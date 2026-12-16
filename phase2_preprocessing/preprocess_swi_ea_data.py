import os
import json
import argparse
import sqlite3
import boto3
import numpy as np
import pandas as pd
import xarray as xr
from dotenv import load_dotenv
from statsmodels.tsa.ar_model import AutoReg

load_dotenv(override=True)

BUCKET_NAME = os.environ["S3_BUCKET_NAME"]
WORK_DIR = "data_cache/phase2"
DB_PATH = "data_cache/ml4ff_state.db"
os.makedirs(WORK_DIR, exist_ok=True)

# Upper Calder Valley catchment bounding box
MIN_LON, MIN_LAT, MAX_LON, MAX_LAT = -2.18, 53.68, -1.85, 53.83
s3 = boto3.client("s3")


# ---------------------------------------------------------------------------
# 1. SHARED SPATIAL & SIGNAL PROCESSING FUNCTIONS (Used by Offline & Live)
# ---------------------------------------------------------------------------
def extract_catchment_swi_from_nc(nc_path: str, band: str = "SWI_020") -> tuple[pd.Timestamp, float]:
    """Clip a daily 1km SWI NetCDF tile to Upper Calder, mask flags (>200), and scale (*0.5)."""
    with xr.open_dataset(nc_path) as ds:
        lat_slice = slice(MAX_LAT, MIN_LAT) if ds.lat[0] > ds.lat[-1] else slice(MIN_LAT, MAX_LAT)
        sub = ds[band].sel(lon=slice(MIN_LON, MAX_LON), lat=lat_slice)

        vals = sub.values.astype("float32")
        # Digital numbers 0..200 map to 0..100% soil saturation; 241..255 are masks/flags
        valid_vals = np.where((vals >= 0) & (vals <= 200), vals * 0.5, np.nan)
        catchment_mean = float(np.nanmean(valid_vals))
        obs_date = pd.to_datetime(ds.time.values[0]).normalize()
    return obs_date, catchment_mean


def interpolate_daily_swi(swi_series: pd.Series) -> pd.Series:
    """Reindex onto a continuous daily calendar and linearly interpolate missing overpass days."""
    swi_clean = swi_series[~swi_series.index.duplicated(keep="last")].sort_index()
    return swi_clean.asfreq("D").interpolate(method="linear").bfill().ffill()


def build_swi_lag_row(swi_window: np.ndarray, max_lag: int) -> dict[str, float]:
    """Build {swi_lag_0: SWI_t, ..., swi_lag_p: SWI_{t-p}} from an ordered daily SWI array."""
    if len(swi_window) < max_lag + 1:
        raise ValueError(f"Need at least {max_lag + 1} daily SWI values, got {len(swi_window)}.")
    recent = swi_window[-(max_lag + 1) :][::-1]  # index 0 = today (t), index p = t - p
    return {f"swi_lag_{lag}": float(recent[lag]) for lag in range(max_lag + 1)}


# ---------------------------------------------------------------------------
# 2. SQLITE ROLLING STATE HELPERS (Bridges Offline Warm-Start & Live Mode)
# ---------------------------------------------------------------------------
def init_state_db(db_path: str = DB_PATH):
    """Initialize SQLite WAL table holding the rolling 120-day SWI state."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS swi_rolling_state (
                obs_date TEXT PRIMARY KEY,
                swi_mean REAL NOT NULL
            )
            """
        )


def sync_swi_to_db(swi_daily: pd.Series, keep_days: int = 130, db_path: str = DB_PATH):
    """Persist the latest rolling window of daily SWI values to SQLite for live inference."""
    init_state_db(db_path)
    tail_series = swi_daily.iloc[-keep_days:]
    rows = [(idx.strftime("%Y-%m-%d"), float(val)) for idx, val in tail_series.items()]
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO swi_rolling_state (obs_date, swi_mean) VALUES (?, ?)",
            rows,
        )
        # Prune entries older than the active rolling buffer
        conn.execute(
            """
            DELETE FROM swi_rolling_state
            WHERE obs_date NOT IN (
                SELECT obs_date FROM swi_rolling_state ORDER BY obs_date DESC LIMIT ?
            )
            """,
            (keep_days,),
        )


def load_swi_window_from_db(db_path: str = DB_PATH) -> pd.Series:
    """Load the cached rolling SWI series from SQLite and interpolate any missed days."""
    init_state_db(db_path)
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT obs_date, swi_mean FROM swi_rolling_state ORDER BY obs_date ASC",
            conn,
        )
    if df.empty:
        raise RuntimeError("swi_rolling_state is empty. Run --mode offline first to warm-start.")
    s = pd.Series(df["swi_mean"].values, index=pd.to_datetime(df["obs_date"]))
    return interpolate_daily_swi(s)


# ---------------------------------------------------------------------------
# 3. OFFLINE BATCH MODE (Pipe 1 S3 Raw -> Pipe 2 S3 calder_dataset.csv)
# ---------------------------------------------------------------------------
def download_s3_prefix(prefix: str, local_subdir: str, max_files: int | None = None) -> list[str]:
    """Download raw S3 objects under a prefix into a local working directory."""
    target_dir = os.path.join(WORK_DIR, local_subdir)
    os.makedirs(target_dir, exist_ok=True)
    paginator = s3.get_paginator("list_objects_v2")
    local_files = []

    for page in paginator.paginate(Bucket=BUCKET_NAME, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            dest = os.path.join(target_dir, os.path.basename(key))
            if not os.path.exists(dest):
                s3.download_file(BUCKET_NAME, key, dest)
            local_files.append(dest)
            if max_files and len(local_files) >= max_files:
                return sorted(local_files)
    return sorted(local_files)


def select_optimal_lag_bic(swi_daily: pd.Series, min_lag: int = 100, max_lag: int = 120) -> int:
    """Select optimal antecedent SWI lookback p in [min_lag, max_lag] minimizing BIC."""
    best_p, best_bic = min_lag, np.inf
    values = swi_daily.values
    for p in range(min_lag, max_lag + 1):
        bic = AutoReg(values, lags=p, hold_back=max_lag).fit().bic
        if bic < best_bic:
            best_bic, best_p = bic, p
    print(f"[BIC CALIBRATION] Optimal SWI lag p = {best_p} days (BIC = {best_bic:.2f})")
    return best_p


def load_and_align_ea_gauges(csv_files: list[str]) -> pd.DataFrame:
    """Load 15-minute EA rainfall and stage CSVs onto a unified 15-min UTC timestamp index."""
    frames = []
    for path in csv_files:
        df = pd.read_csv(path)
        if df.empty or "dateTime" not in df.columns or "value" not in df.columns:
            continue
        col_name = os.path.basename(path).split("_20")[0]
        s = (
            df.assign(timestamp=pd.to_datetime(df["dateTime"], utc=True))
            .drop_duplicates("timestamp")
            .set_index("timestamp")["value"]
            .rename(col_name)
        )
        frames.append(s)

    if not frames:
        raise RuntimeError("No valid EA gauge CSV records found in raw/ea_gauges/.")

    ea_df = pd.concat(frames, axis=1).sort_index()
    # Resample to exact 15-min intervals and interpolate short telemetry dropouts (up to 1 hr)
    ea_df = ea_df.resample("15min").mean().interpolate(method="linear", limit=4)
    return ea_df


def run_offline_pipeline(min_lag: int = 100, max_lag: int = 120, max_nc_files: int | None = None):
    """Execute batch preprocessing: build calder_dataset.csv, save config.json, and warm-start DB."""
    print("[OFFLINE] 1. Pulling EA gauge CSVs and raw SWI NetCDFs from S3...")
    csv_files = download_s3_prefix("raw/ea_gauges/", "ea")
    ea_15min = load_and_align_ea_gauges(csv_files).reset_index()
    ea_15min["date"] = ea_15min["timestamp"].dt.tz_localize(None).dt.normalize()
    ea_min_date = ea_15min["date"].min()
    print(f"[OFFLINE] EA gauge window: {ea_min_date.date()} -> {ea_15min['date'].max().date()}")

    # Pull all SWI files on or after (ea_min_date - max_lag days)
    all_nc = download_s3_prefix("raw/swi/", "swi")
    cutoff_str = (ea_min_date - pd.Timedelta(days=max_lag + 5)).strftime("%Y%m%d")
    nc_files = [
        p for p in all_nc
        if any(tok[:8] >= cutoff_str for tok in os.path.basename(p).split("_") if tok[:8].isdigit())
    ]
    if max_nc_files:
        nc_files = nc_files[:max_nc_files]

    print(f"[OFFLINE] 2. Processing {len(nc_files)} daily SWI rasters (from {cutoff_str})...")
    records = [extract_catchment_swi_from_nc(p) for p in nc_files]
    raw_series = pd.Series(
        [val for _, val in records],
        index=pd.to_datetime([dt for dt, _ in records]),
    )
    swi_daily = interpolate_daily_swi(raw_series)

    sync_swi_to_db(swi_daily, keep_days=max(130, max_lag + 10))

    print(f"[OFFLINE] 3. Running BIC lag selection over p in [{min_lag}, {max_lag}]...")
    optimal_p = select_optimal_lag_bic(swi_daily, min_lag=min_lag, max_lag=max_lag)

    lag_rows = []
    dates = swi_daily.index
    vals = swi_daily.values
    for idx in range(optimal_p, len(vals)):
        row = {"date": dates[idx]}
        row.update(build_swi_lag_row(vals[: idx + 1], max_lag=optimal_p))
        lag_rows.append(row)
    swi_lag_df = pd.DataFrame(lag_rows)

    print("[OFFLINE] 4. Merging 15-min EA gauge streams with daily SWI memory vectors...")
    merged = pd.merge(ea_15min, swi_lag_df, on="date", how="inner").drop(columns=["date"])
    if merged.empty:
        raise RuntimeError(
            f"0 rows after merging EA ({ea_min_date.date()}..{ea_15min['date'].max().date()}) "
            f"with SWI ({swi_daily.index.min().date()}..{swi_daily.index.max().date()}). "
            "Ensure S3 raw/swi/ contains dates overlapping your EA gauges."
        )

    feature_cols = [c for c in merged.columns if c != "timestamp"]
    dataset_path = os.path.join(WORK_DIR, "calder_dataset.csv")
    config_path = os.path.join(WORK_DIR, "config.json")

    merged.to_csv(dataset_path, index=False)
    with open(config_path, "w") as f:
        json.dump({"optimal_p": optimal_p, "feature_columns": feature_cols}, f, indent=2)

    s3.upload_file(dataset_path, BUCKET_NAME, "processed/calder_dataset.csv")
    s3.upload_file(config_path, BUCKET_NAME, "models/latest/config.json")
    print(f"[OFFLINE COMPLETE] Uploaded processed/calder_dataset.csv ({len(merged):,} rows, {len(feature_cols)} features)")


# ---------------------------------------------------------------------------
# 4. LIVE INFERENCE MODE (Filter 5: Single 15-min Feature Vector Assembly)
# ---------------------------------------------------------------------------
def build_live_feature_vector(
    latest_ea_readings: dict[str, float],
    new_swi_nc_path: str | None = None,
    config_path: str = os.path.join(WORK_DIR, "config.json"),
) -> pd.DataFrame:
    """Assemble a single 15-min feature row matching the exact offline training schema."""
    with open(config_path, "r") as f:
        cfg = json.load(f)

    optimal_p: int = cfg["optimal_p"]
    feature_cols: list[str] = cfg["feature_columns"]

    # If a new daily SWI tile arrived today, ingest and shift the SQLite rolling window
    swi_daily = load_swi_window_from_db()
    if new_swi_nc_path and os.path.exists(new_swi_nc_path):
        obs_date, mean_val = extract_catchment_swi_from_nc(new_swi_nc_path)
        swi_daily.loc[obs_date] = mean_val
        swi_daily = interpolate_daily_swi(swi_daily)
        sync_swi_to_db(swi_daily, keep_days=max(130, optimal_p + 10))

    swi_features = build_swi_lag_row(swi_daily.values, max_lag=optimal_p)
    combined = {**latest_ea_readings, **swi_features}

    # Enforce exact column order from offline training to prevent training-serving skew
    ordered_row = {col: combined.get(col, np.nan) for col in feature_cols}
    return pd.DataFrame([ordered_row])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dual-Mode ML4FF Preprocessing & Feature Engineering")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--min-lag", type=int, default=100, help="Minimum BIC lookback days (use 5 for sample tests)")
    parser.add_argument("--max-lag", type=int, default=120, help="Maximum BIC lookback days (use 10 for sample tests)")
    parser.add_argument("--max-nc", type=int, default=None, help="Limit number of .nc files for fast dry-runs")
    args = parser.parse_args()

    if args.mode == "offline":
        run_offline_pipeline(min_lag=args.min_lag, max_lag=args.max_lag, max_nc_files=args.max_nc)
    else:
        # Smoke-test live vector assembly using dummy latest EA readings and the seeded SQLite DB
        with open(os.path.join(WORK_DIR, "config.json"), "r") as f:
            cols = json.load(f)["feature_columns"]
        ea_cols = [c for c in cols if not c.startswith("swi_lag_")]
        mock_live_ea = {c: 0.25 for c in ea_cols}
        live_df = build_live_feature_vector(mock_live_ea)
        print(f"[LIVE VECTOR READY] Shape: {live_df.shape}, NaNs: {int(live_df.isna().sum().sum())}")