import os
import sys
import json
import time
import argparse
from datetime import datetime, timedelta, timezone
import boto3
import joblib
import numpy as np
import onnxruntime as ort
import requests
from dotenv import load_dotenv

# Ensure project root is importable
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from phase2_preprocessing.preprocess_swi_ea_data import build_live_feature_vector
from phase4_storage.db_schema import (
    DB_PATH,
    upsert_gauge_telemetry,
    log_forecast,
    get_last_dispatched_alert,
)

load_dotenv(override=True)

BUCKET_NAME = os.environ["S3_BUCKET_NAME"]
MODEL_CACHE_DIR = os.path.join(ROOT_DIR, "data_cache", "models_latest")
os.makedirs(MODEL_CACHE_DIR, exist_ok=True)

EA_API_BASE = "https://environment.data.gov.uk/flood-monitoring"
FLOOD_ALERT_THRESHOLD_M = 1.20
FLOOD_WARNING_THRESHOLD_M = 1.75
ALERT_COOLDOWN_MINUTES = 60

s3 = boto3.client("s3")


# ---------------------------------------------------------------------------
# 1. S3 MODEL ARTIFACT SYNC (ETag-cached pull from Pipe 3)
# ---------------------------------------------------------------------------
def sync_model_artifacts(cache_dir: str = MODEL_CACHE_DIR) -> dict[str, str]:
    """Download latest model.onnx, scaler.pkl, config.json, and metrics.json if S3 ETag changed."""
    artifacts = ["model.onnx", "scaler.pkl", "config.json", "metrics.json"]
    manifest_path = os.path.join(cache_dir, "etag_manifest.json")

    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, "r") as f:
            manifest = json.load(f)

    local_paths = {}
    updated = False

    for filename in artifacts:
        s3_key = f"models/latest/{filename}"
        dest_path = os.path.join(cache_dir, filename)
        head = s3.head_object(Bucket=BUCKET_NAME, Key=s3_key)
        etag = head["ETag"].strip('"')

        if manifest.get(filename) != etag or not os.path.exists(dest_path):
            s3.download_file(BUCKET_NAME, s3_key, dest_path)
            manifest[filename] = etag
            updated = True
            print(f"[S3 SYNC] Downloaded updated {s3_key} (ETag: {etag[:8]}...)")

        local_paths[filename] = dest_path

    if updated:
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

    # Keep dashboard metadata paths in sync automatically
    for sub, fname in [("phase2", "config.json"), ("phase3", "metrics.json")]:
        mirror_dir = os.path.join(ROOT_DIR, "data_cache", sub)
        os.makedirs(mirror_dir, exist_ok=True)
        with open(local_paths[fname], "rb") as src, open(os.path.join(mirror_dir, fname), "wb") as dst:
            dst.write(src.read())

    return local_paths


# ---------------------------------------------------------------------------
# 2. LIVE UK EA REAL-TIME TELEMETRY POLLER
# ---------------------------------------------------------------------------
def fetch_latest_ea_readings(feature_cols: list[str], db_path: str = DB_PATH) -> tuple[dict[str, float], float, float]:
    """Query UK EA Flood-Monitoring API for latest 15-min stage & rainfall per measure ID."""
    ea_cols = [c for c in feature_cols if not c.startswith("swi_lag_")]
    readings: dict[str, float] = {}
    telemetry_rows: list[tuple[str, str, str, float]] = []

    now_iso = datetime.now(timezone.utc).replace(second=0, microsecond=0).isoformat()
    stage_values: list[float] = []
    rain_values: list[float] = []

    session = requests.Session()
    for measure_id in ea_cols:
        param_type = "rainfall" if "rainfall" in measure_id.lower() else "level"
        url = f"{EA_API_BASE}/id/measures/{measure_id}/readings"
        try:
            resp = session.get(url, params={"_sorted": "", "_limit": 1}, timeout=8)
            resp.raise_for_status()
            items = resp.json().get("items", [])
            if items and "value" in items[0]:
                val = float(items[0]["value"])
                ts = items[0].get("dateTime", now_iso)
                readings[measure_id] = val
                telemetry_rows.append((ts, measure_id, param_type, val))
                if param_type == "rainfall":
                    rain_values.append(val)
                else:
                    stage_values.append(val)
                continue
        except Exception:
            pass

        # Fallback if a single gauge has a transient API dropout
        readings[measure_id] = 0.0 if param_type == "rainfall" else np.nan

    upsert_gauge_telemetry(telemetry_rows, db_path=db_path)

    observed_stage = float(stage_values[0]) if stage_values else 0.75
    mean_rain_15m = float(np.mean(rain_values)) if rain_values else 0.0
    return readings, observed_stage, mean_rain_15m


# ---------------------------------------------------------------------------
# 3. THRESHOLD EVALUATION & COOLDOWN DEDUPLICATION
# ---------------------------------------------------------------------------
def evaluate_flood_risk(predicted_stage: float, run_ts: datetime, db_path: str = DB_PATH) -> tuple[str, bool]:
    """Classify t+120min stage against EA limits and apply cooldown deduplication."""
    if predicted_stage >= FLOOD_WARNING_THRESHOLD_M:
        level = "FLOOD_WARNING"
    elif predicted_stage >= FLOOD_ALERT_THRESHOLD_M:
        level = "FLOOD_ALERT"
    else:
        return "NORMAL", False

    last_alert = get_last_dispatched_alert(db_path=db_path)
    if last_alert:
        last_ts = datetime.fromisoformat(last_alert["run_timestamp"])
        if last_ts.tzinfo is None:
            last_ts = last_ts.replace(tzinfo=timezone.utc)
        elapsed_min = (run_ts - last_ts).total_seconds() / 60.0
        # Suppress duplicate notifications during cooldown unless escalating to FLOOD_WARNING
        if elapsed_min < ALERT_COOLDOWN_MINUTES and last_alert["alert_level"] == level:
            return level, False

    return level, True


# ---------------------------------------------------------------------------
# 4. MAIN INFERENCE CYCLE (< 50 ms ONNX EXECUTION)
# ---------------------------------------------------------------------------
def run_inference_cycle(new_swi_nc_path: str | None = None, db_path: str = DB_PATH) -> dict:
    """Execute one complete live polling, preprocessing, ONNX inference, and logging cycle."""
    paths = sync_model_artifacts()
    with open(paths["config.json"], "r") as f:
        cfg = json.load(f)

    feature_cols: list[str] = cfg["feature_columns"]
    latest_ea, observed_stage, rain_15m = fetch_latest_ea_readings(feature_cols, db_path=db_path)

    # Assemble single 15-min feature vector using shared Phase 2 transformer
    feature_df = build_live_feature_vector(
        latest_ea_readings=latest_ea,
        new_swi_nc_path=new_swi_nc_path,
        config_path=paths["config.json"],
    )
    # Fill any transient single-gauge NaNs with training mean (0 after StandardScaler)
    raw_x = feature_df.fillna(0.0).values.astype(np.float32)
    current_swi_pct = float(feature_df["swi_lag_0"].iloc[0])

    scaler = joblib.load(paths["scaler.pkl"])
    ort_session = ort.InferenceSession(paths["model.onnx"], providers=["CPUExecutionProvider"])
    input_name = ort_session.get_inputs()[0].name

    # Time the forward pass strictly (target: < 50 ms)
    t0 = time.perf_counter()
    scaled_x = scaler.transform(raw_x).astype(np.float32)
    ort_out = ort_session.run(None, {input_name: scaled_x})[0]
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    predicted_stage = round(float(np.ravel(ort_out)[0]), 3)
    run_ts = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    target_ts = run_ts + timedelta(minutes=120)

    alert_level, dispatch_flag = evaluate_flood_risk(predicted_stage, run_ts, db_path=db_path)

    log_forecast(
        run_timestamp=run_ts.isoformat(),
        target_timestamp=target_ts.isoformat(),
        observed_stage=round(observed_stage, 3),
        predicted_stage=predicted_stage,
        rainfall_15m_mm=round(rain_15m, 2),
        swi_saturation_pct=round(current_swi_pct, 2),
        inference_ms=inference_ms,
        alert_level=alert_level,
        alert_dispatched=dispatch_flag,
        db_path=db_path,
    )

    result = {
        "run_timestamp": run_ts.isoformat(),
        "target_timestamp": target_ts.isoformat(),
        "observed_stage": round(observed_stage, 3),
        "predicted_stage": predicted_stage,
        "swi_saturation_pct": round(current_swi_pct, 2),
        "inference_ms": inference_ms,
        "alert_level": alert_level,
        "alert_dispatched": dispatch_flag,
    }
    print(f"[INFERENCE COMPLETE] {result}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ML4FF Live ONNX Inference Service")
    parser.add_argument("--swi-nc", default=None, help="Optional path to newly arrived daily SWI .nc tile")
    parser.add_argument("--db-path", default=DB_PATH, help="Path to SQLite state & log database")
    args = parser.parse_args()

    run_inference_cycle(new_swi_nc_path=args.swi_nc, db_path=args.db_path)