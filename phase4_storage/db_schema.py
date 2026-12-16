import os
import sqlite3
import argparse
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

DB_PATH = "data_cache/ml4ff_state.db"


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection configured with WAL mode and foreign-key safety."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_db(db_path: str = DB_PATH) -> None:
    """Create all Tier 3 state, telemetry, and forecast tables and indexes."""
    with get_connection(db_path) as conn:
        # 1. Rolling 100-120 day catchment SWI state (shared with Phase 2 live mode)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS swi_rolling_state (
                obs_date TEXT PRIMARY KEY,
                swi_mean REAL NOT NULL
            )
            """
        )

        # 2. Cleaned 15-minute EA gauge readings (rainfall mm & river stage m)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS gauge_telemetry (
                timestamp TEXT NOT NULL,
                measure_id TEXT NOT NULL,
                parameter TEXT NOT NULL,
                value REAL NOT NULL,
                PRIMARY KEY (timestamp, measure_id)
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_telemetry_ts
            ON gauge_telemetry (timestamp DESC)
            """
        )

        # 3. Live ML4FF inference logs & alert audit trail
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS forecast_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_timestamp TEXT UNIQUE NOT NULL,
                target_timestamp TEXT NOT NULL,
                observed_stage REAL NOT NULL,
                predicted_stage REAL NOT NULL,
                rainfall_15m_mm REAL DEFAULT 0.0,
                swi_saturation_pct REAL NOT NULL,
                inference_ms REAL NOT NULL,
                alert_level TEXT NOT NULL,
                alert_dispatched INTEGER DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_forecast_run_ts
            ON forecast_logs (run_timestamp DESC)
            """
        )


# ---------------------------------------------------------------------------
# READ / WRITE HELPERS FOR INFERENCE RUNNER & DASHBOARD
# ---------------------------------------------------------------------------
def upsert_gauge_telemetry(rows: list[tuple[str, str, str, float]], db_path: str = DB_PATH) -> None:
    """Batch-insert or update 15-minute EA readings: [(timestamp_iso, measure_id, parameter, value), ...]."""
    if not rows:
        return
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO gauge_telemetry (timestamp, measure_id, parameter, value)
            VALUES (?, ?, ?, ?)
            """,
            rows,
        )


def log_forecast(
    run_timestamp: str,
    target_timestamp: str,
    observed_stage: float,
    predicted_stage: float,
    rainfall_15m_mm: float,
    swi_saturation_pct: float,
    inference_ms: float,
    alert_level: str,
    alert_dispatched: bool = False,
    db_path: str = DB_PATH,
) -> None:
    """Persist one 15-minute ML4FF prediction cycle into forecast_logs."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO forecast_logs (
                run_timestamp, target_timestamp, observed_stage, predicted_stage,
                rainfall_15m_mm, swi_saturation_pct, inference_ms, alert_level, alert_dispatched
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_timestamp,
                target_timestamp,
                float(observed_stage),
                float(predicted_stage),
                float(rainfall_15m_mm),
                float(swi_saturation_pct),
                float(inference_ms),
                alert_level,
                int(alert_dispatched),
            ),
        )


def fetch_recent_forecasts(hours: int = 48, db_path: str = DB_PATH) -> pd.DataFrame:
    """Return the most recent forecast cycles ordered chronologically for dashboard plotting."""
    init_db(db_path)
    limit_rows = max(1, hours * 4)
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT run_timestamp, target_timestamp, observed_stage, predicted_stage,
                   rainfall_15m_mm, swi_saturation_pct, inference_ms, alert_level, alert_dispatched
            FROM forecast_logs
            ORDER BY run_timestamp DESC
            LIMIT ?
            """,
            conn,
            params=(limit_rows,),
        )
    if df.empty:
        return df
    df["run_timestamp"] = pd.to_datetime(df["run_timestamp"], utc=True)
    df["target_timestamp"] = pd.to_datetime(df["target_timestamp"], utc=True)
    return df.sort_values("run_timestamp").reset_index(drop=True)


def get_last_dispatched_alert(db_path: str = DB_PATH) -> dict | None:
    """Return the most recent dispatched alert row for cooldown deduplication."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT run_timestamp, alert_level, predicted_stage
            FROM forecast_logs
            WHERE alert_dispatched = 1
            ORDER BY run_timestamp DESC
            LIMIT 1
            """
        ).fetchone()
    return dict(row) if row else None


# ---------------------------------------------------------------------------
# SYNTHETIC HYDROGRAPH SEEDER (Enables immediate Phase 6 Dashboard Testing)
# ---------------------------------------------------------------------------
def seed_mock_forecasts(hours: int = 48, db_path: str = DB_PATH) -> None:
    """Seed 48 hours (192 x 15-min steps) of realistic Upper Calder storm response data."""
    init_db(db_path)
    now_utc = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    now_utc -= timedelta(minutes=now_utc.minute % 15)

    steps = hours * 4
    rng = np.random.default_rng(42)

    # Simulate a convective storm pulse peaking ~6 hours ago
    t_idx = np.arange(steps)
    storm_center = steps - 24
    rainfall = np.maximum(0.0, 4.2 * np.exp(-0.5 * ((t_idx - storm_center) / 5.0) ** 2) + rng.normal(0, 0.15, steps))
    rainfall = np.where(rainfall < 0.2, 0.0, np.round(rainfall, 2))

    # River stage responds ~2 hours (8 steps) after rainfall peak
    stage_response = 1.15 * np.exp(-0.5 * ((t_idx - (storm_center + 8)) / 9.0) ** 2)
    observed_stage = np.round(0.68 + stage_response + rng.normal(0, 0.015, steps), 3)

    # Predicted t+120min stage tracks the upcoming hydrograph limb closely
    predicted_stage = np.round(
        0.68 + 1.15 * np.exp(-0.5 * ((t_idx + 8 - (storm_center + 8)) / 9.0) ** 2) + rng.normal(0, 0.02, steps),
        3,
    )

    for i in range(steps):
        run_ts = now_utc - timedelta(minutes=15 * (steps - 1 - i))
        target_ts = run_ts + timedelta(minutes=120)
        pred_val = float(predicted_stage[i])

        if pred_val >= 1.75:
            level = "FLOOD_WARNING"
        elif pred_val >= 1.40:
            level = "FLOOD_ALERT"
        else:
            level = "NORMAL"

        log_forecast(
            run_timestamp=run_ts.isoformat(),
            target_timestamp=target_ts.isoformat(),
            observed_stage=float(observed_stage[i]),
            predicted_stage=pred_val,
            rainfall_15m_mm=float(rainfall[i]),
            swi_saturation_pct=round(74.5 + 0.05 * i, 2),
            inference_ms=round(float(rng.uniform(4.2, 11.8)), 2),
            alert_level=level,
            alert_dispatched=(level != "NORMAL" and i % 8 == 0),
            db_path=db_path,
        )

    print(f"[DB SEEDED] Inserted {steps} synthetic 15-min forecast cycles into {db_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Initialize ML4FF SQLite Persistence Layer")
    parser.add_argument("--db-path", default=DB_PATH, help="Path to SQLite database file")
    parser.add_argument("--seed", action="store_true", help="Populate 48h of mock hydrograph data for UI testing")
    args = parser.parse_args()

    init_db(args.db_path)
    print(f"[DB READY] Initialized WAL-mode SQLite schema at {args.db_path}")
    if args.seed:
        seed_mock_forecasts(hours=48, db_path=args.db_path)