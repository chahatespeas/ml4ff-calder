import os
import json
import boto3
import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK, space_eval
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, f1_score
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from onnxmltools import convert_lightgbm, convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType as OnnxToolsFloatTensorType

load_dotenv(override=True)

BUCKET_NAME = os.environ["S3_BUCKET_NAME"]
WORK_DIR = "data_cache/phase3"
os.makedirs(WORK_DIR, exist_ok=True)
s3 = boto3.client("s3")


# ---------------------------------------------------------------------------
# 1. HYDROLOGIC EVALUATION METRICS (ML4FF Validation Gate)
# ---------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, flood_quantile: float = 0.90) -> dict:
    """Compute NSE, normalized NSE (nNSE), KGE, RMSE, and high-flow F1."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))

    denom = np.sum((y_true - np.mean(y_true)) ** 2)
    nse = float(1.0 - (np.sum((y_true - y_pred) ** 2) / (denom + 1e-12)))
    nnse = float(1.0 / (2.0 - nse)) if nse < 2.0 else 0.0

    # Kling-Gupta Efficiency (KGE)
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 0 else 0.0
    alpha = float(np.std(y_pred) / (np.std(y_true) + 1e-12))
    beta = float(np.mean(y_pred) / (np.mean(y_true) + 1e-12))
    kge = float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))

    # Binary flood-threshold exceedance F1
    threshold = float(np.quantile(y_true, flood_quantile))
    f1 = float(f1_score(y_true >= threshold, y_pred >= threshold, zero_division=0))

    return {"NSE": nse, "nNSE": nnse, "KGE": kge, "RMSE": rmse, "F1": f1}


# ---------------------------------------------------------------------------
# 2. DATA PREPARATION (t + 120 min = 8 steps ahead at 15-min resolution)
# ---------------------------------------------------------------------------
def load_and_split_dataset(target_col: str, horizon_steps: int = 8):
    """Download calder_dataset.csv from S3, create t+120min target, and apply 80/20 split."""
    local_csv = os.path.join(WORK_DIR, "calder_dataset.csv")
    s3.download_file(BUCKET_NAME, "processed/calder_dataset.csv", local_csv)

    df = pd.read_csv(local_csv).sort_values("timestamp").reset_index(drop=True)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in {list(df.columns)}")

    # Drop any gauge columns that are 100% NaN in this date window
    df = df.dropna(axis=1, how="all")

    # Create t + 120 min (8 x 15-min steps) target and drop only rows missing the target
    df["target_stage_t120"] = df[target_col].shift(-horizon_steps)
    df = df.dropna(subset=["target_stage_t120"]).reset_index(drop=True)

    feature_cols = [c for c in df.columns if c not in ("timestamp", "target_stage_t120")]
    # Fill remaining sensor dropouts forward/backward (0.0 fallback for dry/missing rainfall)
    df[feature_cols] = df[feature_cols].ffill().bfill().fillna(0.0)

    if len(df) < 50:
        raise ValueError(f"Insufficient rows ({len(df)}) after alignment; check EA and SWI date overlap.")

    X = df[feature_cols].values.astype(np.float32)
    y = df["target_stage_t120"].values.astype(np.float32)

    split_idx = int(len(df) * 0.80)
    print(f"Dataset ready: {len(df):,} rows ({split_idx:,} train / {len(df) - split_idx:,} holdout), {len(feature_cols)} features")
    return X[:split_idx], y[:split_idx], X[split_idx:], y[split_idx:], feature_cols


# ---------------------------------------------------------------------------
# 3. NESTED CV + BAYESIAN OPTIMIZATION (hyperopt minimizing -nNSE)
# ---------------------------------------------------------------------------
def build_model(model_name: str, params: dict):
    if model_name == "ridge":
        return Ridge(alpha=params["alpha"])
    if model_name == "rf":
        return RandomForestRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            random_state=42,
            n_jobs=-1,
        )
    if model_name == "lgbm":
        return LGBMRegressor(
            n_estimators=int(params["n_estimators"]),
            learning_rate=params["learning_rate"],
            num_leaves=int(params["num_leaves"]),
            random_state=42,
            verbosity=-1,
            n_jobs=-1,
        )
    if model_name == "xgb":
        return XGBRegressor(
            n_estimators=int(params["n_estimators"]),
            learning_rate=params["learning_rate"],
            max_depth=int(params["max_depth"]),
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def tune_and_evaluate(X_train, y_train, X_test, y_test, max_evals: int = 20):
    """Run Nested Time-Series CV + Bayesian TPE optimization across candidate model families."""
    tscv = TimeSeriesSplit(n_splits=4)

    search_spaces = {
        "ridge": {
            "alpha": hp.loguniform("ridge_alpha", np.log(1e-3), np.log(1e3)),
        },
        "rf": {
            "n_estimators": hp.quniform("rf_n_est", 50, 250, 25),
            "max_depth": hp.quniform("rf_depth", 4, 16, 2),
            "min_samples_split": hp.quniform("rf_split", 2, 10, 2),
        },
        "lgbm": {
            "n_estimators": hp.quniform("lgbm_n_est", 50, 300, 25),
            "learning_rate": hp.loguniform("lgbm_lr", np.log(0.01), np.log(0.2)),
            "num_leaves": hp.quniform("lgbm_leaves", 15, 63, 8),
        },
        "xgb": {
            "n_estimators": hp.quniform("xgb_n_est", 50, 300, 25),
            "learning_rate": hp.loguniform("xgb_lr", np.log(0.01), np.log(0.2)),
            "max_depth": hp.quniform("xgb_depth", 3, 9, 1),
        },
    }

    best_overall = {"name": None, "metrics": {"nNSE": -np.inf}, "model": None, "scaler": None, "params": None}

    for name, space in search_spaces.items():
        def objective(params):
            fold_nnse = []
            for tr_idx, val_idx in tscv.split(X_train):
                scaler = StandardScaler()
                X_tr_f = scaler.fit_transform(X_train[tr_idx])
                X_va_f = scaler.transform(X_train[val_idx])

                model = build_model(name, params)
                model.fit(X_tr_f, y_train[tr_idx])
                preds = model.predict(X_va_f)
                fold_nnse.append(compute_metrics(y_train[val_idx], preds)["nNSE"])

            return {"loss": -float(np.mean(fold_nnse)), "status": STATUS_OK}

        best_params = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=max_evals, verbose=False)
        clean_params = space_eval(space, best_params)

        final_scaler = StandardScaler()
        X_train_scaled = final_scaler.fit_transform(X_train)
        X_test_scaled = final_scaler.transform(X_test)

        final_model = build_model(name, clean_params)
        final_model.fit(X_train_scaled, y_train)
        test_preds = final_model.predict(X_test_scaled)
        metrics = compute_metrics(y_test, test_preds)

        print(f"[HOLDOUT] {name.upper():<6} -> {metrics}")

        if metrics["nNSE"] > best_overall["metrics"]["nNSE"]:
            best_overall = {
                "name": name,
                "metrics": metrics,
                "model": final_model,
                "scaler": final_scaler,
                "params": clean_params,
            }

    return best_overall


# ---------------------------------------------------------------------------
# 4. EXPORT MODEL ARTIFACTS (ONNX + PKL + SCALER) TO S3 PIPE 3
# ---------------------------------------------------------------------------
def export_artifacts(winner: dict, feature_cols: list[str], strict_gate: bool = False):
    """Serialize winning model, scaler, metrics, and active feature schema to S3 Pipe 3."""
    n_features = len(feature_cols)
    m = winner["metrics"]
    passed = (
        m["NSE"] > 0.70
        and m["nNSE"] > 0.77
        and m["KGE"] >= 0.75
        and m["RMSE"] <= 0.074
        and m["F1"] > 0.75
    )
    print(f"[VALIDATION GATE] Winner: {winner['name'].upper()} | Passed all thresholds: {passed}")
    if strict_gate and not passed:
        raise RuntimeError(f"Best model failed operational validation gate: {m}")

    model_pkl = os.path.join(WORK_DIR, "model.pkl")
    scaler_pkl = os.path.join(WORK_DIR, "scaler.pkl")
    model_onnx = os.path.join(WORK_DIR, "model.onnx")
    report_json = os.path.join(WORK_DIR, "metrics.json")
    config_json = os.path.join(WORK_DIR, "config.json")

    joblib.dump(winner["model"], model_pkl)
    joblib.dump(winner["scaler"], scaler_pkl)
    with open(report_json, "w") as f:
        json.dump({"winner": winner["name"], "metrics": m, "gate_passed": passed}, f, indent=2)

    # Pull existing config.json (to preserve optimal_p) and overwrite feature_columns with active 37 features
    s3.download_file(BUCKET_NAME, "models/latest/config.json", config_json)
    with open(config_json, "r") as f:
        cfg = json.load(f)
    cfg["feature_columns"] = feature_cols
    with open(config_json, "w") as f:
        json.dump(cfg, f, indent=2)

    # Export ONNX for < 50 ms runtime inference
    name = winner["name"]
    if name in ("ridge", "rf"):
        onnx_obj = convert_sklearn(winner["model"], initial_types=[("input", FloatTensorType([None, n_features]))])
    elif name == "lgbm":
        onnx_obj = convert_lightgbm(winner["model"], initial_types=[("input", OnnxToolsFloatTensorType([None, n_features]))])
    elif name == "xgb":
        onnx_obj = convert_xgboost(winner["model"], initial_types=[("input", OnnxToolsFloatTensorType([None, n_features]))])

    with open(model_onnx, "wb") as f:
        f.write(onnx_obj.SerializeToString())

    for local_file in (model_pkl, scaler_pkl, model_onnx, report_json, config_json):
        s3_key = f"models/latest/{os.path.basename(local_file)}"
        s3.upload_file(local_file, BUCKET_NAME, s3_key)
        print(f"[S3 UPLOADED] s3://{BUCKET_NAME}/{s3_key}")


if __name__ == "__main__":
    # Load full dataset once to pick an active stage column with non-null readings
    s3.download_file(BUCKET_NAME, "processed/calder_dataset.csv", os.path.join(WORK_DIR, "calder_dataset.csv"))
    full_df = pd.read_csv(os.path.join(WORK_DIR, "calder_dataset.csv")).dropna(axis=1, how="all")

    stage_candidates = [
        c for c in full_df.columns
        if ("level" in c.lower() or "stage" in c.lower()) and full_df[c].notna().sum() > 50
    ]
    if not stage_candidates:
        raise RuntimeError(f"No active stage/level columns with data found in {list(full_df.columns)}")

    # Pick the stage gauge with the most valid observations (or hardcode your outlet gauge ID)
    TARGET_COL = max(stage_candidates, key=lambda c: full_df[c].notna().sum())
    print(f"Active stage gauges available: {stage_candidates}")
    print(f"Using target stage column: {TARGET_COL}")

    X_tr, y_tr, X_te, y_te, feat_cols = load_and_split_dataset(target_col=TARGET_COL)
    winner = tune_and_evaluate(X_tr, y_tr, X_te, y_te, max_evals=10)
    # Set strict_gate=True for full multi-year production training
    export_artifacts(winner, feature_cols=feat_cols, strict_gate=False)