import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
import onnxruntime as ort
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from hyperopt import fmin, tpe, hp, STATUS_OK, space_eval
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from onnxmltools import convert_lightgbm, convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType as OnnxToolsFloatTensorType

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from phase3_training.train_ml4ff import (
    WORK_DIR,
    BUCKET_NAME,
    s3,
    compute_metrics,
    build_model,
)

MODEL_NAMES = ["ridge", "rf", "lgbm", "xgb"]
SEARCH_SPACES = {
    "ridge": {"alpha": hp.loguniform("ridge_alpha", np.log(1e-3), np.log(1e3))},
    "rf": {
        "n_estimators": hp.quniform("rf_n_est", 50, 200, 25),
        "max_depth": hp.quniform("rf_depth", 4, 14, 2),
        "min_samples_split": hp.quniform("rf_split", 2, 10, 2),
    },
    "lgbm": {
        "n_estimators": hp.quniform("lgbm_n_est", 50, 250, 25),
        "learning_rate": hp.loguniform("lgbm_lr", np.log(0.01), np.log(0.2)),
        "num_leaves": hp.quniform("lgbm_leaves", 15, 63, 8),
    },
    "xgb": {
        "n_estimators": hp.quniform("xgb_n_est", 50, 250, 25),
        "learning_rate": hp.loguniform("xgb_lr", np.log(0.01), np.log(0.2)),
        "max_depth": hp.quniform("xgb_depth", 3, 8, 1),
    },
}


# ---------------------------------------------------------------------------
# 1. DIEBOLD-MARIANO TEST WITH HARVEY-LEYBOURNE-NEWBOLD (HLN) CORRECTION
# ---------------------------------------------------------------------------
def diebold_mariano_hln(
    y_true: np.ndarray,
    pred_1: np.ndarray,
    pred_2: np.ndarray,
    horizon: int = 8,
    power: int = 2,
) -> dict:
    """Pairwise DM/HLN test comparing equal forecast loss (H0: loss1 == loss2)."""
    e1 = y_true - pred_1
    e2 = y_true - pred_2
    d = np.abs(e1) ** power - np.abs(e2) ** power
    n = len(d)
    d_mean = float(np.mean(d))

    # HAC / Bartlett long-run variance accounting for (h - 1) autocorrelation lags
    d_centered = d - d_mean
    gamma_0 = float(np.dot(d_centered, d_centered) / n)
    var_sum = gamma_0
    max_lag = min(horizon - 1, n - 2)
    for lag in range(1, max_lag + 1):
        weight = 1.0 - (lag / (max_lag + 1.0))
        gamma_k = float(np.dot(d_centered[lag:], d_centered[:-lag]) / n)
        var_sum += 2.0 * weight * gamma_k

    dm_var = max(var_sum / n, 1e-18)
    dm_stat = d_mean / np.sqrt(dm_var)

    # HLN small-sample correction factor
    hln_factor = np.sqrt((n + 1.0 - 2.0 * horizon + (horizon * (horizon - 1.0)) / n) / n)
    hln_stat = float(dm_stat * hln_factor)
    p_value = float(2.0 * stats.t.sf(np.abs(hln_stat), df=n - 1))

    better = "model_1" if d_mean < 0 else "model_2"
    return {
        "dm_hln_stat": round(hln_stat, 4),
        "p_value": round(p_value, 6),
        "significant_5pct": p_value < 0.05,
        "lower_loss_model": better,
    }


# ---------------------------------------------------------------------------
# 2. FLOOD-REGIME STRESS TEST (BASEFLOW vs. >= 85TH PERCENTILE STORM)
# ---------------------------------------------------------------------------
def evaluate_regimes(y_true: np.ndarray, y_pred: np.ndarray, quantile: float = 0.85) -> dict:
    """Split holdout into baseflow (<q) and high-flow storm (>=q) regimes."""
    threshold = float(np.quantile(y_true, quantile))
    storm_mask = y_true >= threshold
    base_mask = ~storm_mask

    base_rmse = float(np.sqrt(np.mean((y_true[base_mask] - y_pred[base_mask]) ** 2)))
    storm_rmse = float(np.sqrt(np.mean((y_true[storm_mask] - y_pred[storm_mask]) ** 2)))

    # Peak amplitude error & peak timing lag (15-min steps)
    true_peak_idx = int(np.argmax(y_true))
    pred_peak_idx = int(np.argmax(y_pred))
    peak_error_m = float(y_pred[pred_peak_idx] - y_true[true_peak_idx])
    peak_lag_steps = int(pred_peak_idx - true_peak_idx)

    return {
        "baseflow_rmse_m": round(base_rmse, 4),
        "storm_rmse_m": round(storm_rmse, 4),
        "storm_threshold_m": round(threshold, 4),
        "peak_error_m": round(peak_error_m, 4),
        "peak_lag_steps_15m": peak_lag_steps,
    }


# ---------------------------------------------------------------------------
# 3. ONNX EXPORT & LATENCY PROFILING (p50 / p95 / p99 OVER 1,000 RUNS)
# ---------------------------------------------------------------------------
def profile_onnx_model(name: str, model, sample_x: np.ndarray, n_runs: int = 1000) -> dict:
    """Export model to ONNX, measure artifact size, and benchmark CPU latency."""
    n_features = sample_x.shape[1]
    if name in ("ridge", "rf"):
        onnx_obj = convert_sklearn(model, initial_types=[("input", FloatTensorType([None, n_features]))])
    elif name == "lgbm":
        onnx_obj = convert_lightgbm(model, initial_types=[("input", OnnxToolsFloatTensorType([None, n_features]))])
    else:
        onnx_obj = convert_xgboost(model, initial_types=[("input", OnnxToolsFloatTensorType([None, n_features]))])

    onnx_bytes = onnx_obj.SerializeToString()
    size_kb = len(onnx_bytes) / 1024.0

    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    single_row = sample_x[:1].astype(np.float32)

    # Warm-up
    for _ in range(25):
        sess.run(None, {input_name: single_row})

    timings_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(None, {input_name: single_row})
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(timings_ms)
    return {
        "onnx_size_kb": round(size_kb, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "passes_50ms_sla": bool(np.percentile(arr, 99) < 50.0),
    }


# ---------------------------------------------------------------------------
# 4. DATASET LOADER & SUITE RUNNER
# ---------------------------------------------------------------------------
def load_split_subset(target_col: str, include_swi: bool, horizon_steps: int = 8):
    local_csv = os.path.join(WORK_DIR, "calder_dataset.csv")
    if not os.path.exists(local_csv):
        s3.download_file(BUCKET_NAME, "processed/calder_dataset.csv", local_csv)

    df = pd.read_csv(local_csv).sort_values("timestamp").reset_index(drop=True)
    df = df.dropna(axis=1, how="all")
    df["target_stage_t120"] = df[target_col].shift(-horizon_steps)
    df = df.dropna(subset=["target_stage_t120"]).reset_index(drop=True)

    all_features = [c for c in df.columns if c not in ("timestamp", "target_stage_t120")]
    if include_swi:
        feature_cols = all_features
    else:
        feature_cols = [c for c in all_features if not c.startswith("swi_lag_")]

    df[feature_cols] = df[feature_cols].ffill().bfill().fillna(0.0)
    X = df[feature_cols].values.astype(np.float32)
    y = df["target_stage_t120"].values.astype(np.float32)

    split_idx = int(len(df) * 0.80)
    return X[:split_idx], y[:split_idx], X[split_idx:], y[split_idx:], feature_cols


def run_suite(X_tr, y_tr, X_te, y_te, max_evals: int, label: str, profile_latency: bool = False):
    tscv = TimeSeriesSplit(n_splits=4)
    results = {}
    preds_map = {}

    print(f"\n=== [{label}] Features: {X_tr.shape[1]} | Train: {len(y_tr):,} | Holdout: {len(y_te):,} ===", flush=True)
    for name in MODEL_NAMES:
        evals = min(8, max_evals) if name == "rf" else max_evals
        print(f"  [TUNING] {name.upper()} ({evals} trials x 4 folds)...", flush=True)
        t_start = time.perf_counter()
        space = SEARCH_SPACES[name]

        def objective(params):
            fold_nnse = []
            for tr_i, va_i in tscv.split(X_tr):
                sc = StandardScaler()
                m = build_model(name, params)
                m.fit(sc.fit_transform(X_tr[tr_i]), y_tr[tr_i])
                p = m.predict(sc.transform(X_tr[va_i]))
                fold_nnse.append(compute_metrics(y_tr[va_i], p)["nNSE"])
            return {"loss": -float(np.mean(fold_nnse)), "status": STATUS_OK}

        best_raw = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=evals, verbose=False)
        best_params = space_eval(space, best_raw)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        model = build_model(name, best_params)
        model.fit(X_tr_s, y_tr)
        y_pred = model.predict(X_te_s)
        tune_sec = round(time.perf_counter() - t_start, 2)

        metrics = compute_metrics(y_te, y_pred)
        regimes = evaluate_regimes(y_te, y_pred, quantile=0.85)

        entry = {
            "tuning_seconds": tune_sec,
            "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
            "regimes": regimes,
        }
        if profile_latency:
            entry["onnx_profile"] = profile_onnx_model(name, model, X_te_s)

        results[name] = entry
        preds_map[name] = y_pred
        print(
            f"  {name.upper():<5} | NSE={metrics['NSE']:.3f} nNSE={metrics['nNSE']:.3f} "
            f"KGE={metrics['KGE']:.3f} RMSE={metrics['RMSE']:.4f} F1={metrics['F1']:.3f} "
            f"| StormRMSE={regimes['storm_rmse_m']:.4f} | {tune_sec:.1f}s",
            flush=True,
        )

    return results, preds_map


def main():
    parser = argparse.ArgumentParser(description="Ablation, Diebold-Mariano, Regime & Latency Audit")
    parser.add_argument(
        "--target-col",
        default="0b5fd566-d9d1-4c66-8855-a096610cd1d1-level-i-900-m-qualified",
        help="Target stage measure column name",
    )
    parser.add_argument("--max-evals", type=int, default=10, help="Hyperopt evals per model")
    parser.add_argument("--horizon", type=int, default=8, help="Forecast horizon in 15-min steps (8 = 120 min)")
    args = parser.parse_args()

    # 1. Ablation Run A: EA gauges only (no SWI lags)
    X_tr_a, y_tr_a, X_te_a, y_te_a, _ = load_split_subset(args.target_col, include_swi=False, horizon_steps=args.horizon)
    res_no_swi, _ = run_suite(X_tr_a, y_tr_a, X_te_a, y_te_a, args.max_evals, "NO-SWI BASELINE", profile_latency=False)

    # 2. Ablation Run B: Full ML4FF features (EA + SWI lags) + ONNX latency profiling
    X_tr_b, y_tr_b, X_te_b, y_te_b, _ = load_split_subset(args.target_col, include_swi=True, horizon_steps=args.horizon)
    res_with_swi, preds_with_swi = run_suite(X_tr_b, y_tr_b, X_te_b, y_te_b, args.max_evals, "WITH-SWI FULL", profile_latency=True)

    # 3. SWI Ablation Deltas (With-SWI minus No-SWI)
    print("\n=== SWI ABLATION DELTAS (WITH-SWI minus NO-SWI) ===", flush=True)
    ablation_deltas = {}
    for name in MODEL_NAMES:
        d_nse = res_with_swi[name]["metrics"]["NSE"] - res_no_swi[name]["metrics"]["NSE"]
        d_kge = res_with_swi[name]["metrics"]["KGE"] - res_no_swi[name]["metrics"]["KGE"]
        d_rmse = res_with_swi[name]["metrics"]["RMSE"] - res_no_swi[name]["metrics"]["RMSE"]
        d_f1 = res_with_swi[name]["metrics"]["F1"] - res_no_swi[name]["metrics"]["F1"]
        ablation_deltas[name] = {
            "delta_NSE": round(d_nse, 4),
            "delta_KGE": round(d_kge, 4),
            "delta_RMSE": round(d_rmse, 4),
            "delta_F1": round(d_f1, 4),
        }
        print(f"  {name.upper():<5} | dNSE={d_nse:+.4f}  dKGE={d_kge:+.4f}  dRMSE={d_rmse:+.4f}  dF1={d_f1:+.4f}", flush=True)

    # 4. Pairwise Diebold-Mariano / HLN tests (Ridge vs. RF, LGBM, XGB)
    print("\n=== PAIRWISE DIEBOLD-MARIANO (HLN) TESTS (h=8, alpha=0.05) ===", flush=True)
    dm_results = {}
    for other in ["rf", "lgbm", "xgb"]:
        key = f"ridge_vs_{other}"
        dm = diebold_mariano_hln(y_te_b, preds_with_swi["ridge"], preds_with_swi[other], horizon=args.horizon)
        dm["lower_loss_model"] = "ridge" if dm["lower_loss_model"] == "model_1" else other
        dm_results[key] = dm
        print(
            f"  RIDGE vs {other.upper():<4} | HLN={dm['dm_hln_stat']:+.4f}  p={dm['p_value']:.6f}  "
            f"| Sig={dm['significant_5pct']}  Winner={dm['lower_loss_model'].upper()}",
            flush=True,
        )

    # 5. ONNX Latency & Size Summary
    print("\n=== ONNX LATENCY & ARTIFACT PROFILE (1,000 CPU runs) ===", flush=True)
    for name in MODEL_NAMES:
        p = res_with_swi[name]["onnx_profile"]
        print(
            f"  {name.upper():<5} | Size={p['onnx_size_kb']:7.1f} KB | "
            f"p50={p['p50_ms']:.3f}ms  p95={p['p95_ms']:.3f}ms  p99={p['p99_ms']:.3f}ms | <50ms={p['passes_50ms_sla']}",
            flush=True,
        )

    report = {
        "target_col": args.target_col,
        "horizon_steps": args.horizon,
        "no_swi_baseline": res_no_swi,
        "with_swi_full": res_with_swi,
        "ablation_deltas": ablation_deltas,
        "diebold_mariano_hln": dm_results,
    }
    out_path = os.path.join(WORK_DIR, "ablation_dm_report.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()