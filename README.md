# ML4FF-Calder: Upper Calder Valley Flash Flood Early Warning System

![Python](https://img.shields.io/badge/Python-3.14-blue.svg)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-%3C50ms%20SLA-brightgreen.svg)
![AWS S3](https://img.shields.io/badge/AWS-S3%20Staged-orange.svg)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg)
![License](https://img.shields.io/badge/Capstone-Sunway%20University-navy.svg)

An automated, cloud-staged **Pipe-and-Filter** flash flood early warning system for the **Upper Calder Valley catchment (UK)** that adapts the **Machine Learning for Flash Flood (ML4FF)** framework with satellite-derived **Soil Water Index (SWI)** historical memory for **120-minute (2-hour) ahead** river-level forecasting.

> **Academic Project:** Capstone Project 2 — Bachelor of Software Engineering (Hons), Sunway University  
> **Author:** Charissa Santos Cruz (`23016199`)  
> **Supervisor:** Professor Ts. Dr.-Ing. Lau Sian Lun  
> **Date:** 24 December 2026

---

## Table of Contents
- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Data Sources](#data-sources)
- [Key Results & Benchmarks](#key-results--benchmarks)
- [Repository Structure](#repository-structure)
- [Quickstart & Usage](#quickstart--usage)
- [Dashboard Features](#dashboard-features)
- [Verification & Testing](#verification--testing)
- [Limitations & Future Work](#limitations--future-work)
- [References](#references)

---

## Overview

Traditional physics-based hydrodynamic models suffer from high computational latency, while existing ML4FF implementations are designed for manual, offline batch benchmarking. **ML4FF-Calder** bridges this gap by:

1. **Integrating Subsurface Wetness Memory:** Combining 15-minute rainfall and river-stage telemetry with a **100–120 day Soil Water Index (`SWI_020`) lag vector** (selected via the Bayesian Information Criterion, BIC) to capture antecedent catchment wetness.
2. **Automating Model Selection:** Evaluating four curated regressors (**Ridge Regression, Random Forest, LightGBM, and XGBoost**) with chronological `80/20` splitting, in-fold scaling, `TimeSeriesSplit`, and Bayesian hyperparameter tuning (`hyperopt`).
3. **Achieving Sub-50 ms Live Inference:** Exporting the winning model to **ONNX** for decoupled, lightweight CPU-only serving via AWS S3 ETag-cached registries.
4. **Providing Real-Time Visualization:** Serving forecasts, rainfall hyetographs, catchment maps, and flood threshold alerts through an interactive **Streamlit + Plotly** dashboard.

**SDG Alignment:** SDG 11 (*Sustainable Cities and Communities*) & SDG 13 (*Climate Action*).

---

## System Architecture

The system operates as a **6-phase Pipe-and-Filter architecture** split into two decoupled pipelines:

### Pipeline A — Cloud-Staged Batch Training (Phases 1–3)
| Phase | Filter / Component | Description |
| :--- | :--- | :--- |
| **Phase 1** | `wekeo_swi_client.py` & `ea_hydrology_client.py` | Ingests daily Copernicus CLMS SWI NetCDF rasters (1,946 daily tiles) and 15-min UK EA gauge CSVs into AWS S3 (`s3://ml4ff-calder-23016199/raw/`). |
| **Phase 2** | `preprocess_swi_ea_data.py` | Clips SWI rasters, masks invalid values (>200), interpolates daily gaps, builds BIC-selected SWI lags (`swi_lag_0` to `swi_lag_100`), and merges with 15-min telemetry into `calder_dataset.csv` (`172,704 rows × 129 features`). |
| **Phase 3** | `train_ml4ff.py` | Runs 80/20 chronological split, `TimeSeriesSplit`, and Bayesian TPE tuning across 4 regressors. Enforces the 5-metric ML4FF validation gate before exporting `model.onnx`, `scaler.pkl`, `config.json`, and `metrics.json` to S3 (`models/latest/`). |

### Pipeline B — Online Live Execution & Alerting (Phases 4–6)
| Phase | Filter / Component | Description |
| :--- | :--- | :--- |
| **Phase 4** | SQLite WAL State Store (`ml4ff_state.db`) | Persists the rolling 120-day `swi_rolling_state`, live `gauge_telemetry`, and `forecast_logs` with concurrent read/write support. |
| **Phase 5** | `inference_runner.py` | Syncs S3 model artifacts via HTTP ETag caching, polls live UK EA readings every 15 minutes, assembles the live feature vector, and executes ONNX Runtime CPU inference (`< 50 ms`). |
| **Phase 6** | `dashboard_app.py` | Evaluates $t + 120\text{ min}$ stage forecasts against Todmorden Callis Bridge flood thresholds (`1.20 m` Alert / `1.75 m` Warning) with 60-minute alert cooldowns and renders the live Streamlit UI. |

---

## Data Sources

* **Target Outlet Gauge:** Todmorden Callis Bridge (`Station ID: L12061`, measure: `0b5fd566-d9d1-4c66-8855-a096610cd1d1-level-i-900-m-qualified`)
* **Hydrological Telemetry:** [UK Environment Agency Real-Time Flood Monitoring API](https://environment.data.gov.uk/flood-monitoring/doc/reference) (15-minute rainfall & river stage across 28 active stage gauges, including Todmorden, Hebden Bridge, Mytholmroyd, Cragg Brook, Gorpley/Walsden Moor, and Widdop Reservoir)
* **Satellite Soil Moisture:** Copernicus Land Monitoring Service (CLMS) 1 km daily `SWI_020` via the **WEkEO Harmonized Data Access (HDA) API** (`BBox: [-2.18, 53.68, -1.85, 53.83]`)

---

## Key Results & Benchmarks

All four curated regressors passed every metric in the **ML4FF Validation Gate** on the unseen 20% chronological holdout set:

| Model | NSE (`> 0.70`) | nNSE (`> 0.77`) | KGE (`>= 0.75`) | RMSE (`<= 0.074 m`) | F1 (`> 0.75`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ridge (Winner)** | **0.9643** | **0.9655** | **0.9452** | **0.0287 m** | **0.9025** | **Pass** |
| XGBoost | 0.9528 | 0.9549 | 0.9368 | 0.0329 m | 0.8820 | Pass |
| LightGBM | 0.9502 | 0.9525 | 0.9383 | 0.0339 m | 0.8861 | Pass |
| Random Forest | 0.9481 | 0.9507 | 0.8593 | 0.0345 m | 0.8641 | Pass |

### ONNX CPU Latency & Statistical Significance (1,000 runs)
| Model | Artifact Size | p50 | p95 | p99 | `< 50 ms` SLA |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ridge (Winner)** | **0.9 KB** | **0.102 ms** | **0.698 ms** | **1.817 ms** | **Pass** |
| XGBoost | 71.2 KB | 0.048 ms | 0.080 ms | 0.857 ms | Pass |
| Random Forest | 339.9 KB | 0.065 ms | 0.240 ms | 2.023 ms | Pass |
| LightGBM | 341.2 KB | 0.062 ms | 0.274 ms | 2.151 ms | Pass |

* **Pairwise Diebold–Mariano (HLN) Tests ($h=8, \alpha=0.05$):** Ridge achieved statistically significant wins over Random Forest (`HLN = -3.5843`, `p = 0.000338`) and XGBoost (`HLN = -2.2155`, `p = 0.026729`).
* **SWI Ablation Insight:** Controlled ablation showed raw daily SWI lag expansion slightly degraded overall regression metrics due to multicollinearity, while marginally improving high-flow F1 for XGBoost (`+0.0176`) and Random Forest (`+0.0011`).

---

## Repository Structure

```text
ml4ff-calder/
├── phase1_ingestion/          # WEkEO HDA & UK EA REST API clients
├── phase2_preprocessing/      # preprocess_swi_ea_data.py (SWI lags & telemetry merge)
├── phase3_training/           # train_ml4ff.py & evaluate_ablation_and_dm.py
├── phase5_inference/          # inference_runner.py (S3 ETag sync + ONNX CPU serving)
├── phase6_dashboard/          # dashboard_app.py (Streamlit + Plotly UI)
├── data_cache/                # Local SQLite WAL DB (ml4ff_state.db) & ablation reports
├── requirements.txt
└── README.md
```

## Quicktstart & Usage
### 1. Environment Setup
```text
git clone [https://github.com/chahatespeas/ml4ff-calder.git](https://github.com/chahatespeas/ml4ff-calder.git)
cd ml4ff-calder

python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# Linux / macOS
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Credentials
Ensure AWS credentials are configured for S3 bucket access (s3://ml4ff-calder-23016199/) along with your Copernicus WEkEO HDA API credentials (via environment variables or .env).

### 3. Run Training & Evaluation (Pipeline A)
```text
python -u phase3_training/train_ml4ff.py
```

### 4. Launch Live Dashboard (Pipeline B)
```text
streamlit run dashboard_app.py
```

## Dashboard Features

- **Top-Line KPIs & Alert Banner:** Live observed outlet stage, $t + 2\text{ h}$ ML4FF forecast, catchment SWI saturation (%), and ONNX inference latency (`ms`).
- **Interactive Catchment Map & Hydrograph:** Displays UK EA monitoring stations alongside a dual-axis 15-minute rainfall hyetograph and 2-hour stage trajectory against Flood Alert (`1.20 m`) and Flood Warning (`1.75 m`) thresholds.
- **Tabbed Operational Views:**
  - *Catchment Monitoring Stations* (coordinates & hydrological roles)
  - *Modified ML4FF Model & Validation Gate* (champion regressor & holdout metrics from `metrics.json`)
  - *Recent Forecast & Alert Audit Log* (live SQLite query view)
- **Manual Pipeline Triggers:** Sidebar controls to adjust the hydrograph window, toggle 60-second auto-refresh, clear cache, or trigger an on-demand live inference cycle.

---

## Verification & Testing

- **TC-1 (Zero Leakage):** 80/20 chronological split without shuffling; `StandardScaler` fitted strictly inside each `TimeSeriesSplit` fold.
- **TC-2 (Validation Gate):** All 4 regressors cleared NSE, nNSE, KGE, RMSE, and F1 thresholds on unseen holdout data.
- **TC-3 (S3 Model Registry):** `model.onnx`, `scaler.pkl`, `config.json`, and `metrics.json` synced via HTTP ETag caching.
- **TC-4 (Training–Serving Consistency):** Shared `preprocess_swi_ea_data.py` logic with SQLite WAL mode for concurrent reads/writes.
- **TC-5 (Dashboard & Alerts):** Verified live UI rendering, station registry, and station-calibrated alert cooldowns.
- **TC-6 (Statistical & Latency SLA):** Verified SWI ablation deltas, DM/HLN significance, storm-regime RMSE, and `p99 = 1.817 ms` (`< 50 ms` SLA).

---

## Limitations & Future Work

### Current Limitations
- Dependent on Copernicus CLMS SWI API availability (limits direct deployment outside Europe).
- Satellite sensors capture only the top ~5 cm of soil; raw daily lag columns introduce multicollinearity in linear models.
- Higher error on extreme storm peaks (Ridge `StormRMSE = 0.0954 m` vs. overall `0.0419 m` in ablation diagnostics).
- Alerting is currently dashboard-only (no external SMS/push notifications yet).

### Future Work
- Replace raw daily SWI lags with weighted moving averages or seasonal wetness indices to reduce collinearity.
- Integrate automated SMS/push alert dispatching after field validation against live flood events.
- Extend forecast lead times by combining longer horizons with additional upstream river gauges.
- Expand to global satellite soil moisture datasets (e.g., NASA SMAP) beyond Copernicus coverage.

---

## References

- Soares, J. A. J. P., et al. (2025). *ML4FF: A machine-learning framework for flash flood forecasting applied to a Brazilian watershed.* Journal of Hydrology, 652, 132674. https://doi.org/10.1016/j.jhydrol.2025.132674
- Liu, Y., et al. (2025). *Historical memory in remotely sensed soil moisture can enhance flash flood modeling for headwater catchments in Germany.* Journal of Hydrology, 648, 132395. https://doi.org/10.1016/j.jhydrol.2024.132395
- Gupta, H. V., et al. (2009). *Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling.* Journal of Hydrology, 377(1), 80–91.
- Diebold, F. X., & Mariano, R. S. (1995). *Comparing Predictive Accuracy.* Journal of Business & Economic Statistics, 13(3), 253–263.
