import os
import sys
import json
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pydeck as pdk
import streamlit as st
from phase4_storage.db_schema import fetch_recent_forecasts
from phase5_inference.inference_runner import run_inference_cycle

# Ensure project root is importable for phase4_storage and phase5_inference
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from phase4_storage.db_schema import fetch_recent_forecasts

# ---------------------------------------------------------------------------
# 1. PAGE CONFIG & STATIC CATCHMENT METADATA
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Upper Calder ML4FF Flood Early Warning",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Upper Calder Valley bounding box (matches Phase 1 WEkEO SWI clipping)
CALDER_BBOX_POLYGON = [[
    [-2.18, 53.68],
    [-1.85, 53.68],
    [-1.85, 53.83],
    [-2.18, 53.83],
    [-2.18, 53.68],
]]

# Core Environment Agency telemetry stations across the Upper Calder catchment
CALDER_STATIONS = pd.DataFrame([
    {"station": "Todmorden (Salford)", "type": "River Level", "lat": 53.7145, "lon": -2.0968, "role": "Upstream Headwater"},
    {"station": "Hebden Bridge", "type": "River Level", "lat": 53.7412, "lon": -2.0124, "role": "Mid-Catchment Confluence"},
    {"station": "Mytholmroyd (Caldene)", "type": "River Level", "lat": 53.7308, "lon": -1.9835, "role": "Primary Forecast Outlet"},
    {"station": "Cragg Brook (Dauber Bridge)", "type": "River Level", "lat": 53.7261, "lon": -1.9882, "role": "Steep Tributary"},
    {"station": "Gorpley / Walsden Moor", "type": "Rain Gauge", "lat": 53.6980, "lon": -2.1150, "role": "Upland Hyetograph"},
    {"station": "Widdop Reservoir", "type": "Rain Gauge", "lat": 53.7985, "lon": -2.0620, "role": "Northern Moorland Rain"},
])

FLOOD_ALERT_THRESHOLD_M = 1.40    # Skeleton threshold (calibrate to target outlet station)
FLOOD_WARNING_THRESHOLD_M = 1.75


# ---------------------------------------------------------------------------
# 2. DATA & MODEL ARTIFACT LOADERS
# ---------------------------------------------------------------------------
@st.cache_data(ttl=30)
def load_dashboard_data(hours: int) -> pd.DataFrame:
    return fetch_recent_forecasts(hours=hours)


@st.cache_data(ttl=60)
def load_ml4ff_metadata() -> tuple[dict, dict]:
    metrics_path = os.path.join(ROOT_DIR, "data_cache", "phase3", "metrics.json")
    config_path = os.path.join(ROOT_DIR, "data_cache", "phase2", "config.json")

    metrics = {}
    config = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = json.load(f)
    return metrics, config


# ---------------------------------------------------------------------------
# 3. VISUALIZATION BUILDERS (MAP & HYDROGRAPH)
# ---------------------------------------------------------------------------
def build_catchment_map(latest_stage: float, alert_level: str) -> pdk.Deck:
    """Render Upper Calder catchment boundary, river corridor, and EA stations."""
    stations_df = CALDER_STATIONS.copy()

    # Color markers by station type and active flood state
    def marker_color(row):
        if row["role"] == "Primary Forecast Outlet":
            if alert_level == "FLOOD_WARNING":
                return [220, 38, 38, 230]
            if alert_level == "FLOOD_ALERT":
                return [245, 158, 11, 230]
            return [16, 185, 129, 230]
        return [59, 130, 246, 210] if row["type"] == "River Level" else [14, 165, 233, 190]

    stations_df["color"] = stations_df.apply(marker_color, axis=1)
    stations_df["status_note"] = stations_df["role"].apply(
        lambda r: f"Forecast Outlet ({latest_stage:.2f} m)" if r == "Primary Forecast Outlet" else "Active EA Telemetry"
    )

    catchment_layer = pdk.Layer(
        "PolygonLayer",
        data=[{"polygon": CALDER_BBOX_POLYGON[0], "name": "Upper Calder SWI Grid Domain"}],
        get_polygon="polygon",
        get_fill_color=[37, 99, 235, 30],
        get_line_color=[37, 99, 235, 180],
        line_width_min_pixels=2,
        pickable=True,
    )

    station_layer = pdk.Layer(
        "ScatterplotLayer",
        data=stations_df,
        get_position=["lon", "lat"],
        get_fill_color="color",
        get_radius=450,
        pickable=True,
    )

    view_state = pdk.ViewState(latitude=53.745, longitude=-2.02, zoom=10.5, pitch=20)
    return pdk.Deck(
        layers=[catchment_layer, station_layer],
        initial_view_state=view_state,
        tooltip={"text": "{station}\nType: {type}\nRole: {role}\n{status_note}"},
    )


def build_hydrograph_figure(df: pd.DataFrame) -> go.Figure:
    """Build combined inverted rainfall hyetograph + observed vs t+120m predicted stage hydrograph."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.28, 0.72],
    )

    # Top subplot: 15-minute Catchment Rainfall (Hyetograph)
    fig.add_trace(
        go.Bar(
            x=df["run_timestamp"],
            y=df["rainfall_15m_mm"],
            name="Rainfall (mm/15m)",
            marker_color="#38bdf8",
        ),
        row=1,
        col=1,
    )
    fig.update_yaxes(title_text="Rain (mm)", autorange="reversed", row=1, col=1)

    # Bottom subplot: Observed Stage vs. ML4FF Predicted Stage (shifted to target_timestamp)
    fig.add_trace(
        go.Scatter(
            x=df["run_timestamp"],
            y=df["observed_stage"],
            mode="lines",
            name="Observed Stage (m)",
            line=dict(color="#1d4ed8", width=2.5),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["target_timestamp"],
            y=df["predicted_stage"],
            mode="lines",
            name="ML4FF Forecast (t + 120m)",
            line=dict(color="#f97316", width=2.5, dash="dot"),
        ),
        row=2,
        col=1,
    )

    # EA Flood Threshold Reference Lines
    fig.add_hline(
        y=FLOOD_ALERT_THRESHOLD_M,
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text="Flood Alert",
        row=2,
        col=1,
    )
    fig.add_hline(
        y=FLOOD_WARNING_THRESHOLD_M,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text="Flood Warning",
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="Stage (m)", row=2, col=1)
    fig.update_layout(
        height=440,
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    return fig


# ---------------------------------------------------------------------------
# 4. SIDEBAR CONTROLS
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("System Controls")
    lookback_hours = st.slider("Hydrograph Window (Hours)", min_value=6, max_value=48, value=24, step=6)
    auto_refresh = st.toggle("Live Auto-Refresh (60s)", value=True)

    st.divider()
    st.subheader("Manual Pipeline Triggers")
    if st.button("Run Live Inference Cycle", use_container_width=True):
        with st.spinner("Polling UK EA gauges & executing ONNX inference..."):
            res = run_inference_cycle()
        st.cache_data.clear()
        st.success(
            f"Forecast logged: {res['predicted_stage']:.3f} m at t+120m "
            f"({res['inference_ms']:.1f} ms | {res['alert_level']})"
        )
        st.rerun()

    if st.button("Clear Cache & Reload DB", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# ---------------------------------------------------------------------------
# 5. MAIN LIVE DASHBOARD FRAGMENT
# ---------------------------------------------------------------------------
@st.fragment(run_every="60s" if auto_refresh else None)
def render_live_dashboard():
    st.title("Upper Calder Valley Flash Flood Early Warning System")
    st.caption("Pipe & Filter Operational Architecture | Modified ML4FF + Copernicus SWI Subsurface Memory")

    df = load_dashboard_data(hours=lookback_hours)
    metrics_meta, config_meta = load_ml4ff_metadata()

    if df.empty:
        st.warning("No forecast logs found in SQLite. Run `python phase4_storage/db_schema.py --seed` first.")
        return

    latest = df.iloc[-1]
    stage_delta = latest["predicted_stage"] - latest["observed_stage"]

    # --- ROW 1: ACTIVE FLOOD STATUS BANNER ---
    alert_state = latest["alert_level"]
    if alert_state == "FLOOD_WARNING":
        st.error(
            f"**FLOOD WARNING (t + 120 min):** Predicted outlet stage **{latest['predicted_stage']:.2f} m** "
            f"exceeds warning threshold ({FLOOD_WARNING_THRESHOLD_M:.2f} m) by {latest['target_timestamp'].strftime('%H:%M UTC')}."
        )
    elif alert_state == "FLOOD_ALERT":
        st.warning(
            f"**FLOOD ALERT (t + 120 min):** Predicted outlet stage **{latest['predicted_stage']:.2f} m** "
            f"exceeds alert threshold ({FLOOD_ALERT_THRESHOLD_M:.2f} m) by {latest['target_timestamp'].strftime('%H:%M UTC')}."
        )
    else:
        st.success(
            f"**NORMAL FLOW CONDITIONS:** Predicted outlet stage at {latest['target_timestamp'].strftime('%H:%M UTC')} "
            f"is **{latest['predicted_stage']:.2f} m** (below flood thresholds)."
        )

    # --- ROW 2: TOP KPI METRIC STRIP ---
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Observed Outlet Stage", f"{latest['observed_stage']:.3f} m")
    k2.metric("ML4FF Forecast (t + 2h)", f"{latest['predicted_stage']:.3f} m", delta=f"{stage_delta:+.3f} m")
    k3.metric("Catchment SWI Saturation", f"{latest['swi_saturation_pct']:.1f} %")
    k4.metric("ONNX Inference Latency", f"{latest['inference_ms']:.1f} ms")

    st.divider()

    # --- ROW 3: SPATIAL CATCHMENT MAP (LEFT) + HYDROGRAPH FORECAST (RIGHT) ---
    col_map, col_chart = st.columns([1.05, 1.35], gap="medium")

    with col_map:
        st.subheader("Upper Calder Catchment & EA Gauges")
        st.pydeck_chart(build_catchment_map(latest["observed_stage"], alert_state), use_container_width=True)

    with col_chart:
        st.subheader("15-Min Rainfall & 2-Hour Stage Trajectory")
        st.plotly_chart(build_hydrograph_figure(df), use_container_width=True)

    # --- ROW 4: DRILL-DOWN TABS (STATIONS, ML4FF MODEL GATE, RAW LOGS) ---
    tab_stations, tab_model, tab_logs = st.tabs([
        "Catchment Monitoring Stations",
        "Modified ML4FF Model & Validation Gate",
        "Recent Forecast & Alert Audit Log",
    ])

    with tab_stations:
        st.dataframe(CALDER_STATIONS, use_container_width=True, hide_index=True)

    with tab_model:
        if metrics_meta:
            m = metrics_meta.get("metrics", {})
            st.write(f"**Selected Champion Regressor:** `{metrics_meta.get('winner', 'N/A').upper()}` | "
                     f"**BIC Optimal SWI Lag:** `{config_meta.get('optimal_p', 'N/A')} days`")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("NSE (> 0.70)", f"{m.get('NSE', 0):.3f}")
            m2.metric("nNSE (> 0.77)", f"{m.get('nNSE', 0):.3f}")
            m3.metric("KGE (>= 0.75)", f"{m.get('KGE', 0):.3f}")
            m4.metric("RMSE (<= 0.074)", f"{m.get('RMSE', 0):.3f}")
            m5.metric("Flood F1 (> 0.75)", f"{m.get('F1', 0):.3f}")
        else:
            st.info("Training metrics not found yet (`data_cache/phase3/metrics.json`). They will appear automatically once `train_ml4ff.py` completes.")

    with tab_logs:
        st.dataframe(df.sort_values("run_timestamp", ascending=False).head(30), use_container_width=True, hide_index=True)


render_live_dashboard()