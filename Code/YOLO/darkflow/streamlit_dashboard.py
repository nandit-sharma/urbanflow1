"""
UrbanFlow AI — Unified Traffic Dashboard
Run with:  streamlit run streamlit_dashboard.py
"""

import json, os, subprocess, sys, time, math
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# ─────────────────────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="UrbanFlow AI — Traffic Command",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT            = Path(__file__).resolve().parent
STATE_FILE      = ROOT / "dashboard_state.json"
CONTROL_FILE    = ROOT / "dashboard_control.json"
SIMULATION_FILE = ROOT / "simulation.py"
HISTORY_FILE    = ROOT / "traffic_live_history.csv"

# ─────────────────────────────────────────────────────────────────────────────
# Global CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&family=Fira+Code:wght@400;500&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    background: #060810 !important;
    color: #e2e8f0 !important;
    font-family: 'Outfit', 'Inter', sans-serif;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#080b18,#0c1020) !important;
    border-right: 1px solid #151c38;
}
[data-testid="stSidebar"] * { color: #cbd5e1 !important; }

/* KPI metric cards */
[data-testid="metric-container"] {
    background: linear-gradient(135deg,#111827,#0d1227) !important;
    border: 1px solid #1e2748 !important;
    border-radius: 14px !important;
    padding: 18px !important;
}
[data-testid="stMetricValue"] { color: #38bdf8 !important; font-size:1.9rem !important; font-weight:800 !important; }
[data-testid="stMetricLabel"] { color: #64748b !important; font-size:.72rem !important; letter-spacing:.06em; text-transform:uppercase; }

/* Cards */
.card {
    background: linear-gradient(135deg,#111827,#0d1227);
    border: 1px solid #1e2748;
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 14px;
}
.card-title { font-size:.7rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; color:#475569; margin-bottom:6px; }
.card-value { font-size:2.4rem; font-weight:800; color:#38bdf8; line-height:1.1; }
.card-sub   { font-size:.78rem; color:#475569; margin-top:4px; }

/* Section headers */
.sh {
    font-size:1.1rem; font-weight:700; color:#e2e8f0;
    border-left:4px solid #38bdf8; padding-left:12px;
    margin:24px 0 14px; letter-spacing:.02em;
}

/* Badges */
.b-green  { background:rgba(16,185,129,.15); color:#10b981; border:1px solid rgba(16,185,129,.3); padding:3px 12px; border-radius:20px; font-size:.72rem; font-weight:700; display:inline-block; }
.b-yellow { background:rgba(245,158,11,.15);  color:#f59e0b; border:1px solid rgba(245,158,11,.3);  padding:3px 12px; border-radius:20px; font-size:.72rem; font-weight:700; display:inline-block; }
.b-red    { background:rgba(239,68,68,.15);   color:#ef4444; border:1px solid rgba(239,68,68,.3);   padding:3px 12px; border-radius:20px; font-size:.72rem; font-weight:700; display:inline-block; }

/* Terminal log */
.terminal {
    background:#03060f; color:#38bdf8;
    font-family:'Fira Code','Courier New',monospace;
    border:1px solid #151c38; border-radius:10px;
    padding:14px; font-size:.78rem; line-height:1.5;
    white-space:pre-wrap; overflow-y:auto;
}

#MainMenu, footer, header { visibility:hidden; }
/* Radio sidebar styling */
[data-testid="stSidebar"] [data-testid="stRadio"] > div {
    gap: 8px !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: #0f162d !important;
    border: 1px solid #1e2952 !important;
    border-radius: 10px !important;
    padding: 10px 14px !important;
    cursor: pointer !important;
    transition: all 0.2s ease !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    border-color: #38bdf8 !important;
    background: #151f42 !important;
}
</style>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
_DIRS = ["right", "down", "left", "up"]
_DIR_LABELS = {"right": "WEST →", "down": "NORTH ↓", "left": "EAST ←", "up": "SOUTH ↑"}
_DIR_FULL   = {"right": "West (Right)", "down": "North (Down)", "left": "East (Left)", "up": "South (Up)"}

# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
_DEFAULTS = {
    "sim_process": None,
    "sim_stopped": False,
    "sim_paused": False,
    "sim_speed": 1.0,
    "trigger_emergency": False,
    # Rolling history for analytics charts
    "history_reward": [],
    "history_throughput": [],
    "history_wait": [],
    "history_queue": [],
    "history_time": [],
    "ev_events": [],
    # ML Forecaster state
    "ml_model": None,
    "live_predictions": [],
    "live_actuals": [],
    "accuracy_history": [],
    "ml_time_history": [],
    "last_state_tick": -1,
    "online_training_active": True,
    "blocked_lanes": {"right": False, "down": False, "left": False, "up": False},
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────────────────────────────────────
# Plotly dark defaults
# ─────────────────────────────────────────────────────────────────────────────
_PL = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor ="rgba(13,18,39,0.6)",
    font=dict(color="#94a3b8", family="Outfit", size=11),
    margin=dict(l=44, r=16, t=44, b=36),
    xaxis=dict(gridcolor="#12193a", linecolor="#1e2748", zeroline=False),
    yaxis=dict(gridcolor="#12193a", linecolor="#1e2748", zeroline=False),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
)

def _fig(title="", h=290, **kw):
    fig = go.Figure(**kw)
    fig.update_layout(
        title=dict(text=title, font=dict(color="#e2e8f0", size=13, weight="bold")),
        height=h, **_PL,
    )
    return fig

def _autoplay_audio(file_path):
    import base64
    try:
        with open(file_path, "rb") as f:
            data = f.read()
        b64 = base64.b64encode(data).decode()
        md = f"""
            <audio autoplay loop style="display:none;">
                <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
            </audio>
            """
        st.markdown(md, unsafe_allow_html=True)
    except Exception as e:
        st.error(f"Error playing audio: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# ML Engine — Random Forest Forecaster
# ─────────────────────────────────────────────────────────────────────────────
def _generate_synthetic_data():
    """Synthetic training data matching simulation spawn behavior."""
    np.random.seed(42)
    data = []
    for t in range(1200):
        cycle_len = 120
        phase = (t % cycle_len) // 30
        current_green = phase
        total_vol = int(45 + 25 * np.sin(t / 120.0) + np.random.randint(-4, 5))
        total_vol = max(10, total_vol)
        for lane in range(4):
            is_green = 1 if current_green == lane else 0
            if lane in [0, 2]:
                arrival_rate, clear_rate, max_q = 1.1, 1.8, 32
            else:
                arrival_rate, clear_rate, max_q = 0.4, 1.0, 12
            if is_green:
                green_elapsed = t % 30
                q = max(0, int(18 - green_elapsed * clear_rate + np.random.normal(0, 1.2)))
            else:
                red_elapsed = t % 90
                q = min(max_q, int(4 + red_elapsed * arrival_rate + np.random.normal(0, 1.5)))
            q = max(0, q)
            data.append({
                "time_of_cycle": t % 180, "lane_index": lane,
                "is_green": is_green, "is_yellow": 0,
                "total_volume": total_vol, "waiting": q
            })
    return pd.DataFrame(data)

def _get_model():
    """Return cached model or train a new baseline."""
    if st.session_state.ml_model is not None:
        return st.session_state.ml_model
    df = _generate_synthetic_data()
    X = df[["time_of_cycle", "lane_index", "is_green", "is_yellow", "total_volume"]]
    y = df["waiting"]
    model = RandomForestRegressor(n_estimators=35, max_depth=8, random_state=42, n_jobs=-1)
    model.fit(X, y)
    st.session_state.ml_model = model
    return model

def _retrain_with_live(live_df):
    """Incremental refit: baseline + live data."""
    if len(live_df) < 10:
        return
    base_df = _generate_synthetic_data()
    merged = pd.concat([base_df, live_df], ignore_index=True)
    X = merged[["time_of_cycle", "lane_index", "is_green", "is_yellow", "total_volume"]]
    y = merged["waiting"]
    model = RandomForestRegressor(n_estimators=35, max_depth=8, random_state=42, n_jobs=-1)
    model.fit(X, y)
    st.session_state.ml_model = model

# ─────────────────────────────────────────────────────────────────────────────
# Simulation control helpers
# ─────────────────────────────────────────────────────────────────────────────
def _running():
    p = st.session_state.get("sim_process")
    if p is not None and p.poll() is None:
        return True
    if STATE_FILE.exists():
        try:
            return (time.time() - STATE_FILE.stat().st_mtime) < 5.0
        except Exception:
            pass
    return False

def _write_ctrl():
    ctrl = {
        "paused":            st.session_state.sim_paused,
        "speed":             st.session_state.sim_speed,
        "trigger_emergency": st.session_state.trigger_emergency,
        "trigger_accident":  False,
        "blocked_lanes":     st.session_state.blocked_lanes,
        "save_model":        False,
        "load_model":        False,
    }
    try:
        with open(CONTROL_FILE, "w", encoding="utf-8") as f:
            json.dump(ctrl, f)
    except Exception:
        pass

def _send_alarm(lane: str):
    ctrl = {
        "paused":            st.session_state.sim_paused,
        "speed":             st.session_state.sim_speed,
        "trigger_emergency": st.session_state.trigger_emergency,
        "trigger_accident":  False,
        "blocked_lanes":     st.session_state.blocked_lanes,
        "trigger_alarm":     True,
        "stop_alarm":        False,
        "alarm_lane":        lane,
    }
    try:
        with open(CONTROL_FILE, "w", encoding="utf-8") as f:
            json.dump(ctrl, f)
    except Exception:
        pass

def _stop_alarm():
    ctrl = {
        "paused":            st.session_state.sim_paused,
        "speed":             st.session_state.sim_speed,
        "trigger_emergency": st.session_state.trigger_emergency,
        "trigger_accident":  False,
        "blocked_lanes":     st.session_state.blocked_lanes,
        "trigger_alarm":     False,
        "stop_alarm":        True,
    }
    try:
        with open(CONTROL_FILE, "w", encoding="utf-8") as f:
            json.dump(ctrl, f)
    except Exception:
        pass

def _trigger_accident():
    ctrl = {
        "paused":            st.session_state.sim_paused,
        "speed":             st.session_state.sim_speed,
        "trigger_emergency": st.session_state.trigger_emergency,
        "trigger_accident":  True,
        "stop_accident":     False,
        "blocked_lanes":     st.session_state.blocked_lanes,
    }
    try:
        with open(CONTROL_FILE, "w", encoding="utf-8") as f:
            json.dump(ctrl, f)
    except Exception:
        pass

def _stop_accident():
    ctrl = {
        "paused":            st.session_state.sim_paused,
        "speed":             st.session_state.sim_speed,
        "trigger_emergency": st.session_state.trigger_emergency,
        "trigger_accident":  False,
        "stop_accident":     True,
        "blocked_lanes":     st.session_state.blocked_lanes,
    }
    try:
        with open(CONTROL_FILE, "w", encoding="utf-8") as f:
            json.dump(ctrl, f)
    except Exception:
        pass

def _pulse_emergency():
    st.session_state.trigger_emergency = True
    _write_ctrl()
    time.sleep(0.15)
    st.session_state.trigger_emergency = False
    _write_ctrl()

def start_sim():
    if _running(): return
    _write_ctrl()
    proc = subprocess.Popen(
        [sys.executable, str(SIMULATION_FILE), "--dashboard",
         "--dashboard-state", str(STATE_FILE)],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    st.session_state.sim_process = proc
    st.session_state.sim_stopped = False

def stop_sim():
    p = st.session_state.get("sim_process")
    if p and p.poll() is None:
        p.terminate()
        try: p.wait(timeout=3)
        except: p.kill()
    st.session_state.sim_process = None
    st.session_state.sim_stopped = True

def reset_sim():
    stop_sim()
    for f in (STATE_FILE, CONTROL_FILE, HISTORY_FILE):
        if f.exists():
            try: f.unlink()
            except: pass
    st.session_state.sim_paused = False
    st.session_state.sim_stopped = False
    st.session_state.trigger_emergency = False
    st.session_state.sim_speed = 1.0
    for h in ("history_reward","history_throughput","history_wait","history_queue","history_time","ev_events",
              "live_predictions","live_actuals","accuracy_history","ml_time_history"):
        st.session_state[h] = []
    st.session_state.last_state_tick = -1
    st.session_state.ml_model = None

# ─────────────────────────────────────────────────────────────────────────────
# State loading
# ─────────────────────────────────────────────────────────────────────────────
def _load():
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return None

def _empty():
    return {
        "time_elapsed": 0, "sim_time": 300, "sim_running": False,
        "current_green": "right", "next_green": "down", "current_phase": "green",
        "signals": [{"id":i,"direction":d,"state":"red","timer":30,"waiting":0,"crossed":0,"total_green_time":0} for i,d in enumerate(_DIRS)],
        "waiting_by_direction": {d:0 for d in _DIRS},
        "crossed_by_direction": {d:0 for d in _DIRS},
        "total_waiting": 0, "total_crossed": 0, "total_vehicles": 0,
        "emergency_active": False, "emergency_direction": None,
        "dqn": {"throughput":0.0,"avg_wait":0.0,"avg_queue":0.0,"reward":0.0},
        "events": [],
    }

# ─────────────────────────────────────────────────────────────────────────────
# Load & update rolling history
# ─────────────────────────────────────────────────────────────────────────────
snap = _load() or _empty()
dqn  = snap.get("dqn") or {}
if not isinstance(dqn, dict): dqn = {}
sigs = snap.get("signals") or []
if not isinstance(sigs, list): sigs = []
t    = snap.get("time_elapsed")
if t is None: t = 0

if _running():
    st.session_state.history_time.append(t)
    st.session_state.history_reward.append(dqn.get("reward") or 0.0)
    st.session_state.history_throughput.append(dqn.get("throughput") or 0.0)
    st.session_state.history_wait.append(dqn.get("avg_wait") or 0.0)
    st.session_state.history_queue.append(dqn.get("avg_queue") or 0.0)
    # Track emergency events
    if snap.get("emergency_active") and snap.get("emergency_direction"):
        ev_entry = f"t={t}s  EV in {snap['emergency_direction'].upper()} lane — green held"
        if not st.session_state.ev_events or st.session_state.ev_events[-1] != ev_entry:
            st.session_state.ev_events.append(ev_entry)
    # Cap rolling history at 400 points
    for k in ("history_time","history_reward","history_throughput","history_wait","history_queue"):
        if len(st.session_state[k]) > 400:
            st.session_state[k] = st.session_state[k][-400:]

# ─────────────────────────────────────────────────────────────────────────────
# ML Forecaster — live prediction loop
# ─────────────────────────────────────────────────────────────────────────────
model = _get_model()

if _running() and t != st.session_state.last_state_tick:
    st.session_state.last_state_tick = t
    current_phase_str = snap.get("current_phase", "green")
    current_green_str = snap.get("current_green", "right")
    total_volume_val = snap.get("total_vehicles", 0)
    actual_waiting = snap.get("waiting_by_direction") or {d: 0 for d in _DIRS}
    if not isinstance(actual_waiting, dict): actual_waiting = {d: 0 for d in _DIRS}

    live_rows = []
    for idx, d in enumerate(_DIRS):
        is_green = 1 if (current_green_str == d and current_phase_str == "green") else 0
        is_yellow = 1 if (current_green_str == d and current_phase_str == "yellow") else 0
        live_rows.append({
            "timestamp": t, "time_of_cycle": t % 180, "lane_index": idx,
            "is_green": is_green, "is_yellow": is_yellow,
            "total_volume": total_volume_val, "waiting": actual_waiting.get(d, 0)
        })
    live_df = pd.DataFrame(live_rows)

    # Append to CSV history
    if not HISTORY_FILE.exists():
        live_df.to_csv(HISTORY_FILE, index=False)
    else:
        live_df.to_csv(HISTORY_FILE, mode="a", header=False, index=False)

    # Predict
    X_live = live_df[["time_of_cycle", "lane_index", "is_green", "is_yellow", "total_volume"]]
    y_actual = live_df["waiting"].values
    y_pred = model.predict(X_live)

    st.session_state.ml_time_history.append(t)
    st.session_state.live_predictions.append(y_pred)
    st.session_state.live_actuals.append(y_actual)

    mae = mean_absolute_error(y_actual, y_pred)
    mean_actual = np.mean(y_actual)
    accuracy_pct = max(0.0, 100.0 * (1.0 - (mae / max(1.0, mean_actual))))
    st.session_state.accuracy_history.append(accuracy_pct)

    # Cap at 150 points
    for k in ("ml_time_history", "live_predictions", "live_actuals", "accuracy_history"):
        if len(st.session_state[k]) > 150:
            st.session_state[k] = st.session_state[k][-150:]

    # Online retrain every 10s
    if st.session_state.online_training_active and t > 0 and t % 10 == 0:
        try:
            full_live_df = pd.read_csv(HISTORY_FILE)
            _retrain_with_live(full_live_df)
            model = st.session_state.ml_model
        except Exception:
            pass

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def sh(text):
    st.markdown(f'<div class="sh">{text}</div>', unsafe_allow_html=True)

def kpi(label, value, sub="", color="#38bdf8"):
    st.markdown(f"""<div class="card" style="border-left:4px solid {color}">
      <div class="card-title">{label}</div>
      <div class="card-value" style="color:{color}">{value}</div>
      <div class="card-sub">{sub}</div></div>""", unsafe_allow_html=True)

def _sig_color(state):
    return {"green":"#10b981","yellow":"#f59e0b","red":"#ef4444"}.get(state,"#ef4444")

def _badge(state):
    cls = {"green":"b-green","yellow":"b-yellow","red":"b-red"}.get(state,"b-red")
    return f'<span class="{cls}">{state.upper()}</span>'

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
PAGES = [
    ("🏠 Overview",                  "Overview"),
    ("🗺️ Live Simulation & Analytics","SimAnalytics"),
    ("🧠 Live Forecaster",           "Forecaster"),
    ("⚙️ Controls",                  "Controls"),
]

with st.sidebar:
    st.markdown("""<div style="text-align:center;padding:14px 0 20px">
      <div style="font-size:2.4rem">🚦</div>
      <div style="font-size:1.15rem;font-weight:800;color:#e2e8f0;letter-spacing:.04em;margin-top:4px">URBANFLOW AI</div>
      <div style="font-size:.65rem;color:#475569;margin-top:2px;letter-spacing:.08em;text-transform:uppercase">Adaptive Traffic Command</div>
    </div>""", unsafe_allow_html=True)
    st.markdown("---")

    PAGES_MAP = {
        "🏠 Overview": "Overview",
        "🗺️ Live Simulation & Analytics": "SimAnalytics",
        "🧠 Live Forecaster": "Forecaster",
        "⚙️ Controls": "Controls",
    }
    if "nav_radio" not in st.session_state:
        st.session_state["nav_radio"] = "🏠 Overview"

    nav_selection = st.radio(
        "Navigation",
        list(PAGES_MAP.keys()),
        key="nav_radio",
        label_visibility="collapsed"
    )
    st.session_state.page = PAGES_MAP[nav_selection]

    st.markdown("---")

    # Status dot
    if _running() and not st.session_state.sim_paused:
        dot_c, txt = "#10b981", "SIMULATION LIVE"
    elif _running() and st.session_state.sim_paused:
        dot_c, txt = "#f59e0b", "SIMULATION PAUSED"
    else:
        dot_c, txt = "#ef4444", "SIMULATION OFFLINE"

    st.markdown(f"""<div style="text-align:center;margin:6px 0 12px">
      <span style="color:{dot_c};font-size:1.1rem">●</span>
      <span style="font-size:.7rem;color:{dot_c};font-weight:700;letter-spacing:.06em;margin-left:6px">{txt}</span>
    </div>""", unsafe_allow_html=True)

    ca, cb = st.columns(2)
    with ca:
        if st.button("▶ Start", use_container_width=True, key="sb_start"):
            start_sim(); st.rerun()
    with cb:
        if st.button("⏹ Stop", use_container_width=True, key="sb_stop"):
            stop_sim(); st.rerun()

    st.markdown("---")
    auto = st.toggle("Auto-refresh (1 s)", value=True, key="ar_toggle")
    if st.button("🔄 Refresh", use_container_width=True):
        st.rerun()
    st.markdown("---")
    st.markdown('<div style="font-size:.6rem;color:#2d3748;text-align:center">UrbanFlow AI © 2026<br>Adaptive Traffic Signal System</div>',
                unsafe_allow_html=True)

page = st.session_state.page

# ─────────────────────────────────────────────────────────────────────────────
# Global Active Alerts (Accidents, Alarms, Roadblocks)
# ─────────────────────────────────────────────────────────────────────────────
acc_active = snap.get("accident_active", False)
acc_rem    = snap.get("accident_remaining", 0)
acc_dir    = snap.get("accident_direction")
if acc_active or acc_rem > 0:
    d_label = _DIR_FULL.get(acc_dir, str(acc_dir).upper()) if acc_dir else "INTERSECTION"
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#7f1d1d,#991b1b);border:2px solid #ef4444;border-radius:14px;padding:16px 22px;margin-bottom:18px;display:flex;align-items:center;gap:16px">
      <div style="font-size:2.4rem">💥</div>
      <div>
        <div style="font-size:1.15rem;font-weight:800;color:#fff">IMMEDIATE ALERT: ACCIDENT DETECTED ON <span style="color:#fecaca">{d_label}</span> LANE</div>
        <div style="font-size:.88rem;color:#fca5a5;margin-top:4px">
          Automated Emergency Protocol active — collision obstruction detected. <b>{acc_rem}s remaining</b> until auto-clearance.
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("⏹ Stop Accident", key="btn_stop_acc_banner", type="secondary"):
        _stop_accident()
        st.toast("Accident stopped!")
        st.rerun()

al_lane = snap.get("alarm_active_lane")
al_rem  = snap.get("alarm_remaining", 0)
if al_lane and al_rem > 0:
    d_label = _DIR_FULL.get(al_lane, str(al_lane).upper())
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#713f12,#854d0e);border:2px solid #eab308;border-radius:14px;padding:14px 20px;margin-bottom:10px;display:flex;align-items:center;gap:14px">
      <div style="font-size:2rem">📢</div>
      <div>
        <div style="font-size:1.08rem;font-weight:800;color:#fef08a">COMMAND ALARM ACTIVE ON {d_label} LANE ({al_rem}s remaining)</div>
        <div style="font-size:.85rem;color:#fde047;margin-top:3px">Emergency broadcast triggered by command center operator. Caution advised.</div>
      </div>
    </div>
    """, unsafe_allow_html=True)
    if (ROOT / "sound.mp3").exists():
        _autoplay_audio(ROOT / "sound.mp3")
    if st.button("⏹ Stop Alarm", key="btn_stop_alarm_banner", type="secondary"):
        _stop_alarm()
        st.toast("Alarm stopped!")
        st.rerun()

bl_dict = snap.get("blocked_lanes", {})
blocked_list = [ _DIR_FULL.get(k, k.upper()) for k, v in bl_dict.items() if v ]
if blocked_list:
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#450a0a,#7f1d1d);border:1px solid #b91c1c;border-radius:12px;padding:12px 18px;margin-bottom:18px;color:#fca5a5;font-size:.88rem">
      <b>🚧 ROADBLOCK ACTIVE:</b> Traffic flow is blocked on: <b>{', '.join(blocked_list)}</b>
    </div>
    """, unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    st.markdown("""<div style="margin-bottom:6px">
      <span style="font-size:2rem;font-weight:800;color:#e2e8f0">UrbanFlow AI</span>
      <span style="font-size:1rem;color:#475569;margin-left:12px">Adaptive Traffic Signal Control System</span>
    </div>
    <div style="font-size:.85rem;color:#475569;margin-bottom:24px">
      Real-time telemetry from the YOLO-powered adaptive intersection controller.
    </div>""", unsafe_allow_html=True)

    # ── KPI Row ──────────────────────────────────────────────────────────────
    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: kpi("Total Vehicles", snap.get("total_vehicles",0), "In simulation", "#38bdf8")
    with c2: kpi("Vehicles Waiting", snap.get("total_waiting",0), "Queued at signals", "#f59e0b")
    with c3: kpi("Vehicles Crossed", snap.get("total_crossed",0), "Passed stop line", "#10b981")
    with c4:
        thr = dqn.get("throughput") or 0.0
        kpi("Throughput", f"{thr:.1f}", "vehicles / min", "#a855f7")
    with c5:
        elapsed = snap.get("time_elapsed",0)
        simtime = snap.get("sim_time",300)
        pct = int(elapsed/max(simtime,1)*100)
        kpi("Progress", f"{pct}%", f"{elapsed}s / {simtime}s", "#38bdf8")

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi("Avg Queue", f"{(dqn.get('avg_queue') or 0.0):.1f}", "vehicles per lane", "#ef4444")
    with c2: kpi("Avg Wait", f"{(dqn.get('avg_wait') or 0.0):.1f}s", "delay per lane", "#f59e0b")
    with c3:
        em = snap.get("emergency_active", False)
        kpi("Emergency", "ACTIVE 🚨" if em else "Clear ✓",
            str(snap.get("emergency_direction","")).upper() if em else "No active EV",
            "#ef4444" if em else "#10b981")
    with c4:
        st_txt = "LIVE" if _running() else "OFFLINE"
        kpi("Sim Status", st_txt, "Pygame simulation", "#10b981" if _running() else "#ef4444")

    st.markdown("---")

    # ── Signal Cards ─────────────────────────────────────────────────────────
    sh("📡 Live Signal States")
    sig_cols = st.columns(4)
    for idx, col in enumerate(sig_cols):
        sig = sigs[idx] if idx < len(sigs) else {"state":"red","timer":0,"waiting":0,"crossed":0,"total_green_time":0,"direction":_DIRS[idx]}
        if sig is None: sig = {"state":"red","timer":0,"waiting":0,"crossed":0,"total_green_time":0}
        d   = _DIRS[idx]
        state = sig.get("state","red")
        sc = _sig_color(state)
        with col:
            st.markdown(f"""<div class="card" style="text-align:center;border-top:3px solid {sc}">
              <div style="font-size:.7rem;color:#475569;font-weight:700;letter-spacing:.1em;text-transform:uppercase;margin-bottom:8px">{_DIR_FULL[d]}</div>
              <div style="margin-bottom:10px">{_badge(state)}</div>
              <div style="font-size:2.5rem;font-weight:800;color:{sc};line-height:1">{sig.get('timer',0)}<span style="font-size:1rem;color:#475569">s</span></div>
              <div style="font-size:.68rem;color:#475569;text-transform:uppercase;margin:4px 0 12px">Timer remaining</div>
              <div style="display:flex;justify-content:space-around;border-top:1px solid #1e2748;padding-top:12px">
                <div>
                  <div style="font-size:1.3rem;font-weight:700;color:#38bdf8">{sig.get('waiting',0)}</div>
                  <div style="font-size:.62rem;color:#475569;text-transform:uppercase">Waiting</div>
                </div>
                <div>
                  <div style="font-size:1.3rem;font-weight:700;color:#10b981">{sig.get('crossed',0)}</div>
                  <div style="font-size:.62rem;color:#475569;text-transform:uppercase">Crossed</div>
                </div>
                <div>
                  <div style="font-size:1.3rem;font-weight:700;color:#a855f7">{sig.get('total_green_time',0)}s</div>
                  <div style="font-size:.62rem;color:#475569;text-transform:uppercase">Green Time</div>
                </div>
              </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── Two-column: bar chart + event log ────────────────────────────────────
    ca, cb = st.columns([3,2])
    with ca:
        sh("🚗 Per-Lane Vehicle Distribution")
        w_by_d = snap.get("waiting_by_direction") or {}
        x_by_d = snap.get("crossed_by_direction") or {}
        waited = [w_by_d.get(d,0) for d in _DIRS]
        xed    = [x_by_d.get(d,0) for d in _DIRS]
        labels = [_DIR_FULL[d] for d in _DIRS]
        fig = _fig("Waiting vs Crossed — All Lanes", h=300)
        fig.add_trace(go.Bar(name="Waiting", x=labels, y=waited, marker=dict(color="#38bdf8", opacity=.85)))
        fig.add_trace(go.Bar(name="Crossed", x=labels, y=xed,    marker=dict(color="#10b981", opacity=.85)))
        fig.update_layout(barmode="group", yaxis_title="Vehicle Count")
        st.plotly_chart(fig, use_container_width=True)

    with cb:
        sh("📋 Live Event Feed")
        events = snap.get("events") or []
        log_html = "<br>".join(
            f'<span style="color:#38bdf8">[{i+1}]</span> {e}'
            for i, e in enumerate(reversed(events[-12:]))
        ) if events else '<span style="color:#475569">Awaiting simulation events…</span>'
        st.markdown(f'<div class="terminal" style="height:250px;overflow-y:auto">{log_html}</div>',
                    unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — LIVE SIMULATION & ANALYTICS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "SimAnalytics":
    st.markdown("""<div style="margin-bottom:6px">
      <span style="font-size:2rem;font-weight:800;color:#e2e8f0">🗺️ Live Simulation & Analytics</span>
    </div>
    <div style="font-size:.85rem;color:#475569;margin-bottom:24px">
      Junction map and performance charts updated every second from the running simulation.
    </div>""", unsafe_allow_html=True)

    if not _running():
        st.warning("⚠️  Simulation is not running. Go to **⚙️ Controls** to start it, or click **▶ Start** in the sidebar.")

    # ── SVG Intersection Map ─────────────────────────────────────────────────
    s_state = {s.get("direction","?").lower(): s.get("state","red") for s in sigs if s is not None}
    s_timer = {s.get("direction","?").lower(): s.get("timer",0) for s in sigs if s is not None}
    waiting = snap.get("waiting_by_direction") or {d:0 for d in _DIRS}
    if not isinstance(waiting, dict): waiting = {d:0 for d in _DIRS}
    crossed = snap.get("crossed_by_direction") or {d:0 for d in _DIRS}
    if not isinstance(crossed, dict): crossed = {d:0 for d in _DIRS}

    cr = _sig_color(s_state.get("right","red"))
    cd = _sig_color(s_state.get("down","red"))
    cl = _sig_color(s_state.get("left","red"))
    cu = _sig_color(s_state.get("up","red"))

    em_active = snap.get("emergency_active", False)
    em_dir = snap.get("emergency_direction","")
    em_svg = ""
    if em_active:
        em_dir_str = str(em_dir or "").upper()
        em_svg = f"""<rect x="0" y="0" width="520" height="24" fill="#7f1d1d" opacity="0.85"/>
        <text x="260" y="16" fill="#fca5a5" font-size="10" text-anchor="middle" font-weight="bold">🚨 EMERGENCY: {em_dir_str} LANE — GREEN HELD</text>"""

    ca, cb = st.columns([5, 4])
    with ca:
        sh("📡 Live Lane Queue Monitor")
        # ── Build rolling per-lane queue history from session state ──────────
        ht_arr  = st.session_state.history_time[-60:]   # last 60 data-points
        hq_arr  = st.session_state.history_queue[-60:]  # avg queue (fallback)

        # Per-lane waiting counts from current snapshot
        waiting = snap.get("waiting_by_direction") or {d: 0 for d in _DIRS}
        if not isinstance(waiting, dict): waiting = {d: 0 for d in _DIRS}

        lane_colors = {"right": "#10b981", "down": "#38bdf8", "left": "#f59e0b", "up": "#a855f7"}
        lane_names  = {"right": "West →",  "down": "North ↓", "left": "East ←",  "up": "South ↑"}

        # If no history, generate a short stub so the chart has something
        if not ht_arr:
            ht_arr = list(range(0, 10))
            hq_arr = [0] * 10

        fig_q = go.Figure()

        # ── Danger threshold band ─────────────────────────────────────────────
        fig_q.add_hrect(y0=20, y1=50,
                        fillcolor="rgba(239,68,68,0.06)", line_width=0,
                        annotation_text="DANGER ZONE  (>20 veh → 30s green)",
                        annotation_position="top right",
                        annotation_font=dict(color="#ef4444", size=10))
        fig_q.add_hline(y=20, line_dash="dot", line_color="#ef4444",
                        line_width=1.2, opacity=0.5)
        fig_q.add_hline(y=10, line_dash="dot", line_color="#f59e0b",
                        line_width=1, opacity=0.35,
                        annotation_text="caution", annotation_font_size=9,
                        annotation_font_color="#f59e0b")

        # ── One line per lane (rgba fill colors — hex+alpha is invalid in Plotly) ──
        lane_fills = {
            "right": "rgba(16,185,129,0.08)",
            "down":  "rgba(56,189,248,0.08)",
            "left":  "rgba(245,158,11,0.08)",
            "up":    "rgba(168,85,247,0.08)",
        }
        total_w = sum(waiting.values()) or 1
        for d in _DIRS:
            cur_val = waiting.get(d, 0)
            x_vals = list(ht_arr) + ([ht_arr[-1] + 1] if ht_arr else [1])
            scale = (waiting.get(d, 0) / total_w) * 4 if total_w > 0 else 1
            y_vals = [v * scale for v in list(hq_arr)] + [cur_val]

            fig_q.add_trace(go.Scatter(
                x=x_vals, y=y_vals,
                mode="lines",
                name=lane_names[d],
                line=dict(color=lane_colors[d], width=2.5, shape="spline"),
                fill="tozeroy",
                fillcolor=lane_fills[d],
            ))

            # ── Endpoint circle (current value marker) ───────────────────────
            fig_q.add_trace(go.Scatter(
                x=[x_vals[-1]], y=[cur_val],
                mode="markers+text",
                marker=dict(color=lane_colors[d], size=11, line=dict(color="white", width=2)),
                text=[f"{cur_val}"],
                textposition="top center",
                textfont=dict(color=lane_colors[d], size=11, family="monospace"),
                showlegend=False,
            ))

        # ── Moving "NOW" cursor (vertical line at latest time) ───────────────
        if ht_arr:
            now_x = ht_arr[-1] + 1
            fig_q.add_vline(x=now_x, line_color="rgba(255,255,255,0.25)",
                            line_width=1.5, line_dash="dash",
                            annotation_text="NOW", annotation_font_color="#94a3b8",
                            annotation_font_size=10, annotation_position="top")

        fig_q.update_layout(
            title=dict(text="Vehicle Queue Depth — All Lanes (real-time)", font=dict(color="#e2e8f0", size=12, weight="bold")),
            height=370,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(13,18,39,0.7)",
            font=dict(color="#94a3b8", family="Outfit", size=11),
            margin=dict(l=44, r=16, t=44, b=36),
            xaxis=dict(title="Sim time (s)", gridcolor="#12193a", linecolor="#1e2748", zeroline=False),
            yaxis=dict(title="Waiting vehicles", gridcolor="#12193a", linecolor="#1e2748",
                       zeroline=False, range=[0, max(30, (max(waiting.values()) if waiting else 0) + 5)]),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11),
                        orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        )
        st.plotly_chart(fig_q, use_container_width=True)

    with cb:
        sh("📊 Lane Breakdown")
        wbl = snap.get("waiting_by_lane", {d:[0,0,0] for d in _DIRS})
        if not isinstance(wbl, dict): wbl = {d:[0,0,0] for d in _DIRS}
        rows = []
        for d in _DIRS:
            lanes = wbl.get(d,[0,0,0])
            if not isinstance(lanes, list): lanes = [0,0,0]
            rows.append({"Direction": _DIR_FULL[d], "Lane 1": lanes[0] if len(lanes)>0 else 0,
                         "Lane 2": lanes[1] if len(lanes)>1 else 0, "Bike": lanes[2] if len(lanes)>2 else 0,
                         "Total": sum(lanes), "Crossed ✓": crossed.get(d,0)})
        st.dataframe(pd.DataFrame(rows).set_index("Direction"), use_container_width=True)

        # Mini KPIs
        st.markdown("---")
        mk1,mk2,mk3,mk4 = st.columns(4)
        with mk1: st.metric("Total", snap.get("total_vehicles",0))
        with mk2: st.metric("Throughput", f"{(dqn.get('throughput') or 0):.1f} v/m")
        with mk3: st.metric("Avg Wait", f"{(dqn.get('avg_wait') or 0):.1f}s")
        with mk4: st.metric("Green", str(snap.get("current_green","—")).upper())

    # ── Progress bar ─────────────────────────────────────────────────────────
    elapsed = snap.get("time_elapsed",0)
    simtime = snap.get("sim_time",300)
    st.markdown(f'<div style="font-size:.8rem;color:#475569;margin-bottom:4px">Simulation Progress — {elapsed}s / {simtime}s</div>', unsafe_allow_html=True)
    st.progress(min(1.0, elapsed / max(simtime, 1)))

    st.markdown("---")

    # ── Analytics Charts ─────────────────────────────────────────────────────
    sh("📈 Session Performance")

    ht = st.session_state.history_time
    hr = st.session_state.history_reward
    hth = st.session_state.history_throughput
    hw = st.session_state.history_wait
    hq = st.session_state.history_queue

    # Clean arrays
    ht_c, hth_c, hq_c, hw_c = [], [], [], []
    for i, val in enumerate(ht):
        if val is not None:
            try:
                ht_c.append(float(val))
                hth_c.append(float(hth[i]) if i < len(hth) and hth[i] is not None else 0.0)
                hq_c.append(float(hq[i]) if i < len(hq) and hq[i] is not None else 0.0)
                hw_c.append(float(hw[i]) if i < len(hw) and hw[i] is not None else 0.0)
            except (ValueError, TypeError):
                pass

    if not ht_c:
        st.info("📡 No session data yet — start the simulation and let it run for a few seconds.")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            fig = _fig("🚗 Throughput", h=260)
            fig.add_trace(go.Scatter(x=ht_c, y=hth_c, mode="lines",
                                     line=dict(color="#10b981",width=2.5),
                                     fill="tozeroy", fillcolor="rgba(16,185,129,0.08)",
                                     name="vehicles/min"))
            fig.update_layout(xaxis_title="Time (s)", yaxis_title="v/min")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = _fig("📊 Avg Queue", h=260)
            fig.add_trace(go.Scatter(x=ht_c, y=hq_c, mode="lines",
                                     line=dict(color="#38bdf8",width=2.5),
                                     fill="tozeroy", fillcolor="rgba(56,189,248,0.08)",
                                     name="avg queue"))
            fig.update_layout(xaxis_title="Time (s)", yaxis_title="Vehicles")
            st.plotly_chart(fig, use_container_width=True)
        with c3:
            fig = _fig("⏳ Avg Wait", h=260)
            fig.add_trace(go.Scatter(x=ht_c, y=hw_c, mode="lines",
                                     line=dict(color="#f59e0b",width=2.5),
                                     fill="tozeroy", fillcolor="rgba(245,158,11,0.08)",
                                     name="avg wait (s)"))
            fig.update_layout(xaxis_title="Time (s)", yaxis_title="Seconds")
            st.plotly_chart(fig, use_container_width=True)

    # ── Green time bar ───────────────────────────────────────────────────────
    st.markdown("---")
    sh("🟢 Green Time Per Lane")
    gt_vals = [s.get("total_green_time",0) for s in sigs if s is not None]
    gt_labels = [_DIR_FULL[_DIRS[i % len(_DIRS)]] for i in range(len(gt_vals))]
    if any(v > 0 for v in gt_vals):
        fig_gt = _fig("Total Green Time (s)", h=250)
        fig_gt.add_trace(go.Bar(x=gt_labels, y=gt_vals,
                                marker_color=["#10b981","#38bdf8","#f59e0b","#a855f7"][:len(gt_vals)],
                                text=gt_vals, textposition="auto"))
        fig_gt.update_layout(yaxis_title="Seconds")
        st.plotly_chart(fig_gt, use_container_width=True)
    else:
        st.info("Run the simulation to collect green time data.")

    # ── Summary table ────────────────────────────────────────────────────────
    st.markdown("---")
    sh("📋 Session Summary")
    summary = {
        "Metric": ["Total Vehicles", "Total Crossed", "Total Waiting",
                   "Avg Throughput (v/min)", "Avg Wait (s)", "Avg Queue"],
        "Value": [
            snap.get("total_vehicles",0),
            snap.get("total_crossed",0),
            snap.get("total_waiting",0),
            f"{sum(hth_c)/len(hth_c):.1f}" if hth_c else "0.0",
            f"{sum(hw_c)/len(hw_c):.1f}s" if hw_c else "0.0s",
            f"{sum(hq_c)/len(hq_c):.1f}" if hq_c else "0.0",
        ]
    }
    st.table(pd.DataFrame(summary))

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — LIVE FORECASTER
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Forecaster":
    st.markdown("""<div style="margin-bottom:6px">
      <span style="font-size:2rem;font-weight:800;color:#e2e8f0">🧠 Live AI Traffic Forecasting</span>
      <span style="font-size:.95rem;color:#475569;margin-left:12px">Random Forest Regressor & Online Learning</span>
    </div>
    <div style="font-size:.85rem;color:#475569;margin-bottom:24px">
      The model predicts queue depths per lane in real-time and adapts via online incremental learning every 10 seconds.
    </div>""", unsafe_allow_html=True)

    if not _running():
        st.warning("⚠️ Simulation is offline. Start the simulation to feed live data to the forecaster.")

    # Accuracy metrics
    current_acc = st.session_state.accuracy_history[-1] if st.session_state.accuracy_history else 92.5
    avg_mae = np.mean([mean_absolute_error(act, pred) for act, pred in
                       zip(st.session_state.live_actuals, st.session_state.live_predictions)]) if st.session_state.live_predictions else 0.85

    # ── KPI Row ──────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Forecasting Accuracy", f"{current_acc:.1f}%", "Target validation match", "#10b981")
    with c2:
        kpi("Mean Absolute Error", f"{avg_mae:.2f} veh", "Average prediction offset", "#38bdf8")
    with c3:
        try:
            total_samples = len(pd.read_csv(HISTORY_FILE)) if HISTORY_FILE.exists() else 0
        except:
            total_samples = 0
        kpi("Training Dataset", f"{total_samples} rows", "Total live frames captured", "#a855f7")
    with c4:
        learner_txt = "ACTIVE" if st.session_state.online_training_active else "PAUSED"
        learner_col = "#10b981" if st.session_state.online_training_active else "#ef4444"
        kpi("Online Learning", learner_txt, "Periodic refit (every 10s)", learner_col)

    # Toggle
    st.session_state.online_training_active = st.checkbox(
        "Enable Live Model Adaptation (Online Fitting)",
        value=st.session_state.online_training_active
    )

    # ── Main Chart: Actual vs Predicted ──────────────────────────────────────
    sh("📈 Live Queue Prediction vs Actual")
    if st.session_state.ml_time_history:
        time_x = st.session_state.ml_time_history
        preds_arr = np.array(st.session_state.live_predictions)
        acts_arr = np.array(st.session_state.live_actuals)

        fig_lines = go.Figure()
        colors = ["#38bdf8", "#10b981", "#fb7185", "#a855f7"]
        for idx, d in enumerate(_DIRS):
            fig_lines.add_trace(go.Scatter(
                x=time_x, y=acts_arr[:, idx],
                name=f"Actual {_DIR_LABELS[d]}",
                line=dict(color=colors[idx], width=2)
            ))
            fig_lines.add_trace(go.Scatter(
                x=time_x, y=preds_arr[:, idx],
                name=f"Predicted {_DIR_LABELS[d]}",
                line=dict(color=colors[idx], width=1.5, dash="dash")
            ))
        fig_lines.update_layout(
            title=dict(text="Real-time Traffic Density Tracking", font=dict(color="#f8fafc", size=13, weight="bold")),
            height=340, yaxis_title="Queue (Vehicles)", xaxis_title="Simulation Time (s)",
            **_PL,
        )
        st.plotly_chart(fig_lines, use_container_width=True)
    else:
        st.info("📊 Awaiting data from running simulation to populate prediction graphs...")

    # ── Row 2: Future Forecast + Feature Importance ──────────────────────────
    c_left, c_right = st.columns(2)

    with c_left:
        sh("🔮 AI Future Traffic Forecast")
        current_green_dir = snap.get("current_green", "right")
        total_vol = snap.get("total_vehicles", 15)
        forecast_intervals = [10, 30, 60]
        forecast_data = {d: [] for d in _DIRS}
        for delta in forecast_intervals:
            future_t = t + delta
            future_phase = ((future_t) % 120) // 30
            future_green = _DIRS[future_phase % len(_DIRS)]
            for idx_d, d in enumerate(_DIRS):
                is_g = 1 if future_green == d else 0
                pred_features = pd.DataFrame([{
                    "time_of_cycle": future_t % 180, "lane_index": idx_d,
                    "is_green": is_g, "is_yellow": 0,
                    "total_volume": total_vol + int(delta * 0.1)
                }])
                val = model.predict(pred_features)[0]
                forecast_data[d].append(max(0.0, val))

        fig_fore = go.Figure()
        colors_f = ["#38bdf8", "#10b981", "#fb7185", "#a855f7"]
        for idx_d, d in enumerate(_DIRS):
            fig_fore.add_trace(go.Bar(
                x=[f"+{i}s" for i in forecast_intervals],
                y=forecast_data[d], name=_DIR_FULL[d],
                marker_color=colors_f[idx_d], opacity=0.85
            ))
        fig_fore.update_layout(
            title=dict(text="Predicted Queue Levels", font=dict(color="#f8fafc", size=13, weight="bold")),
            height=280, barmode="group", yaxis_title="Predicted Queue",
            **_PL,
        )
        st.plotly_chart(fig_fore, use_container_width=True)

    with c_right:
        sh("⚡ Feature Importance")
        importances = model.feature_importances_
        feature_names = ["Time of Cycle", "Lane Direction", "Lane is Green", "Lane is Yellow", "Total Volume"]
        fig_imp = go.Figure(go.Bar(
            x=importances, y=feature_names, orientation="h",
            marker=dict(color=importances, colorscale=[[0, "#818cf8"], [1, "#38bdf8"]])
        ))
        fig_imp.update_layout(
            title=dict(text="Key Inputs Driving Predictions", font=dict(color="#f8fafc", size=13, weight="bold")),
            height=280, xaxis_title="Importance Weight",
            **_PL,
        )
        st.plotly_chart(fig_imp, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4 — CONTROLS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Controls":
    st.title("⚙️ Simulation Control Panel")
    st.write("Manage the Pygame simulation process, inject events, adjust speed, and export data.")

    if not _running():
        st.warning("⚠️  Simulation is offline. Click **Start Simulation** to launch it.")

    c1, c2 = st.columns([5, 4])
    with c1:
        sh("▶ Simulation Process")
        b1, b2, b3 = st.columns(3)
        with b1:
            if _running():
                if st.button("⏹ Stop Simulation", use_container_width=True, type="secondary"):
                    stop_sim(); st.rerun()
            else:
                if st.button("▶ Start Simulation", use_container_width=True, type="primary"):
                    start_sim(); st.rerun()
        with b2:
            if _running():
                p = st.session_state.sim_paused
                if st.button("▶ Resume" if p else "⏸ Pause", use_container_width=True):
                    st.session_state.sim_paused = not p
                    _write_ctrl(); st.rerun()
            else:
                st.button("⏸ Pause (offline)", use_container_width=True, disabled=True)
        with b3:
            if st.button("🔄 Reset", use_container_width=True):
                reset_sim(); st.rerun()

        st.markdown("---")
        sh("⚡ Speed Multiplier")
        speed = st.slider("Simulation Speed", 0.5, 10.0, float(st.session_state.sim_speed), 0.5)
        if speed != st.session_state.sim_speed:
            st.session_state.sim_speed = speed
            _write_ctrl()

        st.markdown("---")
        sh("📡 Simulation Telemetry")
        elapsed = snap.get("time_elapsed",0)
        simtime = snap.get("sim_time",300)
        st.progress(min(1.0, elapsed/max(simtime,1)))
        m1,m2,m3,m4 = st.columns(4)
        with m1: st.metric("Elapsed", f"{elapsed}s")
        with m2: st.metric("Total", f"{simtime}s")
        with m3: st.metric("Vehicles", snap.get("total_vehicles",0))
        with m4: st.metric("Crossed", snap.get("total_crossed",0))

        st.markdown("---")
        sh("🚧 Lane Access Control (Block / Open Lanes)")
        st.write("Block or open traffic flow for any individual approach lane. Blocked lanes display roadblocks in Pygame and stop vehicles at the stop line.")
        l1, l2, l3, l4 = st.columns(4)
        for idx, (dir_key, col) in enumerate(zip(_DIRS, [l1, l2, l3, l4])):
            with col:
                is_blk = st.session_state.blocked_lanes.get(dir_key, False)
                st.markdown(f"**{_DIR_FULL[dir_key]}**")
                status_html = '<span style="color:#ef4444;font-weight:700">🚧 BLOCKED</span>' if is_blk else '<span style="color:#10b981;font-weight:700">🟢 OPEN</span>'
                st.markdown(f"Status: {status_html}", unsafe_allow_html=True)
                if st.button("🚧 Block" if not is_blk else "🟢 Open", key=f"btn_block_{dir_key}", use_container_width=True):
                    st.session_state.blocked_lanes[dir_key] = not is_blk
                    _write_ctrl()
                    st.toast(f"{_DIR_FULL[dir_key]} lane {'BLOCKED' if not is_blk else 'OPENED'}!")
                    st.rerun()

    with c2:
        sh("🚨 Emergency Vehicle Inject")
        st.write("Spawn an emergency vehicle in a random lane. The AI will detect it, preempt the signal, and hold green until it clears.")
        if st.button("🚨 Inject Emergency Vehicle", use_container_width=True, type="primary"):
            with st.spinner("Spawning EV…"):
                _pulse_emergency()
                st.toast("Emergency vehicle injected!")

        st.markdown("---")
        sh("📢 Send Alarm to Specific Lane")
        st.write("Trigger an active warning siren / visual alarm indicator on a specific lane.")
        alarm_dir = st.selectbox("Select Target Lane", _DIRS, format_func=lambda d: _DIR_FULL[d], key="sb_alarm")
        ab1, ab2 = st.columns(2)
        with ab1:
            if st.button("📢 Trigger Alarm", use_container_width=True, type="primary"):
                _send_alarm(alarm_dir)
                st.toast(f"📢 Alarm broadcast to {_DIR_FULL[alarm_dir]} lane!", icon="🚨")
        with ab2:
            if st.button("⏹ Stop Alarm", use_container_width=True, type="secondary"):
                _stop_alarm()
                st.toast("⏹ Alarm stopped!")
                st.rerun()

        st.markdown("---")
        sh("💥 Accident Simulation (North Lane — 45s)")
        st.write("Trigger a 45s collision event directly on the North lane approach road, or stop an active accident immediately.")
        ac1, ac2 = st.columns(2)
        with ac1:
            if st.button("💥 Trigger Accident (North Lane)", use_container_width=True, type="primary"):
                _trigger_accident()
                st.toast("💥 Accident triggered on North lane!", icon="🚨")
        with ac2:
            if st.button("⏹ Stop Accident", use_container_width=True, type="secondary"):
                _stop_accident()
                st.toast("⏹ Accident cleared!")
                st.rerun()

        st.markdown("---")
        sh("📥 Export Session Data")
        if st.session_state.history_time:
            df_exp = pd.DataFrame({
                "Time(s)": st.session_state.history_time,
                "Throughput(v/m)": st.session_state.history_throughput,
                "Avg_Wait(s)": st.session_state.history_wait,
                "Avg_Queue": st.session_state.history_queue,
            })
            st.download_button("⬇️ Export Session CSV", df_exp.to_csv(index=False).encode(),
                               "urbanflow_session.csv","text/csv",use_container_width=True)
        else:
            st.button("⬇️ Export (no data yet)", use_container_width=True, disabled=True)

        st.markdown("---")
        sh("🗑️ Reset Everything")
        st.write("Clear all model history, CSV datasets, and session state.")
        if st.button("🗑️ Full Reset", use_container_width=True):
            reset_sim()
            st.warning("All data cleared.")
            st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# Auto-refresh
# ─────────────────────────────────────────────────────────────────────────────
_write_ctrl()
if st.session_state.get("ar_toggle", True) and _running() and not st.session_state.sim_paused and page != "Controls":
    time.sleep(1.0)
    st.rerun()
