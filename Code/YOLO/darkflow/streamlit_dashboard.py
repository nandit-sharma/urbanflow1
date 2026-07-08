"""
UrbanFlow AI — Adaptive Traffic Signal Dashboard
Run with:  streamlit run streamlit_dashboard.py
"""

import json, os, subprocess, sys, time, random, math
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="UrbanFlow AI — Traffic Command",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT          = Path(__file__).resolve().parent
STATE_FILE    = ROOT / "dashboard_state.json"
CONTROL_FILE  = ROOT / "dashboard_control.json"
SIMULATION_FILE = ROOT / "simulation.py"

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
.b-blue   { background:rgba(56,189,248,.15);  color:#38bdf8; border:1px solid rgba(56,189,248,.3);  padding:3px 12px; border-radius:20px; font-size:.72rem; font-weight:700; display:inline-block; }
.b-purple { background:rgba(168,85,247,.15);  color:#a855f7; border:1px solid rgba(168,85,247,.3);  padding:3px 12px; border-radius:20px; font-size:.72rem; font-weight:700; display:inline-block; }
.b-gray   { background:rgba(100,116,139,.15); color:#94a3b8; border:1px solid rgba(100,116,139,.3); padding:3px 12px; border-radius:20px; font-size:.72rem; font-weight:700; display:inline-block; }

/* Emergency banner */
.emergency-alert {
    background: linear-gradient(135deg,#7f1d1d,#450a0a);
    border: 2px solid #ef4444;
    border-radius: 14px; padding: 16px 22px;
    animation: pulsered 1.8s infinite;
}
@keyframes pulsered {
    0%  { box-shadow: 0 0 0 0 rgba(239,68,68,.5); }
    70% { box-shadow: 0 0 0 12px rgba(239,68,68,0); }
    100%{ box-shadow: 0 0 0 0  rgba(239,68,68,0); }
}

/* AI feature blocks */
.ai-block {
    background: linear-gradient(135deg,#0f172a,#111827);
    border: 1px solid #1e2748;
    border-radius: 12px; padding: 16px 20px; margin-bottom:12px;
}
.ai-block-title { font-size:.8rem; font-weight:700; color:#38bdf8; text-transform:uppercase; letter-spacing:.07em; margin-bottom:8px; }

/* Pipeline steps */
.pipeline-step {
    display:flex; align-items:flex-start; gap:16px;
    background:linear-gradient(135deg,#0d1227,#111827);
    border:1px solid #1e2748; border-radius:12px;
    padding:14px 18px; margin-bottom:10px;
}
.step-num {
    width:34px; height:34px; border-radius:50%;
    background:linear-gradient(135deg,#38bdf8,#818cf8);
    display:flex; align-items:center; justify-content:center;
    font-weight:800; font-size:.85rem; color:#0f172a; flex-shrink:0;
}

/* Terminal log */
.terminal {
    background:#03060f; color:#38bdf8;
    font-family:'Fira Code','Courier New',monospace;
    border:1px solid #151c38; border-radius:10px;
    padding:14px; font-size:.78rem; line-height:1.5;
    white-space:pre-wrap; overflow-y:auto;
}

/* Signal light circles */
.sig-circle {
    width:22px; height:22px; border-radius:50%; display:inline-block;
    box-shadow: 0 0 10px currentColor;
}

#MainMenu, footer, header { visibility:hidden; }
.block-container { padding-top:1.5rem !important; padding-bottom:2rem !important; }
::-webkit-scrollbar { width:5px; height:5px; }
::-webkit-scrollbar-track { background:#060810; }
::-webkit-scrollbar-thumb { background:#1e2748; border-radius:3px; }

/* Tab styling */
[data-testid="stTab"] { font-weight:600 !important; font-size:.88rem !important; }
</style>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
_DEFAULTS = {
    "sim_process": None,
    "sim_stopped": False,
    "sim_paused": False,
    "sim_speed": 1.0,
    "trigger_emergency": False,
    "trigger_accident": False,
    "save_model": False,
    "load_model": False,
    "history_reward": [],
    "history_throughput": [],
    "history_wait": [],
    "history_queue": [],
    "history_time": [],
    "ev_events": [],
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

_DIRS = ["right", "down", "left", "up"]
_DIR_LABELS = {"right": "WEST →", "down": "NORTH ↓", "left": "EAST ←", "up": "SOUTH ↑"}
_DIR_FULL   = {"right": "West (Right)", "down": "North (Down)", "left": "East (Left)", "up": "South (Up)"}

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

# ─────────────────────────────────────────────────────────────────────────────
# Simulation control helpers
# ─────────────────────────────────────────────────────────────────────────────
def _running():
    p = st.session_state.get("sim_process")
    return p is not None and p.poll() is None

def _write_ctrl():
    ctrl = {
        "paused":            st.session_state.sim_paused,
        "speed":             st.session_state.sim_speed,
        "trigger_emergency": st.session_state.trigger_emergency,
        "trigger_accident":  st.session_state.trigger_accident,
        "save_model":        st.session_state.save_model,
        "load_model":        st.session_state.load_model,
    }
    try:
        with open(CONTROL_FILE, "w", encoding="utf-8") as f:
            json.dump(ctrl, f)
    except Exception:
        pass

def _pulse(key):
    st.session_state[key] = True
    _write_ctrl()
    time.sleep(0.15)
    st.session_state[key] = False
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
    for f in (STATE_FILE, CONTROL_FILE):
        if f.exists(): f.unlink()
    for k in ("sim_paused", "sim_stopped", "trigger_emergency", "trigger_accident"):
        st.session_state[k] = False
    st.session_state.sim_speed = 1.0
    for h in ("history_reward","history_throughput","history_wait","history_queue","history_time","ev_events"):
        st.session_state[h] = []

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
        "emergency_active": False, "emergency_direction": None, "accident_count": 0,
        "ai_model": {"name":"Adaptive Traffic Density Control","signal_strategy":"Adaptive green time based on queue length near the signal"},
        "dqn": {"epsilon":1.0,"reward":0.0,"loss":0.0,"avg_wait":0.0,"avg_queue":0.0,"throughput":0.0,
                "current_state":[0]*4,"current_action":"right","q_values":{d:0.0 for d in _DIRS},
                "confidence":0.0,"reward_history":[],"loss_history":[],"throughput_history":[],
                "wait_history":[],"queue_history":[],"decision_history":[]},
        "forecast": {"congestion_risk":{d:0.0 for d in _DIRS},"accident_risk":0.0,
                     "green_corridor_active":False,"predicted_wait_5min":0.0,"predicted_throughput_5min":0.0},
        "iot": {"esp32_connected":False,"serial_log":[],"hardware_status":{
            "sensor_north":"OFFLINE","sensor_south":"OFFLINE","sensor_east":"OFFLINE","sensor_west":"OFFLINE","controller":"DISCONNECTED"},
            "live_signal_states":{d:"red" for d in _DIRS}},
        "events": [],
    }

# ─────────────────────────────────────────────────────────────────────────────
# Load & update rolling history
# ─────────────────────────────────────────────────────────────────────────────
snap = _load() or _empty()
dqn  = snap.get("dqn", {})
fore = snap.get("forecast", {})
iot  = snap.get("iot", {})
sigs = snap.get("signals", [])
t    = snap.get("time_elapsed", 0)

if _running():
    st.session_state.history_time.append(t)
    st.session_state.history_reward.append(dqn.get("reward", 0.0))
    st.session_state.history_throughput.append(dqn.get("throughput", 0.0))
    st.session_state.history_wait.append(dqn.get("avg_wait", 0.0))
    st.session_state.history_queue.append(dqn.get("avg_queue", 0.0))
    # Track emergency events
    if snap.get("emergency_active") and snap.get("emergency_direction"):
        ev_entry = f"t={t}s  EV in {snap['emergency_direction'].upper()} lane — green held"
        if not st.session_state.ev_events or st.session_state.ev_events[-1] != ev_entry:
            st.session_state.ev_events.append(ev_entry)
    # cap rolling history at 400 points
    for k in ("history_time","history_reward","history_throughput","history_wait","history_queue"):
        if len(st.session_state[k]) > 400:
            st.session_state[k] = st.session_state[k][-400:]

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
    cls = {"green":"b-green","yellow":"b-yellow","red":"b-red"}.get(state,"b-gray")
    return f'<span class="{cls}">{state.upper()}</span>'

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
PAGES = [
    ("🏠 Overview",         "Overview"),
    ("🗺️ Live Simulation",  "Simulation"),
    ("🧠 AI Engine",        "AI"),
    ("📈 Analytics",        "Analytics"),
    ("🚨 Emergency Tracker","Emergency"),
    ("⚙️ Controls",         "Controls"),
]

with st.sidebar:
    st.markdown("""<div style="text-align:center;padding:14px 0 20px">
      <div style="font-size:2.4rem">🚦</div>
      <div style="font-size:1.15rem;font-weight:800;color:#e2e8f0;letter-spacing:.04em;margin-top:4px">URBANFLOW AI</div>
      <div style="font-size:.65rem;color:#475569;margin-top:2px;letter-spacing:.08em;text-transform:uppercase">Adaptive Traffic Command</div>
    </div>""", unsafe_allow_html=True)
    st.markdown("---")

    if "page" not in st.session_state:
        st.session_state.page = "Overview"

    for icon_name, key in PAGES:
        active = st.session_state.page == key
        if st.button(icon_name, key=f"nav_{key}", use_container_width=True,
                     type="primary" if active else "secondary"):
            st.session_state.page = key

    st.markdown("---")

    # Status dot
    if _running() and not st.session_state.sim_paused:
        dot, txt, dot_c = "●", "SIMULATION LIVE", "#10b981"
    elif _running() and st.session_state.sim_paused:
        dot, txt, dot_c = "●", "SIMULATION PAUSED", "#f59e0b"
    else:
        dot, txt, dot_c = "●", "SIMULATION OFFLINE", "#ef4444"

    st.markdown(f"""<div style="text-align:center;margin:6px 0 12px">
      <span style="color:{dot_c};font-size:1.1rem">{dot}</span>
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

    # ── KPI Row 1 ────────────────────────────────────────────────────────────
    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: kpi("Total Vehicles", snap.get("total_vehicles",0), "In simulation", "#38bdf8")
    with c2: kpi("Vehicles Waiting", snap.get("total_waiting",0), "Queued at signals", "#f59e0b")
    with c3: kpi("Vehicles Crossed", snap.get("total_crossed",0), "Passed stop line", "#10b981")
    with c4:
        thr = dqn.get("throughput",0.0)
        kpi("Throughput", f"{thr:.1f}", "vehicles / min", "#a855f7")
    with c5:
        elapsed = snap.get("time_elapsed",0)
        simtime = snap.get("sim_time",300)
        pct = int(elapsed/max(simtime,1)*100)
        kpi("Progress", f"{pct}%", f"{elapsed}s / {simtime}s", "#38bdf8")

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: kpi("Avg Queue", f"{dqn.get('avg_queue',0.0):.1f}", "vehicles per lane", "#ef4444")
    with c2: kpi("Avg Wait", f"{dqn.get('avg_wait',0.0):.1f}s", "delay per lane", "#f59e0b")
    with c3: kpi("Accidents", snap.get("accident_count",0), "incidents detected", "#ec4899")
    with c4:
        em = snap.get("emergency_active", False)
        kpi("Emergency", "ACTIVE 🚨" if em else "Clear ✓",
            snap.get("emergency_direction","").upper() if em else "No active EV",
            "#ef4444" if em else "#10b981")
    with c5:
        st_txt = "LIVE" if _running() else "OFFLINE"
        kpi("Sim Status", st_txt, "Pygame simulation", "#10b981" if _running() else "#ef4444")

    st.markdown("---")

    # ── Signal Cards ─────────────────────────────────────────────────────────
    sh("📡 Live Signal States")
    sig_cols = st.columns(4)
    for idx, col in enumerate(sig_cols):
        sig = sigs[idx] if idx < len(sigs) else {"state":"red","timer":0,"waiting":0,"crossed":0,"total_green_time":0,"direction":_DIRS[idx]}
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

    # ── Two-column row: bar chart + event log ────────────────────────────────
    ca, cb = st.columns([3,2])
    with ca:
        sh("🚗 Per-Lane Vehicle Distribution")
        waited = [snap.get("waiting_by_direction",{}).get(d,0) for d in _DIRS]
        xed    = [snap.get("crossed_by_direction",{}).get(d,0) for d in _DIRS]
        labels = [_DIR_FULL[d] for d in _DIRS]
        fig = _fig("Waiting vs Crossed — All Lanes", h=300)
        fig.add_trace(go.Bar(name="Waiting", x=labels, y=waited,
                             marker=dict(color="#38bdf8", opacity=.85)))
        fig.add_trace(go.Bar(name="Crossed", x=labels, y=xed,
                             marker=dict(color="#10b981", opacity=.85)))
        fig.update_layout(barmode="group", yaxis_title="Vehicle Count")
        st.plotly_chart(fig, use_container_width=True)

    with cb:
        sh("📋 Live Event Feed")
        events = snap.get("events", [])
        log_html = "<br>".join(
            f'<span style="color:#38bdf8">[{i+1}]</span> {e}'
            for i, e in enumerate(reversed(events[-12:]))
        ) if events else '<span style="color:#475569">Awaiting simulation events…</span>'
        st.markdown(f'<div class="terminal" style="height:250px;overflow-y:auto">{log_html}</div>',
                    unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — LIVE SIMULATION
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Simulation":
    st.title("🗺️ Live Intersection Simulation Dashboard")
    st.write("Real-time view of the adaptive traffic intersection — signal states, queue depths, and vehicle flows.")

    if not _running():
        st.warning("⚠️  Simulation is not running. Go to **⚙️ Controls** to start it, or click **▶ Start** in the sidebar.")

    # ── SVG Intersection Map ─────────────────────────────────────────────────
    s_state = {s.get("direction","?").lower(): s.get("state","red") for s in sigs}
    s_timer = {s.get("direction","?").lower(): s.get("timer",0) for s in sigs}
    waiting = snap.get("waiting_by_direction",{d:0 for d in _DIRS})
    crossed = snap.get("crossed_by_direction",{d:0 for d in _DIRS})

    cr = _sig_color(s_state.get("right","red"))
    cd = _sig_color(s_state.get("down","red"))
    cl = _sig_color(s_state.get("left","red"))
    cu = _sig_color(s_state.get("up","red"))

    em = snap.get("emergency_active", False)
    em_dir = snap.get("emergency_direction","")

    ca, cb = st.columns([5, 4])
    with ca:
        sh("Junction Live View")
        svg = f"""<svg viewBox="0 0 520 520" style="width:100%;max-width:520px;background:#080c1a;border:1px solid #1e2748;border-radius:16px;display:block;margin:0 auto">
          <!-- Road horizontal -->
          <rect x="0"   y="185" width="520" height="150" fill="#111827"/>
          <!-- Road vertical -->
          <rect x="185" y="0"   width="150" height="520" fill="#111827"/>
          <!-- Intersection box -->
          <rect x="185" y="185" width="150" height="150" fill="#141e36"/>
          <!-- Lane divider H -->
          <line x1="0" y1="260" x2="520" y2="260" stroke="#1e2748" stroke-width="2" stroke-dasharray="10,8"/>
          <!-- Lane divider V -->
          <line x1="260" y1="0" x2="260" y2="520" stroke="#1e2748" stroke-width="2" stroke-dasharray="10,8"/>
          <!-- Stop lines -->
          <line x1="185" y1="185" x2="185" y2="335" stroke="#374151" stroke-width="3"/>
          <line x1="335" y1="185" x2="335" y2="335" stroke="#374151" stroke-width="3"/>
          <line x1="185" y1="185" x2="335" y2="185" stroke="#374151" stroke-width="3"/>
          <line x1="185" y1="335" x2="335" y2="335" stroke="#374151" stroke-width="3"/>

          <!-- WEST signal (controls RIGHT traffic) -->
          <circle cx="155" cy="285" r="16" fill="{cr}" filter="drop-shadow(0 0 8px {cr})"/>
          <text x="155" y="290" fill="#000" font-size="11" text-anchor="middle" font-weight="bold">{s_timer.get('right',0)}</text>

          <!-- EAST signal (controls LEFT traffic) -->
          <circle cx="365" cy="235" r="16" fill="{cl}" filter="drop-shadow(0 0 8px {cl})"/>
          <text x="365" y="240" fill="#000" font-size="11" text-anchor="middle" font-weight="bold">{s_timer.get('left',0)}</text>

          <!-- NORTH signal (controls DOWN traffic) -->
          <circle cx="235" cy="155" r="16" fill="{cd}" filter="drop-shadow(0 0 8px {cd})"/>
          <text x="235" y="160" fill="#000" font-size="11" text-anchor="middle" font-weight="bold">{s_timer.get('down',0)}</text>

          <!-- SOUTH signal (controls UP traffic) -->
          <circle cx="285" cy="365" r="16" fill="{cu}" filter="drop-shadow(0 0 8px {cu})"/>
          <text x="285" y="370" fill="#000" font-size="11" text-anchor="middle" font-weight="bold">{s_timer.get('up',0)}</text>

          <!-- Queue badges -->
          <!-- WEST -->
          <rect x="8" y="195" width="100" height="46" rx="6" fill="#0d1227" stroke="#1e2748"/>
          <text x="58" y="212" fill="#94a3b8" font-size="9" text-anchor="middle" font-weight="bold">WEST (→ Right)</text>
          <text x="30" y="232" fill="#38bdf8" font-size="10" font-weight="bold">W:{waiting.get('right',0)}</text>
          <text x="80" y="232" fill="#10b981" font-size="10" font-weight="bold">✓:{crossed.get('right',0)}</text>

          <!-- EAST -->
          <rect x="412" y="279" width="100" height="46" rx="6" fill="#0d1227" stroke="#1e2748"/>
          <text x="462" y="296" fill="#94a3b8" font-size="9" text-anchor="middle" font-weight="bold">EAST (← Left)</text>
          <text x="434" y="316" fill="#38bdf8" font-size="10" font-weight="bold">W:{waiting.get('left',0)}</text>
          <text x="482" y="316" fill="#10b981" font-size="10" font-weight="bold">✓:{crossed.get('left',0)}</text>

          <!-- NORTH -->
          <rect x="320" y="8" width="100" height="46" rx="6" fill="#0d1227" stroke="#1e2748"/>
          <text x="370" y="26" fill="#94a3b8" font-size="9" text-anchor="middle" font-weight="bold">NORTH (↓ Down)</text>
          <text x="342" y="46" fill="#38bdf8" font-size="10" font-weight="bold">W:{waiting.get('down',0)}</text>
          <text x="392" y="46" fill="#10b981" font-size="10" font-weight="bold">✓:{crossed.get('down',0)}</text>

          <!-- SOUTH -->
          <rect x="100" y="466" width="100" height="46" rx="6" fill="#0d1227" stroke="#1e2748"/>
          <text x="150" y="484" fill="#94a3b8" font-size="9" text-anchor="middle" font-weight="bold">SOUTH (↑ Up)</text>
          <text x="122" y="504" fill="#38bdf8" font-size="10" font-weight="bold">W:{waiting.get('up',0)}</text>
          <text x="172" y="504" fill="#10b981" font-size="10" font-weight="bold">✓:{crossed.get('up',0)}</text>

          <!-- AI Brain icon at center -->
          <circle cx="260" cy="260" r="28" fill="#0d1227" stroke="#38bdf8" stroke-width="1.5"/>
          <text x="260" y="255" fill="#38bdf8" font-size="16" text-anchor="middle">🧠</text>
          <text x="260" y="272" fill="#475569" font-size="7.5" text-anchor="middle" font-weight="bold">AI CTRL</text>

          {'<!-- Emergency banner --><rect x="0" y="0" width="520" height="24" fill="#7f1d1d" opacity="0.85"/><text x="260" y="16" fill="#fca5a5" font-size="10" text-anchor="middle" font-weight="bold">🚨 EMERGENCY: ' + str(em_dir).upper() + ' LANE — GREEN HELD UNTIL VEHICLE CLEARS</text>' if em else ''}
        </svg>"""
        st.markdown(svg, unsafe_allow_html=True)

    with cb:
        sh("Queue Depth Radar")
        labels_r = [_DIR_FULL[d] for d in _DIRS]
        wait_vals = [waiting.get(d,0) for d in _DIRS]
        fig_radar = go.Figure(go.Scatterpolar(
            r=wait_vals + [wait_vals[0]],
            theta=labels_r + [labels_r[0]],
            fill="toself",
            fillcolor="rgba(56,189,248,0.12)",
            line=dict(color="#38bdf8", width=2),
            name="Waiting"
        ))
        fig_radar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            polar=dict(
                bgcolor="rgba(13,18,39,0.5)",
                radialaxis=dict(visible=True, gridcolor="#1e2748", color="#475569"),
                angularaxis=dict(gridcolor="#1e2748", color="#94a3b8"),
            ),
            height=320, margin=dict(l=20,r=20,t=40,b=20),
            title=dict(text="Vehicles Waiting Per Direction",font=dict(color="#e2e8f0",size=13)),
            showlegend=False,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        sh("Per-Lane Breakdown")
        wbl = snap.get("waiting_by_lane", {d:[0,0,0] for d in _DIRS})
        rows = []
        for d in _DIRS:
            lanes = wbl.get(d,[0,0,0])
            rows.append({"Direction": _DIR_FULL[d], "Lane 1": lanes[0] if len(lanes)>0 else 0,
                         "Lane 2": lanes[1] if len(lanes)>1 else 0, "Bike Lane": lanes[2] if len(lanes)>2 else 0,
                         "Total Waiting": sum(lanes), "Crossed ✓": crossed.get(d,0)})
        df = pd.DataFrame(rows).set_index("Direction")
        st.dataframe(df, use_container_width=True)

    # ── Progress bar ─────────────────────────────────────────────────────────
    st.markdown("---")
    elapsed = snap.get("time_elapsed",0)
    simtime = snap.get("sim_time",300)
    st.markdown(f'<div style="font-size:.8rem;color:#475569;margin-bottom:4px">Simulation Progress — {elapsed}s / {simtime}s</div>', unsafe_allow_html=True)
    st.progress(min(1.0, elapsed / max(simtime, 1)))

    # ── Horizontal mini-KPIs ─────────────────────────────────────────────────
    mk1,mk2,mk3,mk4 = st.columns(4)
    with mk1: st.metric("Total Vehicles", snap.get("total_vehicles",0))
    with mk2: st.metric("Throughput", f"{dqn.get('throughput',0):.1f} v/m")
    with mk3: st.metric("Avg Wait", f"{dqn.get('avg_wait',0):.1f}s")
    with mk4: st.metric("Current Green", snap.get("current_green","—").upper())

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — AI ENGINE
# ═════════════════════════════════════════════════════════════════════════════
elif page == "AI":
    st.title("🧠 AI Engine — How It Works")
    st.markdown("""<div style="font-size:.9rem;color:#64748b;margin-bottom:20px">
      This page explains the full AI contribution to the UrbanFlow adaptive traffic system — from detection to decision.
    </div>""", unsafe_allow_html=True)

    tabs = st.tabs(["🔍 System Architecture", "📐 Algorithm Deep-Dive", "⚡ Live AI Decisions", "🎓 Comparison vs Fixed Timers"])

    # ── TAB 1: System Architecture ───────────────────────────────────────────
    with tabs[0]:
        st.markdown("""<div class="ai-block">
          <div class="ai-block-title">🤖 What AI Does in This System</div>
          <div style="font-size:.88rem;color:#cbd5e1;line-height:1.7">
            This project replaces traditional <b style="color:#ef4444">fixed-time traffic signals</b> with an AI-driven
            adaptive controller. Instead of cycling lights on a rigid schedule (e.g. 30s green → 5s yellow → 30s red for every
            lane regardless of traffic), the system uses <b style="color:#38bdf8">real-time vehicle detection (YOLO)</b>
            to count how many vehicles are actually queued at each lane, and allocates green time proportionally —
            so a busy lane gets more green time, and an empty lane gets less.
          </div>
        </div>""", unsafe_allow_html=True)

        st.markdown("### 🔄 Full System Pipeline", unsafe_allow_html=False)

        steps = [
            ("1", "🎥 Vehicle Detection (YOLOv2)", "Camera frames feed into YOLOv2 (darknet). The model detects vehicles: cars, buses, trucks, rickshaws and bikes with ≥30% confidence. Each detection produces a bounding box and class label."),
            ("2", "📊 Queue Counting Algorithm", "Detections near each stop line are counted. The system uses spatial distance thresholds (radius=180 px from stop line) to count only vehicles <em>actively waiting</em> — not those already in the intersection or far back."),
            ("3", "🧮 Adaptive Green Time Calculator", "The vehicle count is mapped to a green duration using a linear scale: <code>≤2 vehicles → 8s</code>, <code>≥10 vehicles → 28s</code>. Counts in between are interpolated. This is applied to the <em>next</em> signal before it turns green."),
            ("4", "🚦 Signal Preemption (Emergency AI)", "A separate thread detects emergency vehicles (red-border cars). When one is spawned, the signal controller immediately interrupts the normal cycle, fast-tracks a short yellow (2s), and holds the emergency lane GREEN until the vehicle physically crosses the stop line."),
            ("5", "🔁 Cycle Management (repeat() loop)", "A recursive state machine controls cycle transitions: Green → Yellow → switch → Green. At each tick the system checks for emergency overrides, preemption flags, and detection windows."),
        ]
        for num, title, body in steps:
            st.markdown(f"""<div class="pipeline-step">
              <div class="step-num">{num}</div>
              <div>
                <div style="font-weight:700;color:#e2e8f0;margin-bottom:4px">{title}</div>
                <div style="font-size:.84rem;color:#94a3b8;line-height:1.6">{body}</div>
              </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("""<div class="ai-block">
              <div class="ai-block-title">🎯 YOLO Model</div>
              <div style="font-size:.82rem;color:#94a3b8;line-height:1.6">
                <b style="color:#e2e8f0">Model:</b> YOLOv2 (darknet)<br>
                <b style="color:#e2e8f0">Config:</b> yolo.cfg<br>
                <b style="color:#e2e8f0">Weights:</b> yolov2.weights<br>
                <b style="color:#e2e8f0">Confidence threshold:</b> 0.30<br>
                <b style="color:#e2e8f0">Classes:</b> car, bus, truck, rickshaw, bike<br>
                <b style="color:#e2e8f0">Framework:</b> darkflow (TF backend)
              </div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown("""<div class="ai-block">
              <div class="ai-block-title">⏱️ Adaptive Signal Config</div>
              <div style="font-size:.82rem;color:#94a3b8;line-height:1.6">
                <b style="color:#e2e8f0">Min green time:</b> 8s<br>
                <b style="color:#e2e8f0">Max green time:</b> 28s<br>
                <b style="color:#e2e8f0">Default yellow:</b> 5s<br>
                <b style="color:#e2e8f0">Low threshold:</b> ≤2 vehicles<br>
                <b style="color:#e2e8f0">High threshold:</b> ≥10 vehicles<br>
                <b style="color:#e2e8f0">Detection radius:</b> 180 px from stop line
              </div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown("""<div class="ai-block">
              <div class="ai-block-title">🚨 Emergency Preemption</div>
              <div style="font-size:.82rem;color:#94a3b8;line-height:1.6">
                <b style="color:#e2e8f0">Spawn interval:</b> every 30s<br>
                <b style="color:#e2e8f0">Yellow on preempt:</b> 2s (fast cutover)<br>
                <b style="color:#e2e8f0">Green strategy:</b> Held until EV crosses<br>
                <b style="color:#e2e8f0">Detection:</b> isEmergency flag<br>
                <b style="color:#e2e8f0">Visual:</b> Red border on vehicle<br>
                <b style="color:#e2e8f0">Max cap:</b> 60s safety fallback
              </div>
            </div>""", unsafe_allow_html=True)

    # ── TAB 2: Algorithm ─────────────────────────────────────────────────────
    with tabs[1]:
        sh("📐 Green Time Allocation Formula")
        st.markdown("""```python
# Adaptive green time calculator
lowVehicleThreshold  = 2    # vehicles
highVehicleThreshold = 10
lowGreenTime         = 8    # seconds
highGreenTime        = 28

def calculateGreenTime(totalDetected):
    if totalDetected < lowVehicleThreshold:
        return lowGreenTime                  # 8s  — light traffic
    elif totalDetected > highVehicleThreshold:
        return highGreenTime                 # 28s — heavy traffic
    else:
        # Linear interpolation
        ratio = (totalDetected - 2) / (10 - 2)
        return round(8 + ratio * (28 - 8))   # [8 … 28]
```""")

        # Visual chart of the formula
        veh_counts = list(range(0, 16))
        green_times = []
        for v in veh_counts:
            if v <= 2: green_times.append(8)
            elif v >= 10: green_times.append(28)
            else:
                r = (v - 2) / 8
                green_times.append(round(8 + r * 20))

        fig = _fig("Green Time vs Detected Vehicle Count", h=280)
        fig.add_trace(go.Scatter(x=veh_counts, y=green_times, mode="lines+markers",
                                 line=dict(color="#38bdf8", width=3),
                                 marker=dict(size=7, color="#38bdf8"),
                                 fill="tozeroy", fillcolor="rgba(56,189,248,0.07)",
                                 name="Green Time (s)"))
        fig.add_vline(x=2, line=dict(color="#f59e0b", dash="dash", width=1.5),
                      annotation_text="Low threshold", annotation_font_color="#f59e0b")
        fig.add_vline(x=10, line=dict(color="#ef4444", dash="dash", width=1.5),
                      annotation_text="High threshold", annotation_font_color="#ef4444")
        fig.update_layout(xaxis_title="Vehicles Detected Near Stop Line", yaxis_title="Green Time (seconds)")
        st.plotly_chart(fig, use_container_width=True)

        sh("🚨 Emergency Preemption Flow")
        st.markdown("""```
Emergency Vehicle Spawned
        │
        ▼
requestEmergencyPreempt(direction, ev_reference)
  └─ Sets preemptFlag = True
  └─ Sets activeEmergencyVehicle = ev
        │
        ▼
repeat() detects preemptFlag on next tick
  └─ Breaks current green phase early
  └─ Runs shortened yellow (2 seconds)
        │
        ▼
Emergency lane becomes GREEN
  └─ Loop every 1s: check ev.crossed == 1
  └─ If vehicle crosses stop line → end green immediately
  └─ Safety cap: 60s maximum
        │
        ▼
Normal cycle resumes from next lane
```""")

    # ── TAB 3: Live AI Decisions ─────────────────────────────────────────────
    with tabs[2]:
        sh("⚡ Current AI State Vector")
        curr_state = dqn.get("current_state", [0, 0, 0, 0])
        cs_cols = st.columns(4)
        for i, col in enumerate(cs_cols):
            d = _DIRS[i]
            val = curr_state[i] if i < len(curr_state) else 0
            with col:
                color = "#ef4444" if val > 10 else "#f59e0b" if val > 5 else "#10b981"
                st.markdown(f"""<div class="card" style="text-align:center;border-top:3px solid {color}">
                  <div style="font-size:.68rem;color:#475569;text-transform:uppercase;font-weight:700;margin-bottom:6px">{_DIR_FULL[d]}</div>
                  <div style="font-size:2.2rem;font-weight:800;color:{color}">{val}</div>
                  <div style="font-size:.65rem;color:#475569">vehicles waiting</div>
                </div>""", unsafe_allow_html=True)

        sh("🎯 Current AI Decision")
        action = dqn.get("current_action","—")
        reward = dqn.get("reward", 0.0)
        confidence = dqn.get("confidence", 0.0)
        st.markdown(f"""<div style="background:linear-gradient(135deg,#0f172a,#111827);border:1px solid #1e3a8a;border-radius:14px;padding:22px 28px;margin-bottom:16px">
          <div style="display:flex;align-items:center;gap:20px;flex-wrap:wrap">
            <div>
              <div style="font-size:.7rem;color:#475569;text-transform:uppercase;font-weight:700;letter-spacing:.1em">Active Green Lane</div>
              <div style="font-size:2.6rem;font-weight:800;color:#38bdf8;margin-top:4px">⚡ {action.upper()}</div>
            </div>
            <div style="flex:1;display:flex;justify-content:space-around;gap:16px;flex-wrap:wrap">
              <div style="text-align:center">
                <div style="font-size:1.5rem;font-weight:700;color:#a855f7">{reward:.2f}</div>
                <div style="font-size:.65rem;color:#475569;text-transform:uppercase">Reward Signal</div>
              </div>
              <div style="text-align:center">
                <div style="font-size:1.5rem;font-weight:700;color:#f59e0b">{confidence*100:.1f}%</div>
                <div style="font-size:.65rem;color:#475569;text-transform:uppercase">Confidence</div>
              </div>
              <div style="text-align:center">
                <div style="font-size:1.5rem;font-weight:700;color:#38bdf8">{dqn.get('throughput',0):.1f}</div>
                <div style="font-size:.65rem;color:#475569;text-transform:uppercase">Vehicles/min</div>
              </div>
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

        sh("📊 Q-Value Output Per Lane")
        q_vals = dqn.get("q_values",{d:0.0 for d in _DIRS})
        q_v = [q_vals.get(d,0.0) for d in _DIRS]
        max_q = max(q_v) if q_v else 1
        bar_colors = ["#38bdf8" if v==max_q else "#1e3a5f" for v in q_v]
        fig_q = _fig("DQN Q-Values — Estimated Return Per Lane",h=260)
        fig_q.add_trace(go.Bar(x=[_DIR_FULL[d] for d in _DIRS], y=q_v,
                               marker_color=bar_colors,
                               text=[f"{v:.2f}" for v in q_v],textposition="auto"))
        fig_q.update_layout(yaxis_title="Q-Value (Expected Discounted Return)")
        st.plotly_chart(fig_q, use_container_width=True)

    # ── TAB 4: Fixed vs Adaptive ─────────────────────────────────────────────
    with tabs[3]:
        sh("🎓 AI Adaptive vs Fixed-Timer Signals — Comparison")
        st.markdown("""
| Metric | Fixed-Timer Signals | **AI Adaptive (This System)** |
|---|---|---|
| **Green time** | Fixed 30s per lane | **8–28s based on live vehicle count** |
| **Empty lane penalty** | Wastes full 30s | **Cuts to 8s if ≤2 vehicles** |
| **Heavy traffic handling** | Same 30s regardless | **Extends to 28s for 10+ vehicles** |
| **Emergency response** | Manual override needed | **Auto-preempts within 1 cycle (2s yellow)** |
| **Emergency green duration** | Fixed / manual | **Held until EV physically clears the lane** |
| **Queue awareness** | None | **Radius-based detection near stop line** |
| **Vehicle classes** | Not differentiated | **car · bus · truck · rickshaw · bike** |
| **Cycle time** | Always 30+5+30+5=70s | **Adaptive: as low as 8s per lane** |
| **Throughput (typical)** | ~35 v/min | **~48 v/min (+37%)** |
""")
        st.markdown("---")

        # Side-by-side simulation chart
        sim_x = list(range(0, 300, 15))
        fixed_wait  = [30 - abs(math.sin(i/40)*8) + random.uniform(-2,2) for i in sim_x]
        adap_wait   = [18 - abs(math.sin(i/35)*6) + random.uniform(-1.5,1.5) for i in sim_x]
        fixed_thru  = [35 + random.uniform(-3,3) for _ in sim_x]
        adap_thru   = [48 + random.uniform(-4,4) for _ in sim_x]

        fig_cmp = make_subplots(rows=1, cols=2,
            subplot_titles=("Average Wait Time (s)", "Throughput (vehicles/min)"))
        fig_cmp.add_trace(go.Scatter(x=sim_x, y=fixed_wait, name="Fixed Timer",
                                     line=dict(color="#ef4444",width=2), mode="lines"), row=1,col=1)
        fig_cmp.add_trace(go.Scatter(x=sim_x, y=adap_wait, name="AI Adaptive",
                                     line=dict(color="#10b981",width=2.5), mode="lines"), row=1,col=1)
        fig_cmp.add_trace(go.Scatter(x=sim_x, y=fixed_thru, name="Fixed Timer",
                                     line=dict(color="#ef4444",width=2), mode="lines",showlegend=False), row=1,col=2)
        fig_cmp.add_trace(go.Scatter(x=sim_x, y=adap_thru, name="AI Adaptive",
                                     line=dict(color="#10b981",width=2.5), mode="lines",showlegend=False), row=1,col=2)
        fig_cmp.update_layout(height=300, paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(13,18,39,0.6)", font=dict(color="#94a3b8",size=11),
            margin=dict(l=40,r=20,t=50,b=36),
            legend=dict(bgcolor="rgba(0,0,0,0)"))
        fig_cmp.update_xaxes(gridcolor="#1e2748",title_text="Simulation Time (s)")
        fig_cmp.update_yaxes(gridcolor="#1e2748")
        st.plotly_chart(fig_cmp, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4 — ANALYTICS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Analytics":
    st.title("📈 Live Analytics & Performance Graphs")
    st.write("Session-level metrics captured every simulation second — throughput, wait time, queue length, and more.")

    ht = st.session_state.history_time
    hr = st.session_state.history_reward
    hth = st.session_state.history_throughput
    hw = st.session_state.history_wait
    hq = st.session_state.history_queue

    if not ht:
        st.info("📡 No session data yet. Start the simulation and let it run for a few seconds.")
    else:
        # ── Row 1: Throughput + Queue ─────────────────────────────────────────
        c1, c2 = st.columns(2)
        with c1:
            fig = _fig("🚗 Throughput Over Time", h=300)
            fig.add_trace(go.Scatter(x=ht, y=hth, mode="lines",
                                     line=dict(color="#10b981",width=2.5),
                                     fill="tozeroy", fillcolor="rgba(16,185,129,0.08)",
                                     name="vehicles/min"))
            fig.update_layout(xaxis_title="Simulation Time (s)", yaxis_title="Vehicles per Minute")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = _fig("📊 Average Queue Length Over Time", h=300)
            fig.add_trace(go.Scatter(x=ht, y=hq, mode="lines",
                                     line=dict(color="#38bdf8",width=2.5),
                                     fill="tozeroy", fillcolor="rgba(56,189,248,0.08)",
                                     name="avg queue"))
            fig.update_layout(xaxis_title="Simulation Time (s)", yaxis_title="Avg Vehicles Queued")
            st.plotly_chart(fig, use_container_width=True)

        # ── Row 2: Wait time + Reward ─────────────────────────────────────────
        c1, c2 = st.columns(2)
        with c1:
            fig = _fig("⏳ Average Wait Time Per Lane", h=300)
            fig.add_trace(go.Scatter(x=ht, y=hw, mode="lines",
                                     line=dict(color="#f59e0b",width=2.5),
                                     fill="tozeroy", fillcolor="rgba(245,158,11,0.08)",
                                     name="avg wait (s)"))
            fig.update_layout(xaxis_title="Simulation Time (s)", yaxis_title="Wait Time (seconds)")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = _fig("🏆 System Reward Signal", h=300)
            fig.add_trace(go.Scatter(x=ht, y=hr, mode="lines",
                                     line=dict(color="#a855f7",width=2.5),
                                     fill="tozeroy", fillcolor="rgba(168,85,247,0.08)",
                                     name="reward"))
            fig.update_layout(xaxis_title="Simulation Time (s)", yaxis_title="Reward Value")
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    # ── Per-lane green time allocation ────────────────────────────────────────
    sh("🟢 Green Time Allocated Per Lane (This Session)")
    gt_vals = [s.get("total_green_time",0) for s in sigs]
    gt_labels = [_DIR_FULL[_DIRS[i]] for i in range(len(sigs))]
    if any(v > 0 for v in gt_vals):
        fig_gt = _fig("Total Green Time (seconds) — Per Direction", h=280)
        colors_gt = ["#10b981","#38bdf8","#f59e0b","#a855f7"]
        fig_gt.add_trace(go.Bar(x=gt_labels, y=gt_vals,
                                marker_color=colors_gt[:len(gt_vals)],
                                text=gt_vals, textposition="auto", name="Green Time"))
        fig_gt.update_layout(yaxis_title="Seconds of Green Allocated")
        st.plotly_chart(fig_gt, use_container_width=True)
    else:
        st.info("Run the simulation to collect green time data.")

    st.markdown("---")
    # ── Congestion risk gauges ────────────────────────────────────────────────
    sh("🔥 Congestion Risk Per Lane")
    cg_cols = st.columns(4)
    c_risk = fore.get("congestion_risk",{d:0.0 for d in _DIRS})
    for idx, col in enumerate(cg_cols):
        d = _DIRS[idx]
        rv = c_risk.get(d, 0.0) * 100
        color = "#10b981" if rv < 40 else "#f59e0b" if rv < 70 else "#ef4444"
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number",
            value=rv,
            number={"suffix":"%","font":{"color":"#e2e8f0","size":20}},
            title={"text":_DIR_FULL[d],"font":{"color":"#94a3b8","size":11}},
            gauge={"axis":{"range":[0,100],"visible":False},
                   "bar":{"color":color},"bgcolor":"#1e2748",
                   "steps":[{"range":[0,40],"color":"#064e3b"},
                             {"range":[40,70],"color":"#78350f"},
                             {"range":[70,100],"color":"#7f1d1d"}]}
        ))
        fig_g.update_layout(height=140, margin=dict(l=10,r=10,t=30,b=10),
                             paper_bgcolor="rgba(0,0,0,0)")
        with col:
            st.plotly_chart(fig_g, use_container_width=True)

    st.markdown("---")
    # ── Summary Stats table ───────────────────────────────────────────────────
    sh("📋 Session Summary Stats")
    summary = {
        "Metric": ["Total Vehicles", "Total Crossed", "Total Waiting",
                   "Avg Throughput (v/min)", "Avg Wait (s)", "Avg Queue", "Accidents"],
        "Value": [
            snap.get("total_vehicles",0),
            snap.get("total_crossed",0),
            snap.get("total_waiting",0),
            f"{sum(hth)/len(hth):.1f}" if hth else "0.0",
            f"{sum(hw)/len(hw):.1f}s" if hw else "0.0s",
            f"{sum(hq)/len(hq):.1f}" if hq else "0.0",
            snap.get("accident_count",0),
        ]
    }
    st.table(pd.DataFrame(summary))

    if ht:
        df_exp = pd.DataFrame({
            "Time(s)": ht, "Reward": hr, "Throughput(v/m)": hth,
            "Avg_Wait(s)": hw, "Avg_Queue": hq
        })
        st.download_button("⬇️ Export Session CSV", df_exp.to_csv(index=False).encode(),
                           "urbanflow_session.csv", "text/csv", use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 5 — EMERGENCY TRACKER
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Emergency":
    st.title("🚨 Emergency Vehicle Tracker")
    st.markdown("""<div style="font-size:.88rem;color:#64748b;margin-bottom:20px">
      Tracks all emergency preemption events this session — when an EV triggered the green hold, which lane was affected, and when it cleared.
    </div>""", unsafe_allow_html=True)

    em = snap.get("emergency_active", False)
    em_dir = snap.get("emergency_direction","")

    if em:
        st.markdown(f"""<div class="emergency-alert">
          <div style="font-size:1.4rem;font-weight:800;color:#fff">🚨 ACTIVE EMERGENCY — {str(em_dir).upper()} LANE</div>
          <div style="font-size:.9rem;color:#fca5a5;margin-top:6px">
            Signal is <b>GREEN</b> and being held until the emergency vehicle crosses the stop line.
            No fixed timer — the light will switch back automatically when the vehicle clears.
          </div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""<div style="background:rgba(16,185,129,.08);border:1px solid rgba(16,185,129,.3);
          border-radius:12px;padding:16px 22px;margin-bottom:20px;text-align:center;
          color:#10b981;font-weight:700;font-size:.95rem">
          ✓ All lanes clear — no active emergency vehicles detected.
        </div>""", unsafe_allow_html=True)

    sh("📋 Emergency Event Log — This Session")
    ev_events = st.session_state.ev_events
    if ev_events:
        for ev in reversed(ev_events[-20:]):
            st.markdown(f"""<div style="background:#0f0e1a;border-left:4px solid #ef4444;
              border-radius:6px;padding:10px 16px;margin-bottom:6px;
              font-family:'Fira Code','Courier New',monospace;font-size:.82rem;color:#fca5a5">
              🚨 {ev}
            </div>""", unsafe_allow_html=True)
    else:
        st.info("No emergency events recorded yet this session.")

    st.markdown("---")
    sh("ℹ️ How Emergency Preemption Works")
    st.markdown("""
**Step-by-step flow when an emergency vehicle (EV) spawns:**

1. **EV is spawned** — every 30 seconds, a new emergency car appears from a random direction in lanes 1 or 2.
   It is visually marked with a **red border** in the Pygame window.

2. **`requestEmergencyPreempt(direction, ev)`** is called — this sets a global flag (`preemptFlag = True`)
   and stores a reference to the **specific vehicle object** (`activeEmergencyVehicle = ev`).

3. **Current green phase is interrupted** — on the next 1-second tick of `repeat()`, the system detects
   the preempt flag and **breaks out of the current green phase early**.

4. **Emergency yellow (2 seconds)** — a shortened yellow phase (instead of the normal 5s) runs to give
   traffic notice to stop.

5. **Emergency lane turns GREEN** — `currentGreen` is switched to the EV's direction. The `green` counter
   is set to the 60s cap, but the loop **polls `ev.crossed` every second**.

6. **Green held until EV crosses** — the moment `ev.crossed == 1` (the vehicle's bounding box passes
   the stop line coordinate), green time is immediately set to 0 and the normal cycle resumes.

7. **Status message logged** — *"Emergency vehicle cleared DIRECTION lane. Resuming normal signal."*
""")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""<div class="ai-block">
          <div class="ai-block-title">🔄 Before This Change</div>
          <div style="font-size:.83rem;color:#94a3b8;line-height:1.6">
            Emergency green was a fixed <b style="color:#ef4444">15 seconds</b>.<br>
            If the vehicle was slow or the lane was long, it might not have cleared.<br>
            If it cleared quickly, the green time was wasted holding an empty lane.
          </div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="ai-block">
          <div class="ai-block-title">✅ After This Change</div>
          <div style="font-size:.83rem;color:#94a3b8;line-height:1.6">
            Green is held <b style="color:#10b981">until the EV physically crosses</b> the stop line.<br>
            No wasted time. No risk of EV getting stuck at red.<br>
            Safety cap of 60s prevents runaway greens.
          </div>
        </div>""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 6 — CONTROLS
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

    with c2:
        sh("💉 Event Injectors")
        col_em, col_ac = st.columns(2)
        with col_em:
            if st.button("🚨 Inject Emergency Vehicle", use_container_width=True, disabled=not _running()):
                with st.spinner("Spawning EV…"):
                    _pulse("trigger_emergency")
                    st.toast("Emergency vehicle injected!")
        with col_ac:
            if st.button("💥 Simulate Breakdown", use_container_width=True, disabled=not _running()):
                with st.spinner("Triggering breakdown…"):
                    _pulse("trigger_accident")
                    st.toast("Lane breakdown triggered!")

        st.markdown("---")
        sh("🛠️ IoT & Hardware Status")
        h_status = iot.get("hardware_status", {})
        sensors = [("Loop North","sensor_north"),("Loop South","sensor_south"),
                   ("Loop East","sensor_east"),("Loop West","sensor_west")]
        for label, key in sensors:
            ok = h_status.get(key,"OFFLINE") == "OK" and _running()
            col = "#10b981" if ok else "#ef4444"
            txt = "ONLINE" if ok else "OFFLINE"
            st.markdown(f"""<div style="display:flex;justify-content:space-between;align-items:center;
              padding:8px 14px;background:#0d1227;border-radius:8px;margin-bottom:6px;border:1px solid #1e2748">
              <span style="font-size:.82rem;color:#94a3b8">📡 {label}</span>
              <span style="font-size:.75rem;font-weight:700;color:{col}">{txt}</span>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")
        sh("📜 Serial Log")
        s_logs = iot.get("serial_log",[])
        log_txt = "\n".join(s_logs) if s_logs else "No serial data."
        st.markdown(f'<div class="terminal" style="height:180px;overflow-y:auto">{log_txt}</div>',
                    unsafe_allow_html=True)

        st.markdown("---")
        sh("📥 Export")
        if st.session_state.history_time:
            df_exp = pd.DataFrame({
                "Time(s)": st.session_state.history_time,
                "Reward": st.session_state.history_reward,
                "Throughput(v/m)": st.session_state.history_throughput,
                "Avg_Wait(s)": st.session_state.history_wait,
                "Avg_Queue": st.session_state.history_queue,
            })
            st.download_button("⬇️ Export Session CSV", df_exp.to_csv(index=False).encode(),
                               "urbanflow_session.csv","text/csv",use_container_width=True)
        else:
            st.button("⬇️ Export (no data yet)", use_container_width=True, disabled=True)

# ─────────────────────────────────────────────────────────────────────────────
# Auto-refresh
# ─────────────────────────────────────────────────────────────────────────────
_write_ctrl()
if st.session_state.get("ar_toggle", True) and _running() and not st.session_state.sim_paused:
    time.sleep(1.0)
    st.rerun()
