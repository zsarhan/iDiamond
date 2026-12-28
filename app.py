"""
app.py: iDiamond, Eye-Tracking Focus Estimation for Online Learners (Streamlit app)

Turns webcam video into a focus score (0-100) every 10 seconds, using the SAME pipeline
as in training:
    video -> MediaPipe face/iris landmarks -> 12 eye features per 10-s window
    (functions imported from extract_features.py) -> final model (outputs/final_model.joblib)

Run:  streamlit run app.py

Pages (sidebar): Home / Live Session / Upload Video / History / How it works.
Login: streamlit-authenticator with hashed passwords in config.yaml (login + sign up).

Privacy: everything runs locally. Frames are processed in memory and never saved.
An uploaded video is written to a temporary file only because OpenCV needs a file path,
and that file is deleted as soon as the analysis is finished. The History page stores
only numbers (scores per session) in user_data/, never images.
"""

import base64
import hashlib
import json
import os
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit_authenticator as stauth
import yaml
from streamlit_lottie import st_lottie

# v2 pipeline, the same code as in training (do not re-implement it here):
#   features.py    per-frame eye / head measurements + 10-s window features
#   calibration.py personal baseline from the first 60 s (inside FocusSession)
#   model.py       FocusSession: features -> P(low focus) -> smoothing -> decision
from features import (DEFAULT_MODEL, WINDOW_FEATURES as FEATURES, create_landmarker,
                      process_frame, video_frame_records)
from model import FocusSession
# iDiamond logo: diamond whose surface is drawn as brain folds
from diamond_logo import LOGO_CSS, diamond_brain_svg

# ----------------------------------------------------------------------------------
# Settings (scoring logic: unchanged)
# ----------------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parent
MODEL_FILE = PROJECT / "outputs" / "focus_model_v2.joblib"   # built by train.py (see MODEL_REPORT.md)
AUTH_FILE = PROJECT / "config.yaml"
CSS_FILE = PROJECT / "styles.css"
ASSETS = PROJECT / "assets"
HISTORY_DIR = PROJECT / "user_data"
WINDOW_S = 10            # one score per 10-second window (DAiSEE clips are 10 s long)
MIN_WINDOW_S = 5         # a last, shorter window is scored only if it lasts >= 5 s
ANALYSED_FPS = 15        # frames per second analysed (same as in training)
CALIBRATION_S = 60       # live mode: first 60 s = personal baseline
ALERT_AFTER = 3          # live mode: alert after 3 low-focus windows in a row

# iDiamond palette: soft lavender, ice blue, aqua mist, pearl; slate text; orange = alerts only
LAVENDER, ICE_BLUE, AQUA, ORANGE = "#7C6EE6", "#A5D8FF", "#5CC9D6", "#E8833A"
TEXT, MUTED, CARD = "#2E3440", "#6B7280", "#FFFFFF"
C_HIGH, C_LOW, C_MUTED = LAVENDER, ORANGE, ICE_BLUE     # chart colours: high / low focus / line

PAGES = {"Home": "🏠", "Live Session": "🎥", "Upload Video": "📁", "History": "📈", "How it works": "💡"}

st.set_page_config(page_title="iDiamond – Focus Estimation", page_icon=str(ASSETS / "logo.svg"), layout="wide")

# Inject the custom stylesheet (fonts, cards, animations)
st.markdown(f"<style>{CSS_FILE.read_text(encoding='utf-8')}{LOGO_CSS}</style>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------------
@st.cache_data
def lottie(name):
    # Local Lottie animation (assets/lottie_<name>.json): no internet needed
    return json.loads((ASSETS / f"lottie_{name}.json").read_text(encoding="utf-8"))


def card(label, value, sub="", color=TEXT):
    # One big number with a label, as a soft card that lifts on hover
    st.markdown(f'<div class="metric-card"><div class="label">{label}</div>'
                f'<div class="value" style="color:{color}">{value}</div>'
                f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def _mix(c1, c2, t):
    # Blend two hex colours (t = 0 -> c1, t = 1 -> c2)
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def gauge_color(score, threshold_score):
    # Orange below the low-focus threshold; above it aqua (just above) -> lavender (fully focused).
    # Relative to the threshold, because v2 scores are probabilities (most windows score high).
    if score <= threshold_score:
        return ORANGE
    return _mix(AQUA, LAVENDER, min((score - threshold_score) / max(100 - threshold_score, 1e-6), 1))


def gauge(score, threshold_score, label="Focus score", caption="", animate=True, center=None):
    """Animated circular gauge (SVG). score=None -> empty ring with `center` text."""
    r, circ = 52, 2 * np.pi * 52
    if score is None or (isinstance(score, float) and np.isnan(score)):
        off, color, text = circ, ICE_BLUE, center or "–"
    else:
        off, color, text = circ * (1 - score / 100), gauge_color(score, threshold_score), f"{score:.0f}"
    anim = "animate" if animate else ""
    st.markdown(f'''
<div class="gauge-wrap">
  <svg viewBox="0 0 140 140">
    <circle class="gauge-track" cx="70" cy="70" r="{r}" fill="none" stroke-width="12"/>
    <circle class="gauge-arc {anim}" cx="70" cy="70" r="{r}" fill="none" stroke="{color}" stroke-width="12"
            stroke-linecap="round" stroke-dasharray="{circ:.2f}" stroke-dashoffset="{off:.2f}"
            transform="rotate(-90 70 70)"/>
    <text x="70" y="74" text-anchor="middle" class="gauge-value" fill="{color}">{text}</text>
    <text x="70" y="96" text-anchor="middle" class="gauge-label">{label}</text>
  </svg>
  <div class="gauge-caption">{caption}</div>
</div>''', unsafe_allow_html=True)


# ----------------------------------------------------------------------------------
# Message cards and the sparkling background
# ----------------------------------------------------------------------------------
def note(message, alert=False, target=None):
    """Show a short message in a soft card (orange when it is a warning)."""
    (target or st).markdown(f'<div class="note{" alert" if alert else ""}">{message}</div>',
                            unsafe_allow_html=True)


def ripple_layer():
    """HTML for the animated background: soft iridescent blobs and slow concentric pond ripples."""
    ponds = "".join(f'<div class="pond p{i}"><span></span><span></span><span></span></div>' for i in (1, 2, 3))
    blobs = "".join(f'<div class="blob b{i}"></div>' for i in (1, 2, 3))
    return f'<div class="ripples" aria-hidden="true">{blobs}{ponds}</div>'


st.markdown(ripple_layer(), unsafe_allow_html=True)   # animated pond-ripple background


def brand_header(page):
    # Wordmark + tagline + current page, shown at the top of every page
    st.markdown(f'''
<div class="brand-bar fade-up">
  <div class="wordmark">
    {diamond_brain_svg(36, uid="header")}
    <div><div class="name">i<b>Diamond</b></div><div class="tagline">Smarter focus, better learning.</div></div>
  </div>
  <div class="page-title">{PAGES[page]} {page}</div>
</div>''', unsafe_allow_html=True)


def empty_state(text, key, mood="focus"):
    # Friendly empty state: a centred message card
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        note(text)


def count_alerts(low_flags):
    # Number of alerts = how often focus stayed low for ALERT_AFTER windows in a row
    run = n = 0
    for v in low_flags:
        run = run + 1 if v is True else 0
        if run == ALERT_AFTER:
            n += 1
    return n


# ----------------------------------------------------------------------------------
# History (numbers only, one CSV per user)
# ----------------------------------------------------------------------------------
def history_file(username):
    HISTORY_DIR.mkdir(exist_ok=True)
    return HISTORY_DIR / f"history_{hashlib.sha256(username.encode()).hexdigest()[:16]}.csv"


def load_history(username):
    f = history_file(username)
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def save_session(username, kind, name, results):
    # Append one summary row for a finished live session or an analysed video
    scored = results.dropna(subset=["focus_score"])
    flags = results["low_focus"].tolist()
    row = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "type": kind, "name": name,
           "duration_min": round(float(results["end_s"].max()) / 60, 1),
           "windows": len(results),
           "avg_score": round(float(scored["focus_score"].mean()), 1) if len(scored) else np.nan,
           "low_focus_pct": round(100 * float((scored["low_focus"] == True).mean()), 1) if len(scored) else np.nan,  # noqa: E712
           "alerts": count_alerts(flags)}
    pd.concat([load_history(username), pd.DataFrame([row])]).to_csv(history_file(username), index=False)


# ----------------------------------------------------------------------------------
# Model and scoring (v2 pipeline)
# ----------------------------------------------------------------------------------
@st.cache_resource(show_spinner="💎 Loading the focus model…")
def load_model():
    # v2 model: calibrated classifier + threshold + smoothing settings + population baseline
    return joblib.load(MODEL_FILE)


def analyse_video(path, model, progress=None):
    """Upload mode: whole video -> one row per 10-s window.

    The first 60 s calibrate the personal baseline when the video is long enough
    (otherwise the population baseline is used); scores are smoothed over time.
    """
    records, info = video_frame_records(path, target_fps=ANALYSED_FPS, progress=progress)
    results = pd.DataFrame(FocusSession(model).score_records(records))
    if len(results):
        results["end_s"] = results["end_s"].clip(upper=info["duration_s"])
    return results, info


def mmss(seconds):
    # 75 -> "01:15"
    seconds = int(round(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def drop_moments(results):
    # Merge consecutive low-focus windows into time ranges, e.g. "00:20-00:40".
    moments, cur = [], None
    for _, r in results.iterrows():
        if r["low_focus"] is True:
            cur = [r["start_s"], r["end_s"]] if cur is None else [cur[0], r["end_s"]]
        elif cur is not None:
            moments.append(cur)
            cur = None
    if cur is not None:
        moments.append(cur)
    return [f"{mmss(a)}–{mmss(b)}" for a, b in moments]


def score_chart(results, threshold_score, height=320):
    # Focus score over time, coloured by the model decision, with the low-focus line.
    d = results.dropna(subset=["focus_score"]).copy()
    d["time"] = d["start_s"].map(mmss)
    d["status"] = np.where(d["low_focus"] == True, "Low focus", "High focus")  # noqa: E712
    base = alt.Chart(d).encode(x=alt.X("start_s:Q", title="time (s)"))
    area = base.mark_area(color=ICE_BLUE, opacity=0.25, interpolate="monotone").encode(
        y=alt.Y("focus_score:Q", title="focus score", scale=alt.Scale(domain=[0, 100])))
    line = base.mark_line(color=LAVENDER, strokeWidth=3, interpolate="monotone").encode(y="focus_score:Q")
    points = base.mark_circle(size=140, opacity=1).encode(
        y="focus_score:Q",
        color=alt.Color("status:N", scale=alt.Scale(domain=["High focus", "Low focus"],
                                                    range=[C_HIGH, C_LOW]), title=None),
        tooltip=[alt.Tooltip("time:N", title="window start"),
                 alt.Tooltip("focus_score:Q", title="focus score"), "status:N"])
    rule = alt.Chart(pd.DataFrame({"y": [threshold_score]})).mark_rule(
        color=C_LOW, strokeDash=[6, 4]).encode(y="y:Q")
    return ((area + line + points + rule).properties(height=height, background=CARD)
            .configure_view(strokeWidth=0).configure_axis(gridColor="#E9E4F5", labelColor=MUTED, titleColor=MUTED)
            .configure_legend(orient="top"))


class LiveScorer:
    """Collects per-frame eye measurements from the webcam and scores every 10 s.

    Runs inside the video thread of streamlit-webrtc; only numbers are kept, the
    frames themselves are discarded right after processing.
    """

    def __init__(self, model):
        self.model = model
        self.lock = threading.Lock()
        self.landmarker = None
        self.t0 = None               # session start (s)
        self.last_t = -1.0           # time of the last analysed frame
        self.buffer = []             # records of the current window
        self.windows = []            # scored windows
        self.session = FocusSession(model)   # 60-s personal calibration + smoothing

    def on_frame(self, img_bgr):
        now = time.monotonic()
        if self.t0 is None:
            self.t0 = now
            self.landmarker = create_landmarker(DEFAULT_MODEL, video_mode=True)
        t = now - self.t0
        if t - self.last_t < 1 / ANALYSED_FPS:          # sample ~15 frames per second
            return
        self.last_t = t
        self.buffer.append({"t": t, **process_frame(self.landmarker, img_bgr, int(t * 1000))})
        # Window complete -> score it with the same function as in upload mode
        if t >= (len(self.windows) + 1) * WINDOW_S:
            start = len(self.windows) * WINDOW_S
            r = self.session.score_window(self.buffer, start)   # sets calibration=True in the first 60 s
            r.update(start_s=start, end_s=start + WINDOW_S)
            with self.lock:
                self.windows.append(r)
            self.buffer = []

    def snapshot(self):
        with self.lock:
            return pd.DataFrame(self.windows)


# ==================================================================================
# Login page (shown before anything else)
# ==================================================================================
def load_auth_config():
    # First run (e.g. a fresh copy from GitHub): config.yaml is not shared because it holds real
    # password hashes, so start from the demo-only template config.example.yaml.
    if not AUTH_FILE.exists() and (PROJECT / "config.example.yaml").exists():
        AUTH_FILE.write_text((PROJECT / "config.example.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    with open(AUTH_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_auth_config(cfg):
    with open(AUTH_FILE, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


auth_cfg = load_auth_config()
remember = st.session_state.get("remember_me", True)
authenticator = stauth.Authenticate(
    auth_cfg["credentials"], auth_cfg["cookie"]["name"], auth_cfg["cookie"]["key"],
    # "Remember me" off -> the login cookie expires at once (log in again next visit)
    cookie_expiry_days=auth_cfg["cookie"]["expiry_days"] if remember else 0)


DEMO_EMAIL = "demo@idiamond.app"     # demo account in config.yaml


def demo_login():
    # Quick Demo Access: sign in as the demo account without typing credentials
    info = auth_cfg["credentials"]["usernames"].get(DEMO_EMAIL, {})
    st.session_state["authentication_status"] = True
    st.session_state["username"] = DEMO_EMAIL
    st.session_state["name"] = info.get("name", "Demo Student")


HERO_IMAGE = ASSETS / "hero_bg.jpg"      # full-screen background of the login screen


@st.cache_data(show_spinner=False)
def hero_b64(path: str, mtime: float) -> str:
    # Read the hero image once and keep it as Base64 text (mtime in the key: a new image reloads)
    return base64.b64encode(Path(path).read_bytes()).decode()


def hero_css() -> str:
    """CSS for the logged-out screen only: animated photo background + dark frosted-glass card.

    It is injected inside login_page(), so after login Streamlit no longer renders it and the
    normal light workspace theme from styles.css comes back by itself.
    """
    if not HERO_IMAGE.exists():
        return ""                                        # no image -> keep the normal login look
    img = hero_b64(str(HERO_IMAGE), HERO_IMAGE.stat().st_mtime)
    return f"""
<style>
/* ---------- 1. Full-screen background --------------------------------------------- */
/* The app root becomes transparent so the fixed layers below are visible */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{ background: transparent !important; }}
/* Hide Streamlit's top header / deploy bar for a full-screen product look */
header, [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {{
  visibility: hidden !important; height: 0 !important; }}

/* Layer 1 (::before): the photo, with a slow Ken Burns zoom-and-pan.
   inset -3% gives spare image at the edges, so the pan never shows a gap. */
.stApp::before {{
  content: ""; position: fixed; inset: -3%; z-index: -2;
  background: url("data:image/jpeg;base64,{img}") center / cover no-repeat;
  animation: heroKenBurns 20s ease-in-out infinite alternate;
  will-change: transform;                     /* smooth GPU animation */
}}
@keyframes heroKenBurns {{
  0%   {{ transform: scale(1.00) translate(0, 0); }}
  100% {{ transform: scale(1.07) translate(-1.5%, -1%); }}   /* gentle zoom + drift */
}}

/* Layer 2 (::after): dark gradient for readability + soft lavender / aqua glows that pulse */
.stApp::after {{
  content: ""; position: fixed; inset: 0; z-index: -1; pointer-events: none;
  background:
    radial-gradient(40% 45% at 18% 30%, rgba(124,110,230,.30), transparent 70%),   /* lavender glow */
    radial-gradient(35% 40% at 82% 75%, rgba(92,201,214,.22), transparent 70%),    /* aqua glow */
    linear-gradient(180deg, rgba(14,12,32,.55) 0%, rgba(14,12,32,.72) 100%);      /* dark overlay */
  animation: heroGlow 7s ease-in-out infinite alternate;
}}
@keyframes heroGlow {{ from {{ opacity: .85; }} to {{ opacity: 1; }} }}

/* People who prefer less motion get a still background */
@media (prefers-reduced-motion: reduce) {{ .stApp::before, .stApp::after {{ animation: none; }} }}

/* ---------- 2. Frosted-glass login card ---------------------------------------- */
.st-key-login_card {{
  background: rgba(22, 20, 48, .52) !important;              /* semi-transparent dark surface */
  backdrop-filter: blur(16px) saturate(140%); -webkit-backdrop-filter: blur(16px) saturate(140%);
  border: 1px solid rgba(165, 216, 255, .28) !important;     /* thin ice-blue edge */
  box-shadow: 0 0 0 1px rgba(124,110,230,.25), 0 0 32px rgba(124,110,230,.28),
              0 0 60px rgba(92,201,214,.12), 0 20px 50px rgba(0,0,0,.45) !important;   /* lavender/aqua glow */
  border-radius: 22px !important;
  animation: heroCardIn .8s cubic-bezier(.2,.7,.2,1) both !important;   /* fade + rise on load */
}}
@keyframes heroCardIn {{ from {{ opacity: 0; transform: translateY(18px) scale(.98); }}
                         to   {{ opacity: 1; transform: none; }} }}
.st-key-login_card::after {{ display: none !important; }}    /* no light shimmer on the dark card */

/* Text inside the card: light and crisp on the dark glass */
.st-key-login_card, .st-key-login_card p, .st-key-login_card label, .st-key-login_card h1,
.st-key-login_card h2, .st-key-login_card h3, .st-key-login_card span,
.st-key-login_card [data-testid="stCaptionContainer"] {{ color: #EEF0FF !important; }}
.st-key-login_card .hero-sub {{ color: #C9D3F5 !important; }}
.st-key-login_card .hero-brand {{ color: #A99CFF !important; }}   /* brighter lavender: readable on dark glass */

/* Tabs (Log in / Sign up): light labels, gradient underline on the active tab */
.st-key-login_card [data-baseweb="tab"] p {{ color: #C9D3F5 !important; font-weight: 600; }}
.st-key-login_card [data-baseweb="tab"][aria-selected="true"] p {{ color: #FFFFFF !important; }}
.st-key-login_card [data-baseweb="tab-highlight"] {{ background: linear-gradient(90deg, #7C6EE6, #5CC9D6) !important; }}
.st-key-login_card [data-baseweb="tab-border"] {{ background: rgba(255,255,255,.14) !important; }}

/* Forms inside the card: no extra white box */
.st-key-login_card [data-testid="stForm"] {{ background: transparent !important; border: 1px solid rgba(255,255,255,.12) !important; }}

/* Inputs: dark glass fields with light text and a lavender focus ring */
.st-key-login_card [data-baseweb="input"], .st-key-login_card [data-baseweb="base-input"] {{
  background: rgba(255,255,255,.08) !important; border-color: rgba(165,216,255,.30) !important; }}
.st-key-login_card input {{ color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important; }}
.st-key-login_card input::placeholder {{ color: rgba(238,240,255,.55) !important; }}
.st-key-login_card [data-baseweb="input"]:focus-within {{
  border-color: #7C6EE6 !important; box-shadow: 0 0 0 3px rgba(124,110,230,.35) !important; }}
.st-key-login_card [data-baseweb="input"] button svg {{ fill: #C9D3F5 !important; }}   /* show-password eye */
</style>"""


def login_page():
    # Centered card: logo, Log in / Sign up, Remember me, Quick Demo Access, clear error messages
    st.markdown("<style>[data-testid='stSidebar'], [data-testid='stSidebarCollapsedControl']"
                "{display:none}</style>", unsafe_allow_html=True)
    st.markdown(hero_css(), unsafe_allow_html=True)      # animated hero background (logged out only)
    _, mid, _ = st.columns([1, 1.25, 1])
    with mid:
        with st.container(key="login_card"):
            # Big logo: folds draw themselves in, then the diamond outline closes
            st.markdown(f'<div style="text-align:center">{diamond_brain_svg(220, draw=True, uid="login")}</div>',
                        unsafe_allow_html=True)
            st.markdown('<div style="text-align:center"><div style="font-size:2.2rem;font-weight:700">'
                        f'i<span class="hero-brand" style="color:{LAVENDER}">Diamond</span></div>'
                        f'<div class="hero-sub" style="color:{MUTED}">Smarter focus, better learning.</div></div>',
                        unsafe_allow_html=True)
            tab_in, tab_up = st.tabs(["Log in", "Sign up"])
            with tab_in:
                try:
                    authenticator.login(location="main", key="login_form",
                                        fields={"Form name": "Welcome back", "Username": "Email",
                                                "Password": "Password", "Login": "Log in"})
                except Exception as e:                       # e.g. too many attempts
                    st.error(f"Login problem: {e}")
                st.checkbox("Remember me", value=True, key="remember_me",
                            help="Stay logged in on this computer for 30 days.")
                status = st.session_state.get("authentication_status")
                if status is False:
                    st.error("Email or password is incorrect. Please try again.")
                elif status is None:
                    st.caption("Demo account: demo@idiamond.app · iDiamond2026!")
                # One click into the app with the demo account
                st.button("✨  Quick Demo Access", key="demo_btn", width="stretch", on_click=demo_login)
            with tab_up:
                try:
                    res = authenticator.register_user(location="main", key="signup_form", captcha=False,
                                                      merge_username_email=True, password_hint=False,
                                                      fields={"Form name": "Create your account",
                                                              "Register": "Sign up"})
                    if res and res[0]:
                        save_auth_config(auth_cfg)           # store the new (hashed) account
                        st.success("Account created! You can log in now.")
                except Exception as e:                       # clear messages for invalid input
                    st.error(str(e))


if not st.session_state.get("authentication_status"):
    # Silent cookie check first (auto-login when "Remember me" was on)
    try:
        authenticator.login(location="unrendered", key="cookie_check")
    except Exception:
        pass
if not st.session_state.get("authentication_status"):
    login_page()
    if st.session_state.get("authentication_status"):   # just logged in -> show the app at once
        st.rerun()
    st.stop()

# ==================================================================================
# Logged in: model, sidebar, navigation
# ==================================================================================
USER = st.session_state.get("username", "user")
NAME = st.session_state.get("name") or USER

if not MODEL_FILE.exists() or not Path(DEFAULT_MODEL).exists():
    st.error("Model files are missing. Expected `outputs/focus_model_v2.joblib` and "
             "`outputs/models/face_landmarker.task` (see README.md).")
    st.stop()
model = load_model()
THRESHOLD_SCORE = round(100 * (1 - model["threshold"]), 1)   # focus score below this = low focus

st.session_state.setdefault("page", "Home")

with st.sidebar:
    st.markdown(f'<div class="side-brand"><div class="side-logo">{diamond_brain_svg(36, uid="sidebar")}'
                f'<span class="name">i<b>Diamond</b></span></div>'
                f'<div class="tagline">Smarter focus, better learning.</div></div>'
                f'<div class="welcome">Welcome, {NAME} 👋</div>', unsafe_allow_html=True)
    for p, icon in PAGES.items():
        if st.button(f"{icon}  {p}", key=f"nav_{p.replace(' ', '_')}", width="stretch"):
            st.session_state["page"] = p
            st.rerun()
    st.divider()
    authenticator.logout("Log out", "sidebar", key="logout_btn")

page = st.session_state["page"]
# Highlight the active navigation card
st.markdown(f"<style>.st-key-nav_{page.replace(' ', '_')} button{{background:linear-gradient(90deg,{LAVENDER},{AQUA})!important;"
            f"color:white!important;box-shadow:0 4px 18px rgba(124,110,230,.25)}}</style>", unsafe_allow_html=True)
brand_header(page)

# ==================================================================================
# Home
# ==================================================================================
if page == "Home":
    note(f"<span style='font-size:1.3rem'>Hello <b>{NAME.split()[0]}</b>! Ready to focus? ✨</span><br>"
           f"<span style='color:{MUTED}'>Pick a mode below. Everything runs on this computer; "
           "no video is stored or sent anywhere.</span>")
    st.write("")
    c1, c2 = st.columns(2, gap="large")
    for col, target, icon, title, text in [
            (c1, "Live Session", "🎥", "Live Session", "Use your webcam: a focus score every 10 s, with gentle alerts."),
            (c2, "Upload Video", "📁", "Upload Video", "Analyse a recorded lesson and see when focus dropped.")]:
        with col, st.container(key=f"choice_{target.replace(' ', '_')}"):
            st.markdown(f'<div class="choice"><div class="choice-icon">{icon}</div>'
                        f'<div class="choice-title">{title}</div><div class="choice-text">{text}</div></div>',
                        unsafe_allow_html=True)
            if st.button(f"Open {title} →", key=f"open_{target.replace(' ', '_')}", type="primary", width="stretch"):
                st.session_state["page"] = target
                st.rerun()

    st.markdown("#### Your progress")
    hist = load_history(USER)
    if hist.empty:
        empty_state("No sessions yet. Start a live session or upload a video to see your progress here.",
                    key="home_empty", mood="focus")
    else:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            card("Sessions", f"{len(hist)}", "live + uploaded")
        with k2:
            avg = hist["avg_score"].mean()
            card("Average focus", f"{avg:.0f}", "across all sessions", gauge_color(avg, THRESHOLD_SCORE))
        with k3:
            card("Time with low focus", f"{hist['low_focus_pct'].mean():.0f}%", "on average", ORANGE)
        with k4:
            card("Alerts", f"{int(hist['alerts'].sum())}", f"{ALERT_AFTER} low windows in a row")

# ==================================================================================
# Upload Video (logic unchanged)
# ==================================================================================
elif page == "Upload Video":
    with st.container(key="panel_card"):
        up = st.file_uploader("Upload a short video of one student facing the camera "
                              "(mp4, avi, mov, mkv, webm)", type=["mp4", "avi", "mov", "mkv", "webm"])
    if up is None:
        empty_state("Drop a video above to get a focus score for every 10 seconds.", key="upload_empty")
    else:
        key = f"{up.name}-{up.size}"
        if st.session_state.get("result_key") != key:
            # OpenCV needs a file path: write a temporary copy, analyse it, delete it at once.
            suffix = Path(up.name).suffix or ".mp4"
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            try:
                tmp.write(up.getbuffer())
                tmp.close()
                busy = st.empty()
                with busy.container():
                    b1, b2 = st.columns([3, 1])
                    with b1:
                        note("Analysing the video… 👀")
                    with b2:
                        st_lottie(lottie("empty"), height=110, key="busy_anim")   # pulsing rings while busy
                bar = st.progress(0.0, text="Analysing the video…")
                results, info = analyse_video(
                    tmp.name, model, progress=lambda f: bar.progress(f, text=f"Analysing… {f:.0%}"))
                bar.empty()
                busy.empty()
            finally:
                os.unlink(tmp.name)      # nothing of the video is kept on disk
            st.session_state.update(result_key=key, results=results, info=info)
            if not results.empty and results["focus_score"].notna().any():
                save_session(USER, "Upload", up.name, results)

        results, info = st.session_state["results"], st.session_state["info"]
        scored = results.dropna(subset=["focus_score"])

        if results.empty:
            st.warning("The video is too short: at least 5 seconds are needed.")
        elif scored.empty:
            st.error("No face detected in this video.")
        else:
            low_share = 100 * (scored["low_focus"] == True).mean()  # noqa: E712
            avg = scored["focus_score"].mean()
            if low_share == 0:
                note("Amazing! Focus stayed high for the whole video. 🎉")
            elif low_share < 30:
                note(f"Nice work! Focus dropped in <b>{low_share:.0f}%</b> of the time. "
                       "See the moments below.")
            else:
                note(f"Focus was low for <b>{low_share:.0f}%</b> of the video. "
                       "Shorter blocks with small breaks can help.", alert=True)
            g, c1, c2, c3, c4 = st.columns([1.3, 1, 1, 1, 1])
            with g:
                gauge(avg, THRESHOLD_SCORE, "average focus", "0 = very low · 100 = very high")
            with c1:
                card("Time with low focus", f"{low_share:.0f}%",
                     f"{int((scored.low_focus == True).sum())} of {len(scored)} windows",  # noqa: E712
                     ORANGE if low_share > 0 else LAVENDER)
            with c2:
                card("Alerts", f"{count_alerts(results['low_focus'].tolist())}",
                     f"{ALERT_AFTER} low windows in a row", ORANGE)
            with c3:
                card("Video length", mmss(info["duration_s"]), f"{len(results)} windows of 10 s")
            with c4:
                n_noface = int((~results["face_detected"]).sum())
                card("No face detected", f"{n_noface}", "windows without a visible face",
                     ORANGE if n_noface else TEXT)

            st.markdown("#### Focus score over time")
            st.altair_chart(score_chart(results, THRESHOLD_SCORE), width="stretch")
            st.caption(f"Dashed line = low-focus threshold (score {THRESHOLD_SCORE:.0f}). "
                       "Orange points = windows classified as low focus.")

            moments = drop_moments(results)
            st.markdown("#### Moments when focus dropped")
            if moments:
                st.markdown(" · ".join(f"**{m}**" for m in moments))
            else:
                st.success("No low-focus window in this video.")

            # Table and CSV download (scores and features only, never images)
            table = results.copy()
            table.insert(0, "window", [f"{mmss(a)}–{mmss(b)}" for a, b in zip(table.start_s, table.end_s)])
            table["status"] = np.select(
                [~table["face_detected"], table["low_focus"] == True],  # noqa: E712
                ["No face detected", "Low focus"], default="High focus")
            show = table[["window", "focus_score", "status"] + FEATURES]
            with st.expander("Details per window"):
                st.dataframe(show.round(3), hide_index=True, width="stretch")
            st.download_button("⬇️ Download results (CSV)", show.to_csv(index=False).encode("utf-8"),
                               file_name=f"focus_{Path(up.name).stem}.csv", mime="text/csv")

# ==================================================================================
# Live Session (logic unchanged; new controls and display)
# ==================================================================================
elif page == "Live Session":
    try:
        from streamlit_webrtc import WebRtcMode, webrtc_streamer
    except ImportError:
        st.error("Live mode needs `streamlit-webrtc` (pip install -r requirements.txt).")
        st.stop()

    if "live" not in st.session_state:
        st.session_state["live"] = LiveScorer(model)
    scorer = st.session_state["live"]
    st.session_state.setdefault("cam_on", False)

    def callback(frame):
        # Called for every webcam frame: analyse it, then return it unchanged for display.
        scorer.on_frame(frame.to_ndarray(format="bgr24"))
        return frame

    st.markdown(f'<div class="calm-note">Press <b>START</b> and allow camera access. The first '
                f'<b>{CALIBRATION_S} s</b> are used for calibration; after that you get a score every 10 s, '
                f'and an alert if focus stays low for <b>{ALERT_AFTER} windows in a row</b> '
                f'({ALERT_AFTER * WINDOW_S} s).</div>', unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([1, 1.4], gap="large")
    with left:
        # Big START (lavender-aqua gradient, main CTA) / STOP, and Reset as an outline button
        if not st.session_state["cam_on"]:
            if st.button("▶  START", key="start_btn", width="stretch"):
                st.session_state["cam_on"] = True
                st.rerun()
        else:
            if st.button("■  STOP", key="stop_btn", type="primary", width="stretch"):
                st.session_state["cam_on"] = False
                st.rerun()
        with st.container(key="webcam_box"):
            ctx = webrtc_streamer(key="focus-live", mode=WebRtcMode.SENDRECV,
                                  video_frame_callback=callback,
                                  media_stream_constraints={"video": True, "audio": False},
                                  async_processing=True,
                                  desired_playing_state=st.session_state["cam_on"])
        rec = st.empty()
        if st.button("↺  Reset session", key="reset_btn", width="stretch"):
            st.session_state["live"] = LiveScorer(model)
            st.rerun()
    with right:
        dee_box = st.empty()
        gauge_box = st.empty()
        m1, m2, m3 = st.columns(3)
        cur_box, avg_box, alert_count_box = m1.empty(), m2.empty(), m3.empty()
        alert_box, chart_box = st.empty(), st.empty()

    # Pulsing lavender ring around the webcam box while recording
    if ctx.state.playing:
        rec.markdown('<style>.st-key-webcam_box{animation:ringPulse 1.8s ease-out infinite;'
                     f'outline:3px solid {LAVENDER};outline-offset:-3px}}</style>'
                     '<span class="rec-dot"></span><b>Recording</b> · frames are analysed in memory only',
                     unsafe_allow_html=True)
    else:
        note("Press the <b>START</b> button to begin your session. 💎", target=dee_box)
        with gauge_box.container():
            gauge(None, THRESHOLD_SCORE, "focus score", "Press START to begin", animate=False, center="–")

    # Refresh the display once per second while the camera runs (same logic as before)
    shown, dee_mood = None, None
    while ctx.state.playing:
        w = scorer.snapshot()
        elapsed = 0 if scorer.t0 is None else time.monotonic() - scorer.t0
        live = w[~w["calibration"]] if not w.empty else w
        if elapsed < CALIBRATION_S:
            with gauge_box.container():
                gauge(None, THRESHOLD_SCORE, "calibrating", "Sit as you normally do and look at your lesson",
                      animate=False, center=f"{max(0, CALIBRATION_S - elapsed):.0f}s")
        elif w.empty or not w.iloc[-1]["face_detected"]:
            with gauge_box.container():
                gauge(None, THRESHOLD_SCORE, "focus score", "No face detected", animate=False, center="–")
            shown = None
        elif shown != len(w):                       # redraw (and animate) only when a new window arrives
            last = w.iloc[-1]
            base = w[w["calibration"]]["focus_score"].median()
            delta = "" if np.isnan(base) else f"{last.focus_score - base:+.0f} vs your baseline"
            with gauge_box.container():
                gauge(last.focus_score, THRESHOLD_SCORE, "current focus", delta)
            shown = len(w)
        # The message reacts to the current state (redrawn only when it changes)
        if elapsed < CALIBRATION_S:
            mood, msg, warn = "focus", "Calibrating… just sit as you normally do. 🧘", False
        elif w.empty or not w.iloc[-1]["face_detected"]:
            mood, msg, warn = "search", "Your face is not visible. Please come back to the camera. 👀", True
        elif w.iloc[-1]["low_focus"]:
            mood, msg, warn = "sleepy", "Focus is dropping… maybe stretch or take a sip of water? 💧", True
        else:
            mood, msg, warn = "happy", "Great focus! Keep going! ✨", False
        if (mood, msg) != dee_mood:
            note(msg, alert=warn, target=dee_box)
            dee_mood = (mood, msg)
        # Metric cards: current score, session average, number of alerts
        if not w.empty and w["focus_score"].notna().any():
            last_score = w["focus_score"].dropna().iloc[-1]
            with cur_box.container():
                card("Current score", f"{last_score:.0f}", "last 10 s", gauge_color(last_score, THRESHOLD_SCORE))
            with avg_box.container():
                card("Average", f"{w['focus_score'].mean():.0f}", f"{len(w)} windows")
            with alert_count_box.container():
                card("Alerts", f"{count_alerts(live['low_focus'].tolist()) if not live.empty else 0}",
                     "after calibration", ORANGE)
        # Calibration warnings (camera to the side, too dark, face not visible) come from the session
        recent = w[~w["calibration"]].tail(ALERT_AFTER) if not w.empty else w
        if len(recent) == ALERT_AFTER and (recent["low_focus"] == True).all():  # noqa: E712
            alert_box.markdown(f'<div class="focus-alert">⚠️ Focus has been low for '
                               f'{ALERT_AFTER * WINDOW_S} seconds. Time for a short break?</div>',
                               unsafe_allow_html=True)
        elif elapsed >= CALIBRATION_S and scorer.session.warning:
            alert_box.warning(scorer.session.warning)
        else:
            alert_box.empty()
        if not w.empty and w["focus_score"].notna().any():
            chart_box.altair_chart(score_chart(w, THRESHOLD_SCORE, height=260), width="stretch")
        time.sleep(1)

    w = scorer.snapshot()
    if not w.empty and not ctx.state.playing:
        # Save the finished session once to the History page (numbers only)
        sid = f"{scorer.t0}"
        if st.session_state.get("saved_live") != sid and w["focus_score"].notna().any():
            save_session(USER, "Live", f"Live session {datetime.now():%H:%M}", w)
            st.session_state["saved_live"] = sid
        with right:
            st.altair_chart(score_chart(w, THRESHOLD_SCORE, height=260), width="stretch")
            st.download_button("⬇️ Download session results (CSV)",
                               w[["start_s", "end_s", "calibration", "focus_score", "low_focus"] + FEATURES]
                               .to_csv(index=False).encode("utf-8"),
                               file_name="focus_live_session.csv", mime="text/csv")

# ==================================================================================
# History
# ==================================================================================
elif page == "History":
    hist = load_history(USER)
    if hist.empty:
        empty_state("No sessions yet. Your finished sessions will appear here.", key="history_empty", mood="search")
    else:
        k1, k2, k3 = st.columns(3)
        with k1:
            card("Sessions", f"{len(hist)}", f"{hist['duration_min'].sum():.0f} minutes in total")
        with k2:
            avg = hist["avg_score"].mean()
            card("Average focus", f"{avg:.0f}", "across all sessions", gauge_color(avg, THRESHOLD_SCORE))
        with k3:
            card("Alerts", f"{int(hist['alerts'].sum())}", "in all sessions", ORANGE)
        st.markdown("#### Average focus per session")
        h = hist.reset_index().rename(columns={"index": "session"})
        h["session"] += 1
        chart = (alt.Chart(h).mark_line(color=LAVENDER, strokeWidth=3, point=alt.OverlayMarkDef(size=120, color=LAVENDER))
                 .encode(x=alt.X("session:O", title="session"),
                         y=alt.Y("avg_score:Q", title="average focus", scale=alt.Scale(domain=[0, 100])),
                         tooltip=["date", "type", "name", "avg_score", "low_focus_pct", "alerts"])
                 .properties(height=280, background=CARD).configure_view(strokeWidth=0)
                 .configure_axis(gridColor="#E9E4F5", labelColor=MUTED, titleColor=MUTED))
        st.altair_chart(chart, width="stretch")
        st.dataframe(hist.iloc[::-1], hide_index=True, width="stretch",
                     column_config={"avg_score": st.column_config.ProgressColumn(
                         "avg focus", min_value=0, max_value=100, format="%.0f")})
        c1, c2 = st.columns([1, 4])
        c1.download_button("⬇️ Download history (CSV)", hist.to_csv(index=False).encode("utf-8"),
                           file_name="idiamond_history.csv", mime="text/csv")
        if c2.button("Clear history", key="clear_hist"):
            history_file(USER).unlink(missing_ok=True)
            st.rerun()

# ==================================================================================
# How it works
# ==================================================================================
else:
    note("Here's how iDiamond estimates your focus, step by step. 🔍")
    st.write("")
    with st.container(key="panel_card"):
        st.markdown(f"""
1. **Face and eyes.** For every video frame (15 per second), Google MediaPipe finds 478 points on the face, including the irises. Dark frames are brightened first, and blurred, too dark or partly hidden frames are skipped.
2. **Personal calibration.** The first 60 seconds learn *your* normal: how open your eyes are, where you usually look and how you usually sit.
3. **20 features per 10 seconds**, compared with your normal:
   - time looking at the screen, gaze spread, fixations and quick eye jumps (saccades);
   - eye closure (PERCLOS), blinks and long eye closures;
   - head turning and movement;
   - whether the face is visible.
4. **The model** (Logistic Regression trained on the DAiSEE Train + Validation students, 88 people; tuned on Validation, tested once on 21 new Test students) gives the **probability of low focus**. The **focus score (0–100)** is `(1 − probability) × 100`, so most windows score high.
5. A score **below {THRESHOLD_SCORE:.0f}** counts as **low focus**. On the 21 Test students it catches about 6 in 10 low-focus moments, and about 1 in 4 flags is a real low-focus moment, so an alert needs 3 low windows in a row.

**Use it as a hint, not a judgement.** Eyes do not show everything, and people differ. Results are less reliable with poor lighting, glasses glare, a camera placed far to the side, or people unlike the training data (young Asian adults).

**Privacy.** Everything runs on this computer. Video frames are analysed in memory and never saved; the History page stores only the scores.
""")
    st.write("")
    g1, g2, g3 = st.columns(3)
    with g1:
        gauge(98, THRESHOLD_SCORE, "high focus", "lavender: focused")
    with g2:
        gauge(round(THRESHOLD_SCORE + 3), THRESHOLD_SCORE, "medium", "aqua: drifting")
    with g3:
        gauge(round(THRESHOLD_SCORE - 15), THRESHOLD_SCORE, "low focus", f"orange: below {THRESHOLD_SCORE:.0f}")
