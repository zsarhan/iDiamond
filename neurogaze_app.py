"""
iDiamond — Eye-Tracking & Focus Level Explorer (Gradio frontend)

Run:   python neurogaze_app.py      ->  http://localhost:7861

Flow: a frosted-glass login gate -> the eye-tracking & focus workspace.
Accounts come from config.yaml (same hashed accounts as the iDiamond Streamlit app);
"Quick Demo Access" enters without typing credentials.

Tracking uses the real focus model v2 (outputs/focus_model_v2.joblib, see model.py):
uploaded videos are analysed once and replayed second by second; the webcam is analysed
live (MediaPipe per frame, a focus score every 10 s, 60-s personal calibration).
With no video or webcam, a simulated session is shown (also if the model file is missing).
"""

# ----------------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------------
import base64
import math
import threading
import time
import uuid
from pathlib import Path

import bcrypt
import cv2
import gradio as gr
import numpy as np
import pandas as pd
import yaml

from features import DEFAULT_MODEL, create_landmarker, process_frame, video_frame_records, window_features
from model import FocusSession, load_model

# ----------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parent
ACCOUNTS_FILE = PROJECT / "config.yaml"
MODEL_FILE = PROJECT / "outputs" / "focus_model_v2.joblib"
MODEL = load_model(MODEL_FILE) if MODEL_FILE.exists() else None   # None -> simulation only
MODEL_CONNECTED = MODEL is not None
THRESHOLD = round(100 * (1 - MODEL["threshold"]), 1) if MODEL else 55.0   # focus below this = low focus
ANALYSED_FPS = 15            # webcam frames analysed per second (same as training)
MEASURE_S = 10               # the eye measurements on the cards summarise the last 10 s
TICK_SECONDS = 1.0           # one new sample per second of session time
LIVE_WINDOW_S = 60           # live sessions show the last 60 s on the timeline
NOTE_WINDOW_S = 15           # the observation note summarises the last 15 s
PORT = 7861                  # 7860 is used by the first iDiamond Gradio app (gradio_app.py)

# Palette: lavender, aqua mist, pearl silver, deep ink for text
INK, MUTED = "#1E2340", "#5A6080"
LAVENDER, AQUA, PEARL = "#8B7CF6", "#38BDC9", "#C9CCD8"
ROSE, AMBER, SLATE = "#E0607E", "#E7A33E", "#7C86A8"


# ==================================================================================
# 1. Styling: theme + custom CSS (glass, shimmer, ripples)
# ==================================================================================
THEME = gr.themes.Soft(
    primary_hue="violet",
    secondary_hue="cyan",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "Segoe UI", "sans-serif"],
).set(
    body_background_fill="transparent",        # the animated gradient layer shows through
    body_background_fill_dark="transparent",
    block_background_fill="rgba(255,255,255,0.55)",
    block_border_color="rgba(255,255,255,0.75)",
    block_radius="20px",
)

# Note: colours are written in directly (Gradio drops custom CSS variables)
CSS = f"""
/* ---------- Base: crisp, high-contrast text ---------- */
.gradio-container {{ max-width: 1360px !important; color: {INK}; background: transparent !important; }}
footer {{ display: none !important; }}

/* ---------- Animated pearlescent gradient background ---------- */
.ng-bg {{
  position: fixed; inset: 0; z-index: -1; pointer-events: none; overflow: hidden;
  background: linear-gradient(120deg, #EEE9FF 0%, #E3F7F8 30%, #F5F3F8 55%, #E9E4FF 75%, #DDF4F6 100%);
  background-size: 300% 300%; animation: ngDrift 22s ease-in-out infinite;
}}
@keyframes ngDrift {{ 0%,100% {{ background-position: 0% 40%; }} 50% {{ background-position: 100% 60%; }} }}

/* soft iridescent blobs */
.ng-bg .blob {{ position: absolute; border-radius: 50%; filter: blur(60px); opacity: .55; animation: ngFloat 18s ease-in-out infinite; }}
.ng-bg .b1 {{ width: 420px; height: 420px; left: -80px; top: 10%; background: #C7BCFF; }}
.ng-bg .b2 {{ width: 380px; height: 380px; right: -60px; top: 40%; background: #A6E8EE; animation-delay: -6s; }}
.ng-bg .b3 {{ width: 300px; height: 300px; left: 40%; bottom: -100px; background: #F1E3FF; animation-delay: -12s; }}
@keyframes ngFloat {{ 50% {{ transform: translate(40px, -30px) scale(1.08); }} }}

/* concentric pond ripples radiating slowly */
.ng-bg .pond {{ position: absolute; width: 10px; height: 10px; }}
.ng-bg .pond.p1 {{ left: 18%; top: 28%; }} .ng-bg .pond.p2 {{ left: 78%; top: 72%; }} .ng-bg .pond.p3 {{ left: 55%; top: 12%; }}
.ng-bg .pond span {{
  position: absolute; left: 50%; top: 50%; width: 520px; height: 520px; margin: -260px 0 0 -260px;
  border-radius: 50%; border: 2px solid rgba(139,124,246,.45); opacity: 0;
  animation: ngRipple 9s ease-out infinite;
}}
.ng-bg .pond span:nth-child(2) {{ animation-delay: 3s; border-color: rgba(56,189,201,.4); }}
.ng-bg .pond span:nth-child(3) {{ animation-delay: 6s; }}
.ng-bg .pond.p2 span {{ animation-duration: 11s; }} .ng-bg .pond.p3 span {{ animation-duration: 13s; }}
@keyframes ngRipple {{ 0% {{ transform: scale(.05); opacity: .9; }} 100% {{ transform: scale(1); opacity: 0; }} }}

/* ---------- Glass cards with a slow shimmer ---------- */
.glass {{
  position: relative; overflow: hidden; border-radius: 22px; padding: 20px 22px;
  background: linear-gradient(135deg, rgba(255,255,255,.78), rgba(255,255,255,.45)) !important;
  border: 1px solid rgba(255,255,255,.85) !important;
  box-shadow: 0 10px 34px rgba(60,50,140,.12), inset 0 1px 0 rgba(255,255,255,.9);
  backdrop-filter: blur(14px) saturate(140%); -webkit-backdrop-filter: blur(14px) saturate(140%);
  transition: transform .35s ease, box-shadow .35s ease;
}}
.glass::before {{   /* slow light sweep */
  content: ""; position: absolute; top: 0; left: -60%; width: 45%; height: 100%; pointer-events: none;
  background: linear-gradient(100deg, transparent, rgba(255,255,255,.55), rgba(214,236,255,.35), transparent);
  transform: skewX(-18deg); animation: ngShimmer 7s ease-in-out infinite;
}}
@keyframes ngShimmer {{ 0%, 55% {{ left: -60%; }} 100% {{ left: 130%; }} }}
.glass::after {{    /* water ripple on hover */
  content: ""; position: absolute; left: 50%; top: 50%; width: 30px; height: 30px; margin: -15px 0 0 -15px;
  border-radius: 50%; border: 2px solid rgba(139,124,246,.35); opacity: 0; pointer-events: none;
}}
.glass.hoverable:hover {{ transform: translateY(-3px); box-shadow: 0 16px 40px rgba(60,50,140,.18); }}
.glass.hoverable:hover::after {{ animation: ngCardRipple 1.1s ease-out; }}
@keyframes ngCardRipple {{ 0% {{ transform: scale(.2); opacity: .9; }} 100% {{ transform: scale(14); opacity: 0; }} }}

/* iridescent line on top of each glass card */
.sheen {{ position: absolute; left: 0; right: 0; top: 0; height: 3px;
  background: linear-gradient(90deg, {LAVENDER}, {AQUA}, #F3C6F0, {LAVENDER}); background-size: 300% 100%;
  animation: ngSheen 8s linear infinite; }}
@keyframes ngSheen {{ to {{ background-position: -300% 0; }} }}

/* ---------- Login gate ---------- */
.login-wrap {{ min-height: 86vh; display: flex; align-items: center; justify-content: center; }}
.login-card {{ max-width: 460px !important; width: 100%; margin: 0 auto; padding: 30px 30px 24px !important;
  flex: 0 0 auto !important; height: auto !important; gap: 12px !important;
  animation: ngRise .6s cubic-bezier(.2,.8,.2,1); }}
@keyframes ngRise {{ from {{ transform: translateY(18px) scale(.98); }} to {{ transform: none; }} }}
.login-head {{ text-align: center; margin-bottom: 6px; }}
/* ---------- Diamond emblem ---------- */
.emblem {{ display: inline-block; line-height: 0; }}
.emblem svg {{ overflow: visible; display: block; }}
.emb-float {{ animation: embFloat 5s ease-in-out infinite; }}
@keyframes embFloat {{ 0%,100% {{ transform: translateY(0); }} 50% {{ transform: translateY(-4px); }} }}
.emb-shine {{ animation: embShine 5.5s ease-in-out infinite; }}
@keyframes embShine {{ 0%,55% {{ transform: translateX(-90px) skewX(-20deg); }} 100% {{ transform: translateX(150px) skewX(-20deg); }} }}
.emb-glow {{ transform-box: fill-box; transform-origin: center; animation: embGlow 4s ease-in-out infinite; }}
@keyframes embGlow {{ 50% {{ opacity: .55; transform: scale(1.06); }} }}
.emb-spark {{ transform-box: fill-box; transform-origin: center; animation: embTwinkle 3s ease-in-out infinite; }}
.emb-spark.s2 {{ animation-delay: 1s; }} .emb-spark.s3 {{ animation-delay: 2s; }} .emb-spark.s4 {{ animation-delay: 1.5s; }}
@keyframes embTwinkle {{ 0%,100% {{ transform: scale(.35) rotate(0deg); opacity: .3; }} 50% {{ transform: scale(1) rotate(45deg); opacity: 1; }} }}
.login-emblem {{ display: flex; justify-content: center; margin: 2px 0 8px; }}
.header-row {{ align-items: center !important; }}
.header-emblem {{ display: flex; align-items: center; justify-content: center; height: 100%; padding-left: 10px; }}
.login-title {{ font-size: 1.45rem; font-weight: 800; color: {INK}; line-height: 1.25; }}
.login-title span {{ color: {LAVENDER}; }}
.login-sub {{ color: {MUTED}; font-size: .92rem; margin-top: 4px; }}
.login-msg {{ min-height: 22px; text-align: center; font-weight: 600; font-size: .9rem; color: {ROSE}; }}

/* ---------- Header ---------- */
.ng-header {{ display: flex; justify-content: space-between; align-items: center; gap: 18px; padding: 16px 12px; }}
.ng-title {{ font-size: 1.32rem; font-weight: 800; letter-spacing: -.01em; color: {INK}; }}
.ng-title span {{ color: {LAVENDER}; }}
.ng-sub {{ color: {MUTED}; margin-top: 2px; font-size: .96rem; }}
.pill {{ display: inline-flex; align-items: center; gap: 9px; padding: 8px 16px; border-radius: 999px; font-weight: 700;
  font-size: .88rem; white-space: nowrap; background: rgba(255,255,255,.75); border: 1px solid rgba(255,255,255,.9); color: {INK}; }}
.pill .dot {{ width: 10px; height: 10px; border-radius: 50%; }}
.pill.live .dot {{ background: {AQUA}; animation: ngPulse 1.6s infinite; }}
.pill.model .dot {{ background: #22C55E; animation: ngPulse 1.6s infinite; }}
.pill.paused .dot {{ background: {PEARL}; }}
@keyframes ngPulse {{ 0% {{ box-shadow: 0 0 0 0 rgba(56,189,201,.6); }} 70% {{ box-shadow: 0 0 0 10px rgba(56,189,201,0); }} 100% {{ box-shadow: 0 0 0 0 rgba(56,189,201,0); }} }}
.user-box {{ display: flex; align-items: center; gap: 10px; justify-content: flex-end; }}
.avatar {{ width: 38px; height: 38px; border-radius: 50%; display: grid; place-items: center; font-weight: 800; color: #fff;
  background: linear-gradient(135deg, {LAVENDER}, {AQUA}); }}
.user-name {{ font-weight: 700; color: {INK}; line-height: 1.1; }}
.user-mail {{ color: {MUTED}; font-size: .8rem; }}

/* ---------- Hero KPI ---------- */
.kpi-label {{ text-transform: uppercase; letter-spacing: .14em; font-size: .76rem; font-weight: 700; color: {MUTED}; }}
.hero-row {{ display: flex; align-items: flex-end; justify-content: space-between; gap: 12px; margin-top: 6px; }}
.hero-num {{ font-size: 3.6rem; font-weight: 800; line-height: 1; color: {INK}; }}
.hero-num small {{ font-size: 1.5rem; color: {MUTED}; font-weight: 600; }}
.badge {{ padding: 7px 14px; border-radius: 999px; font-weight: 700; font-size: .9rem; color: #fff; white-space: nowrap; }}
.bar {{ height: 12px; border-radius: 999px; background: rgba(201,204,216,.45); margin-top: 14px; overflow: hidden; }}
.bar > div {{ height: 100%; border-radius: 999px; transition: width .8s cubic-bezier(.2,.8,.2,1);
  background: linear-gradient(90deg, {AQUA}, {LAVENDER}, {AQUA}); background-size: 200% 100%; animation: ngSheen 4s linear infinite; }}

/* ---------- Supporting eye-tracking cards ---------- */
.metrics {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
.metric .val {{ font-size: 1.9rem; font-weight: 800; color: {INK}; margin-top: 6px; }}
.metric .val small {{ font-size: .95rem; color: {MUTED}; font-weight: 600; }}
.metric .sub2 {{ color: {INK}; font-weight: 600; font-size: .9rem; margin-top: 2px; }}
.metric .tag {{ display: inline-block; margin-top: 8px; padding: 3px 10px; border-radius: 999px; font-size: .8rem; font-weight: 700; }}
.metric .hint {{ color: {MUTED}; font-size: .8rem; margin-top: 6px; line-height: 1.35; }}
.mini-bar {{ height: 6px; border-radius: 999px; background: rgba(201,204,216,.45); margin-top: 8px; overflow: hidden; }}
.mini-bar > div {{ height: 100%; border-radius: 999px; transition: width .8s ease; }}

/* ---------- Observation note ---------- */
.note h4 {{ margin: 0 0 8px; font-size: 1.02rem; color: {INK}; }}
.note p {{ margin: 0; color: {INK}; line-height: 1.55; }}
.note .meta {{ color: {MUTED}; font-size: .8rem; margin-top: 8px; }}

/* ---------- Ripple buttons ---------- */
.ng-btn {{ position: relative; overflow: hidden; border-radius: 14px !important; font-weight: 700 !important;
  transition: transform .2s ease, box-shadow .25s ease !important; }}
.ng-btn:hover {{ transform: translateY(-2px); box-shadow: 0 8px 22px rgba(139,124,246,.28); }}
.ng-btn::after {{ content: ""; position: absolute; left: 50%; top: 50%; width: 16px; height: 16px; margin: -8px 0 0 -8px;
  border-radius: 50%; background: rgba(255,255,255,.6); opacity: 0; pointer-events: none; }}
.ng-btn:hover::after {{ animation: ngBtnRipple .9s ease-out; }}
.ng-btn:active::after {{ animation: ngBtnRipple .45s ease-out; }}
@keyframes ngBtnRipple {{ 0% {{ transform: scale(.2); opacity: .9; }} 100% {{ transform: scale(22); opacity: 0; }} }}
.grad-btn {{ background: linear-gradient(90deg, {LAVENDER}, {AQUA}) !important; color: #fff !important; border: 0 !important; }}
.outline-btn {{ background: rgba(255,255,255,.7) !important; color: {INK} !important; border: 1px solid rgba(139,124,246,.45) !important; }}

/* calm everything down for people who prefer reduced motion */
@media (prefers-reduced-motion: reduce) {{ *, *::before, *::after {{ animation: none !important; transition: none !important; }} }}
"""

# Fixed decorative layer: gradient, iridescent blobs and three ripple "ponds"
BACKGROUND_HTML = """
<div class="ng-bg" aria-hidden="true">
  <div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>
  <div class="pond p1"><span></span><span></span><span></span></div>
  <div class="pond p2"><span></span><span></span><span></span></div>
  <div class="pond p3"><span></span><span></span><span></span></div>
</div>
"""

# ==================================================================================
# Brand emblem: a faceted diamond (no brain)
# ==================================================================================
# Optional image slot: drop a transparent PNG here and it replaces the SVG emblem
EMBLEM_IMAGE = PROJECT / "assets" / "idiamond_emblem.png"
# Browser-tab icon: the same diamond logo as the Streamlit app (diamond_logo.py exports it)
APP_ICON = PROJECT / "assets" / "logo.svg"

# Diamond geometry (viewBox 0 0 120 120): table on top, girdle, pointed culet at the bottom
TABLE = [(34, 12), (47, 12), (60, 12), (73, 12), (86, 12)]
GIRDLE = [(5, 40), (26.6, 40), (48.2, 40), (71.8, 40), (93.4, 40), (115, 40)]
CULET = (60, 116)
DIAMOND = [TABLE[0], TABLE[-1], GIRDLE[-1], CULET, GIRDLE[0]]

def _mix(c1, c2, t):
    # Blend two hex colours (t = 0..1)
    t = min(1.0, max(0.0, t))
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a, b))


def _diamond_facets():
    """Crown zig-zag triangles + pavilion triangles, each with its own gem shade."""
    zig = [GIRDLE[0]]
    for k in range(len(TABLE)):                       # G0 T0 G1 T1 ... T4 G5
        zig += [TABLE[k], GIRDLE[k + 1]]
    facets = []
    for k in range(len(zig) - 2):                     # crown: light pearl / ice, brighter on the left
        tri = zig[k:k + 3]
        cx = sum(x for x, _ in tri) / 3
        base = "#FFFFFF" if k % 2 else "#DDF2F8"
        facets.append((tri, _mix(base, "#CDBFFF", cx / 120 * .9)))
    for k in range(len(GIRDLE) - 1):                  # pavilion: each wedge split in two facets
        g1, g2 = GIRDLE[k], GIRDLE[k + 1]
        mid = ((g1[0] + g2[0]) / 2, 40)
        for j, tri in enumerate([(g1, mid, CULET), (mid, g2, CULET)]):
            cx = sum(x for x, _ in tri) / 3
            light = "#E6F6FA" if j == 0 else "#C9E8F1"
            facets.append((tri, _mix(light, "#8E7FE6", cx / 120)))
    return facets


_FACETS = _diamond_facets()
_EMBLEM_N = [0]      # counter for unique SVG ids (the emblem can appear twice on one page)


def emblem_svg(size=120):
    """iDiamond emblem: faceted diamond with a soft inner glow (or the PNG from EMBLEM_IMAGE)."""
    if EMBLEM_IMAGE.exists():
        data = base64.b64encode(EMBLEM_IMAGE.read_bytes()).decode()
        return f'<img src="data:image/png;base64,{data}" width="{size}" height="{size}" alt="iDiamond emblem">'
    _EMBLEM_N[0] += 1
    u = f"emb{_EMBLEM_N[0]}"
    pts = lambda poly: " ".join(f"{x:.1f},{y:.1f}" for x, y in poly)
    star = "M0,-9 L1.8,-1.8 L9,0 L1.8,1.8 L0,9 L-1.8,1.8 L-9,0 L-1.8,-1.8 Z"     # 4-point sparkle
    glint = "M0,-14 L1.2,-1.2 L14,0 L1.2,1.2 L0,14 L-1.2,1.2 L-14,0 L-1.2,-1.2 Z"   # long refractive glint
    facets = "".join(f'<polygon points="{pts(t)}" fill="{c}"/>' for t, c in _FACETS)
    edges = "".join(f'<polygon points="{pts(t)}"/>' for t, _ in _FACETS)
    bx, by = 60, 50                                   # centre of the inner glow
    return f'''<svg width="{size}" height="{size}" viewBox="0 0 120 120" role="img" aria-label="iDiamond emblem">
  <defs>
    <radialGradient id="{u}-core"><stop offset="0" stop-color="#FFFFFF" stop-opacity=".95"/>
      <stop offset=".75" stop-color="#FFFFFF" stop-opacity=".55"/><stop offset="1" stop-color="#FFFFFF" stop-opacity="0"/></radialGradient>
    <radialGradient id="{u}-glow"><stop offset="0" stop-color="#B9A9FF" stop-opacity=".5"/>
      <stop offset="1" stop-color="#9FE3EC" stop-opacity="0"/></radialGradient>
    <clipPath id="{u}-gem"><polygon points="{pts(DIAMOND)}"/></clipPath>
  </defs>
  <ellipse class="emb-glow" cx="60" cy="56" rx="60" ry="52" fill="url(#{u}-glow)"/>
  <g class="emb-float">
    <!-- outer diamond: facets + white facet edges + girdle line -->
    {facets}
    <g fill="none" stroke="#FFFFFF" stroke-width=".9" opacity=".8" stroke-linejoin="round">{edges}</g>
    <line x1="5" y1="40" x2="115" y2="40" stroke="#6B6FA0" stroke-width="1" opacity=".7"/>
    <!-- inside the gem: soft pearl glow, a highlight and the moving shine -->
    <g clip-path="url(#{u}-gem)">
      <ellipse class="emb-glow" cx="{bx}" cy="{by}" rx="34" ry="29" fill="url(#{u}-core)"/>
      <ellipse cx="{bx - 10}" cy="{by - 15}" rx="6" ry="2.6" fill="#FFFFFF" opacity=".8" transform="rotate(-25 {bx - 10} {by - 15})"/>
      <rect class="emb-shine" x="0" y="0" width="14" height="120" fill="#FFFFFF" opacity=".5"/>
    </g>
    <!-- crisp dark-slate gem outline -->
    <polygon points="{pts(DIAMOND)}" fill="none" stroke="#23264F" stroke-width="2.6" stroke-linejoin="round"/>
    <path class="emb-spark" d="{glint}" transform="translate(40,20) scale(.5)" fill="#FFFFFF"/>
    <path class="emb-spark s3" d="{glint}" transform="translate(84,30) scale(.4)" fill="#FFFFFF"/>
  </g>
  <!-- sparkles around the gem -->
  <path class="emb-spark" d="{star}" transform="translate(110,12)" fill="#8B7CF6"/>
  <path class="emb-spark s2" d="{star}" transform="translate(10,14) scale(.75)" fill="#38BDC9"/>
  <path class="emb-spark s3" d="{star}" transform="translate(104,84) scale(.65)" fill="#AEB3C9"/>
  <path class="emb-spark s4" d="{star}" transform="translate(16,86) scale(.55)" fill="#8B7CF6"/>
</svg>'''


LOGIN_HEAD_HTML = f"""
<div class="sheen"></div>
<div class="login-head">
  <div class="login-emblem"><span class="emblem">{emblem_svg(150)}</span></div>
  <div class="login-title">iDiamond <span>— Eye-Tracking &amp; Focus Level Explorer</span></div>
  <div class="login-sub">Sign in to explore gaze, blinks and cognitive focus in real time.</div>
</div>
"""


# ==================================================================================
# 2. Accounts (hashed passwords from config.yaml)
# ==================================================================================
def load_accounts():
    """{email: {"name": ..., "password": bcrypt-hash}} from config.yaml (empty if missing)."""
    try:
        # config.yaml is private (not on GitHub); a fresh copy falls back to the demo-only template
        src = ACCOUNTS_FILE if ACCOUNTS_FILE.exists() else PROJECT / "config.example.yaml"
        cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
        return {mail.lower(): info for mail, info in cfg["credentials"]["usernames"].items()}
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return {}


def check_login(email, password):
    """Return the display name if email + password match an account, else None."""
    info = load_accounts().get((email or "").strip().lower())
    if not info or not password:
        return None
    try:
        ok = bcrypt.checkpw(password.encode("utf-8"), info["password"].encode("utf-8"))
    except (ValueError, KeyError):
        ok = False
    return info.get("name", email) if ok else None


# ==================================================================================
# 3. Tracking engine (simulated now, real model later)
# ==================================================================================
def new_session(source="none", duration=None, user=None, seed=None, sid=None):
    """Fresh session state: timeline samples + the hidden pattern of a simulated person."""
    rng = np.random.default_rng(seed)
    return {
        "sid": sid or uuid.uuid4().hex,  # key into ENGINES (real tracking data lives there)
        "user": user,                  # (name, email) once signed in
        "source": source,              # "none" | "video" | "webcam"
        "duration": duration,          # seconds, or None for an open-ended live session
        "t": 0,                        # current second
        "running": False,
        "samples": [],                 # one dict per second (see infer_sample)
        "frame": None,                 # latest webcam frame (numpy RGB) when streaming
        # simulated person: when a drowsy spell and a distraction happen
        "drowsy_at": float(rng.uniform(22, 34)),
        "distract_at": float(rng.uniform(10, 18)),
        "focus": 82.0,                 # smoothed internal focus value
        "seed": int(rng.integers(1_000_000)),
    }


def _bump(t, centre, width):
    # Smooth Gaussian bump used to shape the simulated focus pattern
    return math.exp(-((t - centre) ** 2) / (2 * width ** 2))


def infer_sample(state, frame=None):
    """One second of SIMULATED eye-tracking measurements (used when there is no video/webcam)."""
    t = state["t"]
    rng = np.random.default_rng(state["seed"] + t)
    drowsy = _bump(t, state["drowsy_at"], 4)          # 0..1, how drowsy right now
    distract = _bump(t, state["distract_at"], 2.5)    # 0..1, how distracted right now

    # Focus level: good start, a short distraction, a drowsy spell, then recovery
    target = 74 + 12 * math.exp(-t / 10) - 30 * distract - 34 * drowsy
    state["focus"] = float(np.clip(0.65 * state["focus"] + 0.35 * target + rng.normal(0, 2.8), 3, 99))
    focus = state["focus"]

    # Eye measurements that go with this focus level
    gaze_stability = float(np.clip(focus * 0.8 + 16 - 25 * distract + rng.normal(0, 3), 3, 99))      # %
    ear = float(np.clip(0.30 - 0.085 * drowsy - (100 - focus) * 0.0003 + rng.normal(0, 0.006), 0.12, 0.36))
    blink_rate = float(np.clip(14 + 16 * drowsy + 4 * distract + rng.normal(0, 1.6), 3, 45))         # blinks/min
    iris_move = float(np.clip(0.5 + 3.2 * distract + (100 - focus) * 0.015 + abs(rng.normal(0, .25)), .1, 8))  # deg
    head_move = float(np.clip(0.8 + 4.5 * distract + 1.2 * drowsy + abs(rng.normal(0, .35)), .1, 12))         # deg

    return {"time": t, "focus": focus, "gaze_stability": gaze_stability, "ear": ear,
            "blink_rate": blink_rate, "iris_move": iris_move, "head_move": head_move, "sim": True}


# ---------- real tracking engine (focus model v2) ----------
class Engine:
    """Real eye tracking for one signed-in browser session.

    Kept outside gr.State (in ENGINES) so that the webcam stream and the 1-s timer can both
    use it without overwriting each other's state.
    """

    def __init__(self):
        self.mode = "none"           # "none" | "video" | "webcam"
        self.lock = threading.Lock()
        self.landmarker = None       # MediaPipe FaceLandmarker (webcam only)
        self.records = []            # per-frame measurements (numbers only, no images)
        self.rows = []               # scored 10-s windows (FocusSession output)
        self.session = None          # FocusSession: calibration + model + alert state
        self.duration = None         # video length (s)
        self.t0 = None               # webcam start time (monotonic s)
        self.last_t = -1.0           # time of the last analysed webcam frame
        self.buffer = []             # webcam records of the current 10-s window

    def close(self):
        # Free the MediaPipe landmarker
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None

    def load_video(self, path, progress=None):
        # Whole uploaded video: per-frame measurements, then one score per 10-s window
        self.close()
        records, info = video_frame_records(path, progress=progress)
        session = FocusSession(MODEL)
        rows = session.score_records(records)          # same function as the Streamlit app
        with self.lock:
            self.mode, self.records, self.rows, self.session = "video", records, rows, session
            self.duration = max(3.0, info["duration_s"])

    def start_webcam(self):
        # New live session: fresh landmarker, calibration and buffers
        self.close()
        with self.lock:
            self.mode, self.records, self.rows, self.buffer = "webcam", [], [], []
            self.session, self.duration = FocusSession(MODEL), None
            self.t0, self.last_t = None, -1.0

    def add_frame(self, frame_rgb):
        # One webcam frame -> measurements; every 10 s the window is scored by the model
        now = time.monotonic()
        if self.t0 is None:
            self.t0 = now
            self.landmarker = create_landmarker(DEFAULT_MODEL, video_mode=True)
        t = now - self.t0
        if t - self.last_t < 1 / ANALYSED_FPS:            # analyse ~15 frames per second
            return
        self.last_t = t
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)   # Gradio gives RGB, MediaPipe code expects BGR
        rec = {"t": t, **process_frame(self.landmarker, bgr, int(t * 1000))}
        with self.lock:
            self.records = [r for r in self.records if r["t"] > t - MEASURE_S - 1] + [rec]  # keep ~11 s
            self.buffer.append(rec)
            window_s = self.session.window_s
            if t >= (len(self.rows) + 1) * window_s:       # window complete -> score it
                start = len(self.rows) * window_s
                r = self.session.score_window(self.buffer, start)
                r.update(start_s=start, end_s=start + window_s)
                self.rows.append(r)
                self.buffer = []

    def sample(self, t):
        """Dashboard values at second t (video) or now (webcam), same keys as infer_sample."""
        with self.lock:
            if self.mode == "video":
                now = t + 1
                row = next((r for r in self.rows if r["start_s"] <= t < r["end_s"]), None)
            else:
                now = self.records[-1]["t"] if self.records else 0.0
                row = self.rows[-1] if self.rows else None
            recent = [r for r in self.records if now - MEASURE_S < r["t"] <= now]
            ref = self.session.base.ref
            warning = self.session.warning
        f = window_features(recent, ref)                   # last 10 s, against the personal baseline
        last_s = [r["ear"] for r in recent if r["t"] > now - 1 and r.get("quality") and np.isfinite(r.get("ear", np.nan))]
        focus = row["focus_score"] if row is not None else None
        focus = None if focus is None or not np.isfinite(focus) else float(focus)

        def num(x, scale=1.0):
            # NaN (no usable face) -> 0 on the cards
            return float(x) * scale if x is not None and np.isfinite(x) else 0.0

        return {
            "time": t, "focus": focus,
            "gaze_stability": num(f["on_screen"], 100),                 # % of time looking at the screen
            "ear": float(np.median(last_s)) if last_s else 0.0,         # eye openness, last second
            "blink_rate": num(f["blink_rate"]),                         # blinks / min
            # gaze spread in eye widths; x60 is a rough conversion to degrees of eye rotation
            "iris_move": num(f["gaze_disp"], 60),
            "head_move": num(np.hypot(f["yaw_std"], f["pitch_std"])),  # head turning (deg)
            "perclos": num(f["perclos"]),
            "no_face": not np.isfinite(f["on_screen"]),
            "calibrating": bool(row["calibration"]) if row is not None else True,
            "warning": warning, "sim": False,
        }


ENGINES = {}                         # session id -> Engine


def engine(state):
    # The Engine of this browser session (created on first use)
    return ENGINES.setdefault(state["sid"], Engine())


# ---------- interpretation helpers ----------
def cognitive_state(s):
    # Badge for the hero card
    if not s.get("sim", True):                           # real model
        if s["no_face"] and s["focus"] is None:
            return "No face detected", PEARL
        if s["focus"] is None:
            return "Calibrating…", PEARL
        if s["focus"] >= THRESHOLD:                     # model threshold (F1-optimal on DAiSEE)
            return ("Deep Focus", LAVENDER) if s["focus"] >= THRESHOLD + 7 else ("Moderate Attention", AQUA)
        return ("Fatigue / Drowsiness", AMBER) if s["perclos"] >= 0.15 else ("Mild Distraction", ROSE)
    if s["ear"] < 0.235 or (s["blink_rate"] > 25 and s["focus"] < 60):
        return "Fatigue / Drowsiness", AMBER
    if s["focus"] >= 75:
        return "Deep Focus", LAVENDER
    if s["focus"] >= 55:
        return "Moderate Attention", AQUA
    return "Mild Distraction", ROSE


def blink_label(rate):
    # Normal blinking at a screen is roughly 8–20 per minute
    if rate < 8:
        return "Reduced", AQUA
    if rate <= 20:
        return "Normal", LAVENDER
    return "Elevated", AMBER


def observation_note(samples):
    """One or two sentences describing the focus pattern of the last NOTE_WINDOW_S seconds."""
    if len(samples) < 4:
        return "Calibrating gaze… a summary of your focus pattern appears after a few seconds."
    if samples[-1].get("no_face"):
        return "No face detected. Sit facing the camera in good light."
    win = pd.DataFrame(samples[-NOTE_WINDOW_S:])
    n = len(win)
    stab, blink, ear = win["gaze_stability"].mean(), win["blink_rate"].mean(), win["ear"].mean()
    head = win["head_move"].mean()

    # gaze part
    if stab >= 75:
        gaze = f"Sustained gaze stability detected over the last {n} seconds"
    elif stab >= 55:
        gaze = f"Gaze stayed moderately steady over the last {n} seconds"
    else:
        gaze = f"Frequent gaze shifts away from the target area over the last {n} seconds"
    # blink part
    lvl, _ = blink_label(blink)
    blink_txt = {"Normal": f"with normal blink frequency ({blink:.0f}/min)",
                 "Reduced": f"with reduced blinking ({blink:.0f}/min), typical of intense screen focus",
                 "Elevated": f"with elevated blinking ({blink:.0f}/min), a possible sign of eye strain"}[lvl]
    parts = [f"{gaze} {blink_txt}."]
    # extra observations
    if ear < 0.24:
        parts.append(f"Eye openness is decreasing (EAR {ear:.2f}), suggesting drowsiness.")
    head_limit = 3 if samples[-1].get("sim", True) else 8   # real head-angle jitter is ~3-5 deg when still
    if head > head_limit:
        parts.append(f"Noticeable head movement ({head:.1f}°) is pulling the gaze off-target.")
    half = n // 2
    if n >= 8:
        delta = win["focus"].iloc[half:].astype(float).mean() - win["focus"].iloc[:half].astype(float).mean()
        if delta > 6:
            parts.append(f"Focus level is recovering (+{delta:.0f} points).")
        elif delta < -6:
            parts.append(f"Focus level is trending down ({delta:.0f} points).")
    if samples[-1].get("calibrating") and not samples[-1].get("sim", True):
        parts.append("The first 60 s learn your normal (personal calibration).")
    if samples[-1].get("warning"):
        parts.append(f"Calibration note: {samples[-1]['warning']}.")
    return " ".join(parts)


# ==================================================================================
# 4. HTML renderers for the dashboard
# ==================================================================================
def status_html(state):
    # Status pill: live simulation / model connected / paused
    if not state["running"]:
        return '<span class="pill paused"><span class="dot"></span>Tracking paused</span>'
    if MODEL_CONNECTED and state["source"] in ("video", "webcam"):
        return '<span class="pill model"><span class="dot"></span>Model Connected</span>'
    return '<span class="pill live"><span class="dot"></span>Live Focus Simulation</span>'


EMBLEM_HEADER = emblem_svg(92)    # header emblem (built once)


def header_html(state):
    # Title, subtitle and status pill
    return f"""
<div class="ng-header">
  <div>
    <div class="ng-title">iDiamond <span>— Eye-Tracking &amp; Focus Level Explorer</span></div>
    <div class="ng-sub">Iris coordinates, blinks and eye openness turned into a live cognitive focus level.</div>
  </div>
  {status_html(state)}
</div>"""


def user_html(state):
    # User badge in the top-right corner
    name, email = state["user"] or ("Guest", "")
    initials = "".join(w[0] for w in name.split()[:2]).upper() or "G"
    return (f'<div class="user-box"><div class="avatar">{initials}</div>'
            f'<div><div class="user-name">{name}</div><div class="user-mail">{email}</div></div></div>')


def hero_html(state):
    # Hero KPI: Real-Time Focus Level + progress bar + cognitive state badge
    if state["samples"]:
        s = state["samples"][-1]
        level, (badge, colour) = s["focus"], cognitive_state(s)
    else:
        level, badge, colour = 0, "Waiting for gaze data", PEARL
    where = {"video": "Uploaded face/eye video", "webcam": "Live webcam feed", "none": "Simulated session"}[state["source"]]
    clock = f'{state["t"]}s' + (f' / {state["duration"]:.0f}s' if state["duration"] else "")
    shown = "–" if level is None else f"{level:.0f}"     # no score yet (calibrating / no face)
    level = level or 0
    return f"""
<div class="glass hoverable"><div class="sheen"></div>
  <div class="kpi-label">Real-Time Focus Level</div>
  <div class="hero-row">
    <div class="hero-num">{shown}<small>%</small></div>
    <span class="badge" style="background:{colour}">{badge}</span>
  </div>
  <div class="bar"><div style="width:{level:.0f}%"></div></div>
  <div class="ng-sub" style="margin-top:8px">{where} · {clock}</div>
</div>"""


def metrics_html(state):
    # Three supporting eye-tracking cards side by side
    have = bool(state["samples"])
    s = state["samples"][-1] if have else {"gaze_stability": 0, "ear": 0, "blink_rate": 0, "iris_move": 0, "head_move": 0}

    def card(title, value, unit, second, tag, colour, width, hint):
        return f"""
<div class="glass hoverable metric"><div class="sheen"></div>
  <div class="kpi-label">{title}</div>
  <div class="val">{value}<small> {unit}</small></div>
  <div class="sub2">{second}</div>
  <div class="mini-bar"><div style="width:{width:.0f}%;background:{colour}"></div></div>
  <span class="tag" style="background:{colour}22;color:{colour}">{tag}</span>
  <div class="hint">{hint}</div>
</div>"""

    gs = s["gaze_stability"]
    gaze_tag = ("Steady on target", LAVENDER) if gs >= 75 else (("Some drift", AQUA) if gs >= 55 else ("Unsteady", ROSE))
    blink_tag = blink_label(s["blink_rate"])
    if s["ear"] and s["ear"] < 0.235:
        blink_tag = ("Eyes closing", AMBER)
    move = s["iris_move"] + s["head_move"]
    still, small = (3, 6) if s.get("sim", True) else (8, 15)   # real measures include ~5 deg of tracking jitter
    move_tag = ("Still", LAVENDER) if move < still else (("Small shifts", AQUA) if move < small else ("Frequent shifts", ROSE))
    if not have:
        gaze_tag = blink_tag = move_tag = ("—", PEARL)

    return '<div class="metrics">' + "".join([
        card("Gaze Stability", f"{gs:.0f}", "%", "of gaze samples on target", gaze_tag[0], gaze_tag[1], gs,
             "How steady the iris/gaze stays on the target area."),
        card("Blink Rate &amp; Eye Openness", f"{s['blink_rate']:.0f}", "/min", f"EAR {s['ear']:.2f}",
             blink_tag[0], blink_tag[1], min(100, s["ear"] / 0.36 * 100),
             "Blinks per minute and eye-aspect ratio to detect fatigue."),
        card("Iris &amp; Head Movement", f"{s['iris_move']:.1f}", "° iris", f"{s['head_move']:.1f}° head",
             move_tag[0], move_tag[1], min(100, move / 10 * 100),
             "Micro-movements and gaze shifts per second."),
    ]) + "</div>"


def note_html(state):
    # Live observation note
    return f"""
<div class="glass note"><div class="sheen"></div>
  <h4>◉ Live Observation Note</h4>
  <p>{observation_note(state["samples"])}</p>
  <div class="meta">Summary of the last {min(len(state["samples"]), NOTE_WINDOW_S)} seconds of gaze data.</div>
</div>"""


def timeline_df(state):
    # Table for gr.LinePlot: focus level per second
    samples = state["samples"] if state["duration"] else state["samples"][-LIVE_WINDOW_S:]
    df = pd.DataFrame([{"Time (s)": s["time"], "Focus Level (%)": round(s["focus"], 1), "Series": "Focus Level"}
                       for s in samples if s["focus"] is not None], columns=["Time (s)", "Focus Level (%)", "Series"])
    return df.astype({"Time (s)": float, "Focus Level (%)": float, "Series": str})   # numeric axes, even when empty


def render(state):
    # Everything the dashboard shows, in the order of DASHBOARD in build_app()
    return (header_html(state), user_html(state), hero_html(state), metrics_html(state),
            timeline_df(state), note_html(state))


# ==================================================================================
# 5. UI event handlers
# ==================================================================================
def video_duration(path):
    # Length of an uploaded video in seconds (falls back to 30 s if unreadable)
    cap = cv2.VideoCapture(path)
    fps, frames = cap.get(cv2.CAP_PROP_FPS) or 0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return max(3.0, frames / fps) if fps > 0 and frames > 0 else 30.0


def _enter(state, name, email, sim_on):
    # Shared by Sign In and Quick Demo Access: hide the login card, reveal the workspace
    state = new_session(user=(name, email))
    state["running"] = bool(sim_on)
    return (state, gr.Timer(active=bool(sim_on)), gr.Column(visible=False), gr.Column(visible=True),
            "", *render(state))


def sign_in(email, password, sim_on, state):
    # Check the credentials against config.yaml
    name = check_login(email, password)
    if name is None:
        msg = ('<div class="login-msg">Email or password is incorrect. Please try again, '
               'or use Quick Demo Access.</div>')
        return (state, gr.Timer(active=False), gr.Column(visible=True), gr.Column(visible=False),
                msg, *render(state))
    return _enter(state, name, email.strip().lower(), sim_on)


def demo_access(sim_on, state):
    # Instant entry with the demo profile
    return _enter(state, "Demo User", "demo@idiamond.app", sim_on)


def logout(state):
    # Stop tracking, free the camera model, clear the session and show the login card again
    old = ENGINES.pop(state["sid"], None)
    if old is not None:
        old.close()
    state = new_session()
    return (state, gr.Timer(active=False), gr.Column(visible=True), gr.Column(visible=False),
            "", "", "", *render(state))


def on_video(path, state, progress=gr.Progress()):
    # New face/eye video -> analyse it once with the real model, then replay it second by second
    if not path:
        return state, *render(state)
    if MODEL is None:                                  # no model file: simulated session
        state = new_session("video", video_duration(path), user=state["user"], sid=state["sid"])
        return state, *render(state)
    eng = engine(state)
    progress(0, desc="Analysing eyes in the video…")
    eng.load_video(path, progress=lambda f: progress(f, desc="Analysing eyes in the video…"))
    state = new_session("video", eng.duration, user=state["user"], sid=state["sid"])
    return state, *render(state)


def on_webcam_frame(frame, state):
    # Each webcam frame is analysed by the real model in the Engine (the timer shows the result)
    if frame is None or state["user"] is None:
        return
    if MODEL is None:                                  # no model file: nothing to analyse
        return
    eng = engine(state)
    if eng.mode != "webcam":
        eng.start_webcam()
    eng.add_frame(frame)


def start(state):
    # Start (or resume) tracking; restart from zero if the video had already ended
    if state["duration"] and state["t"] >= state["duration"]:
        state = new_session(state["source"], state["duration"], user=state["user"], sid=state["sid"])
    state["running"] = True
    return state, gr.Timer(active=True), *render(state)


def pause(state):
    # Freeze the session where it is
    state["running"] = False
    return state, gr.Timer(active=False), *render(state)


def reset(state):
    # Clear the timeline but keep the current input and user
    if state["source"] == "webcam":                    # live: start calibration again
        engine(state).start_webcam()
    state = new_session(state["source"], state["duration"], user=state["user"], sid=state["sid"])
    return state, gr.Timer(active=False), *render(state)


def toggle_simulation(on, state):
    # The simulation switch simply starts / pauses the live engine
    return start(state) if on else pause(state)


def tick(state):
    # Called every TICK_SECONDS by gr.Timer: add one sample and refresh the dashboard
    if not state["running"] or state["user"] is None:
        return state, gr.Timer(active=False), *render(state)
    eng = ENGINES.get(state["sid"])
    if eng is not None and eng.mode == "webcam" and state["source"] != "webcam":
        # webcam just started streaming: switch this session to live mode
        state = new_session("webcam", None, user=state["user"], sid=state["sid"])
        state["running"] = True
    real = eng is not None and eng.mode == state["source"] and state["source"] in ("video", "webcam")
    if state["source"] == "webcam" and not (eng and eng.records):
        return state, gr.Timer(active=True), *render(state)   # waiting for the first frame
    state["samples"].append(eng.sample(state["t"]) if real else infer_sample(state))
    state["t"] += 1
    done = state["duration"] is not None and state["t"] >= state["duration"]
    if done:                                   # video finished: stop and keep the final picture
        state["running"] = False
    return state, gr.Timer(active=not done), *render(state)


# ==================================================================================
# 6. Layout
# ==================================================================================
def build_app():
    init = new_session(seed=42)

    with gr.Blocks(title="iDiamond — Eye-Tracking & Focus Level Explorer") as demo:
        gr.HTML(BACKGROUND_HTML)
        state = gr.State(init)
        timer = gr.Timer(TICK_SECONDS, active=False)     # starts after sign-in

        # ---------------- Login gate (initial view) ----------------
        with gr.Column(visible=True, elem_classes=["login-wrap"]) as login_view:
            with gr.Column(elem_classes=["glass", "login-card"]):
                gr.HTML(LOGIN_HEAD_HTML)
                email = gr.Textbox(label="Email", placeholder="you@example.com")
                password = gr.Textbox(label="Password", type="password", placeholder="••••••••")
                login_msg = gr.HTML("")
                signin_btn = gr.Button("Sign In", variant="primary", elem_classes=["ng-btn", "grad-btn"])
                demo_btn = gr.Button("Quick Demo Access", elem_classes=["ng-btn", "outline-btn"])

        # ---------------- Main workspace (hidden until signed in) ----------------
        with gr.Column(visible=False) as app_view:
            with gr.Row(equal_height=False, elem_classes=["glass", "header-row"]):
                with gr.Column(scale=0, min_width=116):
                    # emblem in its own block: never re-rendered, so its animation runs smoothly
                    gr.HTML(f'<div class="header-emblem"><span class="emblem">{EMBLEM_HEADER}</span></div>')
                with gr.Column(scale=8):
                    header = gr.HTML(header_html(init))
                with gr.Column(scale=2, min_width=220):
                    user_badge = gr.HTML(user_html(init))
                    logout_btn = gr.Button("Logout", size="sm", elem_classes=["ng-btn", "outline-btn"])

            with gr.Row(equal_height=False):
                # ---- Left: video / webcam input & session controls ----
                with gr.Column(scale=5):
                    with gr.Tabs():
                        with gr.Tab("🎞️ Upload Face/Eye Video"):
                            video = gr.Video(label="Upload a face/eye video", sources=["upload"], height=300)
                        with gr.Tab("📷 Live Webcam Feed"):
                            webcam = gr.Image(label="Live webcam feed", sources=["webcam"], streaming=True,
                                              type="numpy", height=300)
                    sim = gr.Checkbox(value=True, label="◉ Run Live Focus Simulation",
                                      info="Runs tracking. Video and webcam use the real focus model; with neither, a simulated session is shown.")
                    with gr.Row():
                        start_btn = gr.Button("Start Tracking", variant="primary", elem_classes=["ng-btn", "grad-btn"])
                        pause_btn = gr.Button("Pause", elem_classes=["ng-btn", "outline-btn"])
                        reset_btn = gr.Button("Reset", elem_classes=["ng-btn", "outline-btn"])
                    gr.HTML('<div class="glass" style="padding:14px 18px"><div class="sheen"></div>'
                            '<div class="kpi-label">How it works</div><div class="ng-sub" style="margin-top:6px">'
                            'MediaPipe finds the irises and eyelids in every frame. The first 60 s learn your '
                            'normal; then every 10 s, 20 eye and head features go into the focus model (trained on '
                            'DAiSEE Train + Validation students), which gives the focus level. The cards show the last 10 s.'
                            '</div></div>')

                # ---- Right: focus & gaze analytics dashboard ----
                with gr.Column(scale=7):
                    hero = gr.HTML(hero_html(init))
                    metrics = gr.HTML(metrics_html(init))
                    plot = gr.LinePlot(
                        value=timeline_df(init), x="Time (s)", y="Focus Level (%)", color="Series",
                        color_map={"Focus Level": LAVENDER}, y_lim=[0, 100],
                        title="Focus Timeline", label="Focus Timeline", height=270,
                    )
                    note = gr.HTML(note_html(init))

        # ---------------- Wiring ----------------
        DASHBOARD = [header, user_badge, hero, metrics, plot, note]
        CONTROL = [state, timer] + DASHBOARD
        GATE = [state, timer, login_view, app_view, login_msg] + DASHBOARD

        signin_btn.click(sign_in, inputs=[email, password, sim, state], outputs=GATE)
        password.submit(sign_in, inputs=[email, password, sim, state], outputs=GATE)
        demo_btn.click(demo_access, inputs=[sim, state], outputs=GATE)
        logout_btn.click(logout, inputs=state,
                         outputs=[state, timer, login_view, app_view, login_msg, email, password] + DASHBOARD)

        timer.tick(tick, inputs=state, outputs=CONTROL, show_progress="hidden")
        start_btn.click(start, inputs=state, outputs=CONTROL)
        pause_btn.click(pause, inputs=state, outputs=CONTROL)
        reset_btn.click(reset, inputs=state, outputs=CONTROL)
        sim.change(toggle_simulation, inputs=[sim, state], outputs=CONTROL)
        video.change(on_video, inputs=[video, state], outputs=[state] + DASHBOARD)
        webcam.stream(on_webcam_frame, inputs=[webcam, state], outputs=None,
                      stream_every=0.1, show_progress="hidden")     # ~10 frames/s to the model
    return demo


# ----------------------------------------------------------------------------------
# Entry point (Gradio 6: theme and css are passed to launch())
# ----------------------------------------------------------------------------------
if __name__ == "__main__":
    build_app().launch(server_port=PORT, theme=THEME, css=CSS, inbrowser=False,
                       favicon_path=str(APP_ICON) if APP_ICON.exists() else None)
