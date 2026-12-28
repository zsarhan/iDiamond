"""
gradio_app.py: iDiamond 💎 (Eye-Tracking Focus & Color Estimation Studio), Gradio front end

Install (Python 3.13, run once in the project folder):
    pip install -r requirements.txt
    pip install "gradio>=5" plotly pillow matplotlib

Run:
    python gradio_app.py            -> opens http://127.0.0.1:7860

What is real and what is estimated
- REAL: face/iris landmarks (MediaPipe), the 12 eye features and the focus score come from
  the same code and model as the capstone (extract_features.py + outputs/final_model.joblib).
- ESTIMATED: a normal webcam cannot measure *where on the screen* someone looks. The gaze
  point, fixations, dwell times and "colour zones" are approximations from the iris position
  inside the eye (no screen calibration). Tab 2's "first-fixation capture" is a colour-contrast
  heuristic, not a measurement. The UI says so wherever these numbers appear.

Privacy: frames are processed in memory and never saved; only numbers are kept.

Hooks to replace with your own models later:
    process_gaze_frame()        one frame  -> overlay image + raw eye measurements
    update_fixations()          gaze point -> fixation / dwell bookkeeping
    calculate_focus_metrics()   10-s window -> 12 features + focus score + status
    estimate_fixation_capture() stimulus + AOIs -> predicted first-fixation shares
"""

import tempfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import gradio as gr
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image, ImageDraw, ImageFont

# Same feature code and model as the capstone (not re-implemented here)
from extract_features import FEATURES, DEFAULT_MODEL, compute_clip_features, create_landmarker, frame_measurements
from focus_model import FocusEnsemble  # noqa: F401  (class of the saved final model)

# ----------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parent
MODEL_FILE = PROJECT / "outputs" / "final_model.joblib"
FEATURES_CSV = PROJECT / "outputs" / "features.csv"
WINDOW_S = 10                 # one focus score per 10-second window (as in training)
STREAM_EVERY = 0.1            # seconds between webcam frames sent to the server (~10 fps)
FIX_RADIUS = 0.06             # gaze points closer than this (screen fraction) = same fixation
FIX_MIN_MS = 100              # shorter "fixations" are ignored
CANVAS = (1280, 720)          # size of the Tab 2 stimulus

# 60-30-10 palette
BASE_WHITE, BASE_SAGE = "#F8FAFC", "#EEF6F0"            # 60 % low-strain base
SLATE, TURQUOISE = "#3B6E8C", "#E0F2FE"                 # 30 % structure
AMBER, ORANGE = "#F59E0B", "#EA580C"                    # 10 % focal accents
AOI_COLORS = {"Yellow": "#FACC15", "Orange": "#FB923C", "Red": "#EF4444"}
STIMULUS_THEMES = {"Pale Green Reading Mode": "#EEF6F0", "Soft Gray Neutral": "#E5E7EB",
                   "Turquoise Deep Work": "#E0F2FE"}
AGE_GROUPS = ["Under 18", "18-24", "25-34", "35+"]
STATUS_COLORS = {"Optimal Focus": "#16A34A", "Visual Fatigue": AMBER, "Distracted": ORANGE,
                 "No face detected": "#64748B", "Calibrating": SLATE, "Idle": "#94A3B8"}

# ----------------------------------------------------------------------------------
# Shared resources (loaded once)
# ----------------------------------------------------------------------------------
MODEL = joblib.load(MODEL_FILE)                       # ensemble + threshold + feature order
LANDMARKER = create_landmarker(DEFAULT_MODEL, video_mode=False)   # IMAGE mode: frames are independent
LM_LOCK = threading.Lock()                            # MediaPipe landmarker is not thread-safe
IRIS_LEFT, IRIS_RIGHT = list(range(468, 473)), list(range(473, 478))   # iris landmark indices


def hex_rgb(h):
    # "#F59E0B" -> (245, 158, 11)
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# ==================================================================================
# Hook 1: one webcam frame -> overlay + measurements
# ==================================================================================
def process_gaze_frame(frame_rgb, luminance=100, contrast_boost=0, theme="Pale Green Reading Mode"):
    """Analyse one RGB frame. Returns (overlay_rgb, measurements or None, gaze_point or None).

    measurements: dict from extract_features.frame_measurements (ear, gaze_x, gaze_y, yaw, ...)
    gaze_point  : approximate (x, y) screen position in [0, 1], uncalibrated.
    Replace the body to plug in another eye tracker; keep the return format.
    """
    h, w = frame_rgb.shape[:2]
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
    with LM_LOCK:
        result = LANDMARKER.detect(image)
    m = frame_measurements(result, w, h)

    # Display adjustments only (they do not change the measurements)
    out = np.clip(frame_rgb.astype(np.float32) * (luminance / 100.0), 0, 255).astype(np.uint8)
    gaze = None
    if result.face_landmarks:
        pts = np.array([[p.x * w, p.y * h] for p in result.face_landmarks[0]])
        # AOI = the eye region: boost its contrast so it stands out
        eyes = pts[IRIS_LEFT + IRIS_RIGHT + [33, 133, 362, 263, 159, 145, 386, 374]]
        x0, y0 = (eyes.min(0) - [25, 20]).astype(int).clip(0)
        x1, y1 = (eyes.max(0) + [25, 20]).astype(int)
        x1, y1 = min(x1, w - 1), min(y1, h - 1)
        if contrast_boost > 0 and x1 > x0 and y1 > y0:
            roi = out[y0:y1, x0:x1].astype(np.float32)
            out[y0:y1, x0:x1] = np.clip((roi - roi.mean()) * (1 + contrast_boost / 50) + roi.mean(), 0, 255)
        cv2.rectangle(out, (x0, y0), (x1, y1), hex_rgb(AMBER), 2)
        # Irises (orange) and a gaze arrow from the face centre
        for idx in (IRIS_LEFT, IRIS_RIGHT):
            c = pts[idx].mean(0).astype(int)
            r = max(3, int(np.linalg.norm(pts[idx][1] - pts[idx][3]) / 2))
            cv2.circle(out, tuple(c), r, hex_rgb(ORANGE), 2)
        if m is not None and not np.isnan(m.get("gaze_x", np.nan)):
            # Iris position in the eye (about 0.3-0.7) -> rough screen position (mirrored for the user)
            gx = float(np.clip(1 - (m["gaze_x"] - 0.30) / 0.40, 0, 1))
            gy = float(np.clip((m.get("gaze_y", 0.5) - 0.15) / 0.70, 0, 1)) if not np.isnan(m.get("gaze_y", np.nan)) else 0.5
            gaze = (gx, gy)
            nose = pts[1].astype(int)
            tip = (int(nose[0] + (0.5 - gx) * -160), int(nose[1] + (gy - 0.5) * 160))
            cv2.arrowedLine(out, tuple(nose), tip, hex_rgb(AMBER), 3, tipLength=0.25)

    # Frame the video in the chosen stimulus colour
    pad = hex_rgb(STIMULUS_THEMES.get(theme, BASE_SAGE))
    out = cv2.copyMakeBorder(out, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=pad)
    return out, m, gaze


# ==================================================================================
# Hook 2: fixation bookkeeping (simple dispersion-based detector)
# ==================================================================================
def update_fixations(fix, gaze, t, aois):
    """Add one gaze sample at time t (s). Updates and returns the fixation dict.

    fix = {"cx", "cy", "start", "last", "n", "done": [(duration_ms, zone), ...]}
    """
    def close_current():
        dur = (fix["last"] - fix["start"]) * 1000
        if fix["n"] > 1 and dur >= FIX_MIN_MS:
            fix["done"].append((dur, zone_of((fix["cx"], fix["cy"]), aois)))

    if gaze is None:                                  # no face / no gaze -> end the fixation
        if fix.get("start") is not None:
            close_current()
        fix.update(start=None, n=0)
        return fix
    if fix.get("start") is None:
        fix.update(cx=gaze[0], cy=gaze[1], start=t, last=t, n=1)
    elif np.hypot(gaze[0] - fix["cx"], gaze[1] - fix["cy"]) <= FIX_RADIUS:
        n = fix["n"]                                   # same fixation: update the running centre
        fix.update(cx=(fix["cx"] * n + gaze[0]) / (n + 1), cy=(fix["cy"] * n + gaze[1]) / (n + 1),
                   last=t, n=n + 1)
    else:                                              # gaze jumped: close and start a new one
        close_current()
        fix.update(cx=gaze[0], cy=gaze[1], start=t, last=t, n=1)
    return fix


def zone_of(point, aois):
    # Name of the first AOI (Tab 2 layout, screen fractions) that contains the point
    for a in aois or []:
        if a["x"] <= point[0] <= a["x"] + a["w"] and a["y"] <= point[1] <= a["y"] + a["h"]:
            return f'{a["label"]} ({a["color"]})'
    return "Background"


# ==================================================================================
# Hook 3: one 10-s window -> features + focus score + cognitive-load status
# ==================================================================================
def calculate_focus_metrics(records):
    """records: list of {"t": seconds, **measurements} (or just {"t"} without a face)."""
    duration = records[-1]["t"] - records[0]["t"] if len(records) > 1 else WINDOW_S
    fps = max(len(records) / max(duration, 1e-6), 1.0)
    feats = compute_clip_features(records, fps, duration)
    if feats["face_missing"] >= 0.8:                   # face mostly gone -> no reliable score
        return {**feats, "focus_score": np.nan, "low_focus": None,
                "status": "No face detected" if feats["face_missing"] >= 1 else "Distracted"}
    risk = float(MODEL["pipeline"].predict_proba(pd.DataFrame([feats])[MODEL["features"]])[0, 1])
    low = risk >= MODEL["threshold"]
    if feats["perclos"] >= 0.25:                       # eyes closed a quarter of the time
        status = "Visual Fatigue"
    elif low or feats["on_screen"] < 0.6:
        status = "Distracted"
    else:
        status = "Optimal Focus"
    return {**feats, "focus_score": round(100 * (1 - risk), 1), "low_focus": bool(low), "status": status}


# ----------------------------------------------------------------------------------
# Small HTML helpers
# ----------------------------------------------------------------------------------
def badge_html(status, detail=""):
    c = STATUS_COLORS.get(status, SLATE)
    return (f'<div class="badge" style="border-color:{c}"><span class="dot" style="background:{c}"></span>'
            f'<b>{status}</b><span class="detail">{detail}</span></div>')


def gauge_html(score):
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return '<div class="gauge"><div class="gauge-label">Focus score: waiting for the first 10-s window…</div></div>'
    thr = 100 * (1 - MODEL["threshold"])
    color = ORANGE if score < thr else "#16A34A"
    return (f'<div class="gauge"><div class="gauge-label">Focus score <b style="color:{color}">{score:.0f}</b> / 100'
            f' <span class="muted">(low focus below {thr:.1f})</span></div>'
            f'<div class="gauge-track"><div class="gauge-fill" style="width:{score:.0f}%;background:{color}"></div>'
            f'<div class="gauge-thr" style="left:{thr:.1f}%"></div></div></div>')


def new_session(age_group="18-24"):
    # Fresh live-session state (one per browser tab)
    return {"id": uuid.uuid4().hex[:6], "age": age_group, "t0": None, "buffer": [], "window_start": 0.0,
            "fix": {"start": None, "n": 0, "done": []}, "last": None}


# ==================================================================================
# Tab 1 callbacks
# ==================================================================================
def on_stream(frame, luminance, contrast, theme, aois, sess, history):
    """Called for every webcam frame. Returns overlay, score, fixation ms, status, badge, gauge, states."""
    if frame is None:
        return gr.skip()
    now = time.monotonic()
    if sess["t0"] is None:
        sess["t0"] = now
    t = now - sess["t0"]
    overlay, m, gaze = process_gaze_frame(frame, luminance, contrast, theme)
    sess["buffer"].append({"t": t, **(m or {})})
    sess["fix"] = update_fixations(sess["fix"], gaze, t, aois)
    cur_fix_ms = (sess["fix"]["last"] - sess["fix"]["start"]) * 1000 if sess["fix"].get("start") is not None else 0

    # Every 10 s: score the window and log one row for the dashboard
    if t - sess["window_start"] >= WINDOW_S:
        r = calculate_focus_metrics(sess["buffer"])
        fixes = sess["fix"]["done"]
        zones = pd.Series([z for _, z in fixes]).value_counts() if fixes else pd.Series(dtype=int)
        history = history + [{
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Session": sess["id"],
            "Age Group": sess["age"], "Window Start (s)": round(sess["window_start"]),
            "Focus Score": r["focus_score"], "Fixation Count": len(fixes),
            "Avg Dwell Time (ms)": round(float(np.mean([d for d, _ in fixes])), 0) if fixes else 0.0,
            "Dominant Color Zone": zones.index[0] if len(zones) else "–",
            "Fatigue (PERCLOS %)": round(100 * r["perclos"], 1) if not np.isnan(r["perclos"]) else np.nan,
            "Status": r["status"],
            "_gaze": [(b["gaze_x"], b["gaze_y"]) for b in sess["buffer"]
                      if "gaze_x" in b and not np.isnan(b["gaze_x"]) and not np.isnan(b.get("gaze_y", np.nan))],
        }]
        sess.update(buffer=[], window_start=t, last=r)
        sess["fix"]["done"] = []

    last = sess["last"]
    if m is None:
        status, detail = "No face detected", "move into the camera view"
    elif last is None:
        status, detail = "Calibrating", f"first score in {max(0, WINDOW_S - t):.0f} s"
    else:
        status, detail = last["status"], f"session {sess['id']} · {len(history)} windows logged"
    score = None if last is None else last["focus_score"]
    return (overlay, score, round(cur_fix_ms), status, badge_html(status, detail), gauge_html(score), sess, history)


def on_still(image, luminance, contrast, theme):
    # Uploaded still photo: overlay and instant eye measurements only (a score needs 10 s of video)
    if image is None:
        return None, "Idle", badge_html("Idle", "upload a photo or start the webcam")
    overlay, m, _ = process_gaze_frame(image, luminance, contrast, theme)
    if m is None:
        return overlay, "No face detected", badge_html("No face detected", "no face in this photo")
    return overlay, "Still image", badge_html("Calibrating", f"eye openness (EAR) {m['ear']:.2f} · a score needs 10 s of video")


def on_start(age_group):
    # "Start Focus Session": reset the live session (history is kept for the dashboard)
    s = new_session(age_group)
    return s, badge_html("Calibrating", f"session {s['id']} started · press the webcam record button"), gauge_html(None)


# ==================================================================================
# Hook 4 + Tab 2: stimulus rendering and first-fixation estimate
# ==================================================================================
def render_stimulus(text, slide, theme, aois, pending=None):
    """Draw the stimulus (slide or text on the theme colour) with all AOI boxes."""
    bg = STIMULUS_THEMES.get(theme, BASE_SAGE)
    img = Image.new("RGB", CANVAS, bg)
    if slide is not None:
        s = Image.fromarray(slide).convert("RGB")
        s.thumbnail(CANVAS)
        img.paste(s, ((CANVAS[0] - s.width) // 2, (CANVAS[1] - s.height) // 2))
    elif text:
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("arial.ttf", 34)
        except OSError:
            font = ImageFont.load_default()
        lines, line = [], ""
        for word in text.split():                    # simple word wrap
            if len(line) + len(word) > 60:
                lines.append(line)
                line = word
            else:
                line = f"{line} {word}".strip()
        lines.append(line)
        for i, l in enumerate(lines[:16]):
            draw.text((70, 60 + i * 42), l, fill="#1F2937", font=font)
    overlay = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for a in (aois or []) + ([pending] if pending else []):
        box = [a["x"] * CANVAS[0], a["y"] * CANVAS[1], (a["x"] + a["w"]) * CANVAS[0], (a["y"] + a["h"]) * CANVAS[1]]
        rgb = hex_rgb(AOI_COLORS[a["color"]])
        d.rectangle(box, fill=rgb + (70,), outline=rgb + (255,), width=5 if a is not pending else 2)
        d.text((box[0] + 8, box[1] + 6), a["label"] + (" (preview)" if a is pending else ""), fill=(31, 41, 55, 255))
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def _rel_lum(rgb):
    # WCAG relative luminance of an sRGB colour (0-255)
    c = np.array(rgb, dtype=float) / 255
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def estimate_fixation_capture(stimulus, aois):
    """HEURISTIC estimate of where the first fixation lands (not a measurement).

    Salience of each AOI = colour contrast against its surroundings (WCAG ratio), colour
    saturation and size; shares are normalised against a fixed background baseline.
    Replace with a saliency model or real eye-tracking data later.
    """
    arr = np.asarray(stimulus).astype(float)
    W, H = CANVAS
    rows, scores = [], []
    for a in aois or []:
        x0, y0, x1, y1 = int(a["x"] * W), int(a["y"] * H), int((a["x"] + a["w"]) * W), int((a["y"] + a["h"]) * H)
        ring = arr[max(0, y0 - 40):min(H, y1 + 40), max(0, x0 - 40):min(W, x1 + 40)].reshape(-1, 3)
        surround = ring.mean(0) if len(ring) else arr.reshape(-1, 3).mean(0)
        col = np.array(hex_rgb(AOI_COLORS[a["color"]]))
        l1, l2 = sorted([_rel_lum(col), _rel_lum(surround)], reverse=True)
        contrast = (l1 + 0.05) / (l2 + 0.05)                     # 1 (none) .. 21 (black/white)
        sat = (col.max() - col.min()) / max(col.max(), 1)
        area = a["w"] * a["h"]
        s = 0.45 * min(contrast / 4.5, 1) + 0.35 * sat + 0.20 * min(np.sqrt(area) / 0.5, 1)
        scores.append(s)
        rows.append({"AOI": a["label"], "Color": a["color"], "Contrast ratio": round(contrast, 2)})
    base = 0.35                                                  # pull of the rest of the page
    weights = np.exp(3 * np.array(scores + [base]))
    shares = weights / weights.sum()
    for r, sh in zip(rows, shares[:-1]):
        r["Est. first-fixation share"] = f"{100 * sh:.0f}%"
    rows.append({"AOI": "Rest of the page", "Color": "–", "Contrast ratio": None,
                 "Est. first-fixation share": f"{100 * shares[-1]:.0f}%"})
    # Heat map: Gaussian blob per AOI, weighted by its share
    yy, xx = np.mgrid[0:H:4, 0:W:4]
    heat = np.zeros_like(xx, dtype=float)
    for a, sh in zip(aois or [], shares):
        cx, cy = (a["x"] + a["w"] / 2) * W, (a["y"] + a["h"] / 2) * H
        sx, sy = max(a["w"] * W / 2, 40), max(a["h"] * H / 2, 40)
        heat += sh * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    heat = cv2.resize(heat / heat.max() if heat.max() > 0 else heat, CANVAS)
    colored = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[:, :, ::-1]
    blend = (0.55 * arr + 0.45 * colored * heat[..., None] + 0.45 * arr * (1 - heat[..., None])).clip(0, 255)
    return Image.fromarray(blend.astype(np.uint8)), pd.DataFrame(rows)


def pending_aoi(label, color, x, y, w, h):
    # AOI currently being placed with the sliders (sliders are in %)
    return {"label": label or "AOI", "color": color, "x": x / 100, "y": y / 100, "w": w / 100, "h": h / 100}


def on_tab2_change(text, slide, theme, aois, label, color, x, y, w, h):
    # Live preview: every slider/text/theme change redraws the stimulus and the estimate
    pend = pending_aoi(label, color, x, y, w, h)
    preview = render_stimulus(text, slide, theme, aois, pend)
    heat, table = estimate_fixation_capture(render_stimulus(text, slide, theme, []), aois + [pend])
    return preview, heat, table


def on_add_aoi(text, slide, theme, aois, label, color, x, y, w, h):
    aois = aois + [pending_aoi(label or f"AOI {len(aois) + 1}", color, x, y, w, h)]
    preview, heat, table = on_tab2_change(text, slide, theme, aois, f"AOI {len(aois) + 1}", color, x, y, w, h)
    return aois, preview, heat, table, f"AOI {len(aois) + 1}"


def on_clear_aois(text, slide, theme, label, color, x, y, w, h):
    preview, heat, table = on_tab2_change(text, slide, theme, [], label, color, x, y, w, h)
    return [], preview, heat, table


def on_analyze(text, slide, theme, aois):
    # "Analyze Gaze": estimate for the saved AOIs only
    stim = render_stimulus(text, slide, theme, [])
    heat, table = estimate_fixation_capture(stim, aois)
    return render_stimulus(text, slide, theme, aois), heat, table


# ==================================================================================
# Tab 3: dashboard
# ==================================================================================
def filter_history(history, age, min_minutes):
    df = pd.DataFrame(history)
    if df.empty:
        return df
    if age != "All":
        df = df[df["Age Group"] == age]
    dur = df.groupby("Session")["Window Start (s)"].transform("max") + WINDOW_S
    return df[dur >= 60 * min_minutes]


def heatmap_fig(df, source):
    # Attention heat map of iris positions (where in the eye the iris sits)
    if source == "DAiSEE dataset (8,570 clips)" or df.empty:
        d = pd.read_csv(FEATURES_CSV, usecols=["gaze_x_mean", "gaze_y_mean"]).dropna()
        x, y, title = d["gaze_x_mean"], d["gaze_y_mean"], "DAiSEE reference: mean iris position per clip"
        if source != "DAiSEE dataset (8,570 clips)":
            title += " (no session data yet)"
    else:
        pts = [p for g in df["_gaze"] for p in g]
        x, y = [p[0] for p in pts], [p[1] for p in pts]
        title = f"My sessions: iris position in every analysed frame ({len(pts):,} frames)"
    fig = go.Figure(go.Histogram2d(x=x, y=y, nbinsx=40, nbinsy=30, colorscale="YlOrRd",
                                   xbins=dict(start=0.2, end=0.8), ybins=dict(start=0, end=1)))
    fig.update_layout(title=title, xaxis_title="horizontal iris position (0 = one eye corner, 1 = the other)",
                      yaxis_title="vertical iris position", yaxis_autorange="reversed",
                      paper_bgcolor=BASE_WHITE, plot_bgcolor=BASE_SAGE, height=420, margin=dict(t=60))
    return fig


def timeseries_fig(df):
    fig = go.Figure()
    if df.empty:
        fig.add_annotation(text="No windows logged yet: run a live session in Tab 1", showarrow=False)
    for sid, g in df.groupby("Session"):
        fig.add_trace(go.Scatter(x=g["Window Start (s)"], y=g["Focus Score"], mode="lines+markers",
                                 name=f"Focus · {sid}", line=dict(color=SLATE, width=3)))
        fig.add_trace(go.Scatter(x=g["Window Start (s)"], y=g["Fatigue (PERCLOS %)"], mode="lines+markers",
                                 name=f"Fatigue · {sid}", line=dict(color=ORANGE, width=2, dash="dot")))
    fig.add_hline(y=100 * (1 - MODEL["threshold"]), line_dash="dash", line_color=AMBER,
                  annotation_text="low-focus threshold")
    fig.update_layout(title="Focus vs. fatigue over time", xaxis_title="time in session (s)",
                      yaxis_title="score (0-100)", yaxis_range=[0, 100], paper_bgcolor=BASE_WHITE,
                      plot_bgcolor=BASE_SAGE, height=420, margin=dict(t=60))
    return fig


def on_refresh(history, age, min_minutes, source):
    df = filter_history(history, age, min_minutes)
    table = df.drop(columns=["_gaze"]) if not df.empty else pd.DataFrame(
        columns=["Timestamp", "Session", "Age Group", "Focus Score", "Fixation Count",
                 "Avg Dwell Time (ms)", "Dominant Color Zone", "Fatigue (PERCLOS %)", "Status"])
    path = Path(tempfile.gettempdir()) / f"idiamond_report_{datetime.now():%Y%m%d_%H%M%S}.csv"
    table.to_csv(path, index=False)                   # numbers only, never images
    return heatmap_fig(df, source), timeseries_fig(df), table, gr.DownloadButton(value=str(path))


# ==================================================================================
# Theme and CSS (60-30-10)
# ==================================================================================
THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(c50="#FFFBEB", c100="#FEF3C7", c200="#FDE68A", c300="#FCD34D", c400="#FBBF24",
                                c500=AMBER, c600="#D97706", c700="#B45309", c800="#92400E", c900="#78350F",
                                c950="#451A03"),
    secondary_hue="sky", neutral_hue="slate", radius_size="lg",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
).set(
    body_background_fill=BASE_WHITE,                  # 60 %
    background_fill_primary=BASE_WHITE,
    background_fill_secondary=BASE_SAGE,
    block_background_fill=BASE_SAGE,
    block_border_color="#D7E7DC",
    block_label_background_fill=TURQUOISE,            # 30 %
    block_label_text_color=SLATE,
    block_title_text_color=SLATE,
    button_primary_background_fill=AMBER,             # 10 %
    button_primary_background_fill_hover=ORANGE,
    button_primary_text_color="#FFFFFF",
    button_secondary_background_fill=TURQUOISE,
    button_secondary_text_color=SLATE,
    slider_color=SLATE,
)

CSS = f"""
.gradio-container {{max-width: 1400px !important;}}
#header {{background: linear-gradient(120deg, {SLATE}, #4F8AA8); border-radius: 18px; padding: 22px 28px; color: white;}}
#header h1 {{margin: 0; font-size: 2.2rem; color: white;}}
#header p {{margin: 4px 0 0; color: {TURQUOISE}; font-size: 1.05rem;}}
.tab-nav button.selected, button[role="tab"][aria-selected="true"] {{color: {SLATE} !important; border-color: {SLATE} !important;
    background: {TURQUOISE} !important; font-weight: 700;}}
.badge {{display: inline-flex; gap: 10px; align-items: center; padding: 8px 16px; border: 2px solid; border-radius: 999px;
    background: white; font-size: 1.05rem;}}
.badge .dot {{width: 12px; height: 12px; border-radius: 50%; animation: pulse 1.6s infinite;}}
.badge .detail {{color: #64748B; font-size: .9rem;}}
@keyframes pulse {{0% {{opacity: 1}} 50% {{opacity: .35}} 100% {{opacity: 1}}}}
.gauge {{background: white; border-radius: 14px; padding: 14px 18px; border: 1px solid #D7E7DC;}}
.gauge-label {{font-size: 1.15rem; color: #1F2937; margin-bottom: 8px;}}
.gauge-label b {{font-size: 2.4rem;}}
.gauge-track {{position: relative; height: 16px; background: {TURQUOISE}; border-radius: 999px; overflow: hidden;}}
.gauge-fill {{height: 100%; border-radius: 999px; transition: width .6s;}}
.gauge-thr {{position: absolute; top: 0; bottom: 0; width: 3px; background: {ORANGE};}}
.muted {{color: #64748B; font-size: .85rem;}}
.note {{background: {TURQUOISE}; border-left: 4px solid {SLATE}; padding: 10px 14px; border-radius: 8px;}}
"""

# ==================================================================================
# Layout
# ==================================================================================
with gr.Blocks(title="iDiamond 💎 Focus Studio") as demo:
    sess = gr.State(new_session())        # live session (per browser tab)
    history = gr.State([])                # all logged 10-s windows (for the dashboard)
    aois = gr.State([])                   # AOIs placed in Tab 2 (also used for colour zones in Tab 1)

    with gr.Row(equal_height=True):
        gr.HTML('<div id="header"><h1>iDiamond 💎</h1><p>Crystal-clear frontend design engineered for '
                'precision focus &amp; eye-tracking analytics</p></div>', scale=4)
        badge = gr.HTML(badge_html("Idle", "start a session to begin"), scale=2)

    with gr.Tabs():
        # ---------------------------------------------------------------- Tab 1
        with gr.Tab("👁️ Live Focus & Webcam Gaze"):
            with gr.Row():
                with gr.Column(scale=1):
                    # Gradio streams only from a webcam-only image box, so uploads get their own box
                    cam = gr.Image(sources=["webcam"], streaming=True, type="numpy",
                                   label="Student webcam (frames are analysed in memory, never saved)")
                    photo = gr.Image(sources=["upload"], type="numpy", height=160,
                                     label="…or upload a photo (instant eye check, no score)")
                    with gr.Row():
                        age = gr.Dropdown(AGE_GROUPS, value="18-24", label="Age group (for the dashboard)")
                        start_btn = gr.Button("▶ Start Focus Session", variant="primary")
                    lum = gr.Slider(50, 100, value=100, step=1, label="Luminance control (%)")
                    boost = gr.Slider(0, 100, value=20, step=5, label="AOI contrast boost (eye region)")
                    theme = gr.Dropdown(list(STIMULUS_THEMES), value="Pale Green Reading Mode",
                                        label="Stimulus background theme")
                with gr.Column(scale=1):
                    overlay = gr.Image(label="Processed gaze overlay (amber = eye AOI, orange = irises, arrow = gaze)",
                                       interactive=False)
                    gauge = gr.HTML(gauge_html(None))
                    with gr.Row():
                        score = gr.Number(label="Focus score (0-100, last 10-s window)", precision=0)
                        fix_ms = gr.Number(label="Current fixation duration (ms, estimated)", precision=0)
                        status = gr.Textbox(label="Cognitive load status", value="Idle", interactive=False)
                    gr.Markdown(
                        '<div class="note">The <b>focus score</b> comes from the capstone model (12 eye features per '
                        '10 s). <b>Fixations and gaze direction are estimates</b>: a normal webcam is not calibrated '
                        'to the screen. Status rules: eyes closed ≥ 25 % of the time → <i>Visual Fatigue</i>; low '
                        'focus score or facing away → <i>Distracted</i>; otherwise <i>Optimal Focus</i>.</div>')

        # ---------------------------------------------------------------- Tab 2
        with gr.Tab("🎨 Color & AOI Stimulus Tester"):
            with gr.Row():
                with gr.Column(scale=1):
                    study_text = gr.Textbox(lines=5, label="Study text",
                                            value="Photosynthesis converts light energy into chemical energy. "
                                                  "Key terms: chlorophyll, glucose, oxygen. Remember: light "
                                                  "reactions happen in the thylakoid membranes.")
                    slide = gr.Image(sources=["upload"], type="numpy", label="…or upload an educational slide")
                    theme2 = gr.Dropdown(list(STIMULUS_THEMES), value="Pale Green Reading Mode",
                                         label="Background theme")
                    with gr.Group():
                        aoi_label = gr.Textbox(value="AOI 1", label="AOI label")
                        aoi_color = gr.Radio(list(AOI_COLORS), value="Yellow", label="AOI highlight colour")
                        with gr.Row():
                            ax = gr.Slider(0, 95, value=5, step=1, label="x (%)")
                            ay = gr.Slider(0, 95, value=10, step=1, label="y (%)")
                        with gr.Row():
                            aw = gr.Slider(5, 100, value=40, step=1, label="width (%)")
                            ah = gr.Slider(5, 100, value=15, step=1, label="height (%)")
                    with gr.Row():
                        add_btn = gr.Button("➕ Add AOI")
                        clear_btn = gr.Button("🗑 Clear AOIs")
                        analyze_btn = gr.Button("🔍 Analyze Gaze", variant="primary")
                with gr.Column(scale=2):
                    preview = gr.Image(label="Stimulus preview (dashed = AOI being placed)", interactive=False)
                    heat = gr.Image(label="Estimated first-fixation map (heuristic)", interactive=False)
                    capture = gr.Dataframe(label="Estimated initial fixation capture", interactive=False)
                    gr.Markdown('<div class="note">This estimate is a <b>colour-contrast heuristic</b> (WCAG '
                                'contrast, saturation and size of each AOI), not a measurement. Use it to compare '
                                'designs, then check them with real eye-tracking.</div>')

        # ---------------------------------------------------------------- Tab 3
        with gr.Tab("📊 Student Focus Analytics"):
            with gr.Row():
                f_age = gr.Dropdown(["All"] + AGE_GROUPS, value="All", label="Age group")
                f_min = gr.Slider(0, 30, value=0, step=1, label="Minimum session duration (minutes)")
                f_src = gr.Radio(["My sessions", "DAiSEE dataset (8,570 clips)"], value="My sessions",
                                 label="Heat-map source")
                refresh_btn = gr.Button("🔄 Refresh dashboard", variant="primary")
            with gr.Row():
                heat_plot = gr.Plot(label="Attention heat map")
                ts_plot = gr.Plot(label="Focus vs. fatigue")
            log = gr.Dataframe(label="Session metrics (one row per 10-s window)", interactive=False)
            download = gr.DownloadButton("⬇ Export report (CSV)", value=None)

    # ------------------------------------------------------------------ events
    start_btn.click(on_start, [age], [sess, badge, gauge])
    cam.stream(on_stream, [cam, lum, boost, theme, aois, sess, history],
               [overlay, score, fix_ms, status, badge, gauge, sess, history],
               stream_every=STREAM_EVERY, time_limit=None, concurrency_limit=4, show_progress="hidden")
    photo.change(on_still, [photo, lum, boost, theme], [overlay, status, badge])
    for c in (lum, boost, theme):                      # re-render the uploaded photo when a control changes
        c.change(on_still, [photo, lum, boost, theme], [overlay, status, badge], show_progress="hidden")

    t2_inputs = [study_text, slide, theme2, aois, aoi_label, aoi_color, ax, ay, aw, ah]
    for c in (study_text, slide, theme2, aoi_label, aoi_color, ax, ay, aw, ah):
        c.change(on_tab2_change, t2_inputs, [preview, heat, capture], show_progress="hidden")
    add_btn.click(on_add_aoi, t2_inputs, [aois, preview, heat, capture, aoi_label])
    clear_btn.click(on_clear_aois, [study_text, slide, theme2, aoi_label, aoi_color, ax, ay, aw, ah],
                    [aois, preview, heat, capture])
    analyze_btn.click(on_analyze, [study_text, slide, theme2, aois], [preview, heat, capture])

    dash_inputs = [history, f_age, f_min, f_src]
    refresh_btn.click(on_refresh, dash_inputs, [heat_plot, ts_plot, log, download])
    for c in (f_age, f_min, f_src):
        c.change(on_refresh, dash_inputs, [heat_plot, ts_plot, log, download])

    # Initial content when the page opens
    demo.load(on_tab2_change, t2_inputs, [preview, heat, capture])
    demo.load(on_refresh, dash_inputs, [heat_plot, ts_plot, log, download])


if __name__ == "__main__":
    demo.queue().launch(theme=THEME, css=CSS, inbrowser=True)
