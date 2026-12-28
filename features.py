"""
features.py: per-frame eye / head measurements and 10-second window features (model v2).

Pipeline
    video frame -> quality check (+ low-light enhancement) -> MediaPipe FaceLandmarker
    (478 landmarks incl. iris, blendshapes, 3-D head matrix) -> one numeric record per frame
    -> window_features(): ~20 features per 10-s window, computed from TIMESTAMPS
       (not frame counts), so 8 fps and 30 fps webcams give comparable values.

Personal references (open-eye EAR, the user's "on-screen" zone, the fixation velocity
threshold) come from calibration.py; without them, population defaults are used.

Only numbers are kept: frames are processed in memory and never saved.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# Silence MediaPipe / TensorFlow Lite start-up logs
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_DIR / "outputs" / "models" / "face_landmarker.task"

# ----------------------------------------------------------------------------------
# Landmark indices (MediaPipe 478-point face mesh with iris refinement)
# "R" = subject's right eye (left side of the image), "L" = subject's left eye.
# Corner pairs are ordered image-left -> image-right.
# ----------------------------------------------------------------------------------
R_EYE_EAR = [33, 160, 158, 133, 153, 144]   # p1..p6 for the EAR formula
L_EYE_EAR = [362, 385, 387, 263, 373, 380]
R_CORNERS, L_CORNERS = (33, 133), (362, 263)
R_IRIS, L_IRIS = 468, 473                   # iris centres
NOSE_TIP = 1

# ----------------------------------------------------------------------------------
# Thresholds (all documented in MODEL_REPORT.md)
# ----------------------------------------------------------------------------------
DARK_FRAME = 80          # mean grey level below which the frame is enhanced (CLAHE)
FACE_DARK, FACE_BRIGHT = 30, 235   # usable face brightness range (grey level of the face box)
MIN_SHARPNESS = 6.0      # Laplacian variance of the face box (resized to 128 px); lower = blurred
MIN_IOD_PX = 22          # inter-ocular distance in pixels; lower = face too far / too small
MIN_IN_FRAME = 0.97      # share of landmarks inside the image; lower = face partly out of view
MAX_YAW = 45.0           # beyond this the far eye is hidden and eye landmarks are unreliable
CLOSED_EAR = 0.25        # EAR of a fully closed eye, as a share of the open-eye EAR (DAiSEE: ~1st percentile)
BLINK_OPENNESS = 0.5     # eye counted as closed (blink) below 50 % openness
P80_OPENNESS = 0.2       # PERCLOS: eye more than 80 % closed = openness below 20 %
BLINK_MAX_S = 0.5        # closures longer than this are not blinks ...
LONG_CLOSURE_S = 1.0     # ... and from 1 s on they count as long closures (drowsiness)
MIN_FIXATION_S = 0.15    # shortest fixation
GAZE_U_VALID = (-0.25, 1.25)   # possible iris position along the eye axis
GAZE_V_VALID = (-0.45, 0.45)   # possible iris offset across the eye axis (eye widths)


# ----------------------------------------------------------------------------------
# Personal references (filled by calibration.py; population defaults otherwise)
# ----------------------------------------------------------------------------------
@dataclass
class Reference:
    """What "normal" looks like for one user + camera position.

    ear_open   : open-eye EAR (None -> 90th percentile of the window itself)
    centre     : typical yaw, pitch (deg) and gaze gx, gy while watching the screen
    half_width : how far each of these may deviate and still count as "on screen"
    vel_thr    : gaze velocity (eye widths / s) above which a movement is a saccade
    """
    ear_open: float | None = None
    centre: dict = field(default_factory=lambda: {"yaw": 0.0, "pitch": 0.0, "gx": 0.5, "gy": -0.06})
    half_width: dict = field(default_factory=lambda: {"yaw": 25.0, "pitch": 20.0, "gx": 0.18, "gy": 0.12})
    vel_thr: float = 0.45     # ~10 deg in one 15-fps frame; personal value set by calibration


# ----------------------------------------------------------------------------------
# MediaPipe set-up
# ----------------------------------------------------------------------------------
def create_landmarker(model_path: str | Path = DEFAULT_MODEL, video_mode: bool = True):
    """FaceLandmarker with iris landmarks, blendshapes and the 3-D head matrix (one face)."""
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,     # landmark confidence gate
        min_tracking_confidence=0.5,
        output_face_blendshapes=True,         # learned eye-closure / gaze scores
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


# ----------------------------------------------------------------------------------
# Per-frame helpers
# ----------------------------------------------------------------------------------
def enhance_if_dark(frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Brighten dark frames with CLAHE on the lightness channel. Returns (frame, mean grey)."""
    grey = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    level = float(grey.mean())
    if level >= DARK_FRAME:
        return frame_bgr, level
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), level


def _ear(pts, idx):
    # Eye Aspect Ratio = (|p2-p6| + |p3-p5|) / (2 |p1-p4|)
    p1, p2, p3, p4, p5, p6 = (pts[i] for i in idx)
    w = np.linalg.norm(p1 - p4)
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2 * w)) if w > 1e-6 else np.nan


def _iris_uv(pts, iris, c1, c2):
    """Iris position in the eye's own frame: u along the corner axis (0..1), v across it.

    v is in eye widths (positive = below the axis). Both are rotation invariant, so a
    tilted head (roll) does not look like a gaze change.
    """
    a, b, p = pts[c1], pts[c2], pts[iris]
    d = b - a
    n2 = float(d @ d)
    if n2 < 1e-6:
        return np.nan, np.nan, 0.0
    u = float((p - a) @ d) / n2
    v = float(d[0] * (p - a)[1] - d[1] * (p - a)[0]) / n2
    ok = GAZE_U_VALID[0] <= u <= GAZE_U_VALID[1] and GAZE_V_VALID[0] <= v <= GAZE_V_VALID[1]
    return (u, v, np.sqrt(n2)) if ok else (np.nan, np.nan, 0.0)


def _head_angles(matrix):
    """Yaw, pitch, roll (degrees) from MediaPipe's 4x4 facial transformation matrix."""
    r = np.asarray(matrix)[:3, :3]
    pitch = np.degrees(np.arctan2(r[2, 1], r[2, 2]))
    yaw = np.degrees(np.arctan2(-r[2, 0], np.hypot(r[2, 1], r[2, 2])))
    roll = np.degrees(np.arctan2(r[1, 0], r[0, 0]))
    return float(yaw), float(pitch), float(roll)


def frame_record(result, frame_bgr: np.ndarray, level: float, enhanced: bool) -> dict:
    """One numeric record per frame (no image data). face=0 when no face was found."""
    h, w = frame_bgr.shape[:2]
    rec = {"face": 0.0, "light": level, "enhanced": float(enhanced)}
    if not result.face_landmarks:
        return rec
    lm = result.face_landmarks[0]
    pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float64)

    # --- quality of this frame ---------------------------------------------------
    inside = float(np.mean((pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)))
    x0, y0 = np.clip(pts.min(0).astype(int), 0, [w - 1, h - 1])
    x1, y1 = np.clip(pts.max(0).astype(int), 1, [w, h])
    box = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) if (x1 > x0 + 4 and y1 > y0 + 4) else None
    if box is not None:
        small = cv2.resize(box, (128, max(8, int(128 * box.shape[0] / box.shape[1]))))
        face_light, sharp = float(box.mean()), float(cv2.Laplacian(small, cv2.CV_64F).var())
    else:
        face_light, sharp = np.nan, 0.0
    iod = float(np.linalg.norm(pts[R_CORNERS[0]] - pts[L_CORNERS[1]]))

    # --- head pose -----------------------------------------------------------------
    yaw = pitch = roll = np.nan
    if result.facial_transformation_matrixes:
        yaw, pitch, roll = _head_angles(result.facial_transformation_matrixes[0])

    # --- eyes: openness and gaze (per eye, combined weighted by visible eye width) -----
    ear_r, ear_l = _ear(pts, R_EYE_EAR), _ear(pts, L_EYE_EAR)
    ur, vr, wr = _iris_uv(pts, R_IRIS, *R_CORNERS)
    ul, vl, wl = _iris_uv(pts, L_IRIS, *L_CORNERS)
    wsum = wr + wl
    gx = (np.nan_to_num(ur) * wr + np.nan_to_num(ul) * wl) / wsum if wsum > 0 else np.nan
    gy = (np.nan_to_num(vr) * wr + np.nan_to_num(vl) * wl) / wsum if wsum > 0 else np.nan
    ear = np.nanmean([ear_r, ear_l]) if np.isfinite([ear_r, ear_l]).any() else np.nan

    # --- blendshapes: learned eye closure and gaze direction (robust to glasses) -------
    bs = {}
    if result.face_blendshapes:
        bs = {c.category_name: c.score for c in result.face_blendshapes[0]}
    blink_bs = np.mean([bs.get("eyeBlinkLeft", np.nan), bs.get("eyeBlinkRight", np.nan)])
    look_down = np.mean([bs.get("eyeLookDownLeft", np.nan), bs.get("eyeLookDownRight", np.nan)])
    look_up = np.mean([bs.get("eyeLookUpLeft", np.nan), bs.get("eyeLookUpRight", np.nan)])

    quality_ok = (inside >= MIN_IN_FRAME and iod >= MIN_IOD_PX and sharp >= MIN_SHARPNESS
                  and FACE_DARK <= face_light <= FACE_BRIGHT
                  and (np.isnan(yaw) or abs(yaw) <= MAX_YAW))
    rec.update(face=1.0, quality=float(quality_ok), in_frame=inside, face_light=face_light, sharp=sharp,
               iod=iod, yaw=yaw, pitch=pitch, roll=roll, ear=ear, ear_r=ear_r, ear_l=ear_l,
               gx=gx, gy=gy, blink_bs=blink_bs, look_v=look_up - look_down,
               nose_x=pts[NOSE_TIP, 0], nose_y=pts[NOSE_TIP, 1])
    return rec


def process_frame(landmarker, frame_bgr: np.ndarray, timestamp_ms: int, video_mode: bool = True) -> dict:
    """Enhance (if dark) -> landmarks -> record. timestamp_ms must increase in VIDEO mode."""
    import mediapipe as mp

    img, level = enhance_if_dark(frame_bgr)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(image, int(timestamp_ms)) if video_mode else landmarker.detect(image)
    return frame_record(result, img, level, img is not frame_bgr)


def video_frame_records(video_path, landmarker=None, target_fps: float | None = 15.0,
                        model_path=DEFAULT_MODEL, progress=None, transform=None):
    """Read a video, sample ~target_fps and return (records, info).

    Each record = {"t": seconds, **frame_record}. transform(frame) is an optional
    function used by the robustness tests (e.g. darken / blur / crop the frame).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    native = native if np.isfinite(native) and native > 1 else 30.0
    step = 1 if not target_fps or target_fps >= native else max(1, int(round(native / target_fps)))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    own = landmarker is None
    if own:
        landmarker = create_landmarker(model_path, video_mode=True)
    records, idx = [], 0
    try:
        while cap.grab():
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                if transform is not None:
                    frame = transform(frame)
                t = idx / native                          # timestamp of this frame (s)
                records.append({"t": t, **process_frame(landmarker, frame, int(t * 1000))})
                if progress is not None and total and len(records) % 15 == 0:
                    progress(min(idx / total, 1.0))
            idx += 1
    finally:
        cap.release()
        if own:
            landmarker.close()
    return records, {"native_fps": native, "analysed_fps": native / step,
                     "duration_s": idx / native, "n_frames": idx}


# ----------------------------------------------------------------------------------
# Windows
# ----------------------------------------------------------------------------------
def split_windows(records, window_s=10.0, min_s=5.0, t0=0.0):
    """Cut time-stamped records into consecutive windows -> list of (start_s, records)."""
    if not records:
        return []
    out, start, end = [], t0, records[-1]["t"]
    while start <= end:
        w = [r for r in records if start <= r["t"] < start + window_s]
        if w and (w[-1]["t"] - w[0]["t"]) >= min_s - 0.5:
            out.append((start, w))
        start += window_s
    return out


WINDOW_FEATURES = [
    # attention direction
    "on_screen", "look_down", "head_off", "gaze_disp", "gaze_x_std", "gaze_y_std",
    # eye-movement structure
    "fix_rate", "fix_dur", "sacc_rate",
    # eye closure / fatigue
    "blink_rate", "perclos", "long_closures", "openness", "blink_bs",
    # head
    "head_move", "yaw_std", "pitch_std", "roll_std",
    # presence and quality
    "face_missing", "bad_quality",
]


def _runs(mask):
    """Start/end indices of consecutive True runs."""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def window_features(records, ref: Reference | None = None) -> dict:
    """Aggregate one window of time-stamped records into WINDOW_FEATURES.

    All fractions are time-weighted and all rates use the real elapsed time, so the
    features do not depend on the frame rate.
    """
    ref = ref or Reference()
    out = {f: np.nan for f in WINDOW_FEATURES}
    if not records:
        return out
    df = pd.DataFrame(records)
    for c in ("face", "quality", "ear", "gx", "gy", "yaw", "pitch", "roll", "blink_bs", "nose_x", "nose_y", "iod"):
        if c not in df:
            df[c] = np.nan
    t = df["t"].to_numpy(float)
    gaps = np.diff(t)
    med = float(np.median(gaps)) if len(gaps) else 1 / 15
    dt = np.r_[np.minimum(gaps, 3 * med), med]          # time each sample stands for (s)
    dur = float(dt.sum())
    face = df["face"].fillna(0).to_numpy(bool)
    good = face & (df["quality"].fillna(0).to_numpy(bool))
    out["face_missing"] = float(dt[~face].sum() / dur)
    out["bad_quality"] = float(dt[face & ~good].sum() / max(dt[face].sum(), 1e-9)) if face.any() else np.nan
    if good.sum() < 3:
        return out                                        # too little usable data: only presence features

    w = dt[good]
    ear = df["ear"].to_numpy(float)[good]
    gx, gy = df["gx"].to_numpy(float)[good], df["gy"].to_numpy(float)[good]
    yaw, pitch, roll = (df[c].to_numpy(float)[good] for c in ("yaw", "pitch", "roll"))
    tg = t[good]

    # --- eye openness relative to this person's open eye ---------------------------------
    ear_open = ref.ear_open or np.nanpercentile(ear, 90)
    openness = np.clip((ear / ear_open - CLOSED_EAR) / (1 - CLOSED_EAR), 0, 1.2)
    closed = openness < BLINK_OPENNESS
    out["openness"] = float(np.nansum(openness * w) / w[np.isfinite(openness)].sum())
    out["perclos"] = float(w[openness < P80_OPENNESS].sum() / w.sum())
    out["blink_bs"] = float(np.nanmean(df["blink_bs"].to_numpy(float)[good]))
    s, e = _runs(closed)
    durs = np.array([tg[j - 1] - tg[i] + med for i, j in zip(s, e)])
    out["blink_rate"] = float((durs <= BLINK_MAX_S).sum() / dur * 60)
    out["long_closures"] = float((durs >= LONG_CLOSURE_S).sum() / dur * 60)

    # --- attention zone (personal centre +- half width) ------------------------------------
    c, hw = ref.centre, ref.half_width
    head_in = (np.abs(yaw - c["yaw"]) <= hw["yaw"]) & (np.abs(pitch - c["pitch"]) <= hw["pitch"])
    gaze_in = (np.abs(gx - c["gx"]) <= hw["gx"]) & (np.abs(gy - c["gy"]) <= hw["gy"])
    gaze_unknown = closed | ~np.isfinite(gx)
    on = head_in & (gaze_in | gaze_unknown)               # during a blink judge by head pose only
    out["on_screen"] = float(w[on].sum() / w.sum())
    down = ((gy - c["gy"]) > hw["gy"]) | ((pitch - c["pitch"]) > hw["pitch"])
    out["look_down"] = float(w[down & ~closed].sum() / w.sum())
    out["head_off"] = float(np.nanmean(np.hypot(yaw - c["yaw"], pitch - c["pitch"])))

    # --- gaze dispersion, fixations and saccades (open-eye frames only) ----------------------
    o = ~closed & np.isfinite(gx) & np.isfinite(gy)
    if o.sum() >= 3:
        out["gaze_x_std"], out["gaze_y_std"] = float(np.std(gx[o])), float(np.std(gy[o]))
        out["gaze_disp"] = float(np.hypot(out["gaze_x_std"], out["gaze_y_std"]))
        # velocity between consecutive open-eye samples (eye widths / s)
        idx = np.flatnonzero(o)
        step_t = np.diff(tg[idx])
        v = np.hypot(np.diff(gx[idx]), np.diff(gy[idx])) / np.maximum(step_t, 1e-3)
        contiguous = step_t <= 2.5 * med                   # do not bridge blinks / lost frames
        sacc = (v > ref.vel_thr) & contiguous
        out["sacc_rate"] = float(len(_runs(sacc)[0]) / dur)
        slow = (v <= ref.vel_thr) & contiguous
        fs, fe = _runs(slow)
        fd = np.array([tg[idx[j]] - tg[idx[i]] for i, j in zip(fs, fe)])
        fd = fd[fd >= MIN_FIXATION_S]
        out["fix_rate"] = float(len(fd) / dur)
        out["fix_dur"] = float(fd.mean()) if len(fd) else 0.0

    # --- head movement (scale free: inter-ocular distances per second) ------------------------
    nose = df.loc[good, ["nose_x", "nose_y"]].to_numpy(float)
    iod = np.nanmedian(df["iod"].to_numpy(float)[good])
    if len(nose) > 1 and iod > 0:
        st = np.diff(tg)
        keep = st <= 2.5 * med
        mv = np.linalg.norm(np.diff(nose, axis=0), axis=1)[keep]
        out["head_move"] = float(mv.sum() / iod / max(st[keep].sum(), 1e-3)) if keep.any() else 0.0
    out["yaw_std"], out["pitch_std"], out["roll_std"] = (float(np.nanstd(a)) for a in (yaw, pitch, roll))
    return out
