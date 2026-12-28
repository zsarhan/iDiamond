"""
calibration.py: personal baseline from the first 60 s of a session (model v2).

During calibration the user simply watches the lesson. From those frames we learn:
  * the user's open-eye EAR (eye shape, glasses and camera angle change it),
  * the user's own "on-screen" zone: typical head yaw / pitch and gaze position,
    +- a tolerance from how much they vary while watching,
  * a personal saccade velocity threshold (landmark noise differs per webcam),
  * the median and spread (MAD) of every window feature -> later windows become z-scores
    ("how different is this from YOUR normal?").

If calibration is poor (face hidden, too dark, too few usable frames) the session falls
back to the population baseline (DAiSEE) and a warning message is produced.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from features import WINDOW_FEATURES, Reference, split_windows, window_features

# Tolerance of the personal zone: K x robust spread, kept between a minimum and maximum
ZONE_K = 3.0
ZONE_MIN = {"yaw": 10.0, "pitch": 8.0, "gx": 0.07, "gy": 0.045}
ZONE_MAX = {"yaw": 30.0, "pitch": 25.0, "gx": 0.20, "gy": 0.14}
SHRINK_N0 = 4            # personal std is shrunk towards the population std (6 windows are few)
MIN_USABLE_S = 30.0      # need >= 30 s of good-quality face frames ...
MIN_FACE_SHARE = 0.70    # ... the face visible >= 70 % of the time ...
MIN_WINDOWS = 3          # ... and >= 3 calibration windows
SIDE_CAMERA_DEG = 20.0   # typical head yaw beyond this -> camera is off to the side
DARK_LEVEL = 50.0        # median frame brightness below this -> "low light" warning


@dataclass
class Baseline:
    """Personal (or population) normal: references for the features + feature mean / std."""
    ref: Reference
    mean: dict
    std: dict
    source: str = "population"            # "personal" or "population"
    valid: bool = True
    messages: list = field(default_factory=list)
    usable_s: float = 0.0
    n_windows: int = 0


def _robust_spread(x):
    # 1.4826 x median absolute deviation = standard deviation for normal data, robust to outliers
    x = x[np.isfinite(x)]
    return 1.4826 * float(np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def build_reference(records, population_ref: Reference) -> Reference:
    """Personal EAR / zone / velocity references from calibration frame records."""
    good = [r for r in records if r.get("face") and r.get("quality") and np.isfinite(r.get("ear", np.nan))]
    if len(good) < 20:
        return population_ref
    arr = {k: np.array([r.get(k, np.nan) for r in good], float) for k in ("ear", "yaw", "pitch", "gx", "gy", "t")}
    ear_open = float(np.nanpercentile(arr["ear"], 90))
    is_open = arr["ear"] >= 0.625 * ear_open            # openness >= 0.5 (same rule as blinks)
    centre, half = {}, {}
    for k in ("yaw", "pitch", "gx", "gy"):
        x = arr[k][is_open]
        if np.isfinite(x).sum() < 10:
            centre[k], half[k] = population_ref.centre[k], population_ref.half_width[k]
            continue
        centre[k] = float(np.nanmedian(x))
        half[k] = float(np.clip(ZONE_K * _robust_spread(x), ZONE_MIN[k], ZONE_MAX[k]))
    # Saccade threshold: 4 x the typical (mostly noise) frame-to-frame gaze velocity
    o = is_open & np.isfinite(arr["gx"]) & np.isfinite(arr["gy"])
    t, gx, gy = arr["t"][o], arr["gx"][o], arr["gy"][o]
    dtt = np.diff(t)
    ok = (dtt > 0) & (dtt < 0.2)
    v = np.hypot(np.diff(gx), np.diff(gy))[ok] / dtt[ok]
    vel = float(np.clip(4 * np.median(v), 0.3, 0.8)) if len(v) > 10 else population_ref.vel_thr
    return Reference(ear_open=ear_open, centre=centre, half_width=half, vel_thr=vel)


def population_baseline(population: dict) -> Baseline:
    """Fallback baseline from DAiSEE (stored in the model file by train.py)."""
    return Baseline(ref=population["ref"], mean=dict(population["mean"]), std=dict(population["std"]),
                    source="population")


def build_baseline(records, population: dict, window_s: float = 10.0) -> Baseline:
    """Calibration frame records (first ~60 s) -> personal Baseline, or population fallback."""
    msgs = []
    t = np.array([r["t"] for r in records], float) if records else np.array([])
    total = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    face = np.array([bool(r.get("face")) for r in records])
    good = np.array([bool(r.get("face") and r.get("quality")) for r in records])
    med_dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    usable_s = float(good.sum() * med_dt)
    face_share = float(face.mean()) if len(face) else 0.0
    light = np.nanmedian([r.get("light", np.nan) for r in records]) if records else np.nan

    # --- validity checks -----------------------------------------------------------------
    if face_share < MIN_FACE_SHARE:
        msgs.append("Your face was not visible enough during calibration; using general settings.")
    if usable_s < MIN_USABLE_S:
        msgs.append("Calibration had too few clear frames (light, blur or distance); using general settings.")
    if np.isfinite(light) and light < DARK_LEVEL:
        msgs.append("The room looks dark: more light in front of you will improve the results.")

    pop = population_baseline(population)
    windows = split_windows(records, window_s, min_s=window_s / 2, t0=float(t[0]) if len(t) else 0.0)
    valid = face_share >= MIN_FACE_SHARE and usable_s >= MIN_USABLE_S and len(windows) >= MIN_WINDOWS
    if not valid:
        pop.valid, pop.messages, pop.usable_s, pop.n_windows = False, msgs, usable_s, len(windows)
        return pop

    ref = build_reference(records, population["ref"])
    if abs(ref.centre["yaw"]) > SIDE_CAMERA_DEG:
        msgs.append("Your camera seems to be placed off to the side. Results may be less reliable: "
                    "try to put the camera in front of you.")
    feats = [window_features(w, ref) for _, w in windows]
    mean, std = {}, {}
    n = len(feats)
    for f in WINDOW_FEATURES:
        x = np.array([d[f] for d in feats], float)
        x = x[np.isfinite(x)]
        pm, ps = population["mean"][f], population["std"][f]
        # Robust centre and spread (median / MAD): one odd calibration window (a sneeze, a glance at
        # the phone) does not shift the user's "normal". Chosen in f1_experiments.py (E4) and
        # confirmed on 3 extra student splits: precision +0.04, false alerts -46 %, same F1.
        mean[f] = float(np.median(x)) if len(x) else pm
        mad = 1.4826 * float(np.median(np.abs(x - np.median(x)))) if len(x) else 0.0
        k = len(x)
        # shrink the personal spread towards the population spread (6 windows -> noisy spread)
        std[f] = float(np.sqrt((k * mad ** 2 + SHRINK_N0 * ps ** 2) / (k + SHRINK_N0)))
    return Baseline(ref=ref, mean=mean, std=std, source="personal", valid=True, messages=msgs,
                    usable_s=usable_s, n_windows=n)


def zscores(feats: dict, base: Baseline) -> dict:
    """Window features -> z-scores vs. the baseline (feature + '_z')."""
    return {f + "_z": (feats[f] - base.mean[f]) / base.std[f]
            if np.isfinite(feats.get(f, np.nan)) and base.std[f] > 1e-9 else np.nan
            for f in WINDOW_FEATURES}
