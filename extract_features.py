"""
extract_features.py
===================
Eye-Tracking Focus Estimation for Online Learners - feature extraction.

Pipeline: video -> MediaPipe FaceLandmarker (Tasks API, 478 face + iris landmarks)
          -> per-frame eye measurements -> 12 eye features per clip.

The 12 features (names are fixed, they are used on the slides and in the model):
    gaze_x_mean, gaze_x_std   horizontal iris position inside the eye (0 = outer/left
                              corner side of the image, 1 = right side, ~0.5 = centre)
    gaze_y_mean, gaze_y_std   vertical iris position between upper and lower eyelid
                              (~0.5 = centre, larger = looking down)
    gaze_speed                mean frame-to-frame gaze movement, gaze-ratio units / s
    on_screen                 fraction of face frames where head and gaze point at the
                              screen (|yaw| < 25 deg, |pitch| < 20 deg, gaze in a central box)
    ear_mean, ear_std         Eye Aspect Ratio (Soukupova & Cech 2016), mean of both eyes
    perclos                   fraction of face frames with the eyes closed
                              (EAR < 0.75 x the clip's open-eye EAR, its 90th percentile)
    blinks_per_min            number of closed-eye episodes per minute of video
    face_missing              fraction of analysed frames where no face was found
    head_move                 mean nose-tip movement per second, in inter-ocular distances

The functions are importable (the Streamlit app reuses them), and the script can be
run from the command line to build outputs/features.csv for the whole DAiSEE dataset:

    python extract_features.py --limit 20            # quick test on 20 clips
    python extract_features.py --workers 6 --fps 15  # full run (resumable)

The run is resumable: clips that are already in the output CSV are skipped.
Original data is only read, never modified.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Silence the verbose MediaPipe / TensorFlow Lite start-up logs.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2  # noqa: E402

# ----------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_DIR / "DAiSEE" / "DAiSEE"
DEFAULT_MODEL = PROJECT_DIR / "outputs" / "models" / "face_landmarker.task"
DEFAULT_OUT = PROJECT_DIR / "outputs" / "features.csv"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")

FEATURES = [
    "gaze_x_mean", "gaze_x_std", "gaze_y_mean", "gaze_y_std", "gaze_speed",
    "on_screen", "ear_mean", "ear_std", "perclos", "blinks_per_min",
    "face_missing", "head_move",
]
SPLITS = ["Train", "Validation", "Test"]

# MediaPipe face-mesh landmark indices (478-point model with iris refinement).
# "R" = the subject's right eye (left side of the image), "L" = the subject's left eye.
R_EYE_EAR = [33, 160, 158, 133, 153, 144]   # p1..p6 for the EAR formula
L_EYE_EAR = [362, 385, 387, 263, 373, 380]
R_CORNERS, L_CORNERS = (33, 133), (362, 263)     # horizontal eye corners
R_LIDS, L_LIDS = (159, 145), (386, 374)          # upper / lower eyelid (centre)
R_IRIS, L_IRIS = 468, 473                        # iris centres
NOSE_TIP = 1

# Thresholds (documented in the notebook's Data Dictionary).
CLOSED_RATIO = 0.75          # eye closed if EAR < 0.75 x the clip's open-eye EAR (p90)
YAW_MAX, PITCH_MAX = 25.0, 20.0                  # degrees, head still facing the screen
GAZE_X_BOX, GAZE_Y_BOX = (0.30, 0.70), (0.15, 0.85)  # iris inside the central region
MIN_LID_GAP = 0.08           # vertical gaze needs a lid gap >= 8 % of the eye width
GAZE_VALID = (-0.5, 1.5)     # physically possible range of a gaze ratio


# ----------------------------------------------------------------------------------
# MediaPipe set-up
# ----------------------------------------------------------------------------------
def create_landmarker(model_path: str | Path = DEFAULT_MODEL, video_mode: bool = True):
    """Create a MediaPipe Tasks FaceLandmarker (one face, head-pose matrix enabled).

    video_mode=True uses RunningMode.VIDEO (tracking between frames; timestamps must
    increase). Create a new landmarker for every video.
    """
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Download it from {MODEL_URL}")
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=(vision.RunningMode.VIDEO if video_mode
                      else vision.RunningMode.IMAGE),
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


# ----------------------------------------------------------------------------------
# Per-frame measurements
# ----------------------------------------------------------------------------------
def _ear(pts: np.ndarray, idx: list[int]) -> float:
    """Eye Aspect Ratio = (|p2-p6| + |p3-p5|) / (2 |p1-p4|), on pixel coordinates."""
    p1, p2, p3, p4, p5, p6 = (pts[i] for i in idx)
    width = np.linalg.norm(p1 - p4)
    if width < 1e-6:
        return np.nan
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * width))


def _ratio(value: float, a: float, b: float) -> float:
    """Position of value between a and b (0 at a, 1 at b)."""
    d = b - a
    return float((value - a) / d) if abs(d) > 1e-6 else np.nan


def _head_angles(matrix: np.ndarray) -> tuple[float, float]:
    """Yaw and pitch (degrees) from MediaPipe's 4x4 facial transformation matrix."""
    # The top-left 3x3 block of the matrix is the head's rotation.
    r = np.asarray(matrix)[:3, :3]
    # Standard rotation-matrix -> Euler angle formulas:
    # pitch = nodding up/down, yaw = turning left/right. 0 deg = facing the camera.
    pitch = np.degrees(np.arctan2(r[2, 1], r[2, 2]))
    yaw = np.degrees(np.arctan2(-r[2, 0], np.hypot(r[2, 1], r[2, 2])))
    return float(yaw), float(pitch)


def frame_measurements(result, width: int, height: int) -> dict | None:
    """Turn one FaceLandmarkerResult into raw per-frame measurements.

    Returns None when no face is detected.
    """
    # No face in this frame -> nothing to measure (counted later as face_missing).
    if not result.face_landmarks:
        return None
    lm = result.face_landmarks[0]          # we asked for one face only
    # MediaPipe gives x, y normalised to 0-1. Convert to pixels so that distances
    # in x and y use the same unit (the frame is not square: 640 x 480).
    pts = np.array([[p.x * width, p.y * height] for p in lm], dtype=np.float64)

    # Eye openness: average EAR of the right and left eye.
    ear = np.nanmean([_ear(pts, R_EYE_EAR), _ear(pts, L_EYE_EAR)])

    # Horizontal gaze: iris x between the two eye corners (image left -> right).
    gx = np.nanmean([
        _ratio(pts[R_IRIS, 0], pts[R_CORNERS[0], 0], pts[R_CORNERS[1], 0]),
        _ratio(pts[L_IRIS, 0], pts[L_CORNERS[0], 0], pts[L_CORNERS[1], 0]),
    ])
    # Vertical gaze: iris y between upper and lower eyelid (top -> bottom).
    # Only measured when the lid gap is at least MIN_LID_GAP x eye width; with almost
    # closed lids the ratio divides by ~0 and explodes.
    gy_vals = []
    for iris, (top, bot), (c1, c2) in ((R_IRIS, R_LIDS, R_CORNERS),
                                       (L_IRIS, L_LIDS, L_CORNERS)):
        gap = pts[bot, 1] - pts[top, 1]
        eye_w = np.linalg.norm(pts[c1] - pts[c2])
        gy_vals.append(_ratio(pts[iris, 1], pts[top, 1], pts[bot, 1])
                       if eye_w > 0 and gap >= MIN_LID_GAP * eye_w else np.nan)
    gy = np.nanmean(gy_vals) if np.isfinite(gy_vals).any() else np.nan
    # The iris centre cannot physically lie far outside the eye opening:
    # values outside GAZE_VALID are landmark errors -> treated as missing.
    gx = gx if GAZE_VALID[0] <= gx <= GAZE_VALID[1] else np.nan
    gy = gy if GAZE_VALID[0] <= gy <= GAZE_VALID[1] else np.nan
    # Inter-ocular distance (outer eye corner to outer eye corner, in pixels).
    # Used later to make head movement independent of how close the student sits.
    iod = float(np.linalg.norm(pts[R_CORNERS[0]] - pts[L_CORNERS[1]]))

    # Head orientation (yaw / pitch) from the 3-D transformation matrix, if available.
    yaw = pitch = np.nan
    if result.facial_transformation_matrixes:
        yaw, pitch = _head_angles(result.facial_transformation_matrixes[0])

    # Raw per-frame measurements; the 12 clip features are aggregated from these.
    return {"ear": ear, "gaze_x": gx, "gaze_y": gy,
            "nose_x": pts[NOSE_TIP, 0], "nose_y": pts[NOSE_TIP, 1],
            "iod": iod, "yaw": yaw, "pitch": pitch}


def process_frame(landmarker, frame_bgr: np.ndarray, timestamp_ms: int,
                  video_mode: bool = True) -> dict | None:
    """Run the landmarker on one BGR frame (OpenCV format) and return measurements."""
    import mediapipe as mp

    h, w = frame_bgr.shape[:2]
    # OpenCV reads colours as BGR; MediaPipe expects RGB.
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    # VIDEO mode tracks the face from the previous frame (faster, more stable) and
    # needs an increasing timestamp; IMAGE mode treats every frame independently.
    result = (landmarker.detect_for_video(image, int(timestamp_ms)) if video_mode
              else landmarker.detect(image))
    return frame_measurements(result, w, h)


def video_frame_records(video_path: str | Path, landmarker=None,
                        target_fps: float | None = 15.0,
                        model_path: str | Path = DEFAULT_MODEL,
                        progress=None):
    """Read a video, sample it at ~target_fps and measure every sampled frame.

    Returns (records, info). records is a list with one dict per sampled frame:
    {"t": seconds, **measurements} or {"t": seconds} when no face was found.
    info = {"native_fps", "analysed_fps", "duration_s", "n_frames"}.
    Frames are processed in memory only and never saved.
    progress: optional function progress(fraction_done) for a progress bar (used
    by the Streamlit app); it does not change the measurements.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    # Frame rate stored in the file (DAiSEE = 30 fps); fall back to 30 if unreadable.
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not np.isfinite(native_fps) or native_fps <= 1:
        native_fps = 30.0
    # Keep every `step`-th frame: 30 fps source and target 15 fps -> step = 2.
    step = 1 if not target_fps or target_fps >= native_fps else \
        max(1, int(round(native_fps / target_fps)))

    # Total frame count (for the optional progress bar; may be 0 if unknown).
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # If no landmarker was passed in, create one for this video and close it after.
    own = landmarker is None
    if own:
        landmarker = create_landmarker(model_path, video_mode=True)

    records, idx = [], 0
    try:
        while True:
            ok = cap.grab()               # grab is cheap; decode only sampled frames
            if not ok:
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                t = idx / native_fps                          # time of this frame (s)
                m = process_frame(landmarker, frame, int(t * 1000))
                # Store only numbers (never the image). No face -> only the time.
                records.append({"t": t, **(m or {})})
                if progress is not None and total > 0 and len(records) % 15 == 0:
                    progress(min(idx / total, 1.0))
            idx += 1
    finally:
        cap.release()
        if own:
            landmarker.close()

    info = {"native_fps": native_fps, "analysed_fps": native_fps / step,
            "duration_s": idx / native_fps, "n_frames": idx}
    return records, info


# ----------------------------------------------------------------------------------
# Clip-level features
# ----------------------------------------------------------------------------------
def compute_clip_features(records: list[dict], analysed_fps: float,
                          duration_s: float | None = None) -> dict:
    """Aggregate per-frame records into the 12 clip features.

    Works for any window of records (a 10-s DAiSEE clip, or a 10-s window of a longer
    video in the Streamlit app). If no face was found in any frame, every feature
    except face_missing is NaN.
    """
    n = len(records)
    out = {f: np.nan for f in FEATURES}
    if n == 0:
        return out
    if duration_s is None:
        duration_s = n / analysed_fps

    # A record has measurements only if a face was detected in that frame.
    face = np.array(["ear" in r for r in records])
    out["face_missing"] = float(1.0 - face.mean())
    if face.sum() == 0:
        return out

    def col(key):
        # NaN where the face is missing, so frame order (and gaps) is preserved.
        return np.array([r.get(key, np.nan) for r in records], dtype=float)

    ear, gx, gy = col("ear"), col("gaze_x"), col("gaze_y")
    yaw, pitch = col("yaw"), col("pitch")
    nose = np.c_[col("nose_x"), col("nose_y")]
    iod = col("iod")

    # --- eye closure: adaptive threshold relative to this person's open eye --------
    open_ear = np.nanpercentile(ear, 90)
    closed = ear < CLOSED_RATIO * open_ear          # NaN compares False
    valid = ~np.isnan(ear)
    out["ear_mean"] = float(np.nanmean(ear))
    out["ear_std"] = float(np.nanstd(ear))
    out["perclos"] = float(closed[valid].mean())

    # Blinks = number of closed-eye runs (a rising edge open -> closed).
    starts = np.flatnonzero(closed[1:] & ~closed[:-1]) + 1
    n_blinks = len(starts) + int(closed[0])
    out["blinks_per_min"] = float(n_blinks / (duration_s / 60.0)) if duration_s > 0 else np.nan

    # --- gaze: only frames with open eyes (iris position is unreliable in a blink) --
    gaze_ok = valid & ~closed
    gx_o, gy_o = np.where(gaze_ok, gx, np.nan), np.where(gaze_ok, gy, np.nan)
    if np.isfinite(gx_o).any():
        out["gaze_x_mean"] = float(np.nanmean(gx_o))
        out["gaze_x_std"] = float(np.nanstd(gx_o))
        out["gaze_y_mean"] = float(np.nanmean(gy_o))
        out["gaze_y_std"] = float(np.nanstd(gy_o))
        # Speed: Euclidean change between consecutive frames (both must be valid).
        d = np.hypot(np.diff(gx_o), np.diff(gy_o))
        out["gaze_speed"] = float(np.nanmean(d) * analysed_fps) if np.isfinite(d).any() else 0.0

    # --- on-screen attention -------------------------------------------------------
    head_ok = (np.abs(yaw) < YAW_MAX) & (np.abs(pitch) < PITCH_MAX)
    gaze_in = ((gx >= GAZE_X_BOX[0]) & (gx <= GAZE_X_BOX[1]) &
               (gy >= GAZE_Y_BOX[0]) & (gy <= GAZE_Y_BOX[1]))
    # During a blink the gaze is unknown: judge the frame on head pose only.
    on = head_ok & (gaze_in | closed)
    out["on_screen"] = float(on[valid].mean())

    # --- head movement (scale-free: in inter-ocular distances per second) ----------
    # Distance the nose tip moved between consecutive frames (pixels) ...
    step = np.linalg.norm(np.diff(nose, axis=0), axis=1)
    # ... divided by the eye distance, so a student close to the camera and one far
    # away get comparable values; times fps -> per second.
    scale = np.nanmedian(iod)
    if np.isfinite(step).any() and scale > 0:
        out["head_move"] = float(np.nanmean(step) / scale * analysed_fps)
    else:
        out["head_move"] = 0.0
    return out


def extract_video_features(video_path: str | Path, target_fps: float | None = 15.0,
                           model_path: str | Path = DEFAULT_MODEL) -> dict:
    """Full pipeline for one video file -> dict with the 12 features."""
    records, info = video_frame_records(video_path, None, target_fps, model_path)
    return compute_clip_features(records, info["analysed_fps"], info["duration_s"])


# ----------------------------------------------------------------------------------
# Dataset helpers
# ----------------------------------------------------------------------------------
def load_labels(data_root: str | Path = DEFAULT_DATA_ROOT) -> pd.DataFrame:
    """Load the three official split label files and attach the video path.

    Excludes labels without a video (e.g. 2100552061.avi). Unlabeled videos are
    excluded automatically because we start from the label files.
    """
    data_root = Path(data_root)
    frames = []
    for split in SPLITS:
        df = pd.read_csv(data_root / "Labels" / f"{split}Labels.csv")
        df.columns = df.columns.str.strip()          # "Frustration " -> "Frustration"
        df["ClipID"] = df["ClipID"].astype(str).str.strip()
        df["split"] = split
        frames.append(df)
    labels = pd.concat(frames, ignore_index=True)
    # Subject ID = first 6 digits of ClipID (= subject folder name, checked in EDA).
    labels["subject"] = labels["ClipID"].str[:6]
    # Build the video path: DataSet/<Split>/<Subject>/<ClipID without ext>/<ClipID>
    stem = labels["ClipID"].str.rsplit(".", n=1).str[0]
    labels["path"] = [str(data_root / "DataSet" / sp / su / st / cid)
                      for sp, su, st, cid in zip(labels["split"], labels["subject"],
                                                 stem, labels["ClipID"])]
    # Drop label rows whose video file is missing on disk.
    exists = labels["path"].map(os.path.exists)
    if (~exists).any():
        print(f"Skipping {int((~exists).sum())} label(s) without a video: "
              f"{labels.loc[~exists, 'ClipID'].tolist()[:5]}")
    return labels[exists].reset_index(drop=True)


def _worker(args):
    """Multiprocessing worker: extract one clip, never raise."""
    clip_id, path, fps, model = args
    t0 = time.time()
    try:
        feats = extract_video_features(path, fps, model)
        err = ""
    except Exception as exc:  # keep going; the error is logged in the CSV
        feats, err = {f: np.nan for f in FEATURES}, repr(exc)[:200]
    return clip_id, feats, err, time.time() - t0


def main(argv=None):
    # ---- command-line options ----------------------------------------------------
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--fps", type=float, default=15.0,
                    help="frames per second analysed (native is 30). Default 15.")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=None,
                    help="only process the first N pending clips (for testing)")
    ap.add_argument("--sample", action="store_true",
                    help="with --limit, pick clips at random instead of in order")
    args = ap.parse_args(argv)

    # ---- which clips still need processing? (this makes the run resumable) -------
    labels = load_labels(args.data_root)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    done = set()   # ClipIDs already written to the output CSV by an earlier run
    if out.exists():
        done = set(pd.read_csv(out, usecols=["ClipID"])["ClipID"].astype(str))
    todo = labels[~labels["ClipID"].isin(done)]
    if args.limit:
        todo = (todo.sample(n=min(args.limit, len(todo)), random_state=42)
                if args.sample else todo.head(args.limit))
    print(f"{len(labels)} labelled clips | {len(done)} already done | "
          f"{len(todo)} to process | fps={args.fps} | workers={args.workers}")
    if todo.empty:
        return

    # ---- process the clips and append results to the CSV in small batches --------
    meta = labels.set_index("ClipID")      # quick lookup of subject / split / label
    cols =["ClipID", "subject", "split", *FEATURES, "Engagement", "error"]
    jobs = [(c, p, args.fps, args.model) for c, p in zip(todo["ClipID"], todo["path"])]
    write_header = not out.exists()
    t_start, buffer = time.time(), []

    def flush():
        # Append buffered rows to the CSV (header only the first time).
        nonlocal write_header, buffer
        if buffer:
            pd.DataFrame(buffer, columns=cols).to_csv(out, mode="a", index=False,
                                                     header=write_header)
            write_header, buffer = False, []

    def handle(i, res):
        # Collect one finished clip; save every 25 clips and print progress + ETA.
        clip_id, feats, err, _ = res
        m = meta.loc[clip_id]
        buffer.append({"ClipID": clip_id, "subject": m["subject"], "split": m["split"],
                       **feats, "Engagement": int(m["Engagement"]), "error": err})
        if len(buffer) >= 25 or i == len(jobs):
            flush()
        if i % 25 == 0 or i == len(jobs):
            el = time.time() - t_start
            eta = el / i * (len(jobs) - i)
            print(f"[{i}/{len(jobs)}] {el/60:.1f} min elapsed, "
                  f"ETA {eta/60:.1f} min ({el/i:.2f} s/clip)", flush=True)

    try:
        if args.workers <= 1:
            for i, job in enumerate(jobs, 1):
                handle(i, _worker(job))
        else:
            # Several clips in parallel, one per CPU worker process. Results arrive in
            # any order (imap_unordered), which is fine because each row has its ClipID.
            from multiprocessing import Pool
            with Pool(args.workers) as pool:
                for i, res in enumerate(pool.imap_unordered(_worker, jobs), 1):
                    handle(i, res)
    finally:
        flush()   # keep everything processed so far if interrupted
    print(f"Done in {(time.time()-t_start)/60:.1f} min -> {out}")


if __name__ == "__main__":
    sys.exit(main())
