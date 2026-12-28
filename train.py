"""
train.py: build the training data and fit the v2 focus model.

    python train.py extract --workers 5     # 1) DAiSEE videos -> per-frame records (Parquet, resumable)
    python train.py fit                     # 2) windows + simulated calibration -> model -> outputs/focus_model_v2.joblib

Step 1 stores only numbers per frame (outputs/frames_v2/part_*.parquet), so features can be
re-computed later (other thresholds, other calibration) without re-running MediaPipe.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent
FRAMES_DIR = PROJECT / "outputs" / "frames_v2"
FLOAT_COLS = ["t", "face", "quality", "light", "enhanced", "in_frame", "face_light", "sharp", "iod",
              "yaw", "pitch", "roll", "ear", "ear_r", "ear_l", "gx", "gy", "blink_bs", "look_v",
              "nose_x", "nose_y"]


# ----------------------------------------------------------------------------------
# 1) Extraction (DAiSEE -> per-frame Parquet)
# ----------------------------------------------------------------------------------
def _extract_one(args):
    """Worker: one clip -> DataFrame of frame records (never raises)."""
    clip_id, path, fps = args
    import features as F                     # imported in the worker process
    try:
        recs, _ = F.video_frame_records(path, target_fps=fps)
        df = pd.DataFrame(recs).reindex(columns=FLOAT_COLS).astype("float32")
        err = ""
    except Exception as exc:                 # keep going; the error is stored
        df, err = pd.DataFrame(columns=FLOAT_COLS), repr(exc)[:200]
    df.insert(0, "ClipID", clip_id)
    return clip_id, df, err


def done_clips() -> set:
    # ClipIDs already stored by an earlier (interrupted) run -> the run is resumable
    ids = set()
    for p in FRAMES_DIR.glob("part_*.parquet"):
        ids |= set(pd.read_parquet(p, columns=["ClipID"])["ClipID"].unique())
    return ids


def extract(workers: int, fps: float, limit: int | None):
    from multiprocessing import Pool
    from extract_features import load_labels      # label files + video paths (unchanged helper)

    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    todo = labels[~labels["ClipID"].isin(done_clips())]
    n_done = len(labels) - len(todo)
    if limit:
        todo = todo.head(limit)
    print(f"{len(labels)} clips | {n_done} done | {len(todo)} to do | {workers} workers", flush=True)
    jobs = [(c, p, fps) for c, p in zip(todo["ClipID"], todo["path"])]
    part = len(list(FRAMES_DIR.glob("part_*.parquet")))
    buf, errors, t0 = [], [], time.time()

    def flush():
        # write the buffered clips as one new Parquet part
        nonlocal buf, part
        if buf:
            pd.concat(buf, ignore_index=True).to_parquet(FRAMES_DIR / f"part_{part:04d}.parquet", index=False)
            part, buf = part + 1, []

    with Pool(workers) as pool:
        try:
            for i, (cid, df, err) in enumerate(pool.imap_unordered(_extract_one, jobs, chunksize=2), 1):
                buf.append(df)
                if err:
                    errors.append((cid, err))
                if len(buf) >= 150:
                    flush()
                if i % 50 == 0 or i == len(jobs):
                    el = time.time() - t0
                    print(f"[{i}/{len(jobs)}] {el / 60:.1f} min, ETA {el / i * (len(jobs) - i) / 60:.0f} min", flush=True)
        finally:
            flush()
    if errors:
        pd.DataFrame(errors, columns=["ClipID", "error"]).to_csv(FRAMES_DIR / "errors.csv", index=False)
    print(f"done in {(time.time() - t0) / 60:.1f} min; {len(errors)} errors", flush=True)


# ----------------------------------------------------------------------------------
# 2) Dataset: one row per clip, with a simulated 60-s personal calibration
# ----------------------------------------------------------------------------------
V2_DIR = PROJECT / "outputs" / "v2"
DATASET = V2_DIR / "dataset.parquet"
CALIB_CLIPS = 6                 # 6 x 10-s clips = the 60-s calibration of the app
MIN_CLIPS_FOR_CALIB = CALIB_CLIPS + 2


def load_frames() -> pd.DataFrame:
    parts = sorted(FRAMES_DIR.glob("part_*.parquet"))
    return pd.concat((pd.read_parquet(p) for p in parts), ignore_index=True)


def _records(df: pd.DataFrame, offset: float = 0.0) -> list:
    # Parquet rows of one clip -> list of frame records (NaN columns dropped like a live record)
    d = df.drop(columns="ClipID").copy()
    d["t"] = d["t"].astype(float) + offset
    return [{k: float(v) for k, v in r.items() if not (k != "t" and np.isnan(v))} for r in d.to_dict("records")]


class ClipStore:
    """Frame table sorted by clip + row ranges: records are built one clip at a time
    (keeping 1.3 M frame records as Python dicts would need ~2 GB of RAM)."""

    def __init__(self, frames: pd.DataFrame):
        self.df = frames.sort_values(["ClipID", "t"], kind="stable").reset_index(drop=True)
        ids = self.df["ClipID"].to_numpy()
        starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        ends = np.r_[starts[1:], len(ids)]
        self.ranges = {ids[s]: (s, e) for s, e in zip(starts, ends)}

    def __contains__(self, cid):
        return cid in self.ranges

    def __len__(self):
        return len(self.ranges)

    def records(self, cid, offset: float = 0.0) -> list:
        s, e = self.ranges[cid]
        return _records(self.df.iloc[s:e], offset)

    def values(self):
        for cid in self.ranges:
            yield self.records(cid)


def build_population(frames: pd.DataFrame, by_clip, clips=None) -> dict:
    """Population references + feature mean / std (the fallback baseline).

    clips: optional set of ClipIDs to use (e.g. Train split only, so that no Validation /
    Test video influences the features of the model).
    """
    from calibration import ZONE_K, ZONE_MAX, ZONE_MIN, _robust_spread
    from features import WINDOW_FEATURES, Reference, window_features

    g = frames[(frames["face"] == 1) & (frames["quality"] == 1)]
    if clips is not None:
        g = g[g["ClipID"].isin(clips)]
    rel = g["ear"] / g.groupby("ClipID")["ear"].transform(lambda x: np.nanpercentile(x, 90))
    g = g[rel >= 0.625]                                          # open-eye frames
    centre, half = {}, {}
    for k in ("yaw", "pitch", "gx", "gy"):
        x = g[k].to_numpy(float)
        centre[k] = float(np.nanmedian(x))
        half[k] = float(np.clip(ZONE_K * _robust_spread(x), ZONE_MIN[k], ZONE_MAX[k] * 1.25))
    # population saccade threshold: 4 x median frame-to-frame gaze velocity
    v = []
    for cid, d in g.groupby("ClipID"):
        t, x, y = (d[c].to_numpy(float) for c in ("t", "gx", "gy"))
        dt = np.diff(t)
        ok = (dt > 0) & (dt < 0.2)
        v.append(np.hypot(np.diff(x), np.diff(y))[ok] / dt[ok])
    vel = float(np.clip(4 * np.nanmedian(np.concatenate(v)), 0.3, 0.8))
    ref = Reference(ear_open=None, centre=centre, half_width=half, vel_thr=vel)
    ids = [c for c in by_clip.ranges if clips is None or c in clips]
    feats = pd.DataFrame([window_features(by_clip.records(c), ref) for c in ids])
    mean = {f: float(feats[f].mean()) for f in WINDOW_FEATURES}
    std = {f: float(feats[f].std()) or 1.0 for f in WINDOW_FEATURES}
    return {"ref": ref, "mean": mean, "std": std}


def build_dataset(pop_split=None, out=None) -> pd.DataFrame:
    """One row per clip: personal features + z-scores, population z-scores, label, old v1 features.

    pop_split: build the population baseline from this split only (e.g. "Train");
    out: where to save (default outputs/v2/dataset.parquet).
    """
    from calibration import build_baseline, population_baseline, zscores
    from extract_features import FEATURES as V1_FEATURES, load_labels
    from features import window_features

    V2_DIR.mkdir(parents=True, exist_ok=True)
    frames = load_frames()
    labels = load_labels()[["ClipID", "subject", "split", "Engagement"]]
    by_clip = ClipStore(frames)
    print(f"{len(by_clip)} clips with frame records", flush=True)
    pop_clips = set(labels.loc[labels["split"] == pop_split, "ClipID"]) if pop_split else None
    population = build_population(frames, by_clip, pop_clips)
    pop_base = population_baseline(population)

    rows = []
    for n_s, (subj, lab) in enumerate(labels.sort_values("ClipID").groupby("subject"), 1):
        if n_s % 10 == 0:
            print(f"  subject {n_s}/{labels['subject'].nunique()}", flush=True)
        clips = [c for c in lab["ClipID"] if c in by_clip]
        # simulated 60-s calibration: the subject's first 6 clips, joined end to end
        if len(clips) >= MIN_CLIPS_FOR_CALIB:
            calib = [r for k, c in enumerate(clips[:CALIB_CLIPS]) for r in by_clip.records(c, 10.0 * k)]
            base = build_baseline(calib, population)
        else:
            base = pop_base
        for k, c in enumerate(clips):
            recs = by_clip.records(c)
            feats = window_features(recs, base.ref)
            pop_feats = window_features(recs, pop_base.ref)
            rows.append({"ClipID": c, "subject": subj, "order": k,
                         "is_calib": k < CALIB_CLIPS and base.source == "personal",
                         "baseline": base.source, "calib_valid": base.valid,
                         **feats, **zscores(feats, base),
                         **{f"pop_{f}": v for f, v in pop_feats.items()},
                         **{f"pop_{f}": v for f, v in zscores(pop_feats, pop_base).items()}})
    ds = pd.DataFrame(rows).merge(labels, on="ClipID", suffixes=("", "_l")).drop(columns="subject_l")
    ds["low"] = (ds["Engagement"] <= 1).astype(int)
    own = own_session_rows(population)                 # your labelled recordings (record_session.py)
    if len(own):
        ds = pd.concat([ds, own], ignore_index=True)
        print(f"+ {len(own)} labelled windows from your own recordings", flush=True)
    v1 = pd.read_csv(PROJECT / "outputs" / "features.csv")[["ClipID", *V1_FEATURES]]
    ds = ds.merge(v1.rename(columns={f: f"v1_{f}" for f in V1_FEATURES}), on="ClipID", how="left")
    out = Path(out) if out else DATASET
    ds.to_parquet(out, index=False)
    import joblib
    joblib.dump(population, out.with_name(out.stem.replace("dataset", "population") + ".joblib"))
    print(f"dataset: {ds.shape}, low share {ds['low'].mean():.3f}, personal baselines "
          f"{ds.groupby('subject')['baseline'].first().eq('personal').sum()}/{ds['subject'].nunique()}", flush=True)
    return ds


def own_session_rows(population: dict) -> pd.DataFrame:
    """Labelled 10-s windows from record_session.py (split = "own", subject = "own_<person>")."""
    import json

    from calibration import build_baseline, zscores
    from features import split_windows, window_features

    sess_dir = PROJECT / "user_data" / "sessions"
    rows = []
    for f in sorted(sess_dir.glob("*_frames.parquet")) if sess_dir.exists() else []:
        meta = json.loads(f.with_name(f.name.replace("_frames.parquet", "_meta.json")).read_text())
        lab = pd.read_csv(f.with_name(f.name.replace("_frames.parquet", "_labels.csv")))
        recs = [{k: v for k, v in r.items() if not (k != "t" and pd.isna(v))}
                for r in pd.read_parquet(f).to_dict("records")]
        base = build_baseline([r for r in recs if r["t"] < 60], population)
        for k, (start, w) in enumerate(split_windows(recs, 10.0, 5.0)):
            mid = start + 5
            hit = lab[(lab["start_s"] <= mid) & (mid < lab["end_s"])]
            feats = window_features(w, base.ref)
            rows.append({"ClipID": f"{meta['session']}_{int(start)}", "subject": f"own_{meta['person']}",
                         "order": k, "is_calib": start < 60, "baseline": base.source, "calib_valid": base.valid,
                         "split": "own", "condition": meta["condition"],
                         "low": int(hit["low"].max()) if len(hit) else -1,     # -1 = not labelled
                         **feats, **zscores(feats, base)})
    out = pd.DataFrame(rows)
    return out[out["low"] >= 0] if len(out) else out


def _records_from(recs: list, offset: float) -> list:
    # shift a clip's timestamps so the calibration clips form one continuous minute
    return [{**r, "t": r["t"] + offset} for r in recs]


# ----------------------------------------------------------------------------------
# 3) Final fit (settings chosen in evaluate.py)
# ----------------------------------------------------------------------------------
def fit():
    import json

    import joblib
    from sklearn.model_selection import StratifiedGroupKFold

    from model import INPUT_FEATURES, MODEL_FILE_V2, RuleModel, fit_calibrated, make_ml_model

    ds = pd.read_parquet(DATASET) if DATASET.exists() else build_dataset()
    choice = json.loads((V2_DIR / "chosen.json").read_text())       # written by evaluate.py
    train = ds[~ds["is_calib"]].reset_index(drop=True)          # DAiSEE + your own labelled windows
    X, y, g = train[INPUT_FEATURES], train["low"].to_numpy(), train["subject"].to_numpy()
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g))
    make = (lambda: RuleModel()) if choice["method"] == "rule" else (lambda: make_ml_model(choice["method"]))
    est, _ = fit_calibrated(make, X, y, splits)          # same calibration as in evaluate.py
    model = {"version": 2, "pipeline": est, "features": INPUT_FEATURES, "method": choice["method"],
             "threshold": choice["threshold"], "threshold_off": choice["threshold_off"],
             "ema_alpha": choice["ema_alpha"], "window_s": 10.0, "calibration_s": 60.0,
             "population": joblib.load(V2_DIR / "population.joblib"), "cv_metrics": choice.get("metrics", {})}
    joblib.dump(model, MODEL_FILE_V2)
    print(f"saved {MODEL_FILE_V2.name}: method={choice['method']}, threshold={choice['threshold']:.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="DAiSEE -> per-frame Parquet")
    e.add_argument("--workers", type=int, default=5)
    e.add_argument("--fps", type=float, default=15.0)
    e.add_argument("--limit", type=int, default=None)
    d = sub.add_parser("dataset", help="build outputs/v2/dataset.parquet")
    d.add_argument("--pop-split", default=None, help="build the population baseline from this split only")
    d.add_argument("--out", default=None, help="output parquet (default outputs/v2/dataset.parquet)")
    sub.add_parser("fit", help="train the final v2 model")
    args = ap.parse_args(argv)
    if args.cmd == "extract":
        extract(args.workers, args.fps, args.limit)
    elif args.cmd == "dataset":
        build_dataset(args.pop_split, args.out)
    elif args.cmd == "fit":
        fit()


if __name__ == "__main__":
    os.environ.setdefault("GLOG_minloglevel", "2")
    sys.exit(main())
