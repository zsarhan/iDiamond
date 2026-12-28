"""
record_session.py: record your own labelled sessions from the webcam (numbers only).

    python record_session.py --person zahraa --condition normal --minutes 10
    python record_session.py --person zahraa --condition dim_light --prompt-every 90

While you study (watch a lecture, read, take notes), a small window shows the camera.
  * Every --prompt-every seconds it asks "Were you focused?"  ->  y = yes, n = no, s = somewhat
    (the answer labels the windows since the previous question).
  * Press d any time you notice you drifted off: the last 30 s are labelled "not focused".
  * Press q to stop.
The first 60 s are the calibration minute (just watch normally).

Saved in user_data/sessions/ (no images, only the per-frame numbers):
  <session>_frames.parquet   per-frame records (features.py)
  <session>_labels.csv       start_s, end_s, low (1 = not focused), answer
  <session>_meta.json        person, condition, fps, camera size
Use them with:  python evaluate.py sessions   and   python train.py dataset (adds them to training)
Conditions to test: normal, dim_light, glasses, far, close, notes (looking down at paper).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import features as F

OUT_DIR = Path(__file__).resolve().parent / "user_data" / "sessions"
ANSWERS = {ord("y"): (0, "yes"), ord("n"): (1, "no"), ord("s"): (1, "somewhat")}   # "somewhat" counts as not fully focused


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--person", required=True, help="a short name or code (used to group your sessions)")
    ap.add_argument("--condition", default="normal")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--prompt-every", type=float, default=120.0, help="seconds between 'Were you focused?' questions")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--fps", type=float, default=15.0, help="frames analysed per second")
    a = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sid = f"{a.person}_{a.condition}_{datetime.now():%Y%m%d_%H%M%S}"
    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        raise SystemExit("Cannot open the webcam.")
    lm = F.create_landmarker(video_mode=True)
    records, labels = [], []
    t0 = time.monotonic()
    last_t, last_prompt, asking = -1.0, 0.0, False
    print(f"Recording {sid}: first 60 s = calibration. Keys: y/n/s answer, d = drifted, q = quit")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.monotonic() - t0
            if t >= a.minutes * 60:
                break
            if t - last_t >= 1 / a.fps:                    # analyse ~fps frames per second
                last_t = t
                records.append({"t": t, **F.process_frame(lm, frame, int(t * 1000))})
            # --- prompts --------------------------------------------------------------------
            if not asking and t >= 60 and t - last_prompt >= a.prompt_every:
                asking = True
            view = cv2.flip(frame, 1)                       # mirror view (display only)
            msg = ("Calibration: watch normally" if t < 60 else
                   "Were you focused?  y = yes   n = no   s = somewhat" if asking else
                   f"Recording {int(t // 60)}:{int(t % 60):02d}   (d = I drifted, q = quit)")
            cv2.rectangle(view, (0, 0), (view.shape[1], 34), (40, 30, 60), -1)
            cv2.putText(view, msg, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("iDiamond recorder", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if asking and key in ANSWERS:
                low, ans = ANSWERS[key]
                labels.append({"start_s": max(60.0, last_prompt), "end_s": t, "low": low, "answer": ans})
                last_prompt, asking = t, False
            elif key == ord("d"):
                labels.append({"start_s": max(60.0, t - 30), "end_s": t, "low": 1, "answer": "drifted"})
    finally:
        cap.release()
        cv2.destroyAllWindows()
        lm.close()

    # --- save (numbers only) --------------------------------------------------------------------
    pd.DataFrame(records).to_parquet(OUT_DIR / f"{sid}_frames.parquet", index=False)
    pd.DataFrame(labels, columns=["start_s", "end_s", "low", "answer"]).to_csv(OUT_DIR / f"{sid}_labels.csv", index=False)
    real_fps = len(records) / max(records[-1]["t"], 1e-6) if records else 0
    meta = {"session": sid, "person": a.person, "condition": a.condition, "analysed_fps": round(real_fps, 1),
            "minutes": round((records[-1]["t"] if records else 0) / 60, 2), "labels": len(labels)}
    (OUT_DIR / f"{sid}_meta.json").write_text(json.dumps(meta, indent=2))
    face = np.mean([r["face"] for r in records]) if records else 0
    print(f"Saved {sid}: {meta['minutes']} min, {real_fps:.1f} fps, face found {100 * face:.0f} %, {len(labels)} labels")


if __name__ == "__main__":
    main()
