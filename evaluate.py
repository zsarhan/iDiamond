"""
evaluate.py: honest comparison of the old pipeline and the v2 models.

    python evaluate.py cv            # grouped CV on DAiSEE -> outputs/v2/ tables + chosen.json
    python evaluate.py robustness    # synthetic low light / blur / distance / partial face / low FPS
    python evaluate.py sessions      # own recordings from record_session.py, per condition

Protocol (cv)
  * Outer: 10-fold StratifiedGroupKFold by SUBJECT: no person is ever in train and test.
  * Each subject's first 6 clips are the 60-s calibration (as in the app) and are not scored.
  * Everything that is tuned (decision threshold, EMA strength) is chosen INSIDE the training
    part of each fold (inner grouped 5-fold), never on the test students.
  * Window metrics + an alert simulation per subject (clips in time order) -> false alerts / hour.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, accuracy_score)
from sklearn.model_selection import StratifiedGroupKFold

from model import INPUT_FEATURES, Z_FEATURES, RuleModel, Smoother, fit_calibrated, make_ml_model

warnings.filterwarnings("ignore")
PROJECT = Path(__file__).resolve().parent
V2_DIR = PROJECT / "outputs" / "v2"
WINDOW_S = 10.0
ALPHAS = [1.0]                    # no EMA: smoothing lowered F1 on DAiSEE (f1_experiments.py, E2)
OFF_RATIO = 1.0                   # plain F1-optimal threshold (no hysteresis): fewer false alerts (E4 check)
ALERT_K = 3                       # app rule: alert after 3 low windows in a row


# ----------------------------------------------------------------------------------
# Old pipeline (v1): same three tuned pipelines, refitted per fold, rank-averaged
# ----------------------------------------------------------------------------------
class OldEnsemble:
    """v1 rank-average ensemble; references = the members' training scores."""

    def __init__(self, members):
        self.members = members

    def fit(self, X, y):
        self.fitted_, self.refs_ = {}, {}
        for name, pipe in self.members.items():
            p = clone(pipe).fit(X, y)
            self.fitted_[name] = p
            self.refs_[name] = np.sort(self._raw(p, X))
        return self

    @staticmethod
    def _raw(p, X):
        return p.predict_proba(X)[:, 1] if hasattr(p, "predict_proba") else p.decision_function(X)

    def predict_proba(self, X):
        r = np.mean([np.searchsorted(self.refs_[n], self._raw(p, X)) / len(self.refs_[n])
                     for n, p in self.fitted_.items()], axis=0)
        return np.column_stack([1 - r, r])


def method_specs():
    """name -> (feature columns, base-model factory, uses smoothing)."""
    import joblib
    from extract_features import FEATURES as V1
    old = joblib.load(PROJECT / "outputs" / "final_model.joblib")["pipeline"].members
    pop_cols = [("pop_" + f) for f in INPUT_FEATURES]
    return {
        "Old pipeline (v1 ensemble)": ([f"v1_{f}" for f in V1], lambda: OldEnsemble(old), False),
        "Rule-based v2": (INPUT_FEATURES, lambda: RuleModel(), True),
        "ML v2: Logistic Regression": (INPUT_FEATURES, lambda: make_ml_model("lr"), True),
        "ML v2: Gradient Boosting": (INPUT_FEATURES, lambda: make_ml_model("hgb"), True),
        "ML v2: Gradient Boosting, z-scores only": (Z_FEATURES, lambda: make_ml_model("hgb"), True),
        "ML v2: Gradient Boosting, no personal calibration": (pop_cols, lambda: make_ml_model("hgb"), True),
    }


METHOD_KEYS = {"Rule-based v2": "rule", "ML v2: Logistic Regression": "lr", "ML v2: Gradient Boosting": "hgb"}


# ----------------------------------------------------------------------------------
# Smoothing, decisions and alerts on subject sequences
# ----------------------------------------------------------------------------------
def smooth(p, subj, alpha, thr):
    """EMA + hysteresis per subject (rows already in time order). Returns (ema, decision)."""
    ema, dec = np.empty(len(p)), np.zeros(len(p), bool)
    for s in np.unique(subj):
        idx = np.flatnonzero(subj == s)
        sm = Smoother(alpha, thr, thr * OFF_RATIO)
        for i in idx:
            e, d = sm.update(p[i])
            ema[i], dec[i] = e, d
    return ema, dec


def choose(p, y, subj, alphas):
    """Best (alpha, threshold) by F1 of the low class on these (inner, out-of-fold) predictions."""
    best = (-1, 1.0, 0.5)
    for a in alphas:
        for thr in np.unique(np.quantile(p, np.linspace(0.70, 0.995, 40))):
            _, d = smooth(p, subj, a, thr)
            f = f1_score(y, d, zero_division=0)
            if f > best[0]:
                best = (f, a, float(thr))
    return best[1], best[2]


def alerts(dec, y, subj, k=ALERT_K):
    """App rule: an alert when the decision is 'low' k windows in a row (one per low run).

    Returns (true alerts, false alerts); false = none of the k triggering windows is truly low."""
    tp = fp = 0
    for s in np.unique(subj):
        idx = np.flatnonzero(subj == s)
        run = 0
        for j, i in enumerate(idx):
            run = run + 1 if dec[i] else 0
            if run == k:
                trig = idx[j - k + 1: j + 1]
                tp, fp = (tp + 1, fp) if y[trig].any() else (tp, fp + 1)
    return tp, fp


def within_person_auc(y, p, subj):
    """Mean ROC-AUC computed INSIDE each person (people with both classes): can the model tell a
    person's low-focus moments from their own focused moments? (what live alerts need)"""
    aucs = [roc_auc_score(y[subj == s], p[subj == s]) for s in np.unique(subj)
            if 0 < y[subj == s].sum() < (subj == s).sum()]
    return float(np.mean(aucs)) if aucs else np.nan


def metrics(y, p, dec, subj, k=ALERT_K) -> dict:
    hours = len(y) * WINDOW_S / 3600
    tp_a, fp_a = alerts(dec, y, subj, k)
    tn, fp, fn, tp = confusion_matrix(y, dec, labels=[0, 1]).ravel()
    return {"Accuracy": accuracy_score(y, dec), "Macro-F1": f1_score(y, dec, average="macro"),
            "F1 (low)": f1_score(y, dec, zero_division=0), "Precision (low)": precision_score(y, dec, zero_division=0),
            "Recall (low)": recall_score(y, dec), "ROC-AUC": roc_auc_score(y, p), "Within-person AUC": within_person_auc(y, p, subj), "PR-AUC": average_precision_score(y, p),
            "Brier": brier_score_loss(y, np.clip(p, 0, 1)), "False alerts / h": fp_a / hours,
            "True alerts / h": tp_a / hours, "TN": tn, "FP": fp, "FN": fn, "TP": tp}


# ----------------------------------------------------------------------------------
# Cross-validation
# ----------------------------------------------------------------------------------
def run_cv(n_outer=10):
    ds = pd.read_parquet(V2_DIR / "dataset.parquet")
    # DAiSEE only (own recordings are evaluated separately with "sessions")
    ev = ds[~ds["is_calib"] & (ds["split"] != "own")].sort_values(["subject", "order"]).reset_index(drop=True)
    y, g = ev["low"].to_numpy(), ev["subject"].to_numpy()
    outer = StratifiedGroupKFold(n_outer, shuffle=True, random_state=42)
    specs = method_specs()
    preds = {m: np.full(len(ev), np.nan) for m in specs}
    decs = {m: np.zeros(len(ev), bool) for m in specs}
    emas = {m: np.full(len(ev), np.nan) for m in specs}
    picked = {m: [] for m in specs}
    importances = []

    for fold, (tr, te) in enumerate(outer.split(ev, y, g)):
        inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=fold).split(tr, y[tr], g[tr]))
        for m, (cols, make, smoothed) in specs.items():
            Xtr, Xte = ev.loc[tr, cols], ev.loc[te, cols]
            # inner grouped CV on the training students: calibrated out-of-fold probabilities
            # -> choose threshold + EMA strength there, never on the test students
            est, oof = fit_calibrated(make, Xtr, y[tr], inner)
            a, thr = choose(oof, y[tr], g[tr], ALPHAS if smoothed else [1.0])
            picked[m].append((a, thr))
            p = est.predict_proba(Xte)[:, 1]
            preds[m][te] = p
            e, d = smooth(p, g[te], a, thr)
            emas[m][te], decs[m][te] = e, d
            if m == "ML v2: Gradient Boosting":
                from sklearn.inspection import permutation_importance
                # drop in PR-AUC when one feature is shuffled (on the unseen test students)
                pr_auc = lambda e, X_, y_: average_precision_score(y_, e.predict_proba(X_)[:, 1])  # noqa: E731
                pi = permutation_importance(est, Xte, y[te], scoring=pr_auc, n_repeats=5, random_state=0)
                importances.append(pd.Series(pi.importances_mean, index=cols))
        print(f"fold {fold + 1}/{n_outer} done", flush=True)

    # ---- tables ------------------------------------------------------------------------
    rows = {m: metrics(y, emas[m], decs[m], g) for m in specs}
    table = pd.DataFrame(rows).T
    table.to_csv(V2_DIR / "metrics_table.csv")
    # effect of smoothing / alert length for the best v2 method (by PR-AUC)
    v2 = [m for m in specs if m in METHOD_KEYS]
    best = max(v2, key=lambda m: table.loc[m, "PR-AUC"])
    alpha = float(pd.Series([a for a, _ in picked[best]]).mode()[0])
    thr = float(np.median([t for _, t in picked[best]]))
    ablation = []
    for a in [1.0, 0.6, 0.4]:          # how EMA smoothing would change the alerts (for the report)
        e, d = smooth(preds[best], g, a, thr)
        for k in (1, 2, 3):
            r = metrics(y, e, d, g, k)
            ablation.append({"EMA alpha": a, "alert after k windows": k, **{c: r[c] for c in
                             ("F1 (low)", "Precision (low)", "Recall (low)", "False alerts / h", "True alerts / h")}})
    pd.DataFrame(ablation).to_csv(V2_DIR / "smoothing_alerts.csv", index=False)
    imp = pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False)
    imp.to_csv(V2_DIR / "feature_importance.csv", header=["importance"])
    pd.DataFrame({"subject": g, "order": ev["order"], "low": y,
                  **{f"p::{m}": preds[m] for m in specs}}).to_parquet(V2_DIR / "cv_predictions.parquet")
    chosen = {"method": METHOD_KEYS[best], "method_name": best, "ema_alpha": alpha, "threshold": thr,
              "threshold_off": thr * OFF_RATIO,
              "metrics": {k: float(v) for k, v in table.loc[best].items()}}
    (V2_DIR / "chosen.json").write_text(json.dumps(chosen, indent=2))
    pd.set_option("display.width", 250)
    print(table.round(3).to_string())
    print("\nchosen:", json.dumps({k: v for k, v in chosen.items() if k != "metrics"}))
    print("\ntop features:\n", imp.head(10).round(4).to_string())
    return table


# ----------------------------------------------------------------------------------
# Robustness: synthetic conditions on real DAiSEE test clips
# ----------------------------------------------------------------------------------
def _conditions():
    import cv2

    def dim(f, k=0.25):                              # dim room: darker + sensor noise
        n = np.random.default_rng(0).normal(0, 4, f.shape)
        return np.clip(f.astype(float) * k + n, 0, 255).astype(np.uint8)

    def far(f):                                      # sitting ~2x further away
        h, w = f.shape[:2]
        s = cv2.resize(f, (w // 2, h // 2))
        out = np.zeros_like(f)
        out[h // 4: h // 4 + s.shape[0], w // 4: w // 4 + s.shape[1]] = s
        return out

    def partial(f):                                  # face partly outside the image (bottom 30 % lost)
        out = f.copy()
        out[int(f.shape[0] * 0.62):] = 0
        return out

    return {"normal": (None, 15), "dim light": (dim, 15), "very dim": (lambda f: dim(f, 0.12), 15),
            "blur (cheap webcam)": (lambda f: cv2.GaussianBlur(f, (9, 9), 3), 15),
            "far from camera": (far, 15), "partial face": (partial, 15), "low FPS (5 fps)": (None, 5)}


def run_robustness(n_clips=30):
    import features as F
    from extract_features import load_labels

    lab = load_labels()
    clips = lab[lab["split"] == "Test"].sample(n_clips, random_state=7)
    base, rows = {}, []
    for name, (tf, fps) in _conditions().items():
        for _, c in clips.iterrows():
            recs, _ = F.video_frame_records(c["path"], target_fps=fps, transform=tf)
            f = F.window_features(recs)
            face = np.mean([r["face"] for r in recs])
            good = np.mean([r.get("quality", 0) for r in recs])
            rows.append({"condition": name, "ClipID": c["ClipID"], "face_found": face, "usable": good,
                         "enhanced": np.mean([r["enhanced"] for r in recs]), **f})
        print("done:", name, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(V2_DIR / "robustness_raw.csv", index=False)
    ref = df[df["condition"] == "normal"].set_index("ClipID")
    keys = ["on_screen", "perclos", "blink_rate", "gaze_disp", "head_move"]
    summ = []
    for name, d in df.groupby("condition", sort=False):
        d = d.set_index("ClipID").loc[ref.index]
        r = {"condition": name, "face found %": 100 * d["face_found"].mean(), "usable frames %": 100 * d["usable"].mean(),
             "frames enhanced %": 100 * d["enhanced"].mean()}
        for k in keys:   # agreement of the window feature with the normal recording
            ok = d[k].notna() & ref[k].notna()
            r[f"{k} corr"] = float(np.corrcoef(d.loc[ok, k], ref.loc[ok, k])[0, 1]) if ok.sum() > 3 else np.nan
        summ.append(r)
    out = pd.DataFrame(summ)
    out.to_csv(V2_DIR / "robustness_summary.csv", index=False)
    print(out.round(2).to_string(index=False))


# ----------------------------------------------------------------------------------
# Own recordings (record_session.py), per condition
# ----------------------------------------------------------------------------------
def run_sessions():
    from model import FocusSession, load_model

    sess_dir = PROJECT / "user_data" / "sessions"
    files = sorted(sess_dir.glob("*_frames.parquet"))
    if not files:
        print(f"No recordings in {sess_dir}. Record some with: python record_session.py --condition normal")
        return
    m = load_model()
    rows = []
    for f in files:
        meta = json.loads(f.with_name(f.name.replace("_frames.parquet", "_meta.json")).read_text())
        recs = [{k: v for k, v in r.items() if not (k != "t" and pd.isna(v))} for r in pd.read_parquet(f).to_dict("records")]
        s = FocusSession(m)
        res = pd.DataFrame(s.score_records(recs))
        lab_file = f.with_name(f.name.replace("_frames.parquet", "_labels.csv"))
        r = {"session": meta["session"], "person": meta["person"], "condition": meta["condition"],
             "minutes": recs[-1]["t"] / 60 if recs else 0, "calibration": s.base.source,
             "calib warning": s.warning or "", "face found %": 100 * np.mean([x.get("face", 0) for x in recs]),
             "usable %": 100 * np.mean([x.get("quality", 0) for x in recs]),
             "mean focus score": res["focus_score"].mean()}
        if lab_file.exists():
            lab = pd.read_csv(lab_file)
            res["label_low"] = [lab.loc[(lab.start_s <= st) & (st < lab.end_s), "low"].max() for st in res.start_s]
            ok = res["label_low"].notna() & res["p_low"].notna()
            if ok.sum() and res.loc[ok, "label_low"].nunique() == 2:
                r["ROC-AUC vs your labels"] = roc_auc_score(res.loc[ok, "label_low"], res.loc[ok, "p_low"])
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(V2_DIR / "sessions_summary.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["cv", "robustness", "sessions"])
    a = ap.parse_args()
    {"cv": run_cv, "robustness": run_robustness, "sessions": run_sessions}[a.what]()
    sys.exit(0)
