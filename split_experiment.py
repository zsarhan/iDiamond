"""
split_experiment.py: improve the focus model with the OFFICIAL DAiSEE splits.

Rules (no leakage):
  * Train students fit the models, Validation students choose everything
    (feature set, model, class-imbalance handling, hyperparameters, decision threshold),
    and Test students are used ONCE, at the very end, for the chosen model and the
    current recipe only.
  * No person is in more than one split (checked below).
  * The population baseline of the features is built from Train videos only
    (train.py dataset --pop-split Train --out outputs/v2/splits/dataset.parquet).
  * Each student's first 6 clips are the simulated 60-s calibration minute: they set the
    personal baseline and are not scored (same as the app).

Selection metric: Macro-F1 on Validation (threshold also chosen on Validation).
Also reported: balanced accuracy, F1 / precision / recall of the low class, ROC-AUC,
PR-AUC and the confusion matrix.

    python split_experiment.py            # -> outputs/v2/splits/*.csv, chosen_split.json,
                                          #    focus_model_split.joblib (candidate, not yet in the app)
    python split_experiment.py --threshold oof
        Threshold fix (22 Dec 2026): the first run chose the threshold on Validation only, whose
        low-focus rate (11.8 %) is twice that of Train / Test (4-5 %), so it flagged ~31 % of Test
        windows. With --threshold oof the threshold maximises Macro-F1 on the final model's
        out-of-fold probabilities over ALL Train + Validation students (low rate ~5.8 %).
        Model choice is unchanged (Validation). NOTE: this fix was made after Test had been
        seen once, so its Test result is a second look, not an untouched estimate.
"""

import argparse

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import WINDOW_FEATURES
from model import INPUT_FEATURES, fit_calibrated

warnings.filterwarnings("ignore")
PROJECT = Path(__file__).resolve().parent
OUT = PROJECT / "outputs" / "v2" / "splits"
DATASET = OUT / "dataset.parquet"
SEED = 42

# ----------------------------------------------------------------------------------
# Feature sets (all computed from the same videos; only the columns differ)
# ----------------------------------------------------------------------------------
V1 = ["v1_gaze_x_mean", "v1_gaze_x_std", "v1_gaze_y_mean", "v1_gaze_y_std", "v1_gaze_speed", "v1_on_screen",
      "v1_ear_mean", "v1_ear_std", "v1_perclos", "v1_blinks_per_min", "v1_face_missing", "v1_head_move"]
POP = [f"pop_{f}" for f in WINDOW_FEATURES]          # same features measured against the population zone
FEATURE_SETS = {
    "v2 (current)": INPUT_FEATURES,                  # personal z-scores + window features (40)
    "v2 + v1 features": INPUT_FEATURES + V1,         # + the 12 features of the first model
    "v2 + population view": INPUT_FEATURES + POP,    # + features against the general on-screen zone
    "v2 + v1 + population": INPUT_FEATURES + V1 + POP,
}


# ----------------------------------------------------------------------------------
# Models x class-imbalance handling
# ----------------------------------------------------------------------------------
def lr(C, weight):
    # Logistic Regression: median imputation + scaling; weight = "balanced" | None | positive-class weight
    cw = {0: 1, 1: weight} if isinstance(weight, (int, float)) else weight
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, class_weight=cw, max_iter=5000))


def lr_smote(C):
    # Logistic Regression trained on SMOTE-oversampled data (synthetic low-focus rows, Train only)
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import make_pipeline as imb_pipeline
    return imb_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SMOTE(random_state=SEED),
                        LogisticRegression(C=C, max_iter=5000))


def hgb(depth, leaf, iters, weight):
    # Gradient boosting (handles NaN itself); shallow trees + regularisation for small data
    return HistGradientBoostingClassifier(max_depth=depth, min_samples_leaf=leaf, max_iter=iters,
                                          learning_rate=0.05, l2_regularization=1.0,
                                          class_weight=weight, random_state=SEED)


MODELS = {}
for C in (0.01, 0.03, 0.1, 0.3, 1.0):
    for w in ("balanced", None, 5):
        MODELS[f"LR C={C} weight={w}"] = (lambda C=C, w=w: lr(C, w))
    MODELS[f"LR C={C} SMOTE"] = (lambda C=C: lr_smote(C))
for depth, leaf, iters in ((2, 40, 200), (3, 60, 250), (3, 100, 400), (4, 80, 300)):
    for w in ("balanced", None):
        MODELS[f"HGB depth={depth} leaf={leaf} iter={iters} weight={w}"] = (
            lambda d=depth, l=leaf, i=iters, w=w: hgb(d, l, i, w))
BASELINE = ("v2 (current)", "LR C=0.1 weight=balanced")   # the recipe of the model now in the app


# ----------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------
def best_threshold(y, p):
    # Threshold on P(low) that maximises Macro-F1 (searched on the data it is given = Validation)
    cands = np.unique(np.quantile(p, np.linspace(0.50, 0.995, 200)))
    scores = [f1_score(y, (p >= t).astype(int), average="macro") for t in cands]
    return float(cands[int(np.argmax(scores))])


def metrics(y, p, thr):
    # All reported numbers for one set of predictions
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"Macro-F1": f1_score(y, pred, average="macro"), "Balanced accuracy": balanced_accuracy_score(y, pred),
            "F1 (low)": f1_score(y, pred), "Precision (low)": precision_score(y, pred, zero_division=0),
            "Recall (low)": recall_score(y, pred), "ROC-AUC": roc_auc_score(y, p),
            "PR-AUC": average_precision_score(y, p), "threshold": thr,
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def boot_diff(y, g, p_new, t_new, p_old, t_old, B=1000):
    # Paired bootstrap over Validation STUDENTS: 95 % CI of Macro-F1(new) - Macro-F1(old)
    rng = np.random.default_rng(2026)
    subj = np.unique(g)
    idx = {s: np.flatnonzero(g == s) for s in subj}
    d = []
    for _ in range(B):
        rows = np.concatenate([idx[s] for s in rng.choice(subj, len(subj))])
        a = f1_score(y[rows], (p_new[rows] >= t_new).astype(int), average="macro")
        b = f1_score(y[rows], (p_old[rows] >= t_old).astype(int), average="macro")
        d.append(a - b)
    return np.percentile(d, [2.5, 97.5])


def grouped_splits(X, y, g, k=5):
    # Inner grouped folds (by student) for the probability calibration
    return list(StratifiedGroupKFold(k, shuffle=True, random_state=0).split(X, y, g))


# ----------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------
def main(threshold_mode="val"):
    t0 = time.time()
    ds = pd.read_parquet(DATASET)
    ev = ds[~ds["is_calib"] & ds["split"].isin(["Train", "Validation", "Test"])].reset_index(drop=True)
    assert (ev.groupby("subject")["split"].nunique() == 1).all(), "a student is in more than one split"
    part = {s: ev[ev["split"] == s].reset_index(drop=True) for s in ("Train", "Validation", "Test")}
    for s, d in part.items():
        print(f"{s:10s}: {len(d)} windows, {d['subject'].nunique()} students, {d['low'].sum()} low", flush=True)
    tr, va = part["Train"], part["Validation"]
    ytr, yva = tr["low"].to_numpy(), va["low"].to_numpy()

    # ---- 1) every feature set x model: fit on Train, score on Validation ----
    rows, val_probs = [], {}
    for fs, cols in FEATURE_SETS.items():
        for name, make in MODELS.items():
            p = make().fit(tr[cols], ytr).predict_proba(va[cols])[:, 1]
            thr = best_threshold(yva, p)
            rows.append({"features": fs, "model": name, **metrics(yva, p, thr)})
            val_probs[(fs, name)] = (p, thr)
        print(f"  {fs}: done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    val = pd.DataFrame(rows).sort_values("Macro-F1", ascending=False).reset_index(drop=True)
    val.to_csv(OUT / "validation_results.csv", index=False)

    base_row = val[(val["features"] == BASELINE[0]) & (val["model"] == BASELINE[1])].iloc[0]
    best_row = val.iloc[0]
    chosen = (best_row["features"], best_row["model"])
    lo, hi = boot_diff(yva, va["subject"].to_numpy(), *val_probs[chosen], *val_probs[BASELINE])
    better = bool(best_row["Macro-F1"] > base_row["Macro-F1"]) and chosen != BASELINE
    print(f"\nbest on Validation: {chosen} Macro-F1 {best_row['Macro-F1']:.3f} | current recipe "
          f"{base_row['Macro-F1']:.3f} | difference 95% CI [{lo:+.3f}, {hi:+.3f}] | better: {better}", flush=True)

    # ---- 2) final models: calibrated on Train, threshold on Validation, refit on Train+Val, Test ONCE ----
    trva = pd.concat([tr, va], ignore_index=True)
    final, test_rows, cms = {}, [], {}
    for label, (fs, name) in (("Current recipe", BASELINE), ("New model", chosen)):
        cols, make = FEATURE_SETS[fs], MODELS[name]
        # calibrated probabilities on Validation from a Train-only model -> threshold on the probability scale
        m_tr, _ = fit_calibrated(make, tr[cols], ytr, grouped_splits(tr[cols], ytr, tr["subject"]))
        p_va = m_tr.predict_proba(va[cols])[:, 1]
        thr = best_threshold(yva, p_va)
        # final model: same recipe on Train + Validation students, same probability threshold
        y2 = trva["low"].to_numpy()
        m_final, oof = fit_calibrated(make, trva[cols], y2, grouped_splits(trva[cols], y2, trva["subject"]))
        if threshold_mode == "oof":
            # threshold from out-of-fold probabilities over all 88 Train + Validation students
            thr = best_threshold(y2, oof)
        p_te = m_final.predict_proba(part["Test"][cols])[:, 1]                  # <- the only use of Test
        test_rows.append({"model": label, "features": fs, "config": name,
                          **{f"val {k}": v for k, v in metrics(yva, p_va, thr).items() if k in ("Macro-F1", "Balanced accuracy")},
                          **metrics(part["Test"]["low"].to_numpy(), p_te, thr)})
        final[label] = {"pipeline": m_final, "features": cols, "threshold": thr, "features_name": fs, "config": name}
        if chosen == BASELINE:
            break                                           # same recipe: nothing new to test
    test = pd.DataFrame(test_rows)
    suffix = "" if threshold_mode == "val" else "_oof"
    test.to_csv(OUT / f"test_results{suffix}.csv", index=False)

    # ---- 3) save the candidate model (app format) + the decision ----
    pop = joblib.load(OUT / "population.joblib")              # Train-only population baseline
    new = final["New model" if better else "Current recipe"]
    joblib.dump({"version": 3, "pipeline": new["pipeline"], "features": new["features"],
                 "method": new["config"], "threshold": new["threshold"], "threshold_off": new["threshold"],
                 "ema_alpha": 1.0, "window_s": 10.0, "calibration_s": 60.0, "population": pop,
                 "protocol": "official splits: fit Train, tune Validation, refit Train+Validation, Test once",
                 "test_metrics": test.set_index("model").to_dict("index")},
                OUT / f"focus_model_split{suffix}.joblib")
    decision = {"chosen_features": chosen[0], "chosen_model": chosen[1], "better_on_validation": better,
                "val_macro_f1_new": float(best_row["Macro-F1"]), "val_macro_f1_current": float(base_row["Macro-F1"]),
                "val_balacc_new": float(best_row["Balanced accuracy"]), "val_balacc_current": float(base_row["Balanced accuracy"]),
                "val_diff_ci95": [float(lo), float(hi)], "n_configs": len(val), "threshold_mode": threshold_mode}
    (OUT / f"chosen_split{suffix}.json").write_text(json.dumps(decision, indent=2))
    pd.set_option("display.width", 250)
    print("\nTop 10 on Validation:\n", val.head(10)[["features", "model", "Macro-F1", "Balanced accuracy", "F1 (low)",
                                                       "PR-AUC", "TN", "FP", "FN", "TP"]].round(3).to_string(index=False))
    print("\nTest (once):\n", test.round(3).to_string(index=False))
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", choices=["val", "oof"], default="val",
                    help="val = chosen on Validation (first run); oof = out-of-fold on Train + Validation")
    main(ap.parse_args().threshold)
