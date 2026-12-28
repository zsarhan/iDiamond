"""
f1_experiments.py: can the F1 of the "low" class be improved honestly?

    python f1_experiments.py          # -> outputs/v2/f1_experiments/*.csv

Protocol (identical outer split to evaluate.py, so results compare with MODEL_REPORT.md)
  * Outer: StratifiedGroupKFold(10, shuffle, seed 42) by student, same 7,940 scored windows.
  * Everything tuned (threshold, smoothing rule, class weight, ...) is chosen on the TRAINING
    students only: inner grouped 5-fold out-of-fold probabilities (Platt-calibrated), F1-optimal.
  * Labels of test students are never used for anything except scoring.
  * 95 % bootstrap CIs resample STUDENTS (1,000 draws); paired differences vs. the baseline use the
    same draws. Window-level F1 is the primary metric.

Experiments
  E0 baseline  current v2 LR (balanced, hysteresis + EMA chosen inside) -> reproduces F1 0.284
  E1 nested F1-optimal plain threshold
  E2 temporal smoothing of probabilities: rolling mean of 2 / 3 windows, or 2 consecutive windows
  E3 class weights: balanced vs. fixed positive weight 5 / 10 / 15
  E4 personal baseline: median/MAD on the calibration minute; expanding (all past windows, causal);
     expanding without low-labelled windows (training students only; test students label-free)
  E5 temporal features: lags 1-3, delta from previous window, slope over the last 6 windows
     (same-time-of-day features are impossible: DAiSEE has one ~13-min session per student)
  E6 label alignment: train on labels shifted by -2, -1, +1, +2 windows; evaluate on the ORIGINAL labels
  E7 nested selection: in each fold, the configuration with the best INNER F1 is used on the test fold
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import evaluate as E
from features import WINDOW_FEATURES as RAW
from model import INPUT_FEATURES, PlattCalibrated

warnings.filterwarnings("ignore")
PROJECT = Path(__file__).resolve().parent
OUT = PROJECT / "outputs" / "v2" / "f1_experiments"
B = 1000                     # bootstrap draws (students resampled)
RULES = ["plain", "roll2", "roll3", "consec2"]


# ----------------------------------------------------------------------------------
# Data: all DAiSEE windows in time order; the scored rows are the non-calibration ones
# ----------------------------------------------------------------------------------
def load():
    ds = pd.read_parquet(PROJECT / "outputs" / "v2" / "dataset.parquet")
    full = ds[ds["split"] != "own"].sort_values(["subject", "order"]).reset_index(drop=True)
    ev_rows = np.flatnonzero(~full["is_calib"].to_numpy())          # same rows/order as evaluate.run_cv
    return full, ev_rows


# ----------------------------------------------------------------------------------
# Feature sets (computed on the full sequence, causal: only the current and past windows)
# ----------------------------------------------------------------------------------
def robust_z(full, mode, exclude_low=False):
    """Median/MAD z-scores of the raw features against a personal baseline.

    mode "calib":     baseline = the student's calibration windows (first 60 s)
    mode "expanding": baseline = ALL of the student's previous windows (>= 6), causal
    exclude_low:      leave low-labelled windows out of the baseline (only allowed for training students)
    """
    pop_sd = full[RAW].std().to_numpy()
    pop_med = full[RAW].median().to_numpy()
    out = np.full((len(full), len(RAW)), np.nan)
    for _, d in full.groupby("subject", sort=False):
        idx = d.index.to_numpy()
        X = d[RAW].to_numpy(float)
        calib = d["is_calib"].to_numpy()
        low = d["low"].to_numpy() == 1
        for j in range(len(d)):
            if mode == "calib":
                ref = calib.copy()
            else:
                ref = np.arange(len(d)) < j
                if ref.sum() < 6:
                    ref = calib.copy() if calib.any() else ref
            if exclude_low:
                ref &= ~low
            R = X[ref]
            if len(R) == 0:                                        # no personal data: population baseline
                med, scale = pop_med, pop_sd
            else:
                med = np.nanmedian(R, axis=0)
                mad = 1.4826 * np.nanmedian(np.abs(R - med), axis=0)
                k = np.isfinite(R).sum(axis=0)
                # shrink the robust spread towards the population spread (few windows -> noisy)
                scale = np.sqrt((k * np.nan_to_num(mad) ** 2 + 4 * pop_sd ** 2) / (k + 4))
                med = np.where(np.isfinite(med), med, pop_med)
            out[idx[j]] = (X[j] - med) / np.where(scale > 1e-9, scale, 1.0)
    z = pd.DataFrame(out, columns=[f + "_rz" for f in RAW])
    return pd.concat([z, full[RAW].reset_index(drop=True)], axis=1)   # keep raw features alongside


def temporal(full):
    """Current v2 inputs + lags 1-3, delta from the previous window and slope over the last 6 windows."""
    g = full.groupby("subject", sort=False)[RAW]
    parts = [full[INPUT_FEATURES]]
    for k in (1, 2, 3):
        parts.append(g.shift(k).add_suffix(f"_lag{k}"))
    parts.append((full[RAW] - g.shift(1)).add_suffix("_delta"))

    def slope(x):
        # least-squares slope over the window (ignores missing values)
        t = np.arange(len(x), dtype=float)
        ok = np.isfinite(x)
        return np.polyfit(t[ok], x[ok], 1)[0] if ok.sum() >= 3 else np.nan

    sl = g.rolling(6, min_periods=3).apply(slope, raw=True).reset_index(level=0, drop=True)
    parts.append(sl.sort_index().add_suffix("_slope6"))
    return pd.concat(parts, axis=1)


# ----------------------------------------------------------------------------------
# Decision rules on per-student sequences (rows are in time order within each student)
# ----------------------------------------------------------------------------------
def transform(p, subj, rule):
    """Score used for thresholding: raw p, or a causal rolling mean of the last 2 / 3 windows."""
    if rule in ("roll2", "roll3"):
        k = int(rule[-1])
        return pd.Series(p).groupby(subj).transform(lambda s: s.rolling(k, min_periods=1).mean()).to_numpy()
    return p


def decide(score, subj, rule, thr):
    above = score >= thr
    if rule == "consec2":           # low only when this AND the previous window are above threshold
        prev = pd.Series(above).groupby(subj).shift(1, fill_value=False).to_numpy()
        return above & prev
    return above


def choose_rule(p, y, subj, rules):
    """F1-optimal (rule, threshold) on inner out-of-fold probabilities of the training students."""
    best = (-1.0, "plain", 0.5)
    for r in rules:
        s = transform(p, subj, r)
        for thr in np.unique(np.quantile(s, np.linspace(0.70, 0.995, 40))):
            f = f1_score(y, decide(s, subj, r, thr), zero_division=0)
            if f > best[0]:
                best = (f, r, float(thr))
    return best


# ----------------------------------------------------------------------------------
# One configuration through the outer CV
# ----------------------------------------------------------------------------------
def lr(weight="balanced"):
    cw = "balanced" if weight == "balanced" else {0: 1.0, 1: float(weight)}
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.1, class_weight=cw, max_iter=5000))


def run_config(name, XA, XB, y, y_train, g, outer, weight="balanced", rules=("plain",), hyst=False):
    """XA = features used to TRAIN (training students), XB = features used to PREDICT (label-free).

    y_train = training target (shifted labels in E6); Platt calibration and threshold always use y."""
    score, dec = np.full(len(y), np.nan), np.zeros(len(y), bool)
    inner_f1, picks = [], []
    for fold, (tr, te) in enumerate(outer):
        inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=fold).split(tr, y[tr], g[tr]))
        oof = np.empty(len(tr))
        for itr, ite in inner:
            m = lr(weight).fit(XA.iloc[tr[itr]], y_train[tr[itr]])
            oof[ite] = m.predict_proba(XB.iloc[tr[ite]])[:, 1]
        platt = LogisticRegression().fit(PlattCalibrated.logit(oof), y[tr])
        oof_cal = platt.predict_proba(PlattCalibrated.logit(oof))[:, 1]
        model = PlattCalibrated(lr(weight).fit(XA.iloc[tr], y_train[tr]), platt)
        p = model.predict_proba(XB.iloc[te])[:, 1]
        if hyst:   # E0: exactly the rule of evaluate.py (EMA alpha + hysteresis chosen inside)
            a, thr = E.choose(oof_cal, y[tr], g[tr], E.ALPHAS)
            s, d = E.smooth(p, g[te], a, thr)
            _, d_in = E.smooth(oof_cal, g[tr], a, thr)
            f_in, pick = f1_score(y[tr], d_in, zero_division=0), f"hyst a={a}"
        else:
            f_in, r, thr = choose_rule(oof_cal, y[tr], g[tr], rules)
            s = transform(p, g[te], r)
            d = decide(s, g[te], r, thr)
            pick = r
        score[te], dec[te] = s, d
        inner_f1.append(f_in)
        picks.append(f"{pick} thr={thr:.3f}")
    return {"name": name, "score": score, "dec": dec, "inner_f1": inner_f1, "picks": picks}


# ----------------------------------------------------------------------------------
# Metrics + student-level bootstrap
# ----------------------------------------------------------------------------------
def per_subject(y, score, dec, g):
    """Per-student building blocks, so bootstrap draws can be summed quickly."""
    rows = {}
    for s in np.unique(g):
        i = g == s
        ta, fa = E.alerts(dec[i], y[i], g[i])
        auc = roc_auc_score(y[i], score[i]) if 0 < y[i].sum() < i.sum() else np.nan
        rows[s] = {"tp": int((dec[i] & (y[i] == 1)).sum()), "fp": int((dec[i] & (y[i] == 0)).sum()),
                   "fn": int((~dec[i] & (y[i] == 1)).sum()), "n": int(i.sum()),
                   "brier": float(((np.clip(score[i], 0, 1) - y[i]) ** 2).sum()), "ta": ta, "fa": fa,
                   "auc": auc, "y": y[i], "s": score[i]}
    return rows


def summarise(rows, subjects):
    tp = sum(rows[s]["tp"] for s in subjects); fp = sum(rows[s]["fp"] for s in subjects)
    fn = sum(rows[s]["fn"] for s in subjects); n = sum(rows[s]["n"] for s in subjects)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    yy = np.concatenate([rows[s]["y"] for s in subjects]); ss = np.concatenate([rows[s]["s"] for s in subjects])
    aucs = [rows[s]["auc"] for s in subjects if np.isfinite(rows[s]["auc"])]
    hours = n * E.WINDOW_S / 3600
    return {"F1 (low)": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "Precision": prec, "Recall": rec,
            "PR-AUC": average_precision_score(yy, ss) if yy.any() else np.nan,
            "Within-person AUC": float(np.mean(aucs)) if aucs else np.nan,
            "Brier": sum(rows[s]["brier"] for s in subjects) / n,
            "False alerts/h": sum(rows[s]["fa"] for s in subjects) / hours,
            "True alerts/h": sum(rows[s]["ta"] for s in subjects) / hours}


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    full, ev_rows = load()
    ev = full.iloc[ev_rows].reset_index(drop=True)
    y, g = ev["low"].to_numpy(), ev["subject"].to_numpy()
    outer = list(StratifiedGroupKFold(10, shuffle=True, random_state=42).split(ev, y, g))
    base_X = ev[INPUT_FEATURES]

    # ---- feature sets for E4 / E5 (computed once on the full time-ordered sequence) ----
    rz_cal = robust_z(full, "calib").iloc[ev_rows].reset_index(drop=True)
    rz_exp = robust_z(full, "expanding").iloc[ev_rows].reset_index(drop=True)
    rz_exp_nolow = robust_z(full, "expanding", exclude_low=True).iloc[ev_rows].reset_index(drop=True)
    temp_X = temporal(full).iloc[ev_rows].reset_index(drop=True)
    print(f"features ready {time.time() - t0:.0f}s", flush=True)

    # ---- E6 targets: label of the window k steps later (+) or earlier (-), same student ----
    shifted = {k: full.groupby("subject")["low"].shift(-k).iloc[ev_rows].to_numpy() for k in (-2, -1, 1, 2)}

    cfgs = [
        ("E0 baseline: LR v2 (hysteresis/EMA, as deployed)", dict(XA=base_X, XB=base_X, hyst=True)),
        ("E1 nested F1-optimal threshold", dict(XA=base_X, XB=base_X)),
        ("E2 rolling mean of 2 windows", dict(XA=base_X, XB=base_X, rules=("roll2",))),
        ("E2 rolling mean of 3 windows", dict(XA=base_X, XB=base_X, rules=("roll3",))),
        ("E2 2 consecutive windows above threshold", dict(XA=base_X, XB=base_X, rules=("consec2",))),
        ("E3 positive weight 5", dict(XA=base_X, XB=base_X, weight=5)),
        ("E3 positive weight 10", dict(XA=base_X, XB=base_X, weight=10)),
        ("E3 positive weight 15", dict(XA=base_X, XB=base_X, weight=15)),
        ("E4 median/MAD on calibration minute", dict(XA=rz_cal, XB=rz_cal)),
        ("E4 expanding median/MAD (all past windows)", dict(XA=rz_exp, XB=rz_exp)),
        ("E4 expanding, low windows excluded (train students only)", dict(XA=rz_exp_nolow, XB=rz_exp)),
        ("E5 temporal features (lags, delta, slope)", dict(XA=temp_X, XB=temp_X)),
    ] + [(f"E6 train on label shifted {k:+d} window(s)", dict(XA=base_X, XB=base_X, shift=k)) for k in (-2, -1, 1, 2)]

    results = []
    for name, c in cfgs:
        k = c.pop("shift", 0)
        y_train = y if k == 0 else np.where(np.isnan(shifted[k]), y, shifted[k]).astype(int)   # edge rows keep own label
        res = run_config(name, c.pop("XA"), c.pop("XB"), y, y_train, g, outer,
                         weight=c.get("weight", "balanced"), rules=c.get("rules", ("plain",)), hyst=c.get("hyst", False))
        results.append(res)
        print(f"{name}: F1 {f1_score(y, res['dec']):.3f}  ({time.time() - t0:.0f}s)", flush=True)

    # ---- E7: nested selection across all configurations (by INNER F1 per fold) ----
    sel_score, sel_dec, chosen = np.full(len(y), np.nan), np.zeros(len(y), bool), []
    for f, (tr, te) in enumerate(outer):
        best = max(results, key=lambda r: r["inner_f1"][f])
        sel_score[te], sel_dec[te] = best["score"][te], best["dec"][te]
        chosen.append(best["name"])
    results.append({"name": "E7 nested selection of the best configuration", "score": sel_score, "dec": sel_dec,
                    "inner_f1": [np.nan] * len(outer), "picks": chosen})

    # ---- student bootstrap: point estimates, 95 % CIs and paired differences vs. E0 ----
    subjects = np.unique(g)
    rng = np.random.default_rng(2026)
    draws = [rng.choice(subjects, len(subjects), replace=True) for _ in range(B)]
    per = [per_subject(y, r["score"], r["dec"], g) for r in results]
    boot = [[summarise(pr, d) for d in draws] for pr in per]
    metrics = list(summarise(per[0], subjects))
    long, wide = [], []
    for r, pr, bt in zip(results, per, boot):
        point = summarise(pr, subjects)
        row = {"experiment": r["name"]}
        for m in metrics:
            v = np.array([b[m] for b in bt]); d = v - np.array([b[m] for b in boot[0]])
            lo, hi = np.nanpercentile(v, [2.5, 97.5]); dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
            long.append({"experiment": r["name"], "metric": m, "value": point[m], "ci_low": lo, "ci_high": hi,
                         "diff_vs_E0": point[m] - summarise(per[0], subjects)[m], "diff_ci_low": dlo, "diff_ci_high": dhi})
            row[m] = f"{point[m]:.3f} [{lo:.3f}, {hi:.3f}]"
        row["ΔF1 vs E0 [95% CI]"] = next(f"{x['diff_vs_E0']:+.3f} [{x['diff_ci_low']:+.3f}, {x['diff_ci_high']:+.3f}]"
                                         for x in long[::-1] if x["experiment"] == r["name"] and x["metric"] == "F1 (low)")
        row["tuned inside (per fold)"] = "; ".join(pd.Series(r["picks"]).value_counts().head(3).index)
        wide.append(row)
    pd.DataFrame(long).to_csv(OUT / "results_long.csv", index=False)
    table = pd.DataFrame(wide)
    table.to_csv(OUT / "results_table.csv", index=False)
    pd.set_option("display.width", 400); pd.set_option("display.max_colwidth", 60)
    print(table.drop(columns="tuned inside (per fold)").to_string(index=False))
    print("\nE7 chosen per fold:", chosen)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
