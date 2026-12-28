"""
model.py: focus scoring for the app (model v2).

Pieces
  * RuleModel      transparent, hand-weighted score on personal z-scores (no training of
                   the weights; only a monotone Platt mapping to a probability is fitted)
  * make_ml_model  Logistic Regression / HistGradientBoosting, probability-calibrated
  * FocusSession   what the app uses: 60-s personal calibration -> window features ->
                   P(low focus) -> EMA smoothing -> hysteresis decision

The saved model (outputs/focus_model_v2.joblib) is a dict with the same keys the app has
always read: "pipeline" (predict_proba), "threshold" (on P(low focus)) and "features".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

from calibration import build_baseline, population_baseline, zscores
from features import WINDOW_FEATURES, split_windows, window_features

PROJECT = Path(__file__).resolve().parent
MODEL_FILE_V2 = PROJECT / "outputs" / "focus_model_v2.joblib"

Z_FEATURES = [f + "_z" for f in WINDOW_FEATURES]       # change vs. the user's own normal
# Model input: personal z-scores (within-person change) + the window features themselves
# (absolute level, e.g. eyes 30 % closed is meaningful for anyone)
INPUT_FEATURES = Z_FEATURES + list(WINDOW_FEATURES)

# ----------------------------------------------------------------------------------
# Transparent rule-based baseline
# Positive weight = more of this feature (vs. the user's own normal) -> higher low-focus risk.
# ----------------------------------------------------------------------------------
RULE_WEIGHTS = {
    "on_screen_z": -0.30,      # less time looking at the screen zone
    "head_off_z": 0.15,        # head turned away from the usual position
    "gaze_disp_z": 0.10,       # gaze wandering more than usual
    "sacc_rate_z": 0.05,       # more jumps of the eyes
    "fix_dur_z": -0.05,        # shorter fixations (less steady reading / watching)
    "perclos_z": 0.10,         # eyes more closed (fatigue)
    "long_closures_z": 0.05,   # closures >= 1 s (drowsiness)
    "openness_z": -0.05,       # eyes less open than usual
    "head_move_z": 0.10,       # fidgeting / moving around
    "face_missing_z": 0.05,    # leaving the camera
}


class RuleModel(BaseEstimator, ClassifierMixin):
    """Weighted sum of clipped z-scores -> probability via a fitted logistic (Platt) mapping."""

    def __init__(self, weights=None):
        self.weights = weights

    def raw(self, X):
        w = self.weights or RULE_WEIGHTS
        Z = X[list(w)].astype(float).clip(-4, 4).fillna(0.0)   # missing = "as usual"
        return Z.to_numpy() @ np.array(list(w.values()))

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.platt_ = LogisticRegression().fit(self.raw(X).reshape(-1, 1), y)
        return self

    def predict_proba(self, X):
        return self.platt_.predict_proba(self.raw(X).reshape(-1, 1))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_ml_model(kind: str = "hgb", calibrate_cv=None):
    """ML model on INPUT_FEATURES. calibrate_cv = list of (train, test) index splits (grouped)."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "lr":
        base = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
    else:   # gradient boosting: handles NaN itself, shallow trees + strong regularisation (small data)
        base = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250,
                                              min_samples_leaf=60, l2_regularization=1.0,
                                              class_weight="balanced", random_state=42)
    if calibrate_cv is None:
        return base
    # Balanced class weights distort probabilities -> recalibrate them (sigmoid = stable on few positives)
    return CalibratedClassifierCV(base, method="sigmoid", cv=calibrate_cv)


class PlattCalibrated(BaseEstimator, ClassifierMixin):
    """Fitted base model + logistic map learned on its OUT-OF-FOLD scores -> calibrated P(low focus).

    Class weights ("balanced") make raw scores too high; the map brings them back to real
    probabilities without refitting the base model several times.
    """

    def __init__(self, base, platt):
        self.base, self.platt = base, platt
        self.classes_ = np.array([0, 1])

    @staticmethod
    def logit(s):
        s = np.clip(np.asarray(s, float), 1e-4, 1 - 1e-4)
        return np.log(s / (1 - s)).reshape(-1, 1)

    def fit(self, X=None, y=None):
        # already fitted by fit_calibrated(); present so sklearn tools accept the object
        return self

    def predict_proba(self, X):
        return self.platt.predict_proba(self.logit(self.base.predict_proba(X)[:, 1]))


def fit_calibrated(make_base, X, y, splits):
    """Out-of-fold scores on grouped splits -> Platt map; base refitted on all rows.

    Returns (calibrated model, calibrated out-of-fold probabilities)."""
    oof = np.empty(len(y))
    for tr, te in splits:          # make_base() returns a fresh, unfitted model every time
        oof[te] = make_base().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    platt = LogisticRegression().fit(PlattCalibrated.logit(oof), y)
    model = PlattCalibrated(make_base().fit(X, y), platt)
    return model, platt.predict_proba(PlattCalibrated.logit(oof))[:, 1]


# ----------------------------------------------------------------------------------
# Temporal smoothing + hysteresis
# ----------------------------------------------------------------------------------
class Smoother:
    """EMA of P(low focus) + hysteresis: low when EMA >= on, back to normal when EMA < off."""

    def __init__(self, alpha: float, on: float, off: float):
        self.alpha, self.on, self.off = alpha, on, off
        self.ema, self.low = None, False

    def update(self, p: float):
        if not np.isfinite(p):
            return self.ema, self.low                     # no face: keep the last state
        self.ema = p if self.ema is None else self.alpha * p + (1 - self.alpha) * self.ema
        if not self.low and self.ema >= self.on:
            self.low = True
        elif self.low and self.ema < self.off:
            self.low = False
        return self.ema, self.low


# ----------------------------------------------------------------------------------
# Session: what app.py calls
# ----------------------------------------------------------------------------------
class FocusSession:
    """One user session (live webcam or uploaded video).

    The first `calibration_s` seconds build the personal baseline; those windows are still
    scored (with the population baseline) but flagged calibration=True.
    """

    def __init__(self, model: dict, calibrate: bool = True):
        self.m = model
        self.window_s = model.get("window_s", 10.0)
        self.calibration_s = model.get("calibration_s", 60.0) if calibrate else 0.0
        self.base = population_baseline(model["population"])
        self.pop_base = population_baseline(model["population"])   # general baseline (pop_* features)
        self.needs_pop = any(f.startswith("pop_") for f in model["features"])
        self.calib_records = []
        self.calibrated = not calibrate
        self.smoother = Smoother(model["ema_alpha"], model["threshold"], model["threshold_off"])

    @property
    def warning(self):
        # first calibration message (camera to the side, too dark, face not visible), if any
        return self.base.messages[0] if self.base.messages else None

    def score_window(self, records, start_s: float) -> dict:
        in_calib = start_s + self.window_s <= self.calibration_s + 1e-6
        if in_calib:
            self.calib_records += records
        elif not self.calibrated:
            self.base = build_baseline(self.calib_records, self.m["population"], self.window_s)
            self.calibrated = True
            # start smoothing / alert state fresh: calibration-minute scores used general settings
            self.smoother = Smoother(self.m["ema_alpha"], self.m["threshold"], self.m["threshold_off"])
        feats = window_features(records, self.base.ref)
        out = {**feats, "calibration": in_calib, "baseline": self.base.source}
        out["face_detected"] = bool(np.isfinite(feats["face_missing"]) and feats["face_missing"] < 0.9
                                    and np.isfinite(feats["on_screen"]))
        if not out["face_detected"]:
            out.update(p_raw=np.nan, p_low=np.nan, focus_score=np.nan, low_focus=None)
            return out
        row = {**zscores(feats, self.base), **feats}
        if self.needs_pop:
            # same window measured against the general (population) on-screen zone, as in training
            pop = window_features(records, self.pop_base.ref)
            row.update({f"pop_{f}": v for f, v in pop.items()})
            row.update({f"pop_{f}": v for f, v in zscores(pop, self.pop_base).items()})
        X = pd.DataFrame([row])[self.m["features"]]
        p = float(self.m["pipeline"].predict_proba(X)[0, 1])
        ema, low = self.smoother.update(p)
        out.update(p_raw=p, p_low=ema, focus_score=round(100 * (1 - ema), 1), low_focus=bool(low))
        return out

    def score_records(self, records) -> list:
        """Upload mode: whole video. Calibrate on the first 60 s only if the video is long enough."""
        if records and records[-1]["t"] < self.calibration_s + 30:
            self.calibration_s, self.calibrated = 0.0, True      # short video: population baseline
        rows = []
        for start, w in split_windows(records, self.window_s, self.window_s / 2):
            rows.append({"start_s": start, "end_s": start + self.window_s, **self.score_window(w, start)})
        return rows


def load_model(path=MODEL_FILE_V2) -> dict:
    import joblib
    return joblib.load(path)
