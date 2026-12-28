# iDiamond focus model v2: report

*16 Dec 2026, updated 17 Dec 2026 (robust median/MAD baseline, see §4.5) and 22 Dec 2026 (retrained with the official Train / Validation / Test splits, see §10: this is the model now in the app). Model v2 replaces the v1 ensemble in the app; the UI is unchanged.*

## 1. What changed

| | v1 (old) | v2 (new) |
|---|---|---|
| Features | 12 per 10-s clip, frame-count based (assumed exactly 15 fps) | 20 per 10-s window, **timestamp based** (any FPS) |
| Gaze | iris between corners / eyelids | iris in the eye's own rotation-invariant frame, both eyes weighted by visibility, plus MediaPipe gaze/blink blendshapes |
| New signals | none | fixations (I-VT), saccade rate, look-down time, head roll, long eye closures (≥ 1 s), PERCLOS-P80 |
| Frame quality | none | brightness, sharpness, face size, face inside frame, yaw ≤ 45°; bad frames skipped; dark frames enhanced (CLAHE) |
| 60-s calibration | display only (did not change the score) | **personal baseline**: open-eye EAR, personal on-screen zone, saccade threshold, feature median/MAD → z-scores; validity check + warnings |
| Score | rank average of 3 models (not a probability) | **calibrated probability** of low focus (Platt scaling on out-of-fold scores) |
| Alerts | 3 raw low windows in a row | P ≥ threshold for 3 windows in a row (now P ≥ 0.110, see §10 threshold fix); state reset after calibration |

Code: `features.py`, `calibration.py`, `model.py`, `train.py`, `evaluate.py`, `record_session.py`.
The app calls `FocusSession` (model.py) from the same places as before (`analyse_video`, `LiveScorer`).

## 2. Evaluation protocol (honest)

- DAiSEE, 8,570 clips, 109 students; low focus = Engagement 0–1 (5.8 %).
- **10-fold StratifiedGroupKFold by student**: no person is ever in both train and test.
- Each student's first 6 clips are the simulated 60-s calibration and are **not scored** → 7,940 test windows.
- Everything tuned (decision threshold, EMA strength, probability calibration) is chosen **inside the training students** of each fold (inner grouped 5-fold), never on test students.
- The old pipeline is refitted per fold with the same protocol (its hyperparameters were tuned in the original notebooks on Train + Validation students, a small advantage for v1).
- Alerts are simulated per student with clips in time order; "false alert" = none of the 3 triggering windows is truly low.

## 3. Results (out-of-fold, 7,940 windows)

| Method | Accuracy | Macro-F1 | F1 (low) | Precision (low) | Recall (low) | ROC-AUC | Within-person AUC | PR-AUC | Brier | False alerts / h | True alerts / h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Old pipeline (v1 ensemble) | 0.904 | 0.602 | 0.255 | 0.228 | 0.289 | 0.714 | 0.663 | 0.177 | 0.050 | 0.68 | 1.00 |
| Rule-based v2 (transparent) | 0.836 | 0.556 | 0.203 | 0.140 | **0.369** | 0.692 | **0.683** | 0.148 | 0.051 | 3.13 | **1.72** |
| **ML v2: Logistic Regression (chosen)** | **0.927** | **0.628** | **0.294** | **0.324** | 0.269 | **0.744** | 0.680 | **0.233** | **0.049** | **0.41** | 0.77 |
| ML v2: Gradient Boosting | 0.894 | 0.599 | 0.254 | 0.211 | 0.320 | 0.717 | 0.678 | 0.199 | 0.050 | 0.86 | 1.27 |
| ML v2: Gradient Boosting, z-scores only | 0.877 | 0.577 | 0.221 | 0.173 | 0.307 | 0.699 | 0.681 | 0.172 | 0.051 | 1.36 | 0.91 |
| ML v2: Gradient Boosting, no personal calibration | 0.901 | 0.609 | 0.271 | 0.233 | 0.324 | 0.714 | 0.672 | 0.180 | 0.050 | 0.59 | 1.04 |

Confusion matrices (rows = true, columns = predicted [ok, low]):

| Method | TN | FP | FN | TP |
|---|---|---|---|---|
| Old pipeline (v1) | 7050 | 440 | 320 | 130 |
| ML v2: Logistic Regression | 7237 | 253 | 329 | 121 |

**What improved (v2 LR vs v1):**
- F1 (low) 0.255 → 0.294;
- PR-AUC +32 % (0.177 → 0.233);
- ROC-AUC 0.714 → 0.744;
- precision of low-focus flags 0.228 → 0.324 (about 1 in 3 flags is real);
- **false alerts −40 % (0.68 → 0.41 per hour)**, i.e. about one false alert every 2.5 hours;
- the probabilities are calibrated (Brier 0.049).

**Trade-off:** the new model flags less, so recall is 0.27 vs 0.29 and there are fewer true alerts per hour.

*(The v1 row differs slightly from the first version of this report because the outer folds are re-drawn when the dataset is rebuilt; the protocol is identical.)*

## 4. Honest findings

1. **Labels limit accuracy.** DAiSEE "low engagement" is partly a property of the *person*. Knowing only how often a student's other clips are low already gives AUC 0.73. Much of any model's DAiSEE score is recognising "people who look disengaged", not *moments* of distraction.
2. **Personal calibration helps less on DAiSEE than it will live.** Removing between-person differences (z-scores only) loses that person-level signal (PR-AUC 0.158). The best model therefore uses **both** absolute features and personal z-scores. The **within-person AUC** (can the model tell a student's own distracted moments from their focused ones) is higher for v2 than v1 (0.680 vs 0.663).
3. **Calibration matters for camera position.** On a student whose camera sits off-centre, the general zone said "not looking at the screen" (on-screen 0.0–0.03). The personal zone correctly said 1.0. DAiSEE students mostly face the camera, so this benefit is barely visible in the table.
4. **Smoothing:** low focus rarely lasts more than one 10-s clip in DAiSEE (P(low | previous low) = 0.165). EMA smoothing therefore did not help (alpha = 1, no EMA). "3 windows in a row" is what cuts false alerts.

| Alert rule (v2 LR, no EMA) | False alerts / h | True alerts / h |
|---|---|---|
| after 1 low window | 7.62 | 3.31 |
| after 2 in a row | 1.04 | 1.63 |
| **after 3 in a row (app)** | **0.27** | **0.82** |

5. **F1 experiments for the low class** (`f1_experiments.py`, results in `outputs/v2/f1_experiments/`). Same outer folds, all tuning on training students only, 95 % CIs by resampling students (1,000×), paired differences vs the previous LR:
   - nested F1-optimal threshold +0.008, class weights 5/10/15 +0.004 to +0.012: inside the noise (CI ≈ ±0.02);
   - temporal smoothing (rolling 2/3, 2-consecutive), lag/delta/slope features, and shifting labels ±1/±2 windows all **lowered** F1 (−0.02 to −0.08), as expected from labels that barely persist in time;
   - nested selection over all configurations (the honest "pick the best" estimate): +0.003 [−0.014, +0.021];
   - **median/MAD personal baseline on the calibration minute**: same F1 but **precision +0.055 [+0.012, +0.100]** and fewer false alerts. Because it was spotted on these results, it was re-checked on **3 new random student splits** (precision 0.276 → 0.320, false alerts −46 %, F1 0.289 → 0.297) before being adopted;
   - not possible with DAiSEE: "same time of day" deviation (one session per student); the "last hour" slope was done over the last 6 windows.

   Conclusion: tuning cannot move F1 much further; **better labels** (own sessions) are the next lever.

## 5. What drives the score

Grouped permutation importance for the chosen model: the drop in PR-AUC when a feature *and* its z-score are shuffled, on held-out students.

| Feature | PR-AUC drop | Meaning |
|---|---|---|
| blink_bs | 0.045 | MediaPipe eye-closure score (eyes heavier = risk) |
| gaze_disp | 0.041 | gaze wandering |
| gaze_y_std | 0.027 | vertical gaze variation |
| head_off | 0.024 | head turned away from the usual position |
| fix_rate | 0.023 | fixations per second |
| sacc_rate | 0.021 | eye jumps per second |
| perclos | 0.020 | time with eyes > 80 % closed (fatigue) |
| face_missing | 0.010 | leaving the camera |

Low-importance features (head_move, roll_std, long_closures, on_screen) hardly vary in DAiSEE, where students sit still facing the camera. They are kept for live use.

## 6. Rule-based baseline (transparent)

Risk = weighted sum of clipped personal z-scores, mapped to a probability (`model.RULE_WEIGHTS`):

- on-screen −0.30, head-off +0.15;
- gaze dispersion +0.10, saccades +0.05, fixation duration −0.05;
- PERCLOS +0.10, long closures +0.05, openness −0.05;
- head movement +0.10, face missing +0.05.

It ranks moments within a person about as well as the ML models (within-person AUC 0.683), but it raises too many alerts (3.1 per hour). It stays in the code as a documented reference.

## 7. Robustness (synthetic, 30 DAiSEE test clips × 7 conditions)

"corr" = agreement of the window feature with the normal recording of the same clip.

| Condition | Face found | Usable frames | PERCLOS corr | Blink rate corr | Gaze disp. corr | Head move corr |
|---|---|---|---|---|---|---|
| normal | 100 % | 93 % | 1.00 | 1.00 | 1.00 | 1.00 |
| dim light (25 % brightness + noise) | 100 % | 89 % | 0.33 | 0.57 | 0.91 | 0.98 |
| very dim (12 %) | 77 % | 3 % | n/a | n/a | n/a | n/a |
| blur (cheap webcam) | 100 % | 50 % | 0.33 | 0.72 | 0.85 | 0.99 |
| far from camera (half size) | 74 % | 74 % | 0.93 | 0.94 | 0.93 | 0.98 |
| partial face (bottom 38 % hidden) | 57 % | 36 % | 0.27 | 0.64 | 0.93 | 0.91 |
| low FPS (5 fps) | 100 % | 94 % | 0.88 | 0.80 | 0.99 | 0.97 |

- **Low FPS:** the timestamp-based features stay stable at 5 fps (v1 assumed exactly 15 fps).
- **Dim light:** low-light enhancement keeps the face found in dim light. Gaze and head features hold up, but eye-closure features degrade.
- **Very dim light and heavy blur:** the quality check rejects the bad frames. The app then shows "no score" instead of a wrong score, and calibration warns that the room is dark.
- **Glasses and looking down at notes** cannot be simulated. Record them with `record_session.py` (conditions `glasses`, `notes`) and check them with `python evaluate.py sessions`.

## 8. Limits and next steps

- **No personal webcam sessions were recorded.** All training and evaluation use DAiSEE only; `record_session.py` is ready but unused, so performance on real home webcams (glasses, notes, dim rooms) is not measured.

- DAiSEE labels are coarse and person-dependent. The next gain will come from **your own labelled sessions**: `record_session.py` asks "Were you focused?" every 2 minutes, and `train.py dataset` + `train.py fit` add those windows to training, grouped by person.
- 3–5 people × 10 minutes in normal light, dim light, with glasses and at different distances would validate the robustness claims on real webcams.
- Results are a hint, not a judgement: about 1 in 3 low-focus flags is a real low-focus moment.

## 9. Reproduce

```
python train.py extract --workers 5    # DAiSEE -> outputs/frames_v2/*.parquet  (~1-3 h, resumable)
python train.py dataset                # -> outputs/v2/dataset.parquet
python evaluate.py cv                  # -> outputs/v2/metrics_table.csv, chosen.json, ...
python train.py fit                    # -> outputs/focus_model_v2.joblib (used by app.py)
python evaluate.py robustness          # -> outputs/v2/robustness_summary.csv
```

## 10. Retraining with the official splits (22 Dec 2026, model now in the app)

**Data check.** 9,067 DAiSEE videos are on disk (Train 5,481, Validation 1,720, Test 1,866). 8,570 have labels and **all 8,570 were already used** by the previous model. The other 497 (Train 124, Validation 291, Test 82) have no label and cannot be used without inventing labels. So no new videos could be added; the work focused on features, class imbalance and tuning.

**Protocol (no leakage).**
- Official splits: Train 69 students, Validation 19, Test 21; **no student is in two splits** (checked).
- The population baseline of the features was rebuilt from **Train videos only** (before, it used all videos).
- Models fitted on Train; feature set, model, imbalance handling, hyperparameters and threshold chosen on **Validation** (Macro-F1).
- Final model refitted on Train + Validation, with the probability threshold chosen on Validation; **Test used once**, for this model and the current recipe only.
- Each student's first 6 clips are the calibration minute and are not scored: 4,955 / 1,315 / 1,670 windows (212 / 155 / 83 low).

**Search: 4 feature sets × 28 models = 112 settings** (`split_experiment.py`, results in `outputs/v2/splits/`).

| Feature set (best setting) | Val Macro-F1 | Val balanced acc. | Val F1 (low) | Val PR-AUC |
|---|---|---|---|---|
| v2 (current, 40 inputs) | 0.623 | 0.628 | 0.338 | 0.267 |
| **v2 + population view (60)** | **0.625** | 0.634 | 0.338 | **0.281** |
| v2 + v1 + population (72) | 0.619 | 0.641 | 0.330 | 0.275 |
| v2 + v1 features (52) | 0.612 | 0.607 | 0.311 | 0.260 |

| Model / imbalance handling (best setting) | Val Macro-F1 |
|---|---|
| **LR, no class weights + tuned threshold** | **0.625** |
| LR, balanced weights | 0.619 |
| LR, positive weight 5 | 0.616 |
| LR + SMOTE | 0.610 |
| Gradient boosting, balanced | 0.617 |
| Gradient boosting, no weights | 0.606 |

Tuning the decision threshold already handles the imbalance; class weights and SMOTE added nothing.

**Comparison: new model vs current recipe** (same protocol; the current *deployed* file was trained on all 109 students, Test included, so it cannot be scored fairly on Validation or Test; its recipe, LR C = 0.1 balanced on the v2 features, was retrained on Train instead).

| | Val Macro-F1 | Val balanced acc. | Test Macro-F1 | Test balanced acc. | Test F1 (low) | Test precision | Test recall | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| Current recipe (LR C = 0.1, balanced, v2) | 0.616 | 0.610 | 0.500 | 0.717 | 0.193 | 0.111 | 0.747 | 0.809 | 0.312 |
| **New: LR C = 0.03, no weights, v2 + population** | **0.625** | **0.621** | **0.510** | **0.720** | **0.200** | 0.116 | 0.735 | 0.801 | 0.325 |

Test confusion matrices (rows = true ok / low, columns = predicted ok / low):

| | TN | FP | FN | TP |
|---|---|---|---|---|
| Current recipe | 1089 | 498 | 21 | 62 |
| New model | 1120 | 467 | 22 | 61 |

**Decision.** The new model is better on Validation (Macro-F1 +0.009, balanced accuracy +0.011), so it **replaced** the app model; the old one is kept as `outputs/focus_model_v2_backup_2026-12-22.joblib`. The gain is small: the 95 % CI of the Validation difference (bootstrap over students) is [−0.013, +0.030], so it is not clearly better.

**Honest findings.**
- **Ranking is good on new students** (Test ROC-AUC 0.80, PR-AUC 0.33, higher than in cross-validation).
- **The threshold does not transfer well.** Validation has 11.8 % low windows, Test only 5.0 %. The threshold chosen on Validation is therefore low (P ≥ 0.060, app score < 94), and on Test the model flags about 31 % of windows: it catches 3 in 4 low moments, but only about 1 in 9 flags is real. The threshold was not tuned on Test; instead the way it is chosen was fixed (see *Threshold fix* below).
**Threshold fix (22 Dec 2026, model now in the app).** The model is unchanged; only its threshold is now chosen as the Macro-F1 optimum on the final model's **out-of-fold probabilities over all 88 Train + Validation students** (low rate 5.8 %), instead of on Validation alone (11.8 %). New threshold P ≥ 0.110 (app score < 89).

| Test, threshold fix | Macro-F1 | Balanced acc. | F1 (low) | Precision | Recall | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|
| Current recipe | 0.683 | 0.722 | 0.404 | 0.342 | 0.494 | 1508 | 79 | 42 | 41 |
| **New model (in the app)** | 0.650 | **0.750** | 0.358 | 0.257 | **0.590** | 1445 | 142 | 34 | 49 |

- The model now flags 11 % of Test windows (was 31 %): it catches about 6 in 10 low moments and about 1 in 4 flags is real.
- **Caveat:** this fix was made *after* Test had been seen once, so these Test numbers are a second look, not an untouched estimate.
- With this threshold the current recipe has the higher Test Macro-F1 (0.683 vs 0.650) and the new model the higher balanced accuracy (0.750 vs 0.722). The model choice was **not** changed on the basis of Test: it stays the Validation winner. The two are within noise of each other.

- The earlier model reported F1 (low) 0.29 in grouped 10-fold CV over all students; the numbers here are lower mainly because the official Validation/Test splits differ strongly in how often low focus occurs, and because one fixed split is noisier than 10 folds.

Reproduce:

```
python train.py dataset --pop-split Train --out outputs/v2/splits/dataset.parquet
python split_experiment.py            # -> outputs/v2/splits/*.csv, focus_model_split.joblib
python split_experiment.py --threshold oof   # threshold fix -> focus_model_split_oof.joblib (in the app)
```

