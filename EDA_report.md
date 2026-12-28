# Exploratory Data Analysis (EDA) Report — DAiSEE

**Target:** `Engagement`, used as a proxy for student focus.
**Deliverables:** `eda.ipynb` (full Jupyter notebook, executed end-to-end without errors) and `eda_figures/` (6 PNG plots).
**Important note:** `features.csv` is **not present** in the folder, so this analysis covers only the labels and the video properties. Section 3 of the notebook (feature EDA) is ready and runs automatically once the file is placed at `DAiSEE/DAiSEE/features.csv`. It was tested end-to-end on a synthetic file.

**Installed libraries:** `opencv-python` (video metadata only), plus `nbconvert` and `ipykernel` (to execute the notebook). The analysis itself uses only `pandas`, `matplotlib` and `scipy`. No original files were modified or deleted.

---

## 1. Data structure

| Split | Subject folders | Video files | avi | mp4 | Label rows | Matched |
|---|---|---|---|---|---|---|
| Train | 70 | 5,481 | 4,975 | 506 | 5,358 | 5,357 |
| Validation | 22 | 1,720 | 1,536 | 184 | 1,429 | 1,429 |
| Test | 21 | 1,866 | 1,720 | 146 | 1,784 | 1,784 |
| **Total** | 113 | **9,067** | 8,231 | 836 | **8,571** | 8,570 |

- Layout: `DataSet/<Split>/<SubjectID>/<ClipID>/<ClipID>.avi|mp4`.
- Label columns: `ClipID, Boredom, Engagement, Confusion, Frustration`. The last one has a trailing space in the raw CSV header (`"Frustration "`).
- `ClipID` includes the file extension (`.avi`/`.mp4`), and its length varies from **8 to 11 digits**. I checked that the first 6 digits match the subject folder name for **every** clip, so the subject-ID rule still holds.

## 2. Key findings

### 2.1 Engagement distribution: severe imbalance
| Level | Train | Validation | Test | All |
|---|---|---|---|---|
| 0 | 34 (0.63%) | 23 (1.61%) | 4 (0.22%) | 61 (0.71%) |
| 1 | 213 (3.98%) | 143 (10.01%) | 84 (4.71%) | 440 (5.13%) |
| 2 | 2,617 (48.84%) | 813 (56.89%) | 882 (49.44%) | 4,312 (50.31%) |
| 3 | 2,494 (46.55%) | 450 (31.49%) | 814 (45.63%) | 3,758 (43.85%) |

- Levels 2 and 3 make up **~94%** of the data; level 0 is under **1%**.
- Imbalance ratio (largest class / smallest class): **77** in Train, **35** in Validation, **220** in Test.
- Test has **only 4 clips** at level 0, so that class can't be evaluated reliably.
- The distribution **differs across splits** (χ² test, p ≈ 8×10⁻³⁶). Validation is clearly less engaged (L3 = 31.5% vs ~46%).

### 2.2 Other states
- Boredom: 0 = 43.2%, 1 = 31.0%, 2 = 22.0%, 3 = 3.8%.
- Confusion: 0 = 67.2%, 1 = 23.3%, 2 = 8.4%, 3 = 1.2%.
- Frustration: 0 = 77.3%, 1 = 17.8%, 2 = 3.8%, 3 = 1.0%.
- Validation shows more boredom (Boredom ≥ 2 = 42% vs ~22% in Train/Test).

### 2.3 Spearman correlation between states
- Engagement ↔ Boredom: **ρ = −0.41** (strongest relationship).
- Engagement ↔ Frustration: −0.20; Engagement ↔ Confusion: −0.13.
- Confusion ↔ Frustration: **+0.43**.
- All correlations are statistically significant (p < 10⁻³⁰) but moderate or weak, so the states are not redundant.

### 2.4 Subjects
- **109 subjects** have labels: Train 69, Validation 19, Test 21.
- Clips per subject: median ~84 (range 1–142). No IQR outliers, but 7 subjects have fewer than 10 clips.
- **No subject appears in more than one split** (checked against both labels and folders), so the official split is subject-independent.
- **η² = 0.135**: about 13.5% of Engagement variance is explained by who the subject is (Kruskal-Wallis across subjects, p ≈ 10⁻¹⁷⁵). Per-subject mean Engagement ranges from 1.6 to 2.9.
- Only 31 of the 109 subjects have any clip at level 0.

### 2.5 Video properties (random sample of 50 clips)
- All clips opened successfully. **30 FPS** and **640×480** in 100% of the sample.
- Duration is ~10 s (300 frames). A few mp4 clips run slightly longer, up to 10.47 s (314 frames).
- File size: avi averages 1.37 MB, mp4 averages 2.55 MB.

## 3. Data quality issues

1. **497 unlabeled videos:**
   - Train: 124 (subject 522129 accounts for 109, subject 459999 for 15).
   - Validation: 291, including **all** 184 mp4 files. Subjects 799402, 769862 and 826382 are entirely unlabeled.
   - Test: 82 (subject 998826).
   - These must be excluded from training and evaluation.
2. **One label with no video:** `2100552061.avi` in Train. It is also listed in `Train.txt` but missing on disk.
3. **`AllLabels.csv` is inconsistent with the split files:**
   - It has 8,925 rows. 415 of them are not in any split file, and 61 split-file rows are missing from it.
   - Where the files overlap, the values are identical.
   - **Recommendation:** use the three split label files, not `AllLabels.csv`.
4. **Formatting quirks:** the header has a trailing space (`"Frustration "`), and `ClipID` includes the extension and has a variable length (8–11 digits). Names must be cleaned before any merge with `features.csv`.
5. **Two video formats** (avi/mp4) with slightly different frame counts. Rates such as blinks/min should be computed from the actual frame count.
6. **Distribution shift:** Validation does not represent Train/Test well.
7. **Very rare classes:** Engagement = 0 (61 clips), and level 3 of Confusion and Frustration (~1% each).
8. **`features.csv` is missing**, so the features have not been analyzed yet.

## 4. Recommendations for next steps

**A. Handling class imbalance**
- Merge levels:
  - Binary: **Low (0+1) = 5.8%** vs **High (2+3) = 94.2%**.
  - Or three classes: (0+1) / 2 / 3.
  - Level 0 on its own can't be learned or evaluated (4 clips in Test).
- Use `class_weight` / inverse-frequency weights, focal loss, or oversampling (e.g. SMOTE on features), applied **within the training set only**.
- Metrics: **Macro-F1**, **Balanced Accuracy** and low-class recall, plus a confusion matrix. Don't rely on Accuracy: a model that always predicts "2" scores ~50%.
- Alternative: treat Engagement as ordinal (ordinal regression, or regression with rounding) and report QWK.

**B. Data splitting strategy**
- **Keep the split subject-independent.**
  - Any cross-validation should use **GroupKFold / StratifiedGroupKFold grouped by `subject`**.
  - Subject identity explains ~13.5% of target variance, so mixing one subject's clips across folds would leak information and inflate scores.
- Because of the Validation shift:
  - Preferred: merge Train + Validation and run StratifiedGroupKFold on them (88 subjects), keeping Test for the final evaluation only.
  - At minimum: report results on both Validation and Test.
- Exclude the 497 unlabeled videos and the orphan label.

**C. Once `features.csv` is available**
- Run Section 3 of the notebook as is: place the file in `DAiSEE/DAiSEE/`, or set the `EDA_FEATURES_PATH` environment variable.
- If features such as EAR show a high between-subject variance share (η²), apply **per-subject normalization** (z-score within subject). This is very common with eye metrics.
- Drop or merge feature pairs with |ρ| > 0.85.
- Handle clips with `face_missing` > 0.5 (filter them, or keep the value as a separate feature) based on the result of Section 3.6.
- Consider Boredom as an auxiliary (multi-task) target, since it is the state most correlated with Engagement (ρ = −0.41).
