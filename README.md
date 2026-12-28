# 💎 iDiamond: Eye-Tracking Focus Estimation for Online Learners

**Author:** Zahraa Sarhan | **Cohort:** DSB-PT-4-BH | Data Science Capstone

🌐 **Live website:** `<add your deployed link here>`
📊 **Presentation deck:** `<add the file name / link of the final deck>`

---

## 1. Project purpose

Online students often lose focus without noticing it, and teachers cannot see it.
iDiamond estimates a learner's focus **every 10 seconds** from a normal webcam video, using only the eyes and head:
gaze, eye openness, blinks and head movement.

- **Input:** a webcam video or a live webcam.
- **Output:** a focus score (0–100) for each 10-second window, a timeline, and alerts when focus stays low.
- **Data:** the public DAiSEE dataset (8,570 labelled 10-second clips, 109 students). "Low focus" = Engagement level 0 or 1.

## 2. How it works

```
video / webcam → frame quality check → low-light enhancement (CLAHE)
→ MediaPipe FaceLandmarker (478 face + iris landmarks, blendshapes, head pose)
→ per-frame measurements (eye openness, gaze, head angles, blink score)
→ 20 features per 10-s window → personal calibration (first 60 s)
→ Logistic Regression model → focus score
```

- **Personal calibration:** the first 60 seconds are the person's own "normal". Every feature is also measured as a change from that normal, so people with naturally small eyes or many blinks are not punished.
- **Final model:** Logistic Regression on 60 inputs, with calibrated probabilities. A window is "low focus" when the probability is ≥ 0.11.

## 3. Results (official DAiSEE splits)

The model was trained on the Train students, chosen on the Validation students and tested on **21 students it had never seen**.

| Metric (Test, 1,670 windows) | Score |
|---|---|
| Macro-F1 (main metric) | **0.650** |
| Balanced accuracy | 0.750 |
| Accuracy | 0.895 |
| Recall (low focus) | 0.590 |
| Precision (low focus) | 0.257 |
| ROC-AUC | 0.801 |

In plain words, the model catches about **6 in 10** low-focus moments, and about **1 in 4** alerts is a real low-focus moment.
Only about 6% of windows are low focus, so accuracy alone is misleading: a model that always says "focused" gets 95% accuracy but catches nothing.

**Models compared:** Logistic Regression, SVM, XGBoost, Random Forest, an ensemble, Gradient Boosting, and a deep 1D-CNN + BiGRU.
The full comparison is in `MODEL_REPORT.md` and `outputs/capstone.ipynb`.

## 4. How to use the application

### Install

Use Python 3.13.

```bash
pip install -r requirements.txt
```

### Main app (Streamlit)

```bash
streamlit run app.py
```

Open http://localhost:8501.

1. **Log in**, **Sign up**, or use **Quick Demo Access**.
2. Go to **Upload Video** and choose a video of one person facing the camera.
3. The first 60 seconds are used for calibration. After that you get:
   - a focus score for every 10-second window and a chart over time;
   - the share of time with low focus, and the moments when focus dropped;
   - a CSV download of the results.
4. **History** shows your earlier sessions. **How it works** explains the method.

### Live demo (Gradio)

```bash
python neurogaze_app.py
```

Open http://localhost:7861.

- **Live Webcam Feed:** allow camera access and press Start to see your focus in real time.
- **Upload Face/Eye Video:** analyse a recorded video.

Both apps use the same feature extraction (`features.py`) and the same trained model (`model.py`).

## 5. Repository structure

| Path | Purpose |
|---|---|
| `app.py` | Streamlit app (upload, history, how it works) |
| `neurogaze_app.py` | Gradio app (live webcam focus tracking) |
| `features.py` | MediaPipe per-frame measurements and 10-s window features |
| `calibration.py` | Personal 60-s calibration (median / MAD baseline) |
| `model.py` | Model training helpers and `FocusSession` used by both apps |
| `extract_features.py` | Feature extraction for the first (clip-level) model |
| `train.py`, `evaluate.py`, `split_experiment.py` | Build the dataset, evaluate, and run the final experiment on the official splits |
| `cnn_birnn.py` | Deep-learning model (1D-CNN + BiGRU / BiLSTM) |
| `outputs/capstone.ipynb` | Full technical notebook: EDA → preprocessing → models → test → interpretation |
| `outputs/Logistic_Regression.ipynb`, `SVM.ipynb`, `XGBoost.ipynb` | One notebook per model |
| `outputs/focus_model_v2.joblib` | Final trained model used by the apps |
| `outputs/models/face_landmarker.task` | MediaPipe face and iris model |
| `MODEL_REPORT.md` | Model report with all metrics |
| `assets/` | Logo, background image and animations |
| `requirements.txt` | Python packages |

## 6. Data

DAiSEE is not included in this repository (license and size).
Request it from the dataset authors and place it at `DAiSEE/DAiSEE/`.

## 7. Privacy

Everything runs locally. Video frames are analysed in memory and never saved; only the numbers (features and scores) are kept.
An uploaded video is stored in a temporary file only while it is analysed, then deleted.

## 8. Limitations

- DAiSEE labels are per 10-second clip and subjective, and low focus is rare (about 6%).
- The final threshold was set after the Test set had been looked at once, so the Test result above is a second look.
- No personal webcam sessions were recorded; all results come from DAiSEE videos.
- DAiSEE mostly contains young Asian adults, so the model may work less well for other groups.
- Poor lighting, glasses glare and a side camera reduce reliability. Use the score as a hint, not a judgement.
