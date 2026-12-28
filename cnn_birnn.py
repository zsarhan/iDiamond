"""
cnn_birnn.py: 1D-CNN + BiGRU (or BiLSTM) for eye-tracking focus estimation (model 4).

Why this model?
  The other models (Logistic Regression, gradient boosting, the v1 ensemble) only see a
  SUMMARY of each 10-s window (e.g. "PERCLOS = 0.12"). This model sees the raw frame-by-frame
  signal (150 frames per window) and can learn the patterns itself:
    * the Conv1d layers learn SHORT patterns (a blink, a quick glance away, a head turn),
    * the bidirectional GRU/LSTM learns how these patterns follow each other over the window.

Input : X (N, T, F) float sequences  (N windows, T time steps per window, F features per frame)
        y (N,)      integer labels   (0 = focused, 1 = low focus; more classes also work)
        groups (N,) user / session id (GroupKFold: no person is in train and test of a fold)

Pipeline per outer fold
  1. GroupKFold split (subject-independent: the model is always tested on NEW people).
  2. Inside the TRAINING fold, a few students are held out (grouped) as the checkpoint
     set: the best epoch is chosen on their Macro-F1. The outer test fold is never used
     for any choice, so its scores are honest (no leakage).
  3. StandardScaler fitted on the training fold only (per feature, over all time steps).
  4. Model: 2 x Conv1d (BatchNorm, GELU, Dropout) -> BiGRU/BiLSTM -> mean+max pooling
     -> linear head. AdamW optimiser, class-weighted cross-entropy, early stopping.
  5. Accuracy, Macro-F1, Weighted-F1, classification report and confusion matrix
     per fold and over all out-of-fold predictions.

Use with your own arrays:
    from cnn_birnn import Config, cross_validate
    cross_validate(X, y, groups, Config(rnn="lstm"))

Run on the DAiSEE frame data of this project (150 frames per 10-s clip):
    python cnn_birnn.py                 # BiGRU
    python cnn_birnn.py --rnn lstm      # BiLSTM
"""

# ----------------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------------
import argparse                      # command-line options (--rnn, --epochs)
import time                          # elapsed time in the progress messages
from dataclasses import dataclass    # compact settings class (Config)
from pathlib import Path             # file paths that work on Windows and Mac/Linux

import numpy as np                   # arrays and maths
import torch                         # PyTorch: tensors, training
import torch.nn as nn                # PyTorch layers (Conv1d, GRU, LSTM, Linear, ...)
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit   # person-grouped splits
from torch.utils.data import DataLoader, TensorDataset              # mini-batches for training

PROJECT = Path(__file__).resolve().parent          # folder of this script = project folder
OUT = PROJECT / "outputs" / "cnn_birnn"            # checkpoints and predictions are saved here


# ==================================================================================
# 1. Settings
# ==================================================================================
@dataclass
class Config:
    """All hyperparameters in one place, so an experiment = one Config(...)."""
    rnn: str = "gru"            # "gru" -> BiGRU, "lstm" -> BiLSTM (the toggle)
    conv_channels: int = 64     # number of filters (pattern detectors) in each Conv1d layer
    kernel: int = 5             # each filter looks at 5 frames = 1/3 s at 15 fps: short eye / head movements
    hidden: int = 64            # RNN memory size per direction (forward and backward -> 2 x 64)
    dropout: float = 0.3        # randomly switch off 30 % of units in training: less overfitting
    lr: float = 1e-3            # learning rate of AdamW (step size of the weight updates)
    weight_decay: float = 1e-2  # AdamW weight decay: keeps weights small (regularisation)
    batch: int = 64             # windows per training step
    epochs: int = 25            # maximum passes over the training data
    patience: int = 5           # early stopping: stop after 5 epochs without a better checkpoint Macro-F1
    n_splits: int = 5           # outer GroupKFold folds
    ckpt_share: float = 0.15    # share of TRAINING students held out to choose the best epoch
    seed: int = 42              # random seed: the same run gives the same result


# ==================================================================================
# 2. Scaling (fit on the training fold only)
# ==================================================================================
class SequenceScaler:
    """StandardScaler for 3-D data (N, T, F).

    sklearn's StandardScaler expects 2-D data, so the windows and time steps are stacked:
    every feature gets ONE mean and ONE standard deviation over all frames of the training
    students. NaN values (frames without a face) are ignored when fitting and become 0
    (= the training mean) after scaling, so the network never sees NaN.
    """

    def fit(self, X):
        flat = X.reshape(-1, X.shape[-1])                      # (N*T, F): one row per frame
        self.mean_ = np.nanmean(flat, axis=0)                  # per-feature mean, NaN ignored
        self.std_ = np.nanstd(flat, axis=0)                    # per-feature spread, NaN ignored
        # a feature that never changes (or is all NaN) would divide by 0 -> use 1 instead
        self.std_[~np.isfinite(self.std_) | (self.std_ < 1e-8)] = 1.0
        self.mean_[~np.isfinite(self.mean_)] = 0.0
        return self

    def transform(self, X):
        Z = (X - self.mean_) / self.std_                       # z-score: (value - mean) / std
        # missing frames -> 0 (the average frame); float32 = what PyTorch layers expect
        return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# ==================================================================================
# 3. Model
# ==================================================================================
class CNN1D_BiRNN(nn.Module):
    """Conv1d x 2 (local patterns) -> bidirectional GRU/LSTM (longer context) -> pooling -> head."""

    def __init__(self, n_features, n_classes, cfg: Config):
        super().__init__()
        c = cfg.conv_channels
        pad = cfg.kernel // 2                               # padding keeps the sequence length T unchanged
        # --- Convolution block: learns short-term movement patterns -------------------
        # Conv1d slides each filter along the time axis; it needs (batch, features, time).
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, c, cfg.kernel, padding=pad),  # layer 1: raw features -> 64 pattern maps
            nn.BatchNorm1d(c),                                   # normalise each map: faster, stabler training
            nn.GELU(),                                           # smooth non-linearity (like ReLU, softer at 0)
            nn.Dropout(cfg.dropout),                             # regularisation
            nn.Conv1d(c, c, cfg.kernel, padding=pad),            # layer 2: combinations of layer-1 patterns
            nn.BatchNorm1d(c), nn.GELU(), nn.Dropout(cfg.dropout),
        )
        # --- Recurrent block: reads the pattern sequence forwards AND backwards ---------
        rnn_cls = nn.LSTM if cfg.rnn.lower() == "lstm" else nn.GRU   # the GRU / LSTM toggle
        self.rnn = rnn_cls(c, cfg.hidden, batch_first=True, bidirectional=True)
        # --- Classification head ----------------------------------------------------------
        # pooling gives mean (2 x hidden) + max (2 x hidden) = 4 x hidden numbers per window
        self.head = nn.Sequential(
            nn.Linear(4 * cfg.hidden, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, n_classes),                    # one score (logit) per class
        )

    def forward(self, x):                                   # x: (batch, T, F)
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)    # to (batch, F, T) for Conv1d, then back to (batch, T, 64)
        h, _ = self.rnn(h)                                  # (batch, T, 2 x hidden): forward + backward states
        # Pooling over time: the MEAN describes the whole window, the MAX keeps the strongest
        # moment (e.g. one long eye closure), so a short event is not averaged away.
        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=1)
        return self.head(pooled)                            # class logits (softmax is applied later)


# ==================================================================================
# 4. Training and evaluation helpers
# ==================================================================================
def _loader(X, y, batch, shuffle):
    """numpy arrays -> PyTorch DataLoader that yields mini-batches (shuffled for training)."""
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y.astype(np.int64)))  # labels must be int64
    return DataLoader(ds, batch_size=batch, shuffle=shuffle)


@torch.no_grad()                                            # no gradients needed: faster, less memory
def predict(model, X, batch=256):
    """Class predictions + class probabilities for an already scaled array."""
    model.eval()                                            # evaluation mode: dropout off, BatchNorm fixed
    probs = []
    for i in range(0, len(X), batch):                       # in chunks, so memory stays small
        probs.append(torch.softmax(model(torch.from_numpy(X[i:i + batch])), dim=1).numpy())
    p = np.concatenate(probs)                               # (N, n_classes) probabilities
    return p.argmax(1), p                                   # predicted class = highest probability


def train_one(X_tr, y_tr, X_ck, y_ck, n_classes, cfg, ckpt_path):
    """Train on (X_tr, y_tr); keep the epoch with the best Macro-F1 on the checkpoint set (X_ck, y_ck)."""
    torch.manual_seed(cfg.seed)                             # same initial weights every run
    model = CNN1D_BiRNN(X_tr.shape[-1], n_classes, cfg)
    # Class weights ("balanced"): rare classes count more in the loss.
    # weight_c = N / (n_classes * count_c) -> low focus (6 %) gets about 8x the weight of focused.
    counts = np.bincount(y_tr, minlength=n_classes)
    weights = torch.tensor(len(y_tr) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_f1, best_epoch, wait = -1.0, 0, 0
    for epoch in range(1, cfg.epochs + 1):
        # ---- one pass over the training data ----
        model.train()                                       # training mode: dropout on
        total = 0.0
        for xb, yb in _loader(X_tr, y_tr, cfg.batch, shuffle=True):
            opt.zero_grad()                                 # clear gradients of the previous step
            loss = loss_fn(model(xb), yb)                   # forward pass + weighted cross-entropy
            loss.backward()                                 # back-propagation: compute gradients
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # cap very large gradients (keeps the RNN stable)
            opt.step()                                      # update the weights
            total += loss.item() * len(yb)
        # ---- check on the held-out TRAINING students (never the test fold) ----
        f1 = f1_score(y_ck, predict(model, X_ck)[0], average="macro")
        print(f"    epoch {epoch:2d}  loss {total / len(y_tr):.4f}  checkpoint Macro-F1 {f1:.3f}", flush=True)
        if f1 > best_f1:                                    # new best -> save the checkpoint
            best_f1, best_epoch, wait = f1, epoch, 0
            torch.save(model.state_dict(), ckpt_path)
        else:                                               # no improvement -> count towards early stopping
            wait += 1
            if wait >= cfg.patience:
                break
    model.load_state_dict(torch.load(ckpt_path))            # go back to the weights of the best epoch
    return model, best_epoch, best_f1


def report(y_true, y_pred, title):
    """Print Accuracy, Macro-F1, Weighted-F1, the classification report and the confusion matrix."""
    print(f"\n===== {title} =====")
    print(f"Accuracy    {accuracy_score(y_true, y_pred):.3f}")                       # share of correct windows
    print(f"Macro-F1    {f1_score(y_true, y_pred, average='macro'):.3f}")           # F1 averaged over classes (fair to the rare class)
    print(f"Weighted-F1 {f1_score(y_true, y_pred, average='weighted'):.3f}")        # F1 weighted by class size
    print(classification_report(y_true, y_pred, digits=3, zero_division=0))       # precision / recall / F1 per class
    print("Confusion matrix (rows = true, columns = predicted):")
    print(confusion_matrix(y_true, y_pred))


# ==================================================================================
# 5. Subject-independent cross-validation
# ==================================================================================
def cross_validate(X, y, groups, cfg: Config = Config()):
    """GroupKFold CV of the CNN-BiRNN. Returns out-of-fold predictions and probabilities."""
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, groups = np.asarray(X, np.float32), np.asarray(y).astype(int), np.asarray(groups)
    n_classes = int(y.max()) + 1
    oof_pred = np.full(len(y), -1)                          # out-of-fold prediction for every window
    oof_prob = np.zeros((len(y), n_classes), np.float32)    # and its class probabilities
    t0 = time.time()
    for k, (tr, te) in enumerate(GroupKFold(cfg.n_splits).split(X, y, groups), 1):
        # safety check: the same person must never be in train and test
        assert not set(groups[tr]) & set(groups[te]), "a person is in train and test"
        # checkpoint students: a grouped share of the TRAINING fold (used to pick the best epoch)
        gss = GroupShuffleSplit(1, test_size=cfg.ckpt_share, random_state=cfg.seed + k)
        fit_i, ck_i = next(gss.split(X[tr], y[tr], groups[tr]))
        fit_i, ck_i = tr[fit_i], tr[ck_i]                   # positions inside tr -> positions in X
        # scaler fitted on the training students only, then applied to all three parts
        scaler = SequenceScaler().fit(X[fit_i])
        Xf, Xc, Xt = (scaler.transform(X[i]) for i in (fit_i, ck_i, te))
        print(f"\nFold {k}/{cfg.n_splits}: train {len(fit_i)} | checkpoint {len(ck_i)} | test {len(te)} "
              f"({len(set(groups[te]))} people)", flush=True)
        model, ep, ck_f1 = train_one(Xf, y[fit_i], Xc, y[ck_i], n_classes, cfg, OUT / f"{cfg.rnn}_fold{k}.pt")
        oof_pred[te], oof_prob[te] = predict(model, Xt)     # predict the unseen people of this fold
        print(f"  best epoch {ep} (checkpoint Macro-F1 {ck_f1:.3f}) | test Macro-F1 "
              f"{f1_score(y[te], oof_pred[te], average='macro'):.3f} | {(time.time() - t0) / 60:.1f} min", flush=True)
    # every window was predicted exactly once, by a model that never saw its person
    report(y, oof_pred, f"CNN-Bi{cfg.rnn.upper()}: all out-of-fold predictions ({cfg.n_splits} folds)")
    np.savez(OUT / f"{cfg.rnn}_oof.npz", pred=oof_pred, prob=oof_prob, y=y, groups=groups)   # for later comparison
    return oof_pred, oof_prob


# ==================================================================================
# 6. Optional: build (N, T, F) from this project's DAiSEE frame data
# ==================================================================================
# Per-frame MediaPipe measurements used as the sequence features (F = 14)
SEQ_FEATURES = ["ear", "ear_r", "ear_l",        # eye aspect ratio: both eyes, right, left (eye openness)
                "blink_bs",                     # MediaPipe blink score (0 = open, 1 = closed)
                "gx", "gy", "look_v",           # gaze: iris position across / along the eye, look up-down score
                "yaw", "pitch", "roll",         # head rotation in degrees
                "face", "quality",              # face found (0/1), frame passed the quality check (0/1)
                "nose_dx", "nose_dy"]           # head position vs the clip's median (in eye distances)


def load_daisee_sequences(T=150):
    """Per-frame records (outputs/frames_v2) -> X (N, T, F); labels and student ids from the dataset.

    Each DAiSEE clip is 10 s at 15 analysed frames per second = 150 frames.
    Clips shorter than T are padded with NaN (they become 0 after scaling), longer ones are cut.
    """
    import pandas as pd
    # all extracted frame records (about 1.3 million rows), in time order within each clip
    frames = pd.concat(pd.read_parquet(p) for p in sorted((PROJECT / "outputs" / "frames_v2").glob("part_*.parquet")))
    frames = frames.sort_values(["ClipID", "t"])
    # head position relative to the clip's own median, divided by the inter-ocular distance:
    # independent of where the person sits and how far the camera is
    for a, c in (("nose_dx", "nose_x"), ("nose_dy", "nose_y")):
        frames[a] = (frames[c] - frames.groupby("ClipID")[c].transform("median")) / frames["iod"]
    # label (low = Engagement 0-1) and student id of every clip, from the v2 dataset
    meta = pd.read_parquet(PROJECT / "outputs" / "v2" / "dataset.parquet", columns=["ClipID", "low", "subject"])
    X = np.full((len(meta), T, len(SEQ_FEATURES)), np.nan, np.float32)    # start with "missing"
    by_clip = {c: d[SEQ_FEATURES].to_numpy(np.float32)[:T] for c, d in frames.groupby("ClipID")}
    for i, c in enumerate(meta["ClipID"]):
        seq = by_clip.get(c)
        if seq is not None:
            X[i, :len(seq)] = seq                                         # copy the clip's frames
    return X, meta["low"].to_numpy(), meta["subject"].astype(str).to_numpy()


# ----------------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rnn", choices=["gru", "lstm"], default="gru", help="BiGRU or BiLSTM")
    ap.add_argument("--epochs", type=int, default=25, help="maximum training epochs per fold")
    args = ap.parse_args()
    torch.set_num_threads(4)                                # leave some CPU for the rest of the laptop
    X, y, groups = load_daisee_sequences()
    print(f"X {X.shape}, low share {y.mean():.3f}, {len(set(groups))} people", flush=True)
    cross_validate(X, y, groups, Config(rnn=args.rnn, epochs=args.epochs))
