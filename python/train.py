import argparse
import glob
import os
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix
from emg_common import (read_raw, make_bandpass, filter_offline, iter_windows,
                        FS_DEFAULT, FEATURE_NAMES, N_CHANNELS)

parser = argparse.ArgumentParser(description="Task 1b: train a finger-gesture classifier.")
parser.add_argument("--data", nargs="+", default=["../data/*.csv"])
parser.add_argument("--fs", type=float, default=FS_DEFAULT)
parser.add_argument("--window", type=float, default=0.25)
parser.add_argument("--hop", type=float, default=0.05)
parser.add_argument("--model", default="../models/finger_rf.joblib")
args = parser.parse_args()

files = []
for pat in args.data:
    files.extend(sorted(glob.glob(pat)))
files = [f for f in files if os.path.isfile(f)]
if not files:
    print("No data files matched. Run acquire.py or make_synthetic.py first.")
    raise SystemExit(1)

sos = make_bandpass(args.fs)
X_all, y_all, groups = [], [], []
for path in files:
    rows = read_raw(path)
    if not rows:
        continue
    raw = np.array([[r[1], r[2], r[3]] for r in rows], dtype=float)
    labels = np.array([r[4] for r in rows])
    reps = np.array([r[5] for r in rows])
    filt = filter_offline(raw, sos, axis=0)
    X, y = iter_windows(filt, labels, args.fs, args.window, args.hop)
    if len(X) == 0:
        continue
    X_all.append(X)
    y_all.append(y)
    base = os.path.basename(path)
    step = max(1, int(round(args.hop * args.fs)))
    win = max(1, int(round(args.window * args.fs)))
    gs = []
    for i in range(0, len(reps) - win + 1, step):
        gs.append(f"{base}:{int(np.median(reps[i:i+win]))}")
    groups.extend(gs[:len(X)])
    print(f"{base}: {len(X)} windows")

if not X_all:
    print("No usable windows (windows need a single consistent label).")
    raise SystemExit(1)

X = np.vstack(X_all)
y = np.concatenate(y_all)
groups = np.asarray(groups)
print(f"Total windows: {len(X)}  features: {X.shape[1]}  classes: {sorted(set(y))}")

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                   random_state=0, n_jobs=-1)),
])

n_groups = len(set(groups))
n_splits = max(2, min(5, n_groups))
gkf = GroupKFold(n_splits=n_splits)
y_pred = cross_val_predict(pipe, X, y, groups=groups, cv=gkf)
labels_sorted = sorted(set(y))
print(f"\nGrouped CV ({n_splits}-fold by rep):")
print(classification_report(y, y_pred, labels=labels_sorted, zero_division=0))
print("Confusion matrix (rows=true, cols=pred), labels:", labels_sorted)
print(confusion_matrix(y, y_pred, labels=labels_sorted))

pipe.fit(X, y)
bundle = {
    "model": pipe,
    "feature_names": FEATURE_NAMES,
    "fs": args.fs,
    "window_s": args.window,
    "hop_s": args.hop,
    "n_channels": N_CHANNELS,
    "classes": list(pipe.named_steps["clf"].classes_),
}
os.makedirs(os.path.dirname(os.path.abspath(args.model)), exist_ok=True)
joblib.dump(bundle, args.model)
print(f"\nSaved model -> {args.model}")
