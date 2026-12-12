import argparse
import glob
import json
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from emg_common import (read_raw, make_bandpass, filter_offline, iter_windows,
                        FS_DEFAULT)


def main():
    ap = argparse.ArgumentParser(description="Generate evaluation report + confusion matrix.")
    ap.add_argument("--data", nargs="+", default=["../data/*.csv"])
    ap.add_argument("--fs", type=float, default=FS_DEFAULT)
    ap.add_argument("--window", type=float, default=0.25)
    ap.add_argument("--hop", type=float, default=0.05)
    ap.add_argument("--out", default="../docs")
    args = ap.parse_args()

    files = []
    for pat in args.data:
        files.extend(sorted(glob.glob(pat)))
    files = [f for f in files if os.path.isfile(f)]
    if not files:
        raise SystemExit("No data files matched.")

    sos = make_bandpass(args.fs)
    X_all, y_all, groups = [], [], []
    for path in files:
        rows = read_raw(path)
        raw = np.array([[r[1], r[2], r[3]] for r in rows], dtype=float)
        labels = np.array([r[4] for r in rows])
        reps = np.array([r[5] for r in rows])
        filt = filter_offline(raw, sos, axis=0)
        X, y = iter_windows(filt, labels, args.fs, args.window, args.hop)
        if len(X) == 0:
            continue
        base = os.path.basename(path)
        step = max(1, int(round(args.hop * args.fs)))
        win = max(1, int(round(args.window * args.fs)))
        gs = [f"{base}:{int(np.median(reps[i:i+win]))}"
              for i in range(0, len(reps) - win + 1, step)]
        X_all.append(X)
        y_all.append(y)
        groups.extend(gs[:len(X)])

    X = np.vstack(X_all)
    y = np.concatenate(y_all)
    groups = np.asarray(groups)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                       random_state=0, n_jobs=-1)),
    ])
    n_splits = max(2, min(5, len(set(groups))))
    y_pred = cross_val_predict(pipe, X, y, groups=groups, cv=GroupKFold(n_splits=n_splits))
    labels_sorted = sorted(set(y))
    acc = accuracy_score(y, y_pred)
    report = classification_report(y, y_pred, labels=labels_sorted, output_dict=True,
                                   zero_division=0)
    cm = confusion_matrix(y, y_pred, labels=labels_sorted)

    os.makedirs(args.out, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels_sorted)))
    ax.set_yticks(range(len(labels_sorted)))
    ax.set_xticklabels(labels_sorted, rotation=45, ha="right")
    ax.set_yticklabels(labels_sorted)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"EMG finger-gesture — grouped CV ({n_splits}-fold)\naccuracy {acc*100:.1f}%")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    png = os.path.join(args.out, "confusion_matrix.png")
    fig.savefig(png, dpi=150)
    plt.close(fig)

    metrics = {
        "accuracy": round(acc, 4),
        "n_windows": int(len(y)),
        "n_features": int(X.shape[1]),
        "classes": labels_sorted,
        "folds": n_splits,
        "per_class_f1": {k: round(v["f1-score"], 4) for k, v in report.items()
                        if k in labels_sorted},
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print(classification_report(y, y_pred, labels=labels_sorted, zero_division=0))
    print("saved:", png)


if __name__ == "__main__":
    main()
