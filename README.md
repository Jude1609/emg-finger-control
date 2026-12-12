# EMG Finger Control 🖐️⚡

Real-time **finger-gesture recognition from surface EMG** signals, built as a step toward **affordable prosthetic / assistive hand control**. A Random-Forest pipeline classifies gestures from windowed EMG features and drives output in real time.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![PlatformIO](https://img.shields.io/badge/PlatformIO-ESP32-orange?style=flat-square&logo=platformio&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

## Why
Prosthetic hands with individual finger control are expensive. This project explores a low-cost path: read EMG from the forearm, classify intended finger movements, and stream predictions in real time.

## Pipeline
```
NPG-Lite EMG sensor ──serial──▶ acquire.py ──▶ data/*.csv
                                              │
                                   train.py (Random Forest)
                                              │
                                   models/finger_rf.joblib
                                              │
                                   infer.py  ──▶ real-time finger prediction
```

## Features
- **3-channel EMG** acquisition over serial (230400 baud)
- Band-pass filtering + windowed time/frequency features
- **RandomForest** classifier with `GroupKFold` cross-validation (by trial, no leakage)
- Majority-vote + EMA smoothing for stable real-time output
- Synthetic-signal mode so the pipeline runs **without hardware**
- Embedded firmware (PlatformIO) included

## Results

**Grouped 5-fold cross-validation** (splits by repetition, so windows from the same rep never leak across train/test). ~7.9k windows, 36 features, 6 classes.

| Model | Window | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| **RandomForest (deployed)** | 0.25 s | **60.6%** | **0.50** |
| ExtraTrees | 0.50 s | 63.4% | 0.54 |
| HistGradientBoosting | 0.25 s | 60.3% | 0.51 |
| SVM (RBF) | 0.50 s | 54.2% | 0.50 |
| LDA | 0.50 s | 58.4% | 0.45 |

![Confusion matrix](docs/confusion_matrix.png)

Per-class F1 (deployed RF): **rest 0.72** · ring 0.53 · pinky 0.50 · thumb 0.49 · index 0.41 · middle 0.35

> Honest baseline — 6 classes from 3 sEMG channels is genuinely hard, and "rest" dominates the data. This is a solid starting point, not a finished product. Next steps: more electrodes/channels, per-user calibration, and a temporal model (LSTM / Temporal CNN) on the windowed features.

Reproduce the report:
```bash
python python/report.py   # writes docs/confusion_matrix.png + docs/metrics.json
```

## Quick Start
```bash
# 1) Record labeled EMG (or generate synthetic data)
python python/acquire.py --reps 5 --seconds 3
# OR without hardware:
python python/make_synthetic.py

# 2) Train
python python/train.py

# 3) Real-time inference
python python/infer.py            # with board
python python/infer.py --synthetic  # without board
```

## Repo Map
| Path | Purpose |
|---|---|
| `python/acquire.py` | Guided labeled EMG recording |
| `python/train.py` | Feature extraction + RandomForest training/CV |
| `python/report.py` | Evaluation report + confusion-matrix figure |
| `python/infer.py` | Real-time streaming prediction |
| `python/emg_common.py` | Signal processing, serial, features |
| `firmware/` | Device firmware (PlatformIO) |
| `models/` | Trained model bundles |

## Hardware
- **NPG-Lite** EMG board (Upside Down Labs) or compatible sEMG front-end
- 3 EMG electrodes on forearm
- USB data connection

## Notes
Firmware is based on open-source NPG-Lite examples (GPL, attributed). EMG signal-processing and ML pipeline are mine.

## Author
**Jude Victor A.** — [LinkedIn](https://www.linkedin.com/in/jude-victor1609) · [Portfolio](https://judeportfolio-sigma.vercel.app)
