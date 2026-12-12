import argparse
import sys
import time
from collections import deque, Counter
import numpy as np
import joblib
from emg_common import (SerialSource, SyntheticSource, find_serial_port,
                        StreamingFilter, window_features, LABELS)

parser = argparse.ArgumentParser(description="Task 2: real-time finger prediction.")
parser.add_argument("--port", default=None)
parser.add_argument("--baud", type=int, default=230400)
parser.add_argument("--model", default="../models/finger_rf2.joblib")
parser.add_argument("--smooth", type=int, default=6, help="majority vote over last N windows")
parser.add_argument("--alpha", type=float, default=0.35, help="EMA smoothing for probabilities")
parser.add_argument("--active", type=float, default=0.45, help="min confidence to leave 'rest'")
parser.add_argument("--synthetic", action="store_true", help="run on generated signals (no board)")
args = parser.parse_args()

bundle = joblib.load(args.model)
model = bundle["model"]
fs = bundle["fs"]
win = max(1, int(round(bundle["window_s"] * fs)))
hop = max(1, int(round(bundle["hop_s"] * fs)))
n_ch = bundle["n_channels"]
classes = list(bundle["classes"])
print(f"Loaded {args.model}: classes={classes} window={bundle['window_s']}s hop={bundle['hop_s']}s")

if args.synthetic:
    src = SyntheticSource(fs=fs, seed=99)
    states = [s for s in LABELS]
    src.set_state("rest")
else:
    port = find_serial_port(args.port)
    if port is None:
        print("No serial port found. Use --synthetic to test, or fix the cable.")
        sys.exit(1)
    src = SerialSource(port, args.baud)

filt = StreamingFilter(fs, n_ch)
buf = np.zeros((0, n_ch))
history = deque(maxlen=args.smooth)
ema = np.ones(len(classes)) / len(classes)
count = 0
state_i = 0
last_vote = None


def render(vote, conf):
    n = len(classes)
    width = 34
    top = f"CURRENT FINGER:  {vote.upper()}"
    out = ["\033[H\033[J", "=" * 52, top.center(52), "=" * 52,
           f"  confidence {conf*100:5.1f}%", ""]
    for i, c in enumerate(classes):
        p = ema[i]
        bar = "#" * int(round(p * width))
        mark = " <=" if c == vote else ""
        out.append(f"  {c:>7s} {p*100:5.1f}% |{bar:<{width}}|{mark}")
    out.append("")
    out.append("  flex one finger, hold it, then relax.  Ctrl+C to stop.")
    sys.stdout.write("\n".join(out) + "\n")
    sys.stdout.flush()


print("Prediction running. Ctrl+C to stop.")
try:
    while True:
        if args.synthetic and count % (5 * int(fs)) == 0:
            state_i = (state_i + 1) % len(states)
            s = states[state_i]
            src.set_state(s)
        s = src.read_sample()
        if s is None:
            continue
        block = filt.process(np.asarray(s, dtype=float)[None, :])
        buf = np.vstack([buf, block])
        if buf.shape[0] > win:
            buf = buf[-win:, :]
        count += 1
        if buf.shape[0] < win or count % hop != 0:
            continue
        feat = window_features(buf, fs).reshape(1, -1)
        proba = model.predict_proba(feat)[0]
        ema = args.alpha * proba + (1 - args.alpha) * ema
        raw = classes[int(np.argmax(ema))]
        if raw != "rest" and ema[classes.index(raw)] < args.active:
            raw = "rest"
        history.append(raw)
        vote = Counter(history).most_common(1)[0][0]
        conf = float(ema[classes.index(vote)])
        render(vote, conf)
except KeyboardInterrupt:
    print("\nStopped.")
finally:
    if not args.synthetic:
        src.close()
