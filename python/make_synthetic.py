import argparse
import numpy as np
from emg_common import SyntheticSource, write_raw, LABELS, FS_DEFAULT

parser = argparse.ArgumentParser(description="Generate synthetic EMG data to validate the pipeline without hardware.")
parser.add_argument("--out", default="../data/raw_synthetic.csv")
parser.add_argument("--fs", type=float, default=FS_DEFAULT)
parser.add_argument("--reps", type=int, default=6)
parser.add_argument("--seconds", type=float, default=3.0)
parser.add_argument("--rest", type=float, default=2.0)
parser.add_argument("--seed", type=int, default=1)
args = parser.parse_args()

rng = np.random.default_rng(args.seed)
src = SyntheticSource(seed=args.seed, fs=args.fs)
rows = []
t = 0.0


def emit(state, dur, label, rep):
    global t
    src.set_state(state)
    n = int(dur * args.fs)
    for _ in range(n):
        vals = src.read_sample()
        rows.append((round(t, 5), vals[0], vals[1], vals[2], label, rep))
        t += 1.0 / args.fs


emit("rest", args.rest, "rest", 0)
for rep in range(1, args.reps + 1):
    order = list(LABELS[1:])
    rng.shuffle(order)
    for lab in order:
        emit("rest", args.rest, "rest", rep)
        emit(lab, args.seconds, lab, rep)

write_raw(args.out, rows)
print(f"wrote {len(rows)} samples to {args.out} ({len(rows)/args.fs:.1f}s)")
