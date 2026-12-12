import argparse
import sys
import time
import numpy as np
from emg_common import (SerialSource, find_serial_port, write_raw, LABELS,
                        N_CHANNELS, FS_DEFAULT, window_features)

parser = argparse.ArgumentParser(description="Task 1a: guided labeled EMG recording.")
parser.add_argument("--port", default=None)
parser.add_argument("--baud", type=int, default=230400)
parser.add_argument("--fs", type=float, default=FS_DEFAULT)
parser.add_argument("--classes", nargs="+", default=LABELS)
parser.add_argument("--reps", type=int, default=5)
parser.add_argument("--seconds", type=float, default=3.0)
parser.add_argument("--rest", type=float, default=2.0)
parser.add_argument("--out", default="../data/raw_session.csv")
parser.add_argument("--live", action="store_true", help="only show live channel levels")
args = parser.parse_args()

port = find_serial_port(args.port)
if port is None:
    print("No serial port found. Plug the NPG Lite in with a data cable.")
    sys.exit(1)
print(f"Opening {port} @ {args.baud}. Ctrl+C to abort.")
try:
    src = SerialSource(port, args.baud)
except Exception as e:
    print(f"Failed to open {port}: {e}")
    sys.exit(1)


def read_block(n, label, rep, rows):
    vals = []
    for _ in range(n):
        s = src.read_sample()
        if s is None:
            continue
        vals.append(s)
    if not vals:
        return np.zeros(N_CHANNELS)
    arr = np.asarray(vals, dtype=float)
    rms = np.sqrt(np.mean((arr - arr.mean(axis=0)) ** 2, axis=0))
    if rows is not None:
        t = time.time()
        for i, s in enumerate(vals):
            rows.append((round(t + i / args.fs, 5), s[0], s[1], s[2], label, rep))
    return rms


if args.live:
    print("Live channel RMS (move a finger to see it rise). Ctrl+C to stop.")
    try:
        while True:
            r = read_block(int(args.fs * 0.25), None, 0, None)
            bar = "  ".join(f"ch{i}={v:6.1f}" for i, v in enumerate(r))
            print(f"\r{bar}", end="", flush=True)
    except KeyboardInterrupt:
        print()
        src.close()
        sys.exit(0)

rows = []
input(f"Place electrodes, then press ENTER to start ({args.reps} reps x {args.seconds}s per class).")
print("For each named finger: press its tip FIRMLY down (curl hard) and HOLD while it says RECORDING.")
print("Keep all other fingers still, and FULLY relax during the 'relax' parts.\n")
try:
    baseline = read_block(int(args.fs * 1.0), "rest", 0, rows)
    for rep in range(1, args.reps + 1):
        for label in args.classes:
            for c in range(3, 0, -1):
                print(f"\rRep {rep}/{args.reps}  '{label}' in {c}...", end="", flush=True)
                time.sleep(1)
            read_block(int(args.fs * 0.4), None, 0, None)
            print(f"\rRep {rep}/{args.reps}  RECORDING '{label}'  ", end="", flush=True)
            rms = read_block(int(args.fs * args.seconds), label, rep, rows)
            bar = " ".join(f"ch{i}={v:5.1f}" for i, v in enumerate(rms))
            print(f"\rRep {rep}/{args.reps}  '{label}' done  ({bar}){' ' * 12}")
            if label != "rest":
                ratio = float(np.mean(rms)) / max(float(np.mean(baseline)), 1e-6)
                if ratio < 1.3:
                    print("  !! weak signal - press the finger harder / more deliberately next time")
            print("  relax...")
            baseline = read_block(int(args.fs * args.rest), "rest", rep, rows)
except KeyboardInterrupt:
    print("\nStopped early.")
finally:
    src.close()

write_raw(args.out, rows)
print(f"Saved {len(rows)} samples to {args.out}")
