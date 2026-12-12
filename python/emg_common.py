import time
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, welch

FS_DEFAULT = 500.0
N_CHANNELS = 3
LABELS = ["rest", "thumb", "index", "middle", "ring", "pinky"]
RAW_COLUMNS = ["t", "ch0", "ch1", "ch2", "label", "rep"]


def make_bandpass(fs, low=20.0, high=120.0, order=4):
    nyq = fs / 2.0
    high = min(high, nyq * 0.95)
    return butter(order, [low / nyq, high / nyq], btype="band", output="sos")


def filter_offline(signal, sos, axis=0):
    from scipy.signal import sosfiltfilt
    return sosfiltfilt(sos, signal, axis=axis)


class StreamingFilter:
    def __init__(self, fs, n_channels=N_CHANNELS, low=20.0, high=120.0, order=4):
        self.sos = make_bandpass(fs, low, high, order)
        zi = sosfilt_zi(self.sos)
        self.zi = np.repeat(zi[:, :, None], n_channels, axis=2)

    def process(self, block):
        block = np.asarray(block, dtype=float)
        if block.ndim == 1:
            block = block[:, None]
        out, self.zi = sosfilt(self.sos, block, axis=0, zi=self.zi)
        return out

    def reset(self):
        zi = sosfilt_zi(self.sos)
        self.zi = np.repeat(zi[:, :, None], self.zi.shape[2], axis=2)


FEATURE_BANDS = [(20, 40), (40, 60), (60, 90), (90, 120)]


def window_features(window, fs=FS_DEFAULT):
    window = np.asarray(window, dtype=float)
    if window.ndim == 1:
        window = window[:, None]
    feats = []
    for ch in range(window.shape[1]):
        x = window[:, ch]
        feats.extend([
            np.mean(np.abs(x)),
            np.sqrt(np.mean(x * x)),
            np.sum(np.abs(np.diff(x))) if x.size > 1 else 0.0,
            np.std(x),
            float(np.sum(np.diff(np.signbit(x - 0.01 * np.sqrt(np.mean(x * x)))) != 0)),
        ])
    rms = []
    for ch in range(window.shape[1]):
        x = window[:, ch]
        rms.append(np.sqrt(np.mean(x * x)) + 1e-9)
        f, P = welch(x, fs=fs, nperseg=min(256, max(8, x.size)))
        tot = P.sum() + 1e-9
        feats.append(float((f * P).sum() / tot))
        bp = [float(P[(f >= lo) & (f < hi)].sum() / tot) for lo, hi in FEATURE_BANDS]
        feats.extend(bp)
        feats.append(bp[0] / (bp[2] + 1e-6))
    for i in range(window.shape[1]):
        for j in range(i + 1, window.shape[1]):
            feats.append(rms[i] / rms[j])
    return np.asarray(feats, dtype=float)


FEATURE_NAMES = []
for _ch in range(N_CHANNELS):
    FEATURE_NAMES += [f"c{_ch}_mav", f"c{_ch}_rms", f"c{_ch}_wl", f"c{_ch}_std", f"c{_ch}_zc"]
for _ch in range(N_CHANNELS):
    FEATURE_NAMES += [f"c{_ch}_centroid"] + [f"c{_ch}_bp{lo}_{hi}" for lo, hi in FEATURE_BANDS] + [f"c{_ch}_lowhigh"]
for _i in range(N_CHANNELS):
    for _j in range(_i + 1, N_CHANNELS):
        FEATURE_NAMES.append(f"ratio_c{_i}_c{_j}")


def majority(labels):
    vals, counts = np.unique(labels, return_counts=True)
    return vals[np.argmax(counts)], counts.max() / len(labels)


def iter_windows(raw, labels, fs, window_s, hop_s):
    w = max(1, int(round(window_s * fs)))
    h = max(1, int(round(hop_s * fs)))
    n = raw.shape[0]
    X, y = [], []
    for start in range(0, n - w + 1, h):
        seg = raw[start:start + w]
        lab, frac = majority(labels[start:start + w])
        if frac < 0.9:
            continue
        X.append(window_features(seg, fs))
        y.append(lab)
    return np.asarray(X), np.asarray(y)


def find_serial_port(preferred=None):
    import serial.tools.list_ports as lp
    ports = [p.device for p in lp.comports()]
    if preferred:
        return preferred
    for p in ports:
        if "usbmodem" in p or "ttyACM" in p or "ttyUSB" in p or "wchusb" in p:
            return p
    return ports[0] if ports else None


SYNC1 = 0xC7
SYNC2 = 0x7C
END_BYTE = 0x01
NPG_BAUD = 230400
PACKET_LEN = N_CHANNELS * 2 + 3 + 1


class SerialSource:
    def __init__(self, port, baud=NPG_BAUD, timeout=0.2):
        import serial
        self.ser = serial.Serial()
        self.ser.port = port
        self.ser.baudrate = baud
        self.ser.timeout = timeout
        self.ser.dtr = False
        self.ser.rts = False
        self.ser.open()
        time.sleep(0.6)
        self.ser.dtr = True
        self.ser.rts = False
        time.sleep(0.6)
        self._buf = bytearray()
        self._send(b"STOP\n")
        self.ser.reset_input_buffer()
        self._send(b"START\n")

    def _send(self, cmd):
        try:
            self.ser.write(cmd)
            self.ser.flush()
        except Exception:
            pass

    def _parse(self):
        while True:
            i = self._buf.find(SYNC1)
            if i < 0:
                self._buf.clear()
                return None
            if i > 0:
                del self._buf[:i]
            if len(self._buf) < PACKET_LEN:
                return None
            if self._buf[1] != SYNC2 or self._buf[PACKET_LEN - 1] != END_BYTE:
                del self._buf[0]
                continue
            pkt = bytes(self._buf[:PACKET_LEN])
            del self._buf[:PACKET_LEN]
            return [(pkt[3 + 2 * c] << 8) | pkt[4 + 2 * c] for c in range(N_CHANNELS)]

    def read_sample(self):
        for _ in range(40):
            v = self._parse()
            if v is not None:
                return v
            chunk = self.ser.read(64)
            if chunk:
                self._buf.extend(chunk)
        return None

    def close(self):
        self._send(b"STOP\n")
        try:
            self.ser.close()
        except Exception:
            pass


class SyntheticSource:
    def __init__(self, state="rest", seed=0, fs=FS_DEFAULT):
        self.fs = fs
        self.rng = np.random.default_rng(seed)
        self.state = state
        self.phase = 0.0

    def set_state(self, state):
        self.state = state

    def read_sample(self):
        fs = self.fs
        t = self.phase / fs
        self.phase += 1
        base = 2048.0
        out = []
        for ch in range(N_CHANNELS):
            noise = self.rng.normal(0, 6.0)
            val = base + 0.02 * base * np.sin(2 * np.pi * 50 * t + ch)
            if self.state != "rest":
                amp = 60.0 * (1 + 0.4 * ch)
                freq = 60.0 + 20.0 * ch
                if self.state == "index":
                    amp *= 1.5 if ch == 0 else 0.6
                elif self.state == "thumb":
                    amp *= 1.5 if ch == 1 else 0.6
                elif self.state == "middle":
                    amp *= 1.5 if ch == 2 else 0.6
                elif self.state == "ring":
                    amp *= 1.3 if ch == 1 else 0.7
                elif self.state == "pinky":
                    amp *= 1.3 if ch == 2 else 0.7
                val += amp * np.sin(2 * np.pi * freq * t) + self.rng.normal(0, amp * 0.5)
            out.append(int(max(0, min(4095, val + noise))))
        return out


def write_raw(path, rows):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(RAW_COLUMNS)
        for r in rows:
            w.writerow(r)


def read_raw(path):
    import csv
    rows = []
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r, None)
        for line in r:
            if not line or len(line) < 4:
                continue
            try:
                t = float(line[0])
                ch = [float(line[1]), float(line[2]), float(line[3])]
                label = line[4] if len(line) > 4 and line[4] else "rest"
                rep = int(float(line[5])) if len(line) > 5 and line[5] else 0
            except ValueError:
                continue
            rows.append((t, ch[0], ch[1], ch[2], label, rep))
    return rows
