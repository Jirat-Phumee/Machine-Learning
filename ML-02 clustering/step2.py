# preprocess.py
# Step 2: Prepare data for clustering (adapted for 32-channel CSV data)
#   2.1 Low-pass filter (remove high frequency noise)
#   2.2 Extract features from each EEG channel across time samples
#       - time domain: mean, std, min, max, range, skewness, kurtosis,
#                      line length, zero crossing
#       - frequency domain: band power (log & relative) of delta, theta, alpha, beta, gamma
# Input : results/eeg_raw.csv
# Output: results/eeg_features.csv

import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch
from scipy.stats import skew, kurtosis

OUT_DIR = "results"
FS = 256.0         # ปรับให้ตรงกับความถี่สุ่ม (Hz) จริงของข้อมูลคุณ
CUTOFF = 40.0      # low-pass cutoff (Hz) - ต้องน้อยกว่า Nyquist (FS / 2)

# EEG frequency bands (Hz)
BANDS = {
    "delta": [0.5, 4.0],
    "theta": [4.0, 8.0],
    "alpha": [8.0, 13.0],
    "beta": [13.0, 30.0],
    "gamma": [30.0, 40.0],
}


def lowpass_filter(signal, cutoff=CUTOFF, fs=FS, order=4):
    nyq = fs / 2.0
    if cutoff >= nyq:
        raise ValueError(f"CUTOFF ({cutoff} Hz) ต้องน้อยกว่า Nyquist frequency ({nyq} Hz)")
    b, a = butter(order, cutoff / nyq, btype="low")
    return filtfilt(b, a, signal)


def band_power(signal, fs=FS):
    # ป้องกันกรณีความยาวสัญญาณสั้นกว่า 256 จุด
    nperseg = min(256, len(signal))
    freqs, psd = welch(signal, fs=fs, nperseg=nperseg)
    df_freq = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0

    powers = {}
    for name, (low, high) in BANDS.items():
        if low >= fs / 2.0:
            powers[name] = 0.0
            continue
        effective_high = min(high, fs / 2.0)
        idx = (freqs >= low) & (freqs < effective_high)
        powers[name] = float(np.sum(psd[idx]) * df_freq)
    return powers


def extract_features(signal):
    f = {}
    # time domain
    f["mean"] = float(np.mean(signal))
    f["std"] = float(np.std(signal))
    f["min"] = float(np.min(signal))
    f["max"] = float(np.max(signal))
    f["range"] = float(np.max(signal) - np.min(signal))
    f["skewness"] = float(skew(signal))
    f["kurtosis"] = float(kurtosis(signal))
    f["line_length"] = float(np.sum(np.abs(np.diff(signal))))
    f["zero_cross"] = int(np.sum(np.diff(np.sign(signal - np.mean(signal))) != 0))

    # frequency domain
    powers = band_power(signal)
    total = sum(powers.values()) + 1e-12
    for name, p_val in powers.items():
        f["log_" + name] = float(np.log10(p_val + 1e-10))
        f["rel_" + name] = float(p_val / total)
    return f


if __name__ == "__main__":
    raw_path = os.path.join(OUT_DIR, "eeg_raw.csv")
    raw = pd.read_csv(raw_path)
    channel_cols = [c for c in raw.columns if c != "sample_index"]
    print("Raw data:", raw.shape, "| Channels:", len(channel_cols))

    feature_rows = []
    for ch in channel_cols:
        signal = raw[ch].dropna().values.astype(float)
        filtered_signal = lowpass_filter(signal)
        feats = extract_features(filtered_signal)
        feats["channel"] = ch
        feats["n_samples"] = len(filtered_signal)
        feature_rows.append(feats)

    features = pd.DataFrame(feature_rows)

    # ย้ายคอลัมน์ระบุช่องสัญญาณไว้ด้านหน้า
    front_cols = ["channel", "n_samples"]
    other_cols = [c for c in features.columns if c not in front_cols]
    features = features[front_cols + other_cols]

    out_path = os.path.join(OUT_DIR, "eeg_features.csv")
    features.to_csv(out_path, index=False)
    print("Feature table:", features.shape)
    print("Saved ->", out_path)