import numpy as np
from scipy.signal import butter, filtfilt

from src.config import BANDPASS_HICUT, BANDPASS_LOWCUT, FS

def bandpass_filter(x, lowcut=BANDPASS_LOWCUT, highcut=BANDPASS_HICUT, fs=FS, order=4):
    nyquist = fs / 2
    b, a = butter(order, [lowcut / nyquist, highcut / nyquist], btype="band")
    return filtfilt(b, a, x)

def remove_baseline(x, fs=FS, cutoff=0.5):
    nyquist = fs / 2
    b, a = butter(2, cutoff / nyquist, btype="highpass")
    return filtfilt(b, a, x)

def preprocess_window(x):
    x = bandpass_filter(np.asarray(x, dtype=np.float64))
    x = remove_baseline(x)
    std = x.std()
    if std < 1e-6:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - x.mean()) / std).astype(np.float32)

def augment_window(x, rng):
    if rng.random() < 0.5:
        x = x + rng.normal(0, 0.03, size=x.shape)
    if rng.random() < 0.3:
        x = np.roll(x, int(rng.integers(-5, 6)))
    if rng.random() < 0.2:
        x = x * rng.uniform(0.9, 1.1)
    return x.astype(np.float32)
