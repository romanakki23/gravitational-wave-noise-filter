"""
Preprocessing pipeline for gravitational-wave strain windows.

Steps:
1. Fetch/load 1-D strain windows.
2. Bandpass into a GW-sensitive band.
3. Whiten/normalise strain.
4. Window into fixed-length segments for autoencoder training.
"""
import numpy as np
from scipy import signal

def bandpass_filter(strain, fs, low=20.0, high=450.0, order=4):
    nyq = 0.5 * fs
    high = min(high, nyq * 0.95)
    b, a = signal.butter(order, [low / nyq, high / nyq], btype="band")
    return signal.filtfilt(b, a, strain)

def whiten(strain, eps=1e-9):
    return (strain - np.mean(strain)) / (np.std(strain) + eps)

def segment_windows(strain, window_size=2048, hop_size=1024):
    windows = []
    for start in range(0, len(strain) - window_size + 1, hop_size):
        windows.append(strain[start:start + window_size])
    return np.asarray(windows, dtype=np.float32)

def preprocess_strain(strain, fs, window_size=2048, hop_size=1024, low=20.0, high=450.0):
    filtered = bandpass_filter(strain, fs, low=low, high=high)
    whitened = whiten(filtered)
    return segment_windows(whitened, window_size=window_size, hop_size=hop_size)
