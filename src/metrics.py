import numpy as np

def snr_db(clean, observed, eps=1e-12):
    signal_power = np.mean(clean ** 2)
    residual_power = np.mean((observed - clean) ** 2)
    return 10.0 * np.log10((signal_power + eps) / (residual_power + eps))

def reconstruction_mse(clean, reconstructed):
    return float(np.mean((reconstructed - clean) ** 2))

def noise_power_reduction_pct(clean, noisy, reconstructed, eps=1e-12):
    before = np.mean((noisy - clean) ** 2)
    after = np.mean((reconstructed - clean) ** 2)
    return 100.0 * (before - after) / (before + eps)
