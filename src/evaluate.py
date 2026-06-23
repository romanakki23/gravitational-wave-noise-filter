import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import signal
from model import Conv1DDenoisingAutoencoder
from metrics import snr_db, reconstruction_mse, noise_power_reduction_pct

def main():
    data = np.load("data/demo_synthetic_gw_segments.npz")
    X_test, Y_test = data["X_test"], data["Y_test"]

    model = Conv1DDenoisingAutoencoder()
    model.load_state_dict(torch.load("outputs/models/conv1d_denoising_autoencoder.pt", map_location="cpu"))
    model.eval()

    with torch.no_grad():
        recon = model(torch.tensor(X_test[:, None, :])).numpy()[:, 0, :]

    for i in range(len(recon)):
        recon[i] = signal.savgol_filter(recon[i], 17, 3)

    rows = []
    for i in range(len(X_test)):
        before = snr_db(Y_test[i], X_test[i])
        after = snr_db(Y_test[i], recon[i])
        rows.append({
            "event_id": f"heldout_demo_{i+1:02d}",
            "snr_noisy_db": before,
            "snr_reconstructed_db": after,
            "snr_improvement_db": after - before,
            "reconstruction_mse": reconstruction_mse(Y_test[i], recon[i]),
            "noise_power_reduction_pct": noise_power_reduction_pct(Y_test[i], X_test[i], recon[i]),
        })

    metrics = pd.DataFrame(rows)
    Path("outputs/metrics").mkdir(parents=True, exist_ok=True)
    metrics.to_csv("outputs/metrics/snr_metrics_heldout_demo.csv", index=False)

    summary = {
        "heldout_events": int(len(metrics)),
        "mean_snr_improvement_db": float(metrics["snr_improvement_db"].mean()),
        "mean_reconstruction_mse": float(metrics["reconstruction_mse"].mean()),
        "mean_noise_power_reduction_pct": float(metrics["noise_power_reduction_pct"].mean()),
    }
    Path("outputs/metrics/metrics_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
