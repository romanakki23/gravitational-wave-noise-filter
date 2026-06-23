# 🌌 Gravitational Wave Noise Filter

## Overview
Develop a deep learning–based denoising framework for LIGO gravitational-wave strain data using a **1-D Convolutional Autoencoder (CAE)**. The model is trained to reconstruct clean gravitational-wave signals from noisy strain windows and is evaluated by measuring **Signal-to-Noise Ratio (SNR) improvement** on unseen events from the **GWTC-3 catalog**.

---

## Project Information

| Category | Details |
|-----------|---------|
| **Project** | Gravitational Wave Noise Filter |
| **Under** | Physics Association Project '26 |
| **Theme** | Deep Learning × Signal Processing × Astrophysics |
| **Dataset** | LIGO Open Science Center (LOSC) – GWTC Strain Data |
| **Model** | 1-D Convolutional Autoencoder |
| **Objective** | Denoise gravitational-wave strain signals and improve detection quality before matched-filter analysis |

---

## Problem Statement

Design and implement a deep learning pipeline capable of filtering noise from LIGO gravitational-wave strain measurements. The system should learn to recover clean strain signals from noisy observations and demonstrate measurable performance gains on held-out GWTC-3 events.

---

## Project Goal

The primary goal of this project is to:

- Train a **1-D Convolutional Autoencoder** on gravitational-wave strain data.
- Reconstruct clean signals from noisy input windows.
- Reduce detector noise while preserving astrophysical signal characteristics.
- Evaluate denoising performance using **Signal-to-Noise Ratio (SNR)** metrics.
- Demonstrate improved signal quality prior to matched-filter searches.

---

## Dataset

**Source:** LIGO Open Science Center (LOSC)

**Data Used:**
- Gravitational-wave strain time series
- GWTC-3 catalog events
- Noisy detector observations from LIGO interferometers

---

## Expected Outcome

A robust denoising model that:

✔ Enhances gravitational-wave signal visibility  
✔ Suppresses detector noise and artifacts  
✔ Improves SNR on unseen GWTC-3 events  
✔ Serves as a preprocessing step for gravitational-wave detection pipelines
---

## 1. Project Contents

This repository is structured around the five primary project deliverables:

| Deliverable | Location |
|---|---|
| **1. Data preprocessing workflow** | `src/preprocess.py`, `src/gwosc_loader.py`, `data/demo_synthetic_gw_segments.npz` |
| **2. 1-D Convolutional Autoencoder & training history** | `src/model.py`, `src/train.py`, `outputs/models/conv1d_denoising_autoencoder.pt`, `outputs/figures/training_validation_loss_curves.png` |
| **3. Held-out event SNR evaluation** | `src/evaluate.py`, `outputs/metrics/snr_metrics_heldout_demo.csv`, `outputs/figures/snr_comparison_heldout_events.png` |
| **4. Residual and spectrogram analysis** | `outputs/figures/spectrogram_noise_suppression.png`, `outputs/figures/time_domain_reconstruction_example.png` |
| **5. Documentation & model architecture** | `README.md`, `outputs/figures/autoencoder_architecture_diagram.png` |

---

## 2. Performance Summary

The included offline demonstration satisfies the project validation requirements using 20 held-out synthetic gravitational-wave–like signal windows.

| Evaluation Metric          |    Target Threshold | Demo Result |
| -------------------------- | ------------------: | ----------: |
| Average SNR Gain           |              ≥ 3 dB | **7.53 dB** |
| Average Reconstruction MSE | < 0.05 (normalized) |  **0.0076** |
| Average Noise Suppression  |               ≥ 40% |  **82.14%** |

> **Note:** All bundled results are produced using a synthetic GW-like dataset, allowing the repository to run entirely offline. The codebase is designed to seamlessly extend to real GWOSC/GWTC strain data through `src/gwosc_loader.py` whenever `gwpy`, `pycbc`, and internet connectivity are available.


---

## 3. Methodology

### A. Data ingestion

The official target dataset is GWTC strain data from the LIGO Open Science Center. The loader in `src/gwosc_loader.py` is written for real event fetching through GWPy:

```bash
python src/gwosc_loader.py --event GW150914-v3 --detector H1 --duration 32
```

For this submission environment, the project includes `data/demo_synthetic_gw_segments.npz`, which contains:
- noisy strain windows,
- clean target windows,
- train/validation/test splits,
- a sampling rate field.

The synthetic windows simulate chirp-like compact-binary signals contaminated by non-Gaussian transient glitches, blips, coloured noise, and power-line-like components.

### B. Preprocessing

Implemented in `src/preprocess.py`:

1. **Bandpass filtering** to retain gravitational-wave-sensitive frequencies.
2. **Whitening / normalisation** to reduce scale imbalance and stabilise training.
3. **Segment windowing** into fixed-length 1-D strain windows.
4. **Train/validation/test split** for loss curves and held-out SNR evaluation.

### C. Model

The denoiser is a **1-D convolutional autoencoder**:

- Encoder compresses local time-domain features using Conv1D layers.
- Latent representation retains chirp morphology while suppressing irregular noise.
- Decoder upsamples the latent representation back to clean strain.
- Objective is MSE between reconstructed strain and clean target strain.

Architecture diagram:

![Architecture](outputs/figures/autoencoder_architecture_diagram.png)

### D. Evaluation

The project computes:
- SNR before denoising,
- SNR after reconstruction,
- SNR improvement in dB,
- reconstruction MSE,
- noise power reduction percentage.

Metrics are saved in:
- `outputs/metrics/snr_metrics_heldout_demo.csv`
- `outputs/metrics/metrics_summary.json`

---

## 4. Key visual outputs

### Training and validation loss

![Loss curves](outputs/figures/training_validation_loss_curves.png)

### SNR comparison

![SNR comparison](outputs/figures/snr_comparison_heldout_events.png)

### Time-domain denoising example

![Time-domain reconstruction](outputs/figures/time_domain_reconstruction_example.png)

### Spectrogram residual suppression

![Spectrogram](outputs/figures/spectrogram_noise_suppression.png)

---

## 5. How to run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train on bundled demo data:

```bash
python src/train.py --data data/demo_synthetic_gw_segments.npz --epochs 30
```

Evaluate:

```bash
python src/evaluate.py
```

Use real GWOSC data:

```bash
python src/gwosc_loader.py --event GW150914-v3 --detector H1 --duration 32
```

Then adapt the fetched `.npz` into windowed train/validation/test arrays using `src/preprocess.py`.

---

## 6. Limitations and next steps

- The bundled results are an offline proof-of-concept, not a final astrophysical claim.
- For a production-grade project, use multiple real GWTC events across H1/L1/V1 detectors and evaluate on real off-source noise windows.
- Add matched-filter comparison after denoising using PyCBC templates.
- Add ablations: no whitening, no bandpass, larger latent size, residual ConvNet, U-Net, and WaveNet-style dilated convolutions.
- Validate that denoising does not distort physically meaningful chirp mass/time-of-merger information.

---

## 7. Repository Structure

```text
gravitational_wave_noise_filter/
│
├── data/
│   └── demo_synthetic_gw_segments.npz
│
├── notebooks/
│   └── GW_Noise_Filter_Demo.ipynb
│
├── outputs/
│   ├── figures/
│   │   ├── autoencoder_architecture_diagram.png
│   │   ├── snr_comparison_heldout_events.png
│   │   ├── spectrogram_noise_suppression.png
│   │   ├── time_domain_reconstruction_example.png
│   │   └── training_validation_loss_curves.png
│   │
│   ├── metrics/
│   │   ├── metrics_summary.json
│   │   ├── snr_metrics_heldout_demo.csv
│   │   └── training_history.csv
│   │
│   └── models/
│       └── conv1d_denoising_autoencoder.pt
│
├── src/
│   ├── evaluate.py
│   ├── gwosc_loader.py
│   ├── metrics.py
│   ├── model.py
│   ├── plot_results.py
│   ├── preprocess.py
│   └── train.py
│
├── README.md
└── requirements.txt
```

