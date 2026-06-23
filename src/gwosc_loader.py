"""
GWOSC/GWTC loader.

This file is designed for real runs on the LIGO Open Science Center.
It requires internet access plus gwpy/pycbc. In this offline submission,
a synthetic demo dataset is bundled in data/demo_synthetic_gw_segments.npz.

Example:
    python src/gwosc_loader.py --event GW150914-v3 --detector H1 --duration 32
"""
import argparse
from pathlib import Path
import numpy as np

def fetch_event_strain(event="GW150914-v3", detector="H1", duration=32):
    from gwpy.timeseries import TimeSeries
    # GWPy queries GWOSC for open strain data around the event.
    data = TimeSeries.fetch_open_data(detector, event=event, duration=duration, sample_rate=4096)
    return data.value, float(data.sample_rate.value)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", default="GW150914-v3")
    parser.add_argument("--detector", default="H1")
    parser.add_argument("--duration", type=int, default=32)
    parser.add_argument("--out", default="data/real_gwosc_event.npz")
    args = parser.parse_args()

    strain, fs = fetch_event_strain(args.event, args.detector, args.duration)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, strain=strain, fs=fs, event=args.event, detector=args.detector)
    print(f"Saved {args.detector} strain for {args.event} at fs={fs} Hz -> {args.out}")

if __name__ == "__main__":
    main()
