"""Export AP-MS overlap statistics as a metric table."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from compute_exact_overlap import load_exact_data, compute_counts

BASE = Path("./IPMS/mass_spectrometry")
DRY_THRESHOLD = 0.5

if __name__ == "__main__":
    stats = compute_counts(load_exact_data())
    stats = {key: stats[key] for key in ("n", "dry_positive", "wet_positive", "overlap", "dry_only", "wet_only", "neither", "precision", "recall")}
    output = BASE / "overlap" / "export_exact_overlap.csv"
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "value"])
        writer.writerows(stats.items())
