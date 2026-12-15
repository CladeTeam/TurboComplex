"""Export AP-MS overlap statistics as a metric table."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from make_final_overlap_nature import load_exact_data, compute_counts

BASE = Path("./ecoli-phage/zhipu")
DRY_THRESHOLD = 0.5

if __name__ == "__main__":
    stats = compute_counts(load_exact_data())
    output = BASE / "overlap" / "export_exact_overlap.csv"
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "value"])
        writer.writerows(stats.items())
