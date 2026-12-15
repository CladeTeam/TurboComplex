"""Export AP-MS overlap statistics as a metric table."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_control_filtered_pairs import load_data

def control_counts():
    exact = load_data()
    clean = exact.loc[~exact["control_background"]]
    dry, wet = clean["dry_expression_positive"], clean["wet_positive"]
    tp, tn = int((dry & wet).sum()), int((~dry & ~wet).sum())
    excluded = int((exact["control_background"] & exact["dry_expression_positive"]).sum())
    return dict(exact_pairs_before_control_filter=len(exact), clean_pairs=len(clean),
                excluded_control_background=excluded, control_clean_exact_pairs=len(clean),
                control_background_excluded_from_expression_dry_pool=excluded,
                dry_positive=int(dry.sum()), dry_negative=int((~dry).sum()),
                wet_positive=int(wet.sum()), wet_negative=int((~wet).sum()),
                overlap=tp, neither=tn, dry_only=int((dry & ~wet).sum()),
                wet_only=int((~dry & wet).sum()),
                dry_positive_overlap=tp / int(dry.sum()) if dry.any() else 0.0,
                clean_pair_agreement=(tp + tn) / len(clean) if len(clean) else 0.0)

BASE = Path("./IPMS/mass_spectrometry")
if __name__ == "__main__":
    stats = control_counts()
    output = BASE / "overlap" / "compute_control_clean_agreement.csv"
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "value"])
        writer.writerows(stats.items())
