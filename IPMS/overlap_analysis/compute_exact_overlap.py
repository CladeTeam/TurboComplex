"""Export AP-MS overlap statistics as a metric table."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path("./IPMS/mass_spectrometry")
INPUT = BASE / "wt_defense_expression_adjusted_prediction_analysis" / "all_pairs_with_expression_adjusted_predictions.csv"

DRY_THRESHOLD = 0.5

WET_POSITIVE_STATUSES = {"High", "Peak Found"}

def load_exact_data() -> pd.DataFrame:
    df = pd.read_csv(INPUT)
    exact = df[df["match_strategy"].eq("exact")].copy()
    exact["dry_positive"] = exact["prob"].ge(DRY_THRESHOLD)
    exact["wet_positive"] = exact["found_status_in_bait"].isin(WET_POSITIVE_STATUSES)
    exact["wet_negative"] = exact["found_status_in_bait"].eq("Not Found")
    # A matched record must have one of the two wet statuses used in the
    # ground-truth matrix. Fail loudly if the input changes unexpectedly.
    if not bool((exact["wet_positive"] | exact["wet_negative"]).all()):
        bad = sorted(exact.loc[~(exact["wet_positive"] | exact["wet_negative"]), "found_status_in_bait"].unique())
        raise ValueError(f"Unexpected exact-match wet statuses: {bad}")
    return exact

def compute_counts(df: pd.DataFrame) -> dict[str, int | float]:
    dry = df["dry_positive"]
    wet = df["wet_positive"]
    tp = int((dry & wet).sum())
    fp = int((dry & ~wet).sum())
    fn = int((~dry & wet).sum())
    tn = int((~dry & ~wet).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": int(len(df)),
        "dry_positive": int(dry.sum()),
        "dry_negative": int((~dry).sum()),
        "wet_positive": int(wet.sum()),
        "wet_negative": int((~wet).sum()),
        "overlap": tp,
        "dry_only": fp,
        "wet_only": fn,
        "neither": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

if __name__ == "__main__":
    stats = compute_counts(load_exact_data())
    output = BASE / "overlap" / "compute_exact_overlap.csv"
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "value"])
        writer.writerows(stats.items())
