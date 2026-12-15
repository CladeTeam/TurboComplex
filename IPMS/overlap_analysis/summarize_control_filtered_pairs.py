"""Export AP-MS overlap statistics as a metric table."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path("./IPMS/mass_spectrometry")
PAIR_TABLE = BASE / "wt_defense_expression_adjusted_prediction_analysis" / "all_pairs_with_expression_adjusted_predictions.csv"

CONTROL_ANNOTATIONS = BASE / "overlap" / "control_filtered" / "control_filtered_pair_annotations.csv"

DRY_PROB_CUTOFF = 0.5

EXPRESSION_CUTOFF = 200.0

WET_POSITIVE_STATUSES = {"High", "Peak Found"}

def load_data() -> pd.DataFrame:
    pairs = pd.read_csv(PAIR_TABLE)
    controls = pd.read_csv(CONTROL_ANNOTATIONS)
    keys = ["id_1", "id_2", "canonical_prey_id"]
    control_cols = keys + ["primary_control_background"]
    merged = pairs.merge(controls[control_cols], on=keys, how="left", validate="one_to_one")
    exact = merged[merged["match_strategy"].eq("exact")].copy()
    if exact["primary_control_background"].isna().any():
        raise ValueError("Control annotations are missing for exact pairs")
    exact["expression_mean_all_samples"] = pd.to_numeric(exact["expression_mean_all_samples"], errors="coerce")
    exact["dry_expression_positive"] = exact["prob"].ge(DRY_PROB_CUTOFF) & exact["expression_mean_all_samples"].gt(EXPRESSION_CUTOFF)
    exact["wet_positive"] = exact["found_status_in_bait"].isin(WET_POSITIVE_STATUSES)
    exact["control_background"] = exact["primary_control_background"].eq(1)
    exact["wet_negative"] = exact["found_status_in_bait"].eq("Not Found")
    valid_status = exact["wet_positive"] | exact["wet_negative"]
    if not bool(valid_status.all()):
        bad = sorted(exact.loc[~valid_status, "found_status_in_bait"].dropna().unique())
        raise ValueError(f"Unexpected exact-match wet statuses: {bad}")
    return exact

def summarize(df: pd.DataFrame) -> dict[str, int | float]:
    selected = df["dry_expression_positive"]
    excluded = selected & df["control_background"]
    evaluable = selected & ~df["control_background"]
    overlap = evaluable & df["wet_positive"]
    mismatch = evaluable & df["wet_negative"]
    n_evaluable = int(evaluable.sum())
    n_overlap = int(overlap.sum())
    return {
        "exact_pairs": int(len(df)),
        "dry_positive_expression_gate": int(selected.sum()),
        "control_background_excluded": int(excluded.sum()),
        "dry_positive_evaluable": n_evaluable,
        "overlap": n_overlap,
        "mismatch": int(mismatch.sum()),
        "overlap_rate": n_overlap / n_evaluable if n_evaluable else 0.0,
        "wet_positive_statuses": ", ".join(sorted(WET_POSITIVE_STATUSES)),
        "dry_probability_cutoff": DRY_PROB_CUTOFF,
        "expression_mean_cutoff": EXPRESSION_CUTOFF,
    }

if __name__ == "__main__":
    stats = summarize(load_data())
    output = BASE / "overlap" / "summarize_control_filtered_pairs.csv"
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "value"])
        writer.writerows(stats.items())
