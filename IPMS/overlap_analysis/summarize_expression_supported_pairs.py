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

def load_pool() -> tuple[pd.DataFrame, int, int]:
    pairs = pd.read_csv(PAIR_TABLE)
    controls = pd.read_csv(CONTROL_ANNOTATIONS)
    keys = ["id_1", "id_2", "canonical_prey_id"]
    merged = pairs.merge(
        controls[keys + ["primary_control_background"]],
        on=keys,
        how="left",
        validate="one_to_one",
    )
    exact = merged.loc[merged["match_strategy"].eq("exact")].copy()
    if exact["primary_control_background"].isna().any():
        raise ValueError("Control annotation is missing for an exact matched pair")

    expression = pd.to_numeric(exact["expression_mean_all_samples"], errors="coerce")
    exact["dry_positive_expression"] = exact["prob"].ge(DRY_PROB_CUTOFF) & expression.gt(EXPRESSION_CUTOFF)
    exact["control_background"] = exact["primary_control_background"].eq(1)
    exact["wet_positive"] = exact["found_status_in_bait"].isin(WET_POSITIVE_STATUSES)
    exact["wet_negative"] = exact["found_status_in_bait"].eq("Not Found")

    valid_wet = exact["wet_positive"] | exact["wet_negative"]
    if not bool(valid_wet.all()):
        bad = sorted(exact.loc[~valid_wet, "found_status_in_bait"].fillna("<missing>").unique())
        raise ValueError(f"Unexpected exact-match wet statuses: {bad}")

    all_expression_dry = int(exact["dry_positive_expression"].sum())
    excluded = int((exact["dry_positive_expression"] & exact["control_background"]).sum())
    pool = exact.loc[exact["dry_positive_expression"] & ~exact["control_background"]].copy()
    return pool, all_expression_dry, excluded

def summarize(pool: pd.DataFrame, all_expression_dry: int, excluded: int) -> dict[str, int | float | str]:
    overlap = int(pool["wet_positive"].sum())
    mismatch = int(pool["wet_negative"].sum())
    total = overlap + mismatch
    return {
        "expression_supported_dry_positive": all_expression_dry,
        "control_background_excluded": excluded,
        "evaluable_dry_positive": total,
        "wet_confirmed_overlap": overlap,
        "wet_not_found_mismatch": mismatch,
        "overlap_rate": overlap / total if total else 0.0,
        "wet_positive_statuses": ", ".join(sorted(WET_POSITIVE_STATUSES)),
        "dry_probability_cutoff": DRY_PROB_CUTOFF,
        "expression_mean_cutoff": EXPRESSION_CUTOFF,
    }

if __name__ == "__main__":
    stats = summarize(*load_pool())
    output = BASE / "overlap" / "summarize_expression_supported_pairs.csv"
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "value"])
        writer.writerows(stats.items())
