#!/usr/bin/env python3
"""Calculate overlap tables conditioned on model predictions."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path("./IPMS/mass_spectrometry")
INPUT = BASE / "wt_defense_expression_adjusted_prediction_analysis" / "all_pairs_with_expression_adjusted_predictions.csv"
OUT = BASE / "overlap" / "dry_conditioned_overlap_candidates"

DRY_THRESHOLD = 0.5
BLUE = "#0F4D92"
BLUE_MID = "#4D78AE"
BLUE_LIGHT = "#AFC5DF"
TEAL = "#42949E"
GREY_DARK = "#5F6368"
GREY_MID = "#AEB1B5"
GREY_LIGHT = "#E4E6E8"
INK = "#272727"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_pairs = pd.read_csv(INPUT)
    all_pairs["dry_positive"] = all_pairs["prob"].ge(DRY_THRESHOLD)
    all_pairs["wet_positive"] = all_pairs["found_status_in_bait"].isin(["High", "Peak Found"])
    exact = all_pairs[all_pairs["match_strategy"].eq("exact")].copy()
    dry_positive = exact[exact["dry_positive"]].copy()
    dry_negative = exact[~exact["dry_positive"]].copy()
    all_dry_positive = all_pairs[all_pairs["dry_positive"]].copy()
    return all_pairs, exact, dry_positive, dry_negative, all_dry_positive


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    proportion = successes / total
    denominator = 1.0 + z**2 / total
    centre = (proportion + z**2 / (2 * total)) / denominator
    half = z * np.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2)) / denominator
    return float(centre - half), float(centre + half)


def bait_summary(dry_positive: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for bait, group in dry_positive.groupby("id_1"):
        overlap = int(group["wet_positive"].sum())
        n = int(len(group))
        lower, upper = wilson_interval(overlap, n)
        rows.append({"bait": bait, "n": n, "overlap": overlap, "agreement_rate": overlap / n, "ci_low": lower, "ci_high": upper})
    return pd.DataFrame(rows).sort_values("agreement_rate", ascending=False).reset_index(drop=True)


def quintile_summary(dry_positive: pd.DataFrame) -> pd.DataFrame:
    ranked = dry_positive.sort_values("prob", ascending=False, kind="mergesort").reset_index(drop=True)
    ranked["quintile"] = np.floor(np.arange(len(ranked)) * 5 / len(ranked)).astype(int) + 1
    summary = (
        ranked.groupby("quintile")
        .agg(n=("prob", "size"), overlap=("wet_positive", "sum"), prob_min=("prob", "min"), prob_max=("prob", "max"))
        .reset_index()
    )
    summary["agreement_rate"] = summary["overlap"] / summary["n"]
    return summary


def expression_cutoff_summary(exact: pd.DataFrame) -> pd.DataFrame:
    """Overlap-only sensitivity after requiring expression above a cutoff."""
    cutoffs = [0, 10, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    rows: list[dict[str, float | int]] = []
    for cutoff in cutoffs:
        selected = exact[exact["dry_positive"] & exact["expression_mean_all_samples"].gt(cutoff)]
        overlap = int(selected["wet_positive"].sum())
        n = int(len(selected))
        rows.append(
            {
                "expression_cutoff": cutoff,
                "n": n,
                "overlap": overlap,
                "disagreement": n - overlap,
                "agreement_rate": overlap / n if n else np.nan,
            }
        )
    return pd.DataFrame(rows)


def write_tables(
    all_pairs: pd.DataFrame,
    exact: pd.DataFrame,
    dry_positive: pd.DataFrame,
    dry_negative: pd.DataFrame,
    all_dry_positive: pd.DataFrame,
    bait: pd.DataFrame,
    quintiles: pd.DataFrame,
    expr_summary: pd.DataFrame,
) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bait.to_csv(OUT / "bait_overlap_summary.csv", index=False)
    quintiles.to_csv(OUT / "dry_score_quintile_summary.csv", index=False)
    expr_summary.to_csv(OUT / "expression_cutoff_overlap_summary.csv", index=False)
    overlap = int(dry_positive["wet_positive"].sum())
    strict_high = int(dry_positive["found_status_in_bait"].eq("High").sum())
    unknown = int(all_dry_positive["match_strategy"].eq("non_exist").sum())
    pool_rows = [
        {
            "pool": "exact dry+; wet+ = High or Peak Found",
            "n": len(dry_positive),
            "agreement": overlap,
            "disagreement": len(dry_positive) - overlap,
            "unknown": 0,
            "agreement_rate_among_evaluable": overlap / len(dry_positive),
        },
        {
            "pool": "exact dry+; strict wet+ = High only",
            "n": len(dry_positive),
            "agreement": strict_high,
            "disagreement": len(dry_positive) - strict_high,
            "unknown": 0,
            "agreement_rate_among_evaluable": strict_high / len(dry_positive),
        },
        {
            "pool": "all dry+; unmatched kept as unknown",
            "n": len(all_dry_positive),
            "agreement": overlap,
            "disagreement": len(dry_positive) - overlap,
            "unknown": unknown,
            "agreement_rate_among_evaluable": overlap / len(dry_positive),
        },
        {
            "pool": "exact dry-; agreement means wet-",
            "n": len(dry_negative),
            "agreement": int((~dry_negative["wet_positive"]).sum()),
            "disagreement": int(dry_negative["wet_positive"].sum()),
            "unknown": 0,
            "agreement_rate_among_evaluable": float((~dry_negative["wet_positive"]).mean()),
        },
    ]
    pd.DataFrame(pool_rows).to_csv(OUT / "pool_design_comparison.csv", index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    all_pairs, exact, dry_positive, dry_negative, all_dry_positive = load_data()
    bait = bait_summary(dry_positive)
    quintiles = quintile_summary(dry_positive)
    expr500 = exact[exact["dry_positive"] & exact["expression_mean_all_samples"].gt(500)].copy()
    expr_summary = expression_cutoff_summary(exact)
    write_tables(all_pairs, exact, dry_positive, dry_negative, all_dry_positive, bait, quintiles, expr_summary)


if __name__ == "__main__":
    main()
