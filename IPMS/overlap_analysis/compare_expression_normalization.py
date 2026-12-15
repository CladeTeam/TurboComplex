#!/usr/bin/env python3
"""Compare raw and library-size-normalized expression for candidate ranking.

This is a sensitivity analysis only. It does not change the upstream joined
table or the current final figure. The expression workbook is treated as a
count-like matrix; CPM is computed per sample before taking the row mean.
"""

from __future__ import annotations

import json
from pathlib import Path


import numpy as np
import pandas as pd
from openpyxl import load_workbook


BASE = Path("./IPMS/mass_spectrometry")
CURRENT = BASE / "wt_defense_expression_adjusted_prediction_analysis" / "all_pairs_with_expression_adjusted_predictions.csv"
EXPRESSION = BASE / "WT_expression.xlsx"
OUT = BASE / "overlap" / "design_comparison"


def load_expression() -> tuple[pd.DataFrame, dict[str, float]]:
    worksheet = load_workbook(EXPRESSION, read_only=True, data_only=True).active
    rows = list(worksheet.iter_rows(values_only=True))
    header = list(rows[0])
    expression = pd.DataFrame(rows[1:], columns=header)
    value_columns = header[1:]
    for column in value_columns:
        expression[column] = pd.to_numeric(expression[column], errors="coerce").fillna(0.0)
    sample_totals = expression[value_columns].sum(axis=0)
    cpm = expression[value_columns].div(sample_totals, axis=1) * 1_000_000.0
    expression["raw_mean"] = expression[value_columns].mean(axis=1)
    expression["cpm_mean"] = cpm.mean(axis=1)
    expression["log1p_cpm_mean"] = np.log1p(cpm).mean(axis=1)
    return expression.set_index("Geneid")[["raw_mean", "cpm_mean", "log1p_cpm_mean"]], sample_totals.to_dict()


def rank_rows(df: pd.DataFrame, score_column: str, score_label: str, ks: list[int]) -> list[dict[str, object]]:
    order = np.argsort(-df[score_column].fillna(0.0).to_numpy(), kind="mergesort")
    out: list[dict[str, object]] = []
    for k in ks:
        selected = df.iloc[order[:k]]
        out.append(
            {
                "strategy": score_label,
                "k": int(k),
                "selected_n": int(len(selected)),
                "detected_tp": int(selected["wet_detected"].sum()),
                "detected_precision": float(selected["wet_detected"].mean()),
                "strict_high_tp": int(selected["wet_strict"].sum()),
                "strict_high_precision": float(selected["wet_strict"].mean()),
                "median_score": float(selected[score_column].median()),
            }
        )
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    expression, sample_totals = load_expression()
    joined = pd.read_csv(CURRENT)
    dry = joined[joined["match_strategy"].eq("exact") & joined["prob"].ge(0.5)].copy()
    dry["wet_detected"] = dry["found_status_in_bait"].isin(["High", "Peak Found"]).astype(int)
    dry["wet_strict"] = dry["found_status_in_bait"].eq("High").astype(int)
    dry = dry.join(expression, on="canonical_orf_id_for_expression")
    # Missing expression IDs are retained as zero for sensitivity analysis;
    # they naturally fall to the bottom of an expression-prioritized list.
    for column in ["raw_mean", "cpm_mean", "log1p_cpm_mean"]:
        dry[column] = dry[column].fillna(0.0)
    dry["hybrid_log1p_cpm"] = 0.25 * dry["prob"].rank(pct=True) + 0.75 * dry["log1p_cpm_mean"].rank(pct=True)
    ks = [100, 250, 500, 1000, 1500, 2000, 2500, len(dry)]
    strategies = [
        ("prob", "Dry prob only"),
        ("raw_mean", "Raw expression mean"),
        ("cpm_mean", "CPM expression mean"),
        ("log1p_cpm_mean", "Mean log1p(CPM)"),
        ("hybrid_log1p_cpm", "Hybrid (25% prob + 75% log1p(CPM))"),
    ]
    rows: list[dict[str, object]] = []
    for score_column, score_label in strategies:
        rows.extend(rank_rows(dry, score_column, score_label, ks))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "expression_normalization_ranking_comparison.csv", index=False)
    (OUT / "expression_normalization_summary.json").write_text(
        json.dumps(
            {
                "candidate_pool_n": int(len(dry)),
                "expression_matched_n": int(dry["expression_matched"].sum()),
                "sample_totals": sample_totals,
                "note": "CPM is computed per sample before row averaging; missing expression IDs are set to zero for ranking.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    colors = {
        "Dry prob only": "#2F6F9F",
        "Raw expression mean": "#2E9E44",
        "CPM expression mean": "#D9902F",
        "Mean log1p(CPM)": "#B05A9A",
        "Hybrid (25% prob + 75% log1p(CPM))": "#7B61A8",
    }


if __name__ == "__main__":
    main()
