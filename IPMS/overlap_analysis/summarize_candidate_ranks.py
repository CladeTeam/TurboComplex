#!/usr/bin/env python3
"""Calculate candidate rank, abundance and agreement summaries."""

from __future__ import annotations

import json
from pathlib import Path


import numpy as np
import pandas as pd
from openpyxl import load_workbook


BASE = Path("./IPMS/mass_spectrometry")
CURRENT = BASE / "wt_defense_expression_adjusted_prediction_analysis" / "all_pairs_with_expression_adjusted_predictions.csv"
MS_XLSX = BASE / "protein_abundance.xlsx"
OUT = BASE / "overlap" / "design_comparison"


def corr_pair(frame: pd.DataFrame, x: str, y: str, method: str) -> float:
    sub = frame[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
    return float(sub.corr(method=method).iloc[0, 1]) if len(sub) > 1 else 0.0


def load_bait_factors() -> dict[str, float]:
    ws = load_workbook(MS_XLSX, read_only=True, data_only=True)["Sheet1"]
    rows = ws.iter_rows(values_only=True)
    header = list(next(rows))
    bait_cols = [str(x) for x in header[1:12] if x]
    matrix = pd.DataFrame(rows, columns=header)
    factors: dict[str, float] = {}
    for bait in bait_cols:
        values = pd.to_numeric(matrix[bait], errors="coerce").fillna(0.0)
        positive = values[values > 0]
        factors[bait] = float(positive.median()) if len(positive) else 1.0
    return factors


def prepare() -> tuple[pd.DataFrame, dict[str, float]]:
    df = pd.read_csv(CURRENT)
    df["wet_detected"] = df["found_status_in_bait"].isin(["High", "Peak Found"]).astype(int)
    df["wet_strict"] = df["found_status_in_bait"].eq("High").astype(int)
    factors = load_bait_factors()
    df["bait_factor_positive_median"] = df["id_1"].map(factors)
    df["abundance_norm"] = df["abundance_in_bait"] / df["bait_factor_positive_median"]
    df["log10_abundance_norm_plus1"] = np.log10(df["abundance_norm"] + 1.0)
    df["observed_ms"] = df["match_strategy"].eq("exact")
    return df, factors


def summarize_quantitative(df: pd.DataFrame) -> dict[str, object]:
    dry = df[df["observed_ms"] & df["prob"].ge(0.5)].copy()
    overlap = dry[dry["wet_detected"].eq(1)].copy()
    corr_p = corr_pair(overlap, "prob", "log10_abundance_norm_plus1", "pearson")
    corr_s = corr_pair(overlap, "prob", "log10_abundance_norm_plus1", "spearman")
    for status, group in overlap.groupby("found_status_in_bait"):
        pass
    stats: dict[str, object] = {
        "dry_positive_observed_n": int(len(dry)),
        "overlap_n": int(len(overlap)),
        "overlap_abundance_positive_n": int((overlap["abundance_in_bait"] > 0).sum()),
        "pearson_prob_vs_log10_normalized_abundance_overlap": corr_p,
        "spearman_prob_vs_log10_normalized_abundance_overlap": corr_s,
        "status_summary": {},
    }
    for status in ["High", "Peak Found", "Not Found"]:
        group = dry[dry["found_status_in_bait"].eq(status)]
        if group.empty:
            continue
        stats["status_summary"][status] = {
            "n": int(len(group)),
            "abundance_positive_n": int((group["abundance_in_bait"] > 0).sum()),
            "raw_abundance_median": float(group["abundance_in_bait"].median()),
            "log10_normalized_abundance_median": float(group["log10_abundance_norm_plus1"].median()),
            "prob_median": float(group["prob"].median()),
        }

    (OUT / "quantitative_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def rank_summary(df: pd.DataFrame) -> pd.DataFrame:
    dry = df[df["observed_ms"] & df["prob"].ge(0.5)].copy()
    dry = dry.sort_values(["prob", "id_1", "id_2"], ascending=[False, True, True]).reset_index(drop=True)
    dry["rank"] = np.arange(1, len(dry) + 1)
    dry["decile"] = np.ceil(dry["rank"] / len(dry) * 10).astype(int).clip(1, 10)
    rows = []
    for decile, g in dry.groupby("decile", sort=True):
        positive_abund = g.loc[g["abundance_in_bait"] > 0, "log10_abundance_norm_plus1"]
        rows.append({
            "decile_top_to_bottom": int(decile),
            "rank_min": int(g["rank"].min()),
            "rank_max": int(g["rank"].max()),
            "n": int(len(g)),
            "prob_min": float(g["prob"].min()),
            "prob_median": float(g["prob"].median()),
            "prob_max": float(g["prob"].max()),
            "high_n": int(g["found_status_in_bait"].eq("High").sum()),
            "peak_found_n": int(g["found_status_in_bait"].eq("Peak Found").sum()),
            "not_found_n": int(g["found_status_in_bait"].eq("Not Found").sum()),
            "detected_rate_high_or_peak": float(g["wet_detected"].mean()),
            "strict_high_rate": float(g["wet_strict"].mean()),
            "abundance_positive_n": int((g["abundance_in_bait"] > 0).sum()),
            "median_log10_normalized_abundance_positive_only": float(positive_abund.median()) if len(positive_abund) else 0.0,
            "q25_log10_normalized_abundance_positive_only": float(positive_abund.quantile(0.25)) if len(positive_abund) else 0.0,
            "q75_log10_normalized_abundance_positive_only": float(positive_abund.quantile(0.75)) if len(positive_abund) else 0.0,
        })
    return pd.DataFrame(rows)


def write_rank_summary(df: pd.DataFrame) -> None:
    summary = rank_summary(df)
    summary.to_csv(OUT / "rank_decile_summary.csv", index=False)
    x = summary["decile_top_to_bottom"].to_numpy()


def candidate_priority_comparison(df: pd.DataFrame) -> None:
    """Compare ranking strategies inside the dry-positive candidate pool.

    This directly matches the practical use case: retain dry-positive calls
    (prob >= 0.5), then decide which finite number of candidates to validate.
    """
    dry = df[df["observed_ms"] & df["prob"].ge(0.5)].copy()
    dry["prob_rank"] = dry["prob"].rank(method="average", pct=True)
    dry["expr_rank"] = dry["expression_mean_all_samples"].rank(method="average", pct=True)
    dry["hybrid_rank"] = 0.25 * dry["prob_rank"] + 0.75 * dry["expr_rank"]
    dry = dry.reset_index(drop=True)
    strategies = {
        "Dry prob only": "prob_rank",
        "Expression within Dry+": "expr_rank",
        "Hybrid (25% prob + 75% expression)": "hybrid_rank",
    }
    ks = [100, 250, 500, 1000, 1500, 2000, 2500, len(dry)]
    rows = []
    for strategy, score_col in strategies.items():
        order = np.argsort(-dry[score_col].to_numpy(), kind="mergesort")
        for k in ks:
            sel = dry.iloc[order[:k]]
            rows.append({
                "strategy": strategy,
                "k": int(k),
                "selected_n": int(len(sel)),
                "detected_tp": int(sel["wet_detected"].sum()),
                "detected_precision": float(sel["wet_detected"].mean()),
                "strict_high_tp": int(sel["wet_strict"].sum()),
                "strict_high_precision": float(sel["wet_strict"].mean()),
                "median_expression": float(sel["expression_mean_all_samples"].median()),
                "median_prob": float(sel["prob"].median()),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "candidate_priority_ranking_comparison.csv", index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df, factors = prepare()
    summarize_quantitative(df)
    write_rank_summary(df)
    candidate_priority_comparison(df)
    (OUT / "bait_positive_median_factors.json").write_text(json.dumps(factors, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
