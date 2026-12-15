#!/usr/bin/env python3
"""Compare dry/wet overlap designs without changing the existing outputs.

This script evaluates the current joined table under several explicit choices:

* wet label: High only, or High + Peak Found;
* non_exist: exclude, treat as negative, or remove as uncertain;
* expression: no gate, remove low-expression negatives, or gate the dry score;
* dry threshold: threshold sweep for the original and expression-gated scores.

The goal is to distinguish a genuine improvement in agreement from a precision
increase caused only by changing the denominator.
"""

from __future__ import annotations

import json
from pathlib import Path


import numpy as np
import pandas as pd


BASE = Path("./IPMS/mass_spectrometry")
INPUT = BASE / "wt_defense_expression_adjusted_prediction_analysis" / "all_pairs_with_expression_adjusted_predictions.csv"
OUT = BASE / "overlap" / "design_comparison"

EXPR_CUTOFFS = [0, 10, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
PROB_THRESHOLDS = [round(x, 2) for x in np.arange(0.0, 1.001, 0.05)]


def safe_div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def matthews(tp: int, fp: int, tn: int, fn: int) -> float:
    den = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    return safe_div(tp * tn - fp * fn, float(np.sqrt(den))) if den else 0.0


def average_precision(scores: pd.Series, labels: pd.Series) -> float:
    order = np.argsort(-scores.to_numpy(), kind="mergesort")
    y = labels.to_numpy()[order]
    total_pos = int(y.sum())
    if total_pos == 0:
        return 0.0
    tp = 0
    ap = 0.0
    for idx, value in enumerate(y, start=1):
        if value == 1:
            tp += 1
            ap += tp / idx
    return float(ap / total_pos)


def roc_auc(scores: pd.Series, labels: pd.Series) -> float:
    values = list(zip(scores.to_numpy().tolist(), labels.to_numpy().tolist()))
    pos = sum(label for _, label in values)
    neg = len(values) - pos
    if pos == 0 or neg == 0:
        return 0.0
    # Mann-Whitney formulation with average ranks for tied scores.
    values.sort(key=lambda item: item[0])
    rank_sum_pos = 0.0
    idx = 0
    while idx < len(values):
        end = idx + 1
        while end < len(values) and values[end][0] == values[idx][0]:
            end += 1
        avg_rank = (idx + 1 + end) / 2.0
        rank_sum_pos += avg_rank * sum(label for _, label in values[idx:end])
        idx = end
    return float((rank_sum_pos - pos * (pos + 1) / 2.0) / (pos * neg))


def ranking_metrics(scores: pd.Series, labels: pd.Series) -> tuple[float, float]:
    """Return (PR-AUC, ROC-AUC), computed once per score/label vector."""
    scores = pd.to_numeric(scores, errors="coerce").fillna(0.0)
    labels = pd.to_numeric(labels, errors="coerce").fillna(0).astype(int)
    if labels.nunique() <= 1:
        return 0.0, 0.0
    return average_precision(scores, labels), roc_auc(scores, labels)


def metrics(
    scores: pd.Series,
    labels: pd.Series,
    threshold: float,
    rank_values: tuple[float, float] | None = None,
) -> dict[str, float | int]:
    scores = pd.to_numeric(scores, errors="coerce").fillna(0.0)
    labels = pd.to_numeric(labels, errors="coerce").fillna(0).astype(int)
    pred = (scores >= threshold).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    specificity = safe_div(tn, tn + fp)
    balanced_accuracy = (recall + specificity) / 2
    jaccard = safe_div(tp, tp + fp + fn)
    if labels.nunique() > 1:
        mcc = matthews(tp, fp, tn, fn)
        if rank_values is None:
            rank_values = ranking_metrics(scores, labels)
        pr_auc, roc_auc_value = rank_values
    else:
        mcc = pr_auc = roc_auc_value = 0.0
    return {
        "n": int(len(labels)),
        "wet_positive": int(labels.sum()),
        "wet_negative": int(len(labels) - labels.sum()),
        "dry_positive": int(pred.sum()),
        "tp_overlap": tp,
        "fp_dry_only": fp,
        "tn_neither": tn,
        "fn_wet_only": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "jaccard": jaccard,
        "mcc": mcc,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc_value,
        "positive_rate": safe_div(int(labels.sum()), len(labels)),
        "selected_rate": safe_div(int(pred.sum()), len(labels)),
        "threshold": threshold,
    }


def make_masks(df: pd.DataFrame, expr_cutoff: float) -> dict[str, pd.Series]:
    observed = df["match_strategy"].eq("exact")
    wet_positive = df["wet_detected"].eq(1)
    high_expr = df["expression_mean_all_samples"].gt(expr_cutoff)
    # Current final-figure rule: retain all wet positives; retain any label-0
    # pair only when expression is above the cutoff. This intentionally keeps
    # high-expression non_exist rows, so they can be audited separately.
    current_retained = wet_positive | high_expr
    # Same expression rule restricted to observed MS records.
    observed_retained = observed & current_retained
    return {
        "full_nonexist_negative": pd.Series(True, index=df.index),
        "observed_only": observed,
        "current_retained": current_retained,
        "observed_expr_retained": observed_retained,
    }


def build_design_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    label_specs = {
        "detected_high_or_peak": "wet_detected",
        "strict_high_only": "wet_strict",
    }
    for label_name, label_col in label_specs.items():
        for cutoff in EXPR_CUTOFFS:
            masks = make_masks(df, cutoff)
            for population, mask in masks.items():
                subset = df.loc[mask].copy()
                # The score-gated designs are evaluated alongside the original
                # score. They are explicit changes to the dry prediction.
                gate = subset["expression_mean_all_samples"].gt(cutoff)
                original_score = subset["prob"]
                gated_score = original_score.where(gate, 0.0)
                for score_mode, score in {
                    "original_prob": original_score,
                    "expression_gated_prob": gated_score,
                }.items():
                    rank_values = ranking_metrics(score, subset[label_col])
                    for threshold in PROB_THRESHOLDS:
                        m = metrics(score, subset[label_col], threshold, rank_values=rank_values)
                        m.update(
                            {
                                "label_scheme": label_name,
                                "population": population,
                                "expression_cutoff": cutoff,
                                "score_mode": score_mode,
                            }
                        )
                        # Audit fields make denominator changes visible.
                        m["exact_observed_n"] = int(subset["match_strategy"].eq("exact").sum())
                        m["non_exist_n"] = int(subset["match_strategy"].eq("non_exist").sum())
                        m["status_not_found_n"] = int(subset["found_status_in_bait"].eq("Not Found").sum())
                        rows.append(m)
    return pd.DataFrame(rows)


def write_summary_tables(results: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT / "all_design_metrics.csv", index=False)

    # A practical comparison at the conventional prob threshold 0.5.
    at05 = results[results["threshold"].eq(0.5)].copy()
    at05.to_csv(OUT / "design_metrics_at_prob_0_5.csv", index=False)

    # Best threshold by F1 within each explicit design, restricted to the
    # meaningful dry-positive range (>=0.5). Threshold 0 would classify every
    # retained row as positive and is not a useful model operating point.
    key = ["label_scheme", "population", "expression_cutoff", "score_mode"]
    thresholded = results[results["threshold"] >= 0.5].copy()
    best = (
        thresholded.sort_values(key + ["f1", "tp_overlap", "precision", "threshold"], ascending=[True] * len(key) + [False, False, False, True])
        .groupby(key, as_index=False, sort=False)
        .head(1)
        .copy()
    )
    best.to_csv(OUT / "best_threshold_by_design.csv", index=False)

    # A shortlist of designs where precision is high but denominator size is
    # still substantial. This prevents selecting a tiny, trivially positive
    # subset solely because its precision is close to 1.
    shortlist = at05[
        (at05["n"] >= 1000)
        & (at05["dry_positive"] >= 100)
    ].sort_values(["label_scheme", "f1", "tp_overlap"], ascending=[True, False, False])
    shortlist.to_csv(OUT / "shortlist_at_prob_0_5.csv", index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT)
    df["wet_detected"] = df["found_status_in_bait"].isin(["High", "Peak Found"]).astype(int)
    df["wet_strict"] = df["found_status_in_bait"].eq("High").astype(int)
    results = build_design_rows(df)
    write_summary_tables(results)

    summary = {
        "input": str(INPUT),
        "pair_count": int(len(df)),
        "exact_observed_count": int(df["match_strategy"].eq("exact").sum()),
        "non_exist_count": int(df["match_strategy"].eq("non_exist").sum()),
        "expression_columns_used_in_upstream": 12,
        "expression_mean_field": "expression_mean_all_samples",
        "expression_cutoffs": EXPR_CUTOFFS,
        "prob_thresholds": PROB_THRESHOLDS,
    }
    (OUT / "comparison_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
