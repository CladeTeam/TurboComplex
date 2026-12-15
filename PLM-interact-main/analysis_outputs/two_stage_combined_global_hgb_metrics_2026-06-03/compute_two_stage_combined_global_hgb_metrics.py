#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path("./PLM-interact-main")
RUN_TAG = "mlm_pretrain_id070_cov80_id070_cov80_filtered_SaProt_650M_AF2-2026-04-29_14-22-25"
FIRST_ROOT = ROOT / "results" / "retrain_mlm_saprot_id070_cov80" / RUN_TAG
OUT = ROOT / "analysis_outputs" / "two_stage_combined_global_hgb_metrics_2026-06-03"

SCORE_COL = "combined_global_hgb_score"
HGB_PRED_COL = "combined_global_hgb_pred_label_enc_threshold_0p5"

DATASETS = {
    "human": {
        "first_stage": FIRST_ROOT / "best_human" / "predictions.csv",
        "selected": ROOT
        / "analysis_outputs"
        / "protenix05_human_prob_ge_0p8_2026-04-29_14-22-25"
        / "selected_pairs_with_msa_mapping.csv",
        "second_stage": ROOT
        / "analysis_outputs"
        / "protenix05_human_prob_ge_0p8_2026-04-29_14-22-25"
        / "ppi_combined_global_hist_gradient_boosting"
        / "all_predictions.csv",
        "selection_rule": "PLM prob >= 0.8",
    },
    "micro": {
        "first_stage": FIRST_ROOT / "best_micro" / "predictions.csv",
        "selected": ROOT
        / "analysis_outputs"
        / "protenix05_micro_prob_ge_0p95_2026-04-29_14-22-25"
        / "selected_pairs_with_msa_mapping.csv",
        "second_stage": ROOT
        / "analysis_outputs"
        / "protenix05_micro_prob_ge_0p95_2026-04-29_14-22-25"
        / "ppi_combined_global_hist_gradient_boosting"
        / "all_predictions.csv",
        "selection_rule": "PLM prob >= 0.95",
    },
}

TOPK_PCTS = tuple(range(10, 100, 10))
REQUESTED_COLS = [
    "dataset",
    "mode",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "pr_auc",
    "roc_auc",
    "mcc",
    "threshold",
] + [f"recall@{p}%" for p in TOPK_PCTS] + [f"enrichment@{p}%" for p in TOPK_PCTS]


def hard_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }


def rank_metrics(y_true: pd.Series, order_score: pd.Series) -> dict[str, float]:
    work = pd.DataFrame({"y_true": y_true.astype(int), "score": order_score.astype(float)})
    grouped = (
        work.groupby("score", dropna=False)
        .agg(n=("y_true", "size"), positives=("y_true", "sum"))
        .reset_index()
        .sort_values("score", ascending=False)
    )
    total = len(work)
    total_pos = int(work["y_true"].sum())
    prevalence = total_pos / total if total else np.nan
    out: dict[str, float] = {}
    for pct in TOPK_PCTS:
        n_top = int(np.ceil(total * pct / 100.0))
        seen = 0
        positives = 0.0
        for row in grouped.itertuples(index=False):
            n_group = int(row.n)
            pos_group = int(row.positives)
            if seen + n_group <= n_top:
                seen += n_group
                positives += pos_group
                continue
            need = n_top - seen
            if need > 0:
                positives += need * (pos_group / n_group)
            break
        recall = positives / total_pos if total_pos else np.nan
        precision_at_k = positives / n_top if n_top else np.nan
        out[f"recall@{pct}%"] = float(recall)
        out[f"enrichment@{pct}%"] = (
            float(precision_at_k / prevalence) if prevalence and not np.isnan(prevalence) else np.nan
        )
    return out


def safe_auc(y_true: pd.Series, score: pd.Series) -> float:
    return float(roc_auc_score(y_true, score)) if y_true.nunique() == 2 else np.nan


def safe_ap(y_true: pd.Series, score: pd.Series) -> float:
    return float(average_precision_score(y_true, score)) if y_true.nunique() == 2 else np.nan


def best_thresholds(y_true: pd.Series, score: pd.Series) -> tuple[float, float]:
    work = (
        pd.DataFrame({"y_true": y_true.astype(int), "score": score.astype(float)})
        .groupby("score", dropna=False)
        .agg(n=("y_true", "size"), positives=("y_true", "sum"))
        .reset_index()
        .sort_values("score", ascending=False)
    )
    total_pos = int(y_true.sum())
    total_neg = int((y_true == 0).sum())
    tp = fp = 0
    rows = []
    for row in work.itertuples(index=False):
        n_group = int(row.n)
        pos_group = int(row.positives)
        neg_group = n_group - pos_group
        tp += pos_group
        fp += neg_group
        fn = total_pos - tp
        tn = total_neg - fp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        youden = recall + specificity - 1.0
        rows.append((float(row.score), float(youden), float(f1)))
    best_youden = max(rows, key=lambda x: (x[1], x[2], -x[0]))
    best_f1 = max(rows, key=lambda x: (x[2], x[1], -x[0]))
    return best_youden[0], best_f1[0]


def load_and_merge(name: str, cfg: dict[str, Path | str]) -> pd.DataFrame:
    first = pd.read_csv(cfg["first_stage"])
    first = first.rename(columns={"prob": "first_stage_prob"})
    first["row_idx"] = first["row_idx"].astype(int)
    first["y_true"] = first["y_true"].astype(int)

    selected = pd.read_csv(cfg["selected"])
    selected = selected[
        ["row_idx", "pair", "protein_id_1", "protein_id_2", "prob", "y_true", "job_name"]
    ].copy()
    selected = selected.rename(
        columns={
            "prob": "selected_first_stage_prob",
            "y_true": "selected_y_true",
        }
    )
    selected["row_idx"] = selected["row_idx"].astype(int)
    selected["job_name"] = selected["job_name"].astype(str)

    second = pd.read_csv(cfg["second_stage"])
    required = {"protein_name", SCORE_COL, HGB_PRED_COL}
    missing = required - set(second.columns)
    if missing:
        raise ValueError(f"{name}: missing columns in second-stage CSV: {sorted(missing)}")
    second = second[["protein_name", SCORE_COL, HGB_PRED_COL]].copy()
    second["protein_name"] = second["protein_name"].astype(str)
    second[SCORE_COL] = second[SCORE_COL].astype(float)
    second[HGB_PRED_COL] = second[HGB_PRED_COL].astype(int)

    if second["protein_name"].duplicated().any():
        dupes = second.loc[second["protein_name"].duplicated(), "protein_name"].head(10).tolist()
        raise ValueError(f"{name}: duplicated protein_name in second-stage CSV: {dupes}")

    selected = selected.merge(
        second,
        left_on="job_name",
        right_on="protein_name",
        how="left",
        validate="one_to_one",
    )
    merged = first.merge(selected, on="row_idx", how="left", validate="one_to_one")
    merged["dataset"] = name
    merged["selection_rule"] = str(cfg["selection_rule"])
    merged["entered_second_stage"] = merged["job_name"].notna()
    merged["has_second_stage_score"] = merged[SCORE_COL].notna()

    bad_label = merged["selected_y_true"].notna() & (
        merged["selected_y_true"].astype("Int64") != merged["y_true"].astype("Int64")
    )
    if bad_label.any():
        raise ValueError(f"{name}: selected_y_true disagrees with first-stage y_true")
    missing_score = merged["entered_second_stage"] & ~merged["has_second_stage_score"]
    if missing_score.any():
        examples = merged.loc[missing_score, ["row_idx", "job_name"]].head(10).to_dict("records")
        raise ValueError(f"{name}: selected rows missing second-stage score examples={examples}")

    # Keep the requested ranking: all selected second-stage rows are ahead of all
    # unselected first-stage rows, while each stage uses its own score internally.
    merged["two_stage_score"] = np.where(
        merged["entered_second_stage"],
        1.0 + merged[SCORE_COL].astype(float),
        merged["first_stage_prob"].astype(float),
    )
    merged["stage_rank"] = np.where(merged["entered_second_stage"], 0, 1)
    merged["hgb_0p5_plus_first_stage_0p5_pred"] = np.where(
        merged["entered_second_stage"],
        merged[HGB_PRED_COL].fillna(0).astype(int),
        (merged["first_stage_prob"].astype(float) >= 0.5).astype(int),
    )
    merged["hgb_0p5_unselected_negative_pred"] = np.where(
        merged["entered_second_stage"],
        merged[HGB_PRED_COL].fillna(0).astype(int),
        0,
    )
    merged = merged.sort_values(
        ["stage_rank", SCORE_COL, "first_stage_prob", "row_idx"],
        ascending=[True, False, False, True],
    ).reset_index(drop=True)
    merged.insert(0, "two_stage_rank", np.arange(1, len(merged) + 1))
    return merged


def metrics_for_dataset(name: str, merged: pd.DataFrame) -> tuple[dict[str, object], pd.DataFrame]:
    y_true = merged["y_true"].astype(int)
    score = merged["two_stage_score"].astype(float)
    rank = rank_metrics(y_true, score)
    common = {
        "dataset": name,
        "n_total": int(len(merged)),
        "n_positive": int(y_true.sum()),
        "n_negative": int((y_true == 0).sum()),
        "n_entered_second_stage": int(merged["entered_second_stage"].sum()),
        "n_has_second_stage_score": int(merged["has_second_stage_score"].sum()),
        "n_missing_second_stage_score": int(
            (merged["entered_second_stage"] & ~merged["has_second_stage_score"]).sum()
        ),
        "second_stage_positive": int(merged.loc[merged["entered_second_stage"], "y_true"].sum()),
        "second_stage_negative": int((merged.loc[merged["entered_second_stage"], "y_true"] == 0).sum()),
        "second_stage_hgb_pred_positive": int(
            merged.loc[merged["entered_second_stage"], HGB_PRED_COL].sum()
        ),
        "unselected_positive": int(merged.loc[~merged["entered_second_stage"], "y_true"].sum()),
        "unselected_negative": int((merged.loc[~merged["entered_second_stage"], "y_true"] == 0).sum()),
        "pr_auc": safe_ap(y_true, score),
        "roc_auc": safe_auc(y_true, score),
        "second_stage_score_min": float(merged.loc[merged["entered_second_stage"], SCORE_COL].min()),
        "second_stage_score_mean": float(merged.loc[merged["entered_second_stage"], SCORE_COL].mean()),
        "second_stage_score_max": float(merged.loc[merged["entered_second_stage"], SCORE_COL].max()),
    }
    best_youden, best_f1 = best_thresholds(y_true, score)
    threshold_modes = [
        ("threshold_0p5_unified_score", 0.5, (score >= 0.5).astype(int)),
        ("stage_boundary_threshold_1p0", 1.0, (score >= 1.0).astype(int)),
        ("second_stage_hgb_0p5_with_stage_boundary", 1.5, (score >= 1.5).astype(int)),
        (
            "second_stage_hgb_0p5_plus_first_stage_0p5",
            0.5,
            merged["hgb_0p5_plus_first_stage_0p5_pred"].astype(int),
        ),
        (
            "second_stage_hgb_0p5_unselected_negative",
            0.5,
            merged["hgb_0p5_unselected_negative_pred"].astype(int),
        ),
        ("best_youden", best_youden, (score >= best_youden).astype(int)),
        ("best_f1", best_f1, (score >= best_f1).astype(int)),
    ]
    rows = []
    for mode, threshold, pred in threshold_modes:
        row = {
            "dataset": name,
            "mode": mode,
            "threshold": float(threshold),
            "pr_auc": common["pr_auc"],
            "roc_auc": common["roc_auc"],
        }
        row.update(hard_metrics(y_true, pred))
        row.update(rank)
        rows.append(row)
    return common, pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = []
    metric_parts = []
    for name, cfg in DATASETS.items():
        merged = load_and_merge(name, cfg)
        merged.to_csv(OUT / f"{name}_two_stage_combined_global_hgb_ranked_scores.csv", index=False)
        summary, metrics = metrics_for_dataset(name, merged)
        summaries.append(summary)
        metric_parts.append(metrics)

    summary_df = pd.DataFrame(summaries)
    metrics_df = pd.concat(metric_parts, ignore_index=True)
    summary_df.to_csv(OUT / "summary.csv", index=False)
    metrics_df.to_csv(OUT / "metrics_all_threshold_modes.csv", index=False)
    metrics_df[REQUESTED_COLS].to_csv(OUT / "requested_metrics.csv", index=False)
    (OUT / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("Summary")
    print(summary_df.to_string(index=False))
    print()
    print("Requested metrics")
    print(metrics_df[REQUESTED_COLS].to_string(index=False))
    print()
    print(f"Wrote: {OUT}")


if __name__ == "__main__":
    main()
