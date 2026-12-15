#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path("./PLM-interact-main/analysis_outputs")
OUT = ROOT / "ppi_ml_metric_fit_2026-05-22"

DATASETS = {
    "human": {
        "input_dir": ROOT / "protenix05_human_prob_ge_0p8_2026-04-29_14-22-25",
        "ppi_scene": "human",
        "plm_threshold": 0.8,
        "ppi_model": "RandomForestClassifier/protenix05",
    },
    "micro": {
        "input_dir": ROOT / "protenix05_micro_prob_ge_0p95_2026-04-29_14-22-25",
        "ppi_scene": "ecoliphage",
        "plm_threshold": 0.95,
        "ppi_model": "RandomForestClassifier/protenix05",
    },
}


def safe_auc(y_true: pd.Series, score: pd.Series) -> float:
    if y_true.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y_true, score))


def safe_ap(y_true: pd.Series, score: pd.Series) -> float:
    if y_true.nunique() < 2:
        return float("nan")
    return float(average_precision_score(y_true, score))


def hard_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float | int]:
    labels = [0, 1]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    return {
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def metrics_at_threshold(y_true: pd.Series, score: pd.Series, threshold: float) -> dict[str, float | int]:
    y_pred = (score >= threshold).astype(int)
    out = hard_metrics(y_true, y_pred)
    out["threshold"] = float(threshold)
    return out


def best_thresholds(y_true: pd.Series, score: pd.Series) -> tuple[float, float]:
    thresholds = np.unique(np.r_[0.0, score.dropna().to_numpy(dtype=float), 1.0])
    rows = []
    for t in thresholds:
        m = metrics_at_threshold(y_true, score, float(t))
        rows.append((float(t), m["recall"] + m["specificity"] - 1.0, m["f1"]))
    by_youden = max(rows, key=lambda x: (x[1], x[2], -x[0]))
    by_f1 = max(rows, key=lambda x: (x[2], x[1], -x[0]))
    return float(by_youden[0]), float(by_f1[0])


def load_ppi_predictions(input_dir: Path) -> pd.DataFrame:
    pred_dir = input_dir / "ppi_ml_random_forest"
    parts = []
    for p in sorted(pred_dir.glob("gpu_*_predictions.csv")):
        df = pd.read_csv(p)
        df["source_prediction_file"] = p.name
        parts.append(df)
    if not parts:
        raise FileNotFoundError(f"No gpu_*_predictions.csv files under {pred_dir}")
    pred = pd.concat(parts, ignore_index=True)
    pred = pred.drop_duplicates(subset=["protein_name"], keep="first")
    return pred


def probability_bins(df: pd.DataFrame, dataset: str, score_col: str) -> pd.DataFrame:
    bins = np.linspace(0.0, 1.0, 11)
    work = df[[score_col, "y_true"]].dropna().copy()
    work["bin"] = pd.cut(work[score_col], bins=bins, include_lowest=True)
    out = (
        work.groupby("bin", observed=False)
        .agg(
            n=("y_true", "size"),
            positives=("y_true", "sum"),
            observed_positive_rate=("y_true", "mean"),
            score_mean=(score_col, "mean"),
            score_min=(score_col, "min"),
            score_max=(score_col, "max"),
        )
        .reset_index()
    )
    out["dataset"] = dataset
    out["score_col"] = score_col
    return out[["dataset", "score_col", "bin", "n", "positives", "observed_positive_rate", "score_mean", "score_min", "score_max"]]


def summarize_dataset(name: str, cfg: dict) -> tuple[pd.DataFrame, dict, list[dict], list[pd.DataFrame]]:
    input_dir = Path(cfg["input_dir"])
    selected = pd.read_csv(input_dir / "selected_pairs_with_msa_mapping.csv")
    pred = load_ppi_predictions(input_dir)

    merged = selected.merge(
        pred,
        left_on="job_name",
        right_on="protein_name",
        how="left",
        validate="one_to_one",
    )
    merged["dataset"] = name
    merged["ppi_scene"] = cfg["ppi_scene"]
    merged["ppi_model"] = cfg["ppi_model"]
    merged["ppi_label_binary"] = merged["pred_label"].map({"negative": 0, "positive": 1})
    merged["plm_selected_label"] = (merged["prob"] >= float(cfg["plm_threshold"])).astype(int)
    merged["iptm_threshold_0p5_label"] = (merged["iptm"] >= 0.5).astype("Int64")

    out_csv = OUT / f"{name}_ppi_ml_merged.csv"
    merged.to_csv(out_csv, index=False)

    eval_df = merged.dropna(subset=["y_true", "proba_positive"]).copy()
    eval_df["y_true"] = eval_df["y_true"].astype(int)
    eval_df["ppi_label_binary"] = eval_df["ppi_label_binary"].astype(int)

    youden_t, f1_t = best_thresholds(eval_df["y_true"], eval_df["proba_positive"])
    summary = {
        "dataset": name,
        "ppi_scene": cfg["ppi_scene"],
        "ppi_model": cfg["ppi_model"],
        "selected_pairs": int(len(selected)),
        "ppi_prediction_rows": int(len(pred)),
        "merged_rows": int(len(merged)),
        "rows_with_ppi_prediction": int(merged["proba_positive"].notna().sum()),
        "missing_ppi_prediction_rows": int(merged["proba_positive"].isna().sum()),
        "y_true_positive": int(eval_df["y_true"].sum()),
        "y_true_negative": int((eval_df["y_true"] == 0).sum()),
        "plm_threshold": float(cfg["plm_threshold"]),
        "ppi_pred_positive": int((eval_df["pred_label"] == "positive").sum()),
        "ppi_pred_negative": int((eval_df["pred_label"] == "negative").sum()),
        "ppi_positive_rate": float((eval_df["pred_label"] == "positive").mean()),
        "ppi_proba_min": float(eval_df["proba_positive"].min()),
        "ppi_proba_q25": float(eval_df["proba_positive"].quantile(0.25)),
        "ppi_proba_median": float(eval_df["proba_positive"].median()),
        "ppi_proba_mean": float(eval_df["proba_positive"].mean()),
        "ppi_proba_q75": float(eval_df["proba_positive"].quantile(0.75)),
        "ppi_proba_max": float(eval_df["proba_positive"].max()),
        "ppi_roc_auc": safe_auc(eval_df["y_true"], eval_df["proba_positive"]),
        "ppi_average_precision": safe_ap(eval_df["y_true"], eval_df["proba_positive"]),
        "plm_roc_auc_in_selected_subset": safe_auc(eval_df["y_true"], eval_df["prob"]),
        "plm_average_precision_in_selected_subset": safe_ap(eval_df["y_true"], eval_df["prob"]),
        "iptm_roc_auc": safe_auc(eval_df["y_true"], eval_df["iptm"]),
        "iptm_average_precision": safe_ap(eval_df["y_true"], eval_df["iptm"]),
        "corr_pearson_ppi_proba_vs_plm_prob": float(eval_df["proba_positive"].corr(eval_df["prob"], method="pearson")),
        "corr_spearman_ppi_proba_vs_plm_prob": float(eval_df["proba_positive"].corr(eval_df["prob"], method="spearman")),
        "corr_pearson_ppi_proba_vs_iptm": float(eval_df["proba_positive"].corr(eval_df["iptm"], method="pearson")),
        "corr_spearman_ppi_proba_vs_iptm": float(eval_df["proba_positive"].corr(eval_df["iptm"], method="spearman")),
        "best_youden_threshold": youden_t,
        "best_f1_threshold": f1_t,
    }
    summary.update({f"default_label_{k}": v for k, v in hard_metrics(eval_df["y_true"], eval_df["ppi_label_binary"]).items()})
    summary.update({f"iptm_ge_0p5_{k}": v for k, v in metrics_at_threshold(eval_df["y_true"], eval_df["iptm"], 0.5).items() if k != "threshold"})

    threshold_rows = []
    for t in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, youden_t, f1_t]:
        m = metrics_at_threshold(eval_df["y_true"], eval_df["proba_positive"], float(t))
        m["dataset"] = name
        m["score_col"] = "proba_positive"
        threshold_rows.append(m)

    bin_tables = [
        probability_bins(eval_df, name, "proba_positive"),
        probability_bins(eval_df, name, "prob"),
        probability_bins(eval_df, name, "iptm"),
    ]
    examples = (
        eval_df[
            [
                "dataset",
                "rank_by_prob",
                "pair",
                "job_name",
                "y_true",
                "prob",
                "iptm",
                "pred_label",
                "proba_positive",
            ]
        ]
        .assign(abs_error=lambda x: (x["proba_positive"] - x["y_true"]).abs())
        .sort_values(["abs_error", "proba_positive"], ascending=[False, False])
        .head(30)
    )
    examples.to_csv(OUT / f"{name}_largest_ppi_probability_errors.csv", index=False)
    return merged, summary, threshold_rows, bin_tables


def markdown_table(df: pd.DataFrame) -> str:
    text = df.copy()
    for c in text.columns:
        if pd.api.types.is_float_dtype(text[c]):
            text[c] = text[c].map(lambda x: "" if pd.isna(x) else f"{x:.6g}")
        else:
            text[c] = text[c].astype(str)
    headers = list(text.columns)
    rows = text.values.tolist()
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def write_report(summary_df: pd.DataFrame, threshold_df: pd.DataFrame) -> None:
    lines = [
        "# PPI-ML metric fitting summary",
        "",
        "This report was generated without model training. The existing `predict_ppi_ml.py` outputs were merged with `selected_pairs_with_msa_mapping.csv`, then evaluated against `y_true`.",
        "",
        "## Main Metrics",
        "",
        markdown_table(summary_df[
            [
                "dataset",
                "ppi_scene",
                "selected_pairs",
                "rows_with_ppi_prediction",
                "y_true_positive",
                "y_true_negative",
                "ppi_pred_positive",
                "ppi_positive_rate",
                "ppi_roc_auc",
                "ppi_average_precision",
                "default_label_accuracy",
                "default_label_precision",
                "default_label_recall",
                "default_label_specificity",
                "default_label_f1",
                "default_label_balanced_accuracy",
                "best_youden_threshold",
                "best_f1_threshold",
            ]
        ]),
        "",
        "## Reference Continuous Scores",
        "",
        markdown_table(summary_df[
            [
                "dataset",
                "plm_roc_auc_in_selected_subset",
                "plm_average_precision_in_selected_subset",
                "iptm_roc_auc",
                "iptm_average_precision",
                "corr_spearman_ppi_proba_vs_plm_prob",
                "corr_spearman_ppi_proba_vs_iptm",
            ]
        ]),
        "",
        "## Threshold Sweep",
        "",
        markdown_table(threshold_df[
            [
                "dataset",
                "threshold",
                "tp",
                "fp",
                "tn",
                "fn",
                "precision",
                "recall",
                "specificity",
                "f1",
                "balanced_accuracy",
            ]
        ]),
        "",
    ]
    (OUT / "analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = []
    threshold_rows = []
    bin_tables = []
    for name, cfg in DATASETS.items():
        _, summary, thresholds, bins = summarize_dataset(name, cfg)
        summaries.append(summary)
        threshold_rows.extend(thresholds)
        bin_tables.extend(bins)

    summary_df = pd.DataFrame(summaries)
    threshold_df = pd.DataFrame(threshold_rows).drop_duplicates(subset=["dataset", "threshold", "score_col"])
    bins_df = pd.concat(bin_tables, ignore_index=True)

    summary_df.to_csv(OUT / "summary_metrics.csv", index=False)
    threshold_df.to_csv(OUT / "threshold_sweep.csv", index=False)
    bins_df.to_csv(OUT / "probability_bins.csv", index=False)
    (OUT / "summary_metrics.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(summary_df, threshold_df)
    print(summary_df.to_string(index=False))
    print()
    print(f"Wrote: {OUT}")


if __name__ == "__main__":
    main()
