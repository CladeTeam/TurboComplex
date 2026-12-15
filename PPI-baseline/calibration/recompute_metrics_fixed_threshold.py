#!/usr/bin/env python3
"""Recompute PPI metrics from fitted pred_dockq scores with a fixed threshold."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd


OUT = Path("./PPI-baseline/calibration")
THRESHOLD = 0.5
MODELS = ("af3", "boltz1", "boltz2", "chai1", "openfold3", "protenix05", "protenix10")
DATASETS = ("ecoliphage", "human")


def confusion(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    tp = tn = fp = fn = 0
    for y, p in zip(y_true, y_pred):
        if y == 1 and p == 1:
            tp += 1
        elif y == 0 and p == 0:
            tn += 1
        elif y == 0 and p == 1:
            fp += 1
        elif y == 1 and p == 0:
            fn += 1
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / denom) if denom else 0.0
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mcc": mcc,
    }


def roc_auc(y_true: list[int], scores: list[float]) -> float:
    data = [(s, y) for s, y in zip(scores, y_true) if math.isfinite(s)]
    data.sort(key=lambda x: x[0], reverse=True)
    p = sum(y for _, y in data)
    n = len(data) - p
    if p == 0 or n == 0:
        return float("nan")
    tp = fp = 0
    points = [(0.0, 0.0)]
    i = 0
    while i < len(data):
        threshold = data[i][0]
        j = i
        while j < len(data) and data[j][0] == threshold:
            if data[j][1] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        points.append((fp / n, tp / p))
        i = j
    auc = 0.0
    for idx in range(1, len(points)):
        x1, y1 = points[idx - 1]
        x2, y2 = points[idx]
        auc += (x2 - x1) * (y1 + y2) / 2.0
    return auc


def pr_auc(y_true: list[int], scores: list[float]) -> float:
    data = [(s, y) for s, y in zip(scores, y_true) if math.isfinite(s)]
    data.sort(key=lambda x: x[0], reverse=True)
    p = sum(y for _, y in data)
    if p == 0:
        return float("nan")
    tp = fp = 0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    while i < len(data):
        threshold = data[i][0]
        j = i
        while j < len(data) and data[j][0] == threshold:
            if data[j][1] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        recall = tp / p
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return ap


def top_fraction_metrics(y_true: list[int], scores: list[float]) -> dict[str, float]:
    data = [(s, y) for s, y in zip(scores, y_true) if math.isfinite(s)]
    data.sort(key=lambda x: x[0], reverse=True)
    n = len(data)
    p = sum(y for _, y in data)
    prevalence = p / n if n else float("nan")
    out: dict[str, float] = {}
    for pct in (10, 20, 30, 40, 50, 60, 70, 80, 90):
        k = max(1, int(math.ceil(n * pct / 100.0)))
        tp_k = sum(y for _, y in data[:k])
        precision_k = tp_k / k if k else 0.0
        recall_k = tp_k / p if p else float("nan")
        enrichment_k = precision_k / prevalence if prevalence and prevalence > 0 else float("nan")
        out[f"recall@{pct}%"] = recall_k
        out[f"enrichment@{pct}%"] = enrichment_k
    return out


def main() -> None:
    fixed_dir = OUT / "fixed_threshold_0p5"
    metrics_dir = fixed_dir / "metrics"
    eval_dir = fixed_dir / "eval_pairs"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for dataset in DATASETS:
        for model in MODELS:
            pred_path = OUT / "predictions" / f"{dataset}_{model}_dockq_predictions.csv"
            missing_path = OUT / "missing" / f"{dataset}_{model}_missing_pairs.csv"
            df = pd.read_csv(pred_path)
            eval_df = df.dropna(subset=["label_enc", "pred_dockq"]).copy()
            eval_df["label_enc"] = pd.to_numeric(eval_df["label_enc"], errors="coerce")
            eval_df["pred_dockq"] = pd.to_numeric(eval_df["pred_dockq"], errors="coerce")
            eval_df = eval_df.dropna(subset=["label_enc", "pred_dockq"]).copy()
            y_true = [int(x) for x in eval_df["label_enc"].tolist()]
            scores = [float(x) for x in eval_df["pred_dockq"].tolist()]
            y_pred = [1 if s >= THRESHOLD else 0 for s in scores]
            eval_df["pred_label_enc_by_threshold"] = y_pred
            eval_df["pred_label_by_threshold"] = [
                "positive" if x == 1 else "negative" for x in y_pred
            ]
            out_eval = eval_dir / f"{dataset}_{model}_dockq_eval_pairs_threshold0p5.csv"
            eval_df.to_csv(out_eval, index=False, encoding="utf-8", float_format="%.17g")

            metrics: dict[str, object] = {
                "dataset": dataset,
                "model": model,
                "threshold": THRESHOLD,
                "threshold_source": "fixed",
                "n_predictions": len(df),
                "n_pairs_evaluated": len(eval_df),
                "n_missing_pairs_vs_labels": len(pd.read_csv(missing_path)),
                "roc_auc": roc_auc(y_true, scores),
                "pr_auc": pr_auc(y_true, scores),
                "source_prediction_csv": str(pred_path),
                "eval_pairs_csv": str(out_eval),
                "missing_csv": str(missing_path),
            }
            metrics.update(confusion(y_true, y_pred))
            metrics.update(top_fraction_metrics(y_true, scores))
            (metrics_dir / f"{dataset}_{model}_metrics_threshold0p5.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
                encoding="utf-8",
            )
            rows.append(metrics)

    metrics_all = pd.DataFrame(rows)
    ordered = [
        "dataset",
        "model",
        "n_predictions",
        "n_pairs_evaluated",
        "n_missing_pairs_vs_labels",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "mcc",
        "threshold",
        "threshold_source",
        "tp",
        "tn",
        "fp",
        "fn",
        "recall@10%",
        "recall@20%",
        "recall@30%",
        "recall@40%",
        "recall@50%",
        "recall@60%",
        "recall@70%",
        "recall@80%",
        "recall@90%",
        "enrichment@10%",
        "enrichment@20%",
        "enrichment@30%",
        "enrichment@40%",
        "enrichment@50%",
        "enrichment@60%",
        "enrichment@70%",
        "enrichment@80%",
        "enrichment@90%",
    ]
    cols = [c for c in ordered if c in metrics_all.columns] + [
        c for c in metrics_all.columns if c not in ordered
    ]
    metrics_all[cols].to_csv(
        metrics_dir / "metrics_all_threshold0p5.csv",
        index=False,
        float_format="%.17g",
    )
    print(metrics_all[["dataset", "model", "n_pairs_evaluated", "accuracy", "precision", "recall", "f1", "mcc", "threshold"]].to_string(index=False))
    print(f"wrote {fixed_dir}")


if __name__ == "__main__":
    main()
