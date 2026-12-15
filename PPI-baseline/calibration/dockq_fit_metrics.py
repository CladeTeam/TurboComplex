#!/usr/bin/env python3
"""Run FoldBench protein-protein DockQ regressors on PPI inference outputs.

Outputs are written under ./PPI-baseline/calibration:
  predictions/<dataset>_<model>_dockq_predictions.csv
  metrics/<dataset>_<model>_metrics.json
  metrics/metrics_all.csv
  missing/<dataset>_<model>_missing_pairs.csv
  run_manifest.csv
  load_errors.csv
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


MAIN = Path("./TC-PPI/stage2")
BASE = Path("./PPI-baseline")
INFER = BASE / "infer_script"
OUT = BASE / "calibration"
ESTIMATOR = "ExtraTreesRegressor"
FIXED_THRESHOLD = 0.5
THRESHOLD_MODE = "fixed"

if str(MAIN) not in sys.path:
    sys.path.insert(0, str(MAIN))

from util.ml_bundle import (  # noqa: E402
    build_prediction_dataframe,
    load_sklearn_bundle,
    predict_from_features,
)
from util.ppi_shard_load import load_ppi_shard  # noqa: E402


@dataclass(frozen=True)
class Shard:
    dataset: str
    model: str
    backend: str
    path: Path
    source_group: str
    priority: int


def canonical_pair(pair: str) -> str:
    parts = str(pair).strip().split("_")
    if len(parts) != 2:
        return str(pair).strip()
    return "_".join(sorted(parts))


def pair_from_protein_name(name: object) -> str:
    s = str(name).strip()
    if s.endswith("_all_chains"):
        s = s[: -len("_all_chains")]
    parts = s.split("_")
    if len(parts) >= 3 and parts[0].isdigit():
        return canonical_pair("_".join(parts[-2:]))
    if len(parts) >= 2:
        return canonical_pair("_".join(parts[-2:]))
    return s


def read_labels(dataset: str) -> pd.DataFrame:
    if dataset == "ecoliphage":
        path = BASE.parent / "IPMS" / "splits_with_seq" / "test.tsv"
        raw = pd.read_csv(path, sep="\t", usecols=["A_rep", "B_rep", "label"])
        df = pd.DataFrame(
            {
                "pair": raw["A_rep"].astype(str).str.strip()
                + "_"
                + raw["B_rep"].astype(str).str.strip(),
                "label": raw["label"],
            }
        )
        df["label_enc"] = pd.to_numeric(df["label"], errors="coerce").astype("Int64")
        df["label"] = df["label_enc"].map({1: "positive", 0: "negative"})
    elif dataset == "human":
        path = BASE / "human_raw" / "positives_and_negatives.tsv"
        df = pd.read_csv(path, sep="\t")
        df = df.rename(columns={"Protein pairs": "pair", "Category": "label"})
        df["label"] = df["label"].astype(str).str.lower()
        df["label_enc"] = df["label"].map({"positive": 1, "negative": 0}).astype("Int64")
    else:
        raise ValueError(dataset)
    df["pair_key"] = df["pair"].map(canonical_pair)
    df = df.dropna(subset=["label_enc"]).drop_duplicates("pair_key", keep="first")
    return df[["pair_key", "pair", "label", "label_enc"]]


def gpu_model_dirs(root: Path, subpath: str | None = None) -> list[Path]:
    out: list[Path] = []
    if not root.exists():
        return out
    for gpu in sorted(root.glob("gpu_*")):
        if not gpu.is_dir():
            continue
        d = gpu / "model"
        if subpath:
            d = d / subpath
        if d.is_dir():
            out.append(d)
    return out


def boltz_shards_from_model_dir(model_dir: Path) -> list[Path]:
    if not model_dir.is_dir():
        return []
    result_dirs = sorted(
        d for d in model_dir.glob("boltz_results_*") if d.is_dir()
    )
    if not result_dirs:
        return []

    # Multi-sample batch directories (gpu_N/input) need the predictions child.
    # Per-pair rerun directories can be loaded together from their parent model dir.
    batch_like = [
        d
        for d in result_dirs
        if d.name.startswith("boltz_results_gpu_")
        or d.name in {"boltz_results_input", "boltz_results_input_msa"}
        or d.name.startswith("boltz_results_input")
    ]
    if batch_like:
        return [d / "predictions" for d in batch_like if (d / "predictions").is_dir()]
    return [model_dir]


def boltz_shards_from_roots(*roots: Path) -> list[Path]:
    out: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if (root / "model").is_dir():
            out.extend(boltz_shards_from_model_dir(root / "model"))
        out.extend(boltz_shards_from_model_dir(root))
        for gpu in sorted(root.glob("gpu_*")):
            if gpu.is_dir():
                out.extend(boltz_shards_from_model_dir(gpu / "model"))
    return unique_paths(out)


def unique_paths(paths: Iterable[Path]) -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for p in paths:
        rp = str(p.resolve())
        if rp in seen:
            continue
        seen.add(rp)
        out.append(p)
    return out


def configured_shards() -> list[Shard]:
    cfg: list[Shard] = []

    def add(dataset: str, model: str, backend: str, paths: Iterable[Path], group: str, start_priority: int) -> None:
        for i, p in enumerate(unique_paths(paths)):
            cfg.append(Shard(dataset, model, backend, p, group, start_priority + i))

    # ecoliphage
    add(
        "ecoliphage",
        "af3",
        "af3",
        gpu_model_dirs(INFER / "ecoliphage_af3_ppi" / "prediction"),
        "prediction",
        1000,
    )
    add(
        "ecoliphage",
        "boltz1",
        "boltz1",
        boltz_shards_from_roots(INFER / "ecoliphage_boltz1_ppi" / "prediction"),
        "prediction",
        1000,
    )
    add(
        "ecoliphage",
        "boltz1",
        "boltz1",
        boltz_shards_from_roots(
            INFER
            / "ecoliphage_boltz1_ppi"
            / "rerun_unfinished_2916_batch_20260419_125207"
            / "prediction_r1"
        ),
        "rerun_unfinished_2916",
        2000,
    )
    add(
        "ecoliphage",
        "boltz2",
        "boltz2",
        boltz_shards_from_roots(INFER / "ecoliphage_boltz2_ppi" / "prediction"),
        "prediction",
        1000,
    )
    add(
        "ecoliphage",
        "chai1",
        "chai1",
        gpu_model_dirs(INFER / "ecoliphage_chai1_ppi" / "prediction"),
        "prediction",
        1000,
    )
    add(
        "ecoliphage",
        "openfold3",
        "openfold3",
        gpu_model_dirs(INFER / "ecoliphage_openfold3_ppi" / "prediction", "all_queries"),
        "prediction",
        1000,
    )
    add(
        "ecoliphage",
        "protenix05",
        "protenix05",
        gpu_model_dirs(
            INFER / "ecoliphage_protenix_ppi" / "protenix_base_default_v0.5.0" / "prediction"
        ),
        "prediction_v0.5.0",
        1000,
    )
    add(
        "ecoliphage",
        "protenix10",
        "protenix10",
        gpu_model_dirs(
            INFER / "ecoliphage_protenix_ppi" / "protenix_base_default_v1.0.0" / "prediction"
        ),
        "prediction_v1.0.0",
        1000,
    )

    # human
    add(
        "human",
        "af3",
        "af3",
        gpu_model_dirs(INFER / "human_af3_ppi_merged_20260513" / "prediction_seed5_nostop"),
        "prediction_seed5_nostop",
        1000,
    )
    add(
        "human",
        "boltz1",
        "boltz1",
        boltz_shards_from_roots(INFER / "human_boltz1_ppi" / "prediction"),
        "prediction",
        1000,
    )
    add(
        "human",
        "boltz1",
        "boltz1",
        boltz_shards_from_roots(
            INFER
            / "human_boltz1_ppi"
            / "human_boltz1_ppi_rerun_partial6_20260324"
            / "prediction_single_gpu"
            / "model"
        ),
        "rerun_partial6",
        2000,
    )
    add(
        "human",
        "boltz2",
        "boltz2",
        boltz_shards_from_roots(INFER / "human_boltz2_ppi" / "prediction"),
        "prediction",
        1000,
    )
    add(
        "human",
        "boltz2",
        "boltz2",
        boltz_shards_from_roots(
            INFER / "human_boltz2_ppi" / "rerun_anomalies_20260320" / "prediction"
        ),
        "rerun_anomalies_20260320",
        2000,
    )
    add(
        "human",
        "chai1",
        "chai1",
        gpu_model_dirs(INFER / "human_chai1_ppi" / "prediction"),
        "prediction",
        1000,
    )
    add(
        "human",
        "openfold3",
        "openfold3",
        gpu_model_dirs(INFER / "human_openfold3_ppi" / "prediction", "all_queries"),
        "prediction",
        1000,
    )
    add(
        "human",
        "openfold3",
        "openfold3",
        gpu_model_dirs(
            INFER / "human_openfold3_ppi" / "openfold3_audit" / "rerun_stage1_allqueries",
            "all_queries",
        ),
        "rerun_stage1_allqueries",
        2000,
    )
    add(
        "human",
        "protenix05",
        "protenix05",
        gpu_model_dirs(INFER / "human_protenix_ppi" / "prediction"),
        "prediction_v0.5.0",
        1000,
    )
    add(
        "human",
        "protenix10",
        "protenix10",
        gpu_model_dirs(
            INFER / "human_protenix_ppi" / "protenix_base_default_v1.0.0" / "prediction"
        ),
        "prediction_v1.0.0",
        1000,
    )
    return cfg


def bundle_path(model: str) -> Path:
    return (
        MAIN
        / "results"
        / "foldbench"
        / "protein-protein"
        / "ml_model"
        / "saved_models"
        / ESTIMATOR
        / f"{model}.joblib"
    )


def internal_backend_and_boltz(cli_backend: str) -> tuple[str, str]:
    boltz_name = "boltz2" if cli_backend == "boltz2" else "boltz"
    if cli_backend in ("protenix05", "protenix10"):
        return "protenix", boltz_name
    return cli_backend, boltz_name


def load_one_shard(shard: Shard) -> pd.DataFrame:
    internal, boltz_model_name = internal_backend_and_boltz(shard.backend)
    payload = {
        "backend": internal,
        "shard_dir": str(shard.path),
        "boltz_model_name": boltz_model_name,
        "calculate_dockq": False,
        "ground_truth_dir": None,
        "dockq_workers": None,
        "dockq_quiet": True,
        "allowed_mismatches": None,
        "suppress_inner_tqdm": True,
        "is_protein_dna": False,
    }
    df = load_ppi_shard(payload)
    if df is None:
        df = pd.DataFrame()
    if not df.empty:
        df = df.copy()
        df["source_shard"] = str(shard.path)
        df["source_group"] = shard.source_group
        df["source_priority"] = shard.priority
    return df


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


def choose_threshold(y_true: list[int], scores: list[float], mode: str) -> float:
    data = [(s, y) for s, y in zip(scores, y_true) if math.isfinite(s)]
    data.sort(key=lambda x: x[0], reverse=True)
    if not data:
        return float("nan")
    p = sum(y for _, y in data)
    n = len(data) - p
    tp = fp = 0
    fn = p
    tn = n
    best_value = -1e18
    best_threshold = data[0][0]
    i = 0
    while i < len(data):
        threshold = data[i][0]
        j = i
        while j < len(data) and data[j][0] == threshold:
            if data[j][1] == 1:
                tp += 1
                fn -= 1
            else:
                fp += 1
                tn -= 1
            j += 1
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        tnr = tn / (tn + fp) if (tn + fp) else 0.0
        youden = recall + tnr - 1.0
        value = youden if mode == "youden" else f1
        if value > best_value:
            best_value = value
            best_threshold = threshold
        i = j
    return best_threshold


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


def compute_metrics(df: pd.DataFrame, labels: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    eval_df = df.merge(labels, on="pair_key", how="inner", suffixes=("", "_label"))
    eval_df["pred_dockq"] = pd.to_numeric(eval_df["pred_dockq"], errors="coerce")
    eval_df = eval_df.dropna(subset=["pred_dockq", "label_enc"]).copy()
    y_true = [int(x) for x in eval_df["label_enc"].tolist()]
    scores = [float(x) for x in eval_df["pred_dockq"].tolist()]
    threshold = FIXED_THRESHOLD
    y_pred = [1 if s >= threshold else 0 for s in scores]
    eval_df["pred_label_enc_by_threshold"] = y_pred
    eval_df["pred_label_by_threshold"] = np.where(
        eval_df["pred_label_enc_by_threshold"] == 1, "positive", "negative"
    )
    metrics: dict[str, float] = {
        "threshold": threshold,
        "threshold_source": THRESHOLD_MODE,
        "roc_auc": roc_auc(y_true, scores),
        "pr_auc": pr_auc(y_true, scores),
    }
    metrics.update(confusion(y_true, y_pred))
    metrics.update(top_fraction_metrics(y_true, scores))
    return metrics, eval_df


def write_processing_steps(shards: list[Shard]) -> None:
    rows = [
        "# DockQ fitted-score PPI metric run",
        "",
        f"- Python: `{sys.executable}`",
        f"- Af3Speed main: `{MAIN}`",
        f"- Output directory: `{OUT}`",
        f"- DockQ regressor scene: `dockq + protein-protein`",
        f"- Estimator: `{ESTIMATOR}`",
        "- Models/data-key: `af3`, `boltz1`, `boltz2`, `chai1`, `openfold3`, `protenix05`, `protenix10`",
        "- Label source for ecoliphage: `IPMS/splits_with_seq/test.tsv` (`A_rep`, `B_rep`, `label`)",
        "- Label source for human: `baseline/human_raw/positives_and_negatives.tsv`",
        "- Score used for metrics: fitted `pred_dockq` from the FoldBench protein-protein DockQ regressor.",
        f"- Threshold: fixed at `{FIXED_THRESHOLD}`; saved in every metrics JSON and in `metrics/metrics_all.csv`.",
        "- Duplicate prediction rows after combining `prediction` and rerun folders are resolved by `pair_key`; later/high-priority rerun sources override earlier main prediction sources.",
        "",
        "## Processing Logic",
        "",
        "1. Each backend is loaded with the same parser used by `scripts/predict_ppi_ml.py`, via `util.ppi_shard_load.load_ppi_shard`, with `is_protein_dna=False` and without calculating true DockQ from structures.",
        "2. Loaded feature tables are passed to `./TC-PPI/stage2/results/foldbench/protein-protein/ml_model/saved_models/ExtraTreesRegressor/<model>.joblib`.",
        "3. The fitted DockQ score column is `pred_dockq`; this is the continuous score used for all downstream metrics.",
        "4. `pair_key` is parsed from `protein_name`: names like `00001_A_B` become canonical sorted pair `A_B`.",
        "5. Labels are merged by canonical `pair_key`. Rows without labels stay in `*_dockq_predictions.csv` but are excluded from `*_dockq_eval_pairs.csv` and metrics.",
        "6. For rerun folders, the source priority is higher than the main `prediction` folder. After concatenation, duplicate `pair_key` rows keep the highest-priority/latest source.",
        f"7. `threshold` is fixed at `{FIXED_THRESHOLD}`. Predicted positives are `pred_dockq >= threshold`.",
        "8. `recall@10%` ... `recall@90%` sort pairs by `pred_dockq` descending, take the top fraction of evaluated pairs, and report recovered positives divided by all evaluated positives.",
        "9. `enrichment@10%` ... `enrichment@90%` is `precision@fraction / positive_prevalence`.",
        "",
        "## Output Files",
        "",
        "- `metrics/metrics_all.csv`: one-row summary for each dataset/model, including all requested metrics.",
        "- `metrics/<dataset>_<model>_metrics.json`: full per-combination metrics and paths.",
        "- `predictions/<dataset>_<model>_dockq_predictions.csv`: de-duplicated prediction table with features, labels when available, and `pred_dockq`.",
        "- `predictions/<dataset>_<model>_dockq_eval_pairs.csv`: evaluated label-matched rows with thresholded predictions.",
        "- `missing/<dataset>_<model>_missing_pairs.csv`: label pairs with no final prediction row.",
        "- `run_manifest.csv`: every loaded shard path, status, source priority, and loaded row count.",
        "- `load_errors.csv`: batch-level loader exceptions.",
        "- `logs/run_dockq_fit_metrics.log`: terminal log from the full run.",
        "",
        "## Shard mapping",
        "",
        "| dataset | model | backend | group | priority | path |",
        "|---|---|---|---|---:|---|",
    ]
    for s in shards:
        rows.append(
            f"| {s.dataset} | {s.model} | {s.backend} | {s.source_group} | {s.priority} | `{s.path}` |"
        )
    (OUT / "processing_steps.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    os.environ.setdefault("AF3SPEED_TQDM_DISABLE", "1")
    os.environ.setdefault("AF3SPEED_LOAD_QUIET", "1")
    for sub in ("predictions", "metrics", "missing", "logs"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    all_shards = configured_shards()
    write_processing_steps(all_shards)

    label_tables = {dataset: read_labels(dataset) for dataset in ("ecoliphage", "human")}
    manifest_rows: list[dict[str, object]] = []
    error_rows: list[dict[str, object]] = []
    metrics_rows: list[dict[str, object]] = []

    for dataset in ("ecoliphage", "human"):
        for model in ("af3", "boltz1", "boltz2", "chai1", "openfold3", "protenix05", "protenix10"):
            shards = [s for s in all_shards if s.dataset == dataset and s.model == model]
            print(f"[START] {dataset}/{model}: {len(shards)} shard(s)", flush=True)
            parts: list[pd.DataFrame] = []
            for shard in shards:
                row = {
                    "dataset": dataset,
                    "model": model,
                    "backend": shard.backend,
                    "source_group": shard.source_group,
                    "source_priority": shard.priority,
                    "path": str(shard.path),
                    "exists": shard.path.is_dir(),
                    "rows_loaded": 0,
                    "status": "pending",
                }
                try:
                    if not shard.path.is_dir():
                        row["status"] = "missing_dir"
                        manifest_rows.append(row)
                        continue
                    df_part = load_one_shard(shard)
                    row["rows_loaded"] = len(df_part)
                    row["status"] = "ok"
                    if not df_part.empty:
                        parts.append(df_part)
                except Exception as exc:  # keep batch going and record exact failing shard
                    row["status"] = "error"
                    error_rows.append({**row, "error": repr(exc)})
                    print(f"[ERROR] {dataset}/{model}: {shard.path}: {exc!r}", flush=True)
                manifest_rows.append(row)

            if not parts:
                print(f"[WARN] {dataset}/{model}: no rows loaded", flush=True)
                metrics_rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "estimator": ESTIMATOR,
                        "n_shards": len(shards),
                        "n_raw_rows": 0,
                        "n_predictions": 0,
                        "n_label_pairs": len(label_tables[dataset]),
                        "n_pairs_evaluated": 0,
                        "n_missing_pairs_vs_labels": len(label_tables[dataset]),
                    }
                )
                continue

            raw = pd.concat(parts, ignore_index=True, sort=False)
            raw["pair_key"] = raw["protein_name"].map(pair_from_protein_name)
            raw["dataset"] = dataset
            raw["model"] = model
            raw = raw.sort_values(["source_priority", "source_shard", "protein_name"])

            bundle = load_sklearn_bundle(bundle_path(model))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                arrs = predict_from_features(bundle, raw)
            pred_df = build_prediction_dataframe(raw.index, bundle, arrs)
            pred_df.index = raw.index
            scored_raw = pd.concat([raw, pred_df], axis=1)
            scored = scored_raw.drop_duplicates("pair_key", keep="last").copy()

            labels = label_tables[dataset]
            metrics, eval_df = compute_metrics(scored, labels)
            label_pairs = set(labels["pair_key"])
            pred_pairs = set(scored["pair_key"])
            missing = sorted(label_pairs - pred_pairs)

            scored = scored.merge(labels, on="pair_key", how="left", suffixes=("", "_label"))
            pred_path = OUT / "predictions" / f"{dataset}_{model}_dockq_predictions.csv"
            scored.to_csv(pred_path, index=False, encoding="utf-8", float_format="%.17g")

            missing_path = OUT / "missing" / f"{dataset}_{model}_missing_pairs.csv"
            pd.DataFrame({"pair_key": missing}).to_csv(missing_path, index=False)

            eval_path = OUT / "predictions" / f"{dataset}_{model}_dockq_eval_pairs.csv"
            eval_df.to_csv(eval_path, index=False, encoding="utf-8", float_format="%.17g")

            metrics_out: dict[str, object] = {
                "dataset": dataset,
                "model": model,
                "estimator": ESTIMATOR,
                "bundle_path": str(bundle_path(model)),
                "n_shards": len(shards),
                "n_raw_rows": len(raw),
                "n_predictions": len(scored),
                "n_label_pairs": len(labels),
                "n_pairs_evaluated": len(eval_df),
                "n_missing_pairs_vs_labels": len(missing),
                "prediction_csv": str(pred_path),
                "eval_pairs_csv": str(eval_path),
                "missing_csv": str(missing_path),
                **metrics,
            }
            metrics_path = OUT / "metrics" / f"{dataset}_{model}_metrics.json"
            metrics_path.write_text(
                json.dumps(metrics_out, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
                encoding="utf-8",
            )
            metrics_rows.append(metrics_out)
            print(
                f"[DONE] {dataset}/{model}: raw={len(raw)} dedup={len(scored)} "
                f"eval={len(eval_df)} missing={len(missing)} threshold={metrics['threshold']:.6g}",
                flush=True,
            )

    pd.DataFrame(manifest_rows).to_csv(OUT / "run_manifest.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    pd.DataFrame(error_rows).to_csv(OUT / "load_errors.csv", index=False, quoting=csv.QUOTE_MINIMAL)

    metrics_all = pd.DataFrame(metrics_rows)
    ordered = [
        "dataset",
        "model",
        "estimator",
        "n_shards",
        "n_raw_rows",
        "n_predictions",
        "n_label_pairs",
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
    metrics_all = metrics_all[cols]
    metrics_all.to_csv(OUT / "metrics" / "metrics_all.csv", index=False, float_format="%.17g")
    print(f"[ALL DONE] wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
