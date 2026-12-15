"""
Save/load sklearn estimators with training metadata for PPI ML (classification + regression).
Used by ``classification.py`` / ``regression.py`` when saving, and by ``scripts/predict_ppi_ml.py``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn

TaskKind = Literal["classification", "regression"]

BUNDLE_VERSION = 1


def align_features(
    df: pd.DataFrame,
    feature_names: list[str],
    *,
    fill_value: float = np.nan,
) -> pd.DataFrame:
    """
    按训练时的列名与顺序构造 ``X``；缺失列用 ``fill_value`` 填充，以便与训练时
    `dropna` 后行为不完全一致时仍能 `predict`（部分模型在 NaN 上可能失败）。
    """
    X = pd.DataFrame(index=df.index)
    for c in feature_names:
        if c in df.columns:
            X[c] = df[c]
        else:
            X[c] = fill_value
    return X[feature_names]


def build_bundle_dict(
    *,
    estimator: Any,
    feature_names: list[str],
    task: TaskKind,
    target: str,
    source_csv: str,
    sklearn_model_name: str,
    ppi_model_key: str,
    ppi_task_name: str,
    label_classes: Optional[list[str]] = None,
    label_encoding: Optional[dict[str, int]] = None,
) -> dict[str, Any]:
    return {
        "bundle_version": BUNDLE_VERSION,
        "task": task,
        "target": target,
        "feature_names": list(feature_names),
        "estimator": estimator,
        "sklearn_model_name": sklearn_model_name,
        "ppi_model_key": ppi_model_key,
        "ppi_task_name": ppi_task_name,
        "source_csv": source_csv,
        "sklearn_version": sklearn.__version__,
        "label_classes": label_classes,
        "label_encoding": label_encoding,
    }


def save_sklearn_bundle(path: Path | str, bundle: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    side = path.with_suffix(path.suffix + ".meta.json")
    small = {k: v for k, v in bundle.items() if k != "estimator"}
    with open(side, "w", encoding="utf-8") as f:
        json.dump(small, f, ensure_ascii=False, indent=2, default=str)
    return path


def load_sklearn_bundle(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    b = joblib.load(p)
    if not isinstance(b, dict) or "estimator" not in b:
        raise ValueError(f"not a valid ML bundle: {p}")
    if int(b.get("bundle_version", 0)) != BUNDLE_VERSION:
        pass
    return b


def predict_from_features(bundle: dict[str, Any], X: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return arrays for ``pred`` and optional proba / scores."""
    est = bundle["estimator"]
    task: TaskKind = bundle["task"]
    names: list[str] = bundle["feature_names"]
    Xa = align_features(X, names)
    out: dict[str, np.ndarray] = {}
    if task == "regression":
        out["pred"] = np.asarray(est.predict(Xa), dtype=float)
        return out
    y_hat = est.predict(Xa)
    out["pred_label_enc"] = np.asarray(y_hat).ravel()
    if hasattr(est, "predict_proba"):
        proba = est.predict_proba(Xa)
        out["proba"] = proba
        if proba.shape[1] == 2:
            out["proba_pos"] = proba[:, 1]
    if hasattr(est, "decision_function") and "proba_pos" not in out:
        try:
            dv = est.decision_function(Xa)
            out["decision"] = np.asarray(dv).ravel()
        except Exception:
            pass
    le = bundle.get("label_classes")
    if le is not None and len(le) > 0:
        inv = [str(x) for x in le]
        idx = out["pred_label_enc"].astype(int, copy=False)
        idx = np.clip(idx, 0, len(inv) - 1)
        out["pred_label"] = np.asarray([inv[i] for i in idx], dtype=object)
    return out


def build_prediction_dataframe(
    index: Any,
    bundle: dict[str, Any],
    arrs: dict[str, np.ndarray],
) -> pd.DataFrame:
    dfp = pd.DataFrame(index=index)
    task: TaskKind = bundle["task"]
    if task == "regression":
        dfp["pred_dockq"] = arrs["pred"]
    else:
        if "pred_label" in arrs:
            dfp["pred_label"] = arrs["pred_label"]
        dfp["pred_label_enc"] = arrs.get("pred_label_enc")
        if "proba_pos" in arrs:
            dfp["proba_positive"] = arrs["proba_pos"]
        elif "proba" in arrs and arrs["proba"].ndim == 2 and arrs["proba"].shape[1] == 2:
            dfp["proba_positive"] = arrs["proba"][:, 1]
        if "decision" in arrs:
            dfp["decision_function"] = arrs["decision"]
    return dfp
