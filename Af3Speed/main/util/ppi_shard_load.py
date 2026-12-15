"""
Picklable per-shard loader for ProcessPoolExecutor (used by scripts/load_ppi_infer_results.py).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Optional

import pandas as pd

_MAIN = Path(__file__).resolve().parent.parent
if str(_MAIN) not in sys.path:
    sys.path.insert(0, str(_MAIN))

from util.load_result import (  # noqa: E402
    load_af3_results,
    load_boltz_results,
    load_boltz2_results,
    load_chai1_results,
    load_openfold3_results,
    load_protenix_results,
)


def load_ppi_shard(payload: dict[str, Any]) -> pd.DataFrame:
    """
    Load one shard directory. Payload keys:
      backend, shard_dir, boltz_model_name, calculate_dockq, ground_truth_dir,
      dockq_workers, dockq_quiet, allowed_mismatches,
      suppress_inner_tqdm (optional): if true, set AF3SPEED_TQDM_DISABLE for util.load_result tqdm
      is_protein_dna (optional, default False): FoldBench protein-dna 任务下需 True，与训练数据一致
    """
    backend = payload["backend"]
    d = Path(payload["shard_dir"])
    if not d.is_dir():
        return pd.DataFrame()
    boltz_model_name = payload.get("boltz_model_name", "boltz")
    calculate_dockq = bool(payload.get("calculate_dockq", False))
    ground_truth_dir: Optional[str] = payload.get("ground_truth_dir")
    dockq_workers = payload.get("dockq_workers")
    dockq_quiet = bool(payload.get("dockq_quiet", True))
    allowed_mismatches = payload.get("allowed_mismatches")
    suppress_inner = bool(payload.get("suppress_inner_tqdm", False))
    prev_tqdm_disable = os.environ.get("AF3SPEED_TQDM_DISABLE")
    if suppress_inner:
        os.environ["AF3SPEED_TQDM_DISABLE"] = "1"

    ds = str(d)
    is_protein_dna = bool(payload.get("is_protein_dna", False))
    try:
        return _load_ppi_shard_impl(
            backend,
            ds,
            boltz_model_name=boltz_model_name,
            calculate_dockq=calculate_dockq,
            ground_truth_dir=ground_truth_dir,
            dockq_workers=dockq_workers,
            dockq_quiet=dockq_quiet,
            allowed_mismatches=allowed_mismatches,
            is_protein_dna=is_protein_dna,
        )
    finally:
        if suppress_inner:
            if prev_tqdm_disable is None:
                os.environ.pop("AF3SPEED_TQDM_DISABLE", None)
            else:
                os.environ["AF3SPEED_TQDM_DISABLE"] = prev_tqdm_disable


def _load_ppi_shard_impl(
    backend: str,
    ds: str,
    *,
    boltz_model_name: str,
    calculate_dockq: bool,
    ground_truth_dir: Optional[str],
    dockq_workers: Optional[int],
    dockq_quiet: bool,
    allowed_mismatches: Optional[int],
    is_protein_dna: bool = False,
) -> pd.DataFrame:
    ipd = is_protein_dna
    if backend == "boltz1":
        part = load_boltz_results(
            ds,
            output_csv=None,
            model_name=boltz_model_name,
            calculate_dockq=calculate_dockq,
            ground_truth_dir=ground_truth_dir,
            targets_csv=None,
            is_protein_dna=ipd,
            dockq_workers=dockq_workers,
            dockq_quiet=dockq_quiet,
            align_to_targets=False,
            allowed_mismatches=allowed_mismatches,
        )
    elif backend == "boltz2":
        part = load_boltz2_results(
            ds,
            output_csv=None,
            calculate_dockq=calculate_dockq,
            ground_truth_dir=ground_truth_dir,
            targets_csv=None,
            is_protein_dna=ipd,
            dockq_workers=dockq_workers,
            dockq_quiet=dockq_quiet,
            align_to_targets=False,
            allowed_mismatches=allowed_mismatches,
        )
    elif backend == "af3":
        part = load_af3_results(
            ds,
            output_csv=None,
            calculate_dockq=calculate_dockq,
            ground_truth_dir=ground_truth_dir,
            targets_csv=None,
            is_protein_dna=ipd,
            dockq_workers=dockq_workers,
            dockq_quiet=dockq_quiet,
            allowed_mismatches=allowed_mismatches,
        )
    elif backend == "chai1":
        part = load_chai1_results(
            ds,
            output_csv=None,
            calculate_dockq=calculate_dockq,
            ground_truth_dir=ground_truth_dir,
            targets_csv=None,
            is_protein_dna=ipd,
            dockq_workers=dockq_workers,
            dockq_quiet=dockq_quiet,
            allowed_mismatches=allowed_mismatches,
        )
    elif backend == "openfold3":
        part = load_openfold3_results(
            ds,
            output_csv=None,
            calculate_dockq=calculate_dockq,
            ground_truth_dir=ground_truth_dir,
            targets_csv=None,
            is_protein_dna=ipd,
            dockq_workers=dockq_workers,
            dockq_quiet=dockq_quiet,
            allowed_mismatches=allowed_mismatches,
        )
    elif backend == "protenix":
        part = load_protenix_results(
            ds,
            output_csv=None,
            calculate_dockq=calculate_dockq,
            ground_truth_dir=ground_truth_dir,
            targets_csv=None,
            is_protein_dna=ipd,
            dockq_workers=dockq_workers,
            dockq_quiet=dockq_quiet,
            align_to_targets=False,
            target_filter=None,
            allowed_mismatches=allowed_mismatches,
        )
    else:
        raise ValueError(f"unknown backend: {backend!r}")

    if part is None or part.empty:
        return pd.DataFrame()
    return part
