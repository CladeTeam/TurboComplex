"""
DockQ calculation plugin for protein-protein and protein-DNA interfaces.

This module provides a wrapper around the DockQv2 implementation from FoldBench
(FoldBench) to calculate
DockQ scores, iRMSD, LRMSD, and other docking quality metrics.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import traceback
from functools import lru_cache

# 使用项目下的 FoldBench 路径，与 FoldBench/evaluation/eval_by_dockqv2.py 一致
_FOLDBENCH_DIR = Path(os.environ.get("FOLDBENCH_DIR", Path(__file__).resolve().parents[2] / "FoldBench"))
_FOLDBENCH_EVAL = _FOLDBENCH_DIR / "evaluation"

try:
    if _FOLDBENCH_EVAL.exists():
        sys.path.insert(0, str(_FOLDBENCH_DIR))
        from evaluation.eval_by_dockqv2 import dockq as dockq_calc
        DOCKQ_AVAILABLE = True
    else:
        DOCKQ_AVAILABLE = False
        print("Warning: FoldBench evaluation module not found. DockQ calculation will not be available.")
except ImportError as e:
    DOCKQ_AVAILABLE = False
    print(f"Warning: Could not import DockQv2 module: {e}")
    print("DockQ calculation will not be available.")

_DOCKQ_DEBUG = os.environ.get("AF3SPEED_DOCKQ_DEBUG", "0") == "1"


def _call_dockq_calc_silenced(**kwargs):
    """调用 FoldBench dockq_calc 时暂时静音 root logger，避免 DockQv2 刷屏。"""
    if not DOCKQ_AVAILABLE:
        return None
    _root = logging.getLogger()
    _saved_handlers = _root.handlers[:]
    _saved_level = _root.level
    _root.handlers = [logging.NullHandler()]
    _root.setLevel(logging.CRITICAL + 1)
    try:
        return dockq_calc(**kwargs)
    finally:
        _root.handlers = _saved_handlers
        _root.setLevel(_saved_level)


def _infer_sample_name_from_path(model_path: str) -> str:
    """
    从模型路径尽量推断样本名，失败时回退为文件名。
    常见目录结构下优先返回距离文件最近、且不是 seed/model/predictions 的目录名。
    """
    p = Path(model_path)
    skip_names = {"seed", "model", "predictions", "all_queries", "output"}
    for parent in p.parents:
        name = parent.name
        if not name:
            continue
        if name in skip_names:
            continue
        if name.startswith("seed_"):
            continue
        return name
    return p.stem or p.name


@lru_cache(maxsize=4096)
def _first_model_chain_ids(structure_path: str) -> Optional[set]:
    """返回结构首个 model 的链 ID 集合；解析失败时返回 None。"""
    try:
        from Bio.PDB import MMCIFParser, PDBParser

        sp = Path(structure_path)
        ext = sp.suffix.lower()
        if ext == ".cif":
            parser = MMCIFParser(QUIET=True)
        elif ext == ".pdb":
            parser = PDBParser(QUIET=True)
        else:
            parser = MMCIFParser(QUIET=True)
        st = parser.get_structure("x", str(sp))
        model = next(st.get_models())
        return {ch.id for ch in model.get_chains()}
    except Exception:
        return None


def calculate_dockq(
    model_path: str,
    native_path: str,
    model_chains: Optional[List[str]] = None,
    native_chains: Optional[List[str]] = None,
    small_molecule: bool = False,
    allowed_mismatches: int = 0,
    no_align: bool = False,
) -> Optional[Dict]:
    """
    Calculate DockQ scores for a predicted structure.

    This function calculates DockQ scores, iRMSD, LRMSD, and other docking quality
    metrics by comparing a model structure against a native (ground truth) structure.

    Args:
        model_path: Path to the model (predicted) structure file (PDB or mmCIF format)
        native_path: Path to the native (ground truth) structure file (PDB or mmCIF format)
        model_chains: List of chain IDs in the model structure to consider.
                     If None, all chains will be considered.
        native_chains: List of chain IDs in the native structure to consider.
                      If None, all chains will be considered.
        small_molecule: Whether the structure contains a small molecule ligand.
                       Default is False.
        allowed_mismatches: Maximum number of allowed mismatches between model
                           and native chains. Default is 0.

    Returns:
        Dictionary containing:
        - 'best_dockq': float - Best DockQ score found
        - 'GlobalDockQ': float - Global DockQ score (best_dockq / number of interfaces)
        - 'best_result': dict - Detailed results for the best chain mapping
        - 'best_mapping': dict - Best chain mapping between model and native
        - 'model': str - Model filename
        - 'native': str - Native filename

        Returns None if calculation fails or DockQ is not available.

    Example:
        >>> result = calculate_dockq(
        ...     model_path='prediction.pdb',
        ...     native_path='native.pdb',
        ...     native_chains=['A', 'B']
        ... )
        >>> print(f"DockQ score: {result['best_dockq']}")
        >>> if result['best_result']:
        ...     interface_key = list(result['best_result'].keys())[0]
        ...     print(f"iRMSD: {result['best_result'][interface_key]['iRMSD']}")
        ...     print(f"LRMSD: {result['best_result'][interface_key]['LRMSD']}")
    """
    if not DOCKQ_AVAILABLE:
        print("Error: DockQ calculation is not available. Please ensure FoldBench is properly installed.")
        return None

    if not os.path.exists(model_path):
        print(f"Error: Model file not found: {model_path}")
        return None

    if not os.path.exists(native_path):
        print(f"Error: Native file not found: {native_path}")
        return None

    try:
        info = _call_dockq_calc_silenced(
            model_path=model_path,
            native_path=native_path,
            model_chains=model_chains,
            native_chains=native_chains,
            small_molecule=small_molecule,
            allowed_mismatches=allowed_mismatches,
            no_align=no_align,
        )

        if info is None:
            return None

        # Update paths to use basenames for consistency
        info["model"] = os.path.basename(model_path)
        info["native"] = os.path.basename(native_path)

        return info

    except (SystemExit, AssertionError, ValueError, IndexError, UnboundLocalError, KeyError):
        # FoldBench DockQv2 在部分病态样本/链映射上会抛异常；
        # 批量评估时按该接口不可计算处理，继续后续样本。
        # 如需详细异常堆栈，设置 AF3SPEED_DOCKQ_DEBUG=1。
        if _DOCKQ_DEBUG:
            sample_name = _infer_sample_name_from_path(model_path)
            print(f"[DockQError] sample={sample_name}")
            print(f"[DockQError] model_path={model_path}")
            print(f"[DockQError] native_path={native_path}")
            print(f"[DockQError] model_chains={model_chains}, native_chains={native_chains}")
            print(
                f"[DockQError] small_molecule={small_molecule}, "
                f"allowed_mismatches={allowed_mismatches}, no_align={no_align}"
            )
            print(traceback.format_exc())
        return None
    except Exception as e:
        if not _DOCKQ_DEBUG:
            return None
        sample_name = _infer_sample_name_from_path(model_path)
        print(f"[DockQError] sample={sample_name}")
        print(f"[DockQError] model_path={model_path}")
        print(f"[DockQError] native_path={native_path}")
        print(f"[DockQError] model_chains={model_chains}, native_chains={native_chains}")
        print(
            f"[DockQError] small_molecule={small_molecule}, "
            f"allowed_mismatches={allowed_mismatches}, no_align={no_align}"
        )
        print(f"Error calculating DockQ: {e}")
        print(traceback.format_exc())
        return None


def _resolve_native_path(ground_truth_dir: str, pdb_id: str) -> Optional[str]:
    """解析 native 路径：依次尝试 pdb_id.cif / .pdb，以及去掉 -assembly1 的变体。"""
    for pid in (pdb_id, pdb_id.replace("-assembly1", "").strip("-")):
        if not pid:
            continue
        for ext in (".cif", ".pdb"):
            p = os.path.join(ground_truth_dir, f"{pid}{ext}")
            if os.path.exists(p):
                return p
    return None


def calculate_dockq_foldbench_style(
    model_path: str,
    ground_truth_dir: str,
    pdb_id: str,
    interface_chain_1: str,
    interface_chain_2: str,
    small_molecule: bool = False,
    allowed_mismatches: int = 4,
    no_align: bool = False,
) -> Optional[Dict]:
    """
    与 FoldBench evaluation/eval_by_dockqv2.py 中 process_single_case 一致：
    native 路径为 ground_truth_dir/{pdb_id}.cif（不存在则尝试 .pdb 及去掉 -assembly1 的变体），
    调用 FoldBench 的 dockq()，参数 native_chains、allowed_mismatches 与 FoldBench 一致。
    no_align=True 时使用残基编号对齐而非序列对齐，适用于 model 为截断结构或编号与 native 不一致的情况。
    用于 Protenix 等模型与 FoldBench 官方评估逻辑对齐。
    """
    if not DOCKQ_AVAILABLE:
        return None
    native_path = _resolve_native_path(ground_truth_dir, pdb_id)
    if not native_path or not os.path.exists(model_path):
        return None
    try:
        info = _call_dockq_calc_silenced(
            model_path=model_path,
            native_path=native_path,
            native_chains=[interface_chain_1, interface_chain_2],
            small_molecule=small_molecule,
            allowed_mismatches=allowed_mismatches,
            no_align=no_align,
        )
    except Exception:
        return None
    if info is None or not info.get("best_result"):
        return None
    key = list(info["best_result"].keys())[0]
    best = info["best_result"][key]
    return {
        "dockq_score": best.get("DockQ"),
        "lrmsd": best.get("LRMSD"),
        "irmsd": best.get("iRMSD"),
        "fnat": best.get("fnat"),
        "fnonnat": best.get("fnonnat"),
        "f1_score": best.get("F1"),
        "nat_correct": best.get("nat_correct"),
        "nat_total": best.get("nat_total"),
        "nonnat_count": best.get("nonnat_count"),
        "model_total": best.get("model_total"),
        "clashes": best.get("clashes"),
    }


def calculate_dockq_for_interface(
    model_path: str,
    native_path: str,
    interface_chain_1: str,
    interface_chain_2: str,
    model_chain_1: Optional[str] = None,
    model_chain_2: Optional[str] = None,
    small_molecule: bool = False,
    allowed_mismatches: int = 4,
    no_align: bool = False,
) -> Optional[Dict]:
    """
    Calculate DockQ score for a specific interface between two chains.

    This is a convenience function that calculates DockQ for a specific interface
    defined by two chain IDs. It's useful when you know exactly which chains
    form the interface of interest.

    Args:
        model_path: Path to the model (predicted) structure file
        native_path: Path to the native (ground truth) structure file
        interface_chain_1: Native structure chain ID of the first chain in the interface
        interface_chain_2: Native structure chain ID of the second chain in the interface
        model_chain_1: Optional model chain ID corresponding to interface_chain_1
        model_chain_2: Optional model chain ID corresponding to interface_chain_2
        small_molecule: Whether the structure contains a small molecule ligand
        allowed_mismatches: Maximum number of allowed mismatches

    Returns:
        Dictionary containing DockQ results for the specified interface, or None if calculation fails.
        The dictionary includes:
        - 'DockQ': float - DockQ score
        - 'LRMSD': float - Ligand RMSD
        - 'iRMSD': float - Interface RMSD
        - 'fnat': float - Fraction of native contacts
        - 'fnonnat': float - Fraction of non-native contacts
        - 'F1': float - F1 score
        - 'nat_correct': int - Number of correct native contacts
        - 'nat_total': int - Total number of native contacts
        - 'nonnat_count': int - Number of non-native contacts
        - 'model_total': int - Total number of model contacts
        - 'clashes': int - Number of clashes
        - 'len1': int - Length of first chain
        - 'len2': int - Length of second chain
        - 'class1': str - Class of first chain (e.g., 'ligand', 'receptor')
        - 'class2': str - Class of second chain
        - 'is_het': bool - Whether chain is a heteroatom
        - Other detailed metrics

    Example:
        >>> result = calculate_dockq_for_interface(
        ...     model_path='prediction.pdb',
        ...     native_path='native.pdb',
        ...     interface_chain_1='A',
        ...     interface_chain_2='B'
        ... )
        >>> print(f"DockQ: {result['DockQ']:.3f}")
        >>> print(f"iRMSD: {result['iRMSD']:.3f}")
    """
    result = None
    mc1 = model_chain_1 if model_chain_1 is not None else interface_chain_1
    mc2 = model_chain_2 if model_chain_2 is not None else interface_chain_2
    model_ids = _first_model_chain_ids(model_path)
    # 仅当能解析出模型链集合且两条链均存在时，才向 DockQv2 传入 model_chains。
    # 若解析失败（model_ids 为 None）仍强制传入 targets 链名（如 A-2），会在 query 结构上 KeyError。
    can_force_model_chains = model_ids is not None and mc1 in model_ids and mc2 in model_ids
    # 对于 FoldBench 接口评估，优先显式约束 model/native 的接口链，
    # 可避免 DockQv2 在全链自动映射时选到异常链对（如空原子链）导致计算报错。
    if can_force_model_chains:
        result = calculate_dockq(
            model_path=model_path,
            native_path=native_path,
            model_chains=[mc1, mc2],
            native_chains=[interface_chain_1, interface_chain_2],
            small_molecule=small_molecule,
            allowed_mismatches=allowed_mismatches,
            no_align=no_align,
        )
    if result is None or not result.get('best_result'):
        # 兼容历史结果目录：若模型链名与目标链名不一致，再回退到“仅限制 native 链”。
        result = calculate_dockq(
            model_path=model_path,
            native_path=native_path,
            native_chains=[interface_chain_1, interface_chain_2],
            small_molecule=small_molecule,
            allowed_mismatches=allowed_mismatches,
            no_align=no_align,
        )

    if result is None or not result.get('best_result'):
        return None

    # Extract results for the specific interface
    interface_key = f"{interface_chain_1}{interface_chain_2}"
    if interface_key in result['best_result']:
        return result['best_result'][interface_key]
    else:
        # Try reverse order
        interface_key_rev = f"{interface_chain_2}{interface_chain_1}"
        if interface_key_rev in result['best_result']:
            return result['best_result'][interface_key_rev]
        else:
            # Return first available result
            if result['best_result']:
                first_key = list(result['best_result'].keys())[0]
                return result['best_result'][first_key]
            return None


def get_dockq_quality_category(dockq_score: float) -> str:
    """
    Get the quality category for a DockQ score.

    DockQ score categories:
    - 0.00 <= DockQ < 0.23: Incorrect
    - 0.23 <= DockQ < 0.49: Acceptable quality
    - 0.49 <= DockQ < 0.80: Medium quality
    - DockQ >= 0.80: High quality

    Args:
        dockq_score: DockQ score value

    Returns:
        Quality category string
    """
    if dockq_score < 0.23:
        return "Incorrect"
    elif dockq_score < 0.49:
        return "Acceptable quality"
    elif dockq_score < 0.80:
        return "Medium quality"
    else:
        return "High quality"


def format_dockq_result(result: Dict, verbose: bool = False) -> str:
    """
    Format DockQ result as a human-readable string.

    Args:
        result: Dictionary returned by calculate_dockq()
        verbose: If True, include detailed metrics

    Returns:
        Formatted string with DockQ results
    """
    if result is None:
        return "DockQ calculation failed or returned no results."

    output = []
    output.append(f"Model: {result.get('model', 'N/A')}")
    output.append(f"Native: {result.get('native', 'N/A')}")
    output.append(f"Global DockQ: {result.get('GlobalDockQ', 0.0):.3f}")
    output.append(f"Best DockQ: {result.get('best_dockq', 0.0):.3f}")

    quality = get_dockq_quality_category(result.get('best_dockq', 0.0))
    output.append(f"Quality: {quality}")

    if result.get('best_mapping'):
        mapping_str = ", ".join([f"{k}->{v}" for k, v in result['best_mapping'].items()])
        output.append(f"Best mapping: {mapping_str}")

    if verbose and result.get('best_result'):
        output.append("\nDetailed results per interface:")
        for interface_key, interface_result in result['best_result'].items():
            output.append(f"\n  Interface {interface_key}:")
            if isinstance(interface_result, dict):
                for key, value in interface_result.items():
                    if isinstance(value, float):
                        output.append(f"    {key}: {value:.3f}")
                    else:
                        output.append(f"    {key}: {value}")

    return "\n".join(output)
# ./Af3Speed/main/data/ground_truth_20250520/7qrr-assembly1.cif
# example usage
"""""
python DockQ.py ./Af3Speed/main/outputs/protein-dna/af3/output/7ftn_A_B/7ftn_A_B_model.cif \
 ./Af3Speed/main/data/ground_truth_20250520/7ftn-assembly1.cif \
  --model-chains A B --native-chains A B --small-molecule --allowed-mismatches 0 --verbose

"""
# Example usage
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Calculate DockQ scores for protein-protein or protein-DNA interfaces"
    )
    parser.add_argument(
        "model",
        help="Path to the model (predicted) structure file (PDB or mmCIF)"
    )
    parser.add_argument(
        "native",
        help="Path to the native (ground truth) structure file (PDB or mmCIF)"
    )
    parser.add_argument(
        "--model-chains",
        nargs="+",
        help="Chain IDs in the model structure to consider (default: all chains)"
    )
    parser.add_argument(
        "--native-chains",
        nargs="+",
        help="Chain IDs in the native structure to consider (default: all chains)"
    )
    parser.add_argument(
        "--small-molecule",
        action="store_true",
        help="Structure contains a small molecule ligand"
    )
    parser.add_argument(
        "--allowed-mismatches",
        type=int,
        default=0,
        help="Maximum number of allowed mismatches (default: 0)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed results"
    )

    args = parser.parse_args()

    # Calculate DockQ
    result = calculate_dockq(
        model_path=args.model,
        native_path=args.native,
        model_chains=args.model_chains,
        native_chains=args.native_chains,
        small_molecule=args.small_molecule,
        allowed_mismatches=args.allowed_mismatches
    )

    # Print results
    print(format_dockq_result(result, verbose=args.verbose))
