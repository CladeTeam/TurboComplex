"""
加载不同蛋白质预测模型的结果文件并转换为CSV格式
"""

import os
import json
import itertools
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import glob
import sys


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def _load_info_print(msg: str) -> None:
    if _env_truthy("AF3SPEED_LOAD_QUIET"):
        return
    print(msg)


try:
    import tqdm as _tqdm_module

    def tqdm(iterable=None, desc=None, total=None, unit="", bar_format=None, **kwargs):
        """与 tqdm 一致：可 `tqdm(items, desc=...)`，也可 `tqdm(total=n)` 手动 update。
        AF3SPEED_LOAD_QUIET 不关闭进度条；若需关闭 tqdm 可设 AF3SPEED_TQDM_DISABLE=1。
        """
        kw = dict(kwargs)
        if _env_truthy("AF3SPEED_TQDM_DISABLE"):
            kw["disable"] = True
        return _tqdm_module.tqdm(
            iterable, desc=desc, total=total, unit=unit, bar_format=bar_format, **kw
        )
except ImportError:
    class _TqdmFallback:
        def __init__(self, iterable=None, **_kwargs):
            self._iterable = iterable

        def __iter__(self):
            return iter(self._iterable if self._iterable is not None else ())

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return None

        def update(self, _n=1):
            pass

    def tqdm(iterable=None, desc=None, total=None, unit="", bar_format=None, **kwargs):
        return _TqdmFallback(iterable)

# 导入DockQ计算模块（load_result 作为 util 工具时使用相对导入）
try:
    from .DockQ import (
        calculate_dockq,
        calculate_dockq_for_interface,
        calculate_dockq_foldbench_style,
        DOCKQ_AVAILABLE,
    )
except ImportError:
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from util.DockQ import (
            calculate_dockq,
            calculate_dockq_for_interface,
            calculate_dockq_foldbench_style,
            DOCKQ_AVAILABLE,
        )
    except ImportError:
        calculate_dockq_foldbench_style = None
        DOCKQ_AVAILABLE = False
        print("Warning: DockQ module not available. DockQ calculation will be skipped.")

try:
    from .protenix_cif_postprocess import postprocess_protenix_cif
except ImportError:
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from util.protenix_cif_postprocess import postprocess_protenix_cif
    except ImportError:
        def postprocess_protenix_cif(_path: str) -> Optional[str]:
            return None

# OpenStructure：FoldBench 官方对 interface_protein_protein 使用 OST compare-structures，与 DockQv2 结果可能差异较大
import subprocess
import tempfile

def _ost_available() -> bool:
    """检查 OpenStructure 的 ost 命令是否可用。"""
    try:
        r = subprocess.run(["ost", "--version"], capture_output=True, timeout=5)
        return r.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _dockq_via_ost(
    model_path: str,
    native_path: str,
    chain_id_1: str,
    chain_id_2: str,
) -> Optional[Dict[str, Any]]:
    """
    使用 OpenStructure compare-structures 计算 DockQ（与 FoldBench 官方 protein-protein 评估一致）。
    返回格式与 calculate_dockq_foldbench_style 兼容。
    """
    if not _ost_available():
        return None
    model_path = os.path.abspath(model_path)
    native_path = os.path.abspath(native_path)
    if not os.path.exists(model_path) or not os.path.exists(native_path):
        return None
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        out_path = f.name
    try:
        cmd = [
            "ost", "compare-structures",
            "-m", model_path,
            "-r", native_path,
            "-o", out_path,
            "--fault-tolerant",
            "--min-pep-length", "4",
            "--min-nuc-length", "4",
            "--lddt", "--rigid-scores", "--tm-score", "--dockq",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            return None
        if not os.path.exists(out_path):
            return None
        with open(out_path, "r") as fp:
            data = json.load(fp)
        # 查找目标 interface：dockq_interfaces 为 [[ref1, ref2, mdl1, mdl2], ...]
        interfaces = data.get("dockq_interfaces", [])
        dockqs = data.get("dockq", [])
        irmsds = data.get("irmsd", [])
        lrmsds = data.get("lrmsd", [])
        for i, iface in enumerate(interfaces):
            if not isinstance(iface, (list, tuple)) or len(iface) < 2:
                continue
            ref1, ref2 = str(iface[0]), str(iface[1])
            if (ref1 == chain_id_1 and ref2 == chain_id_2) or (ref1 == chain_id_2 and ref2 == chain_id_1):
                dockq = dockqs[i] if i < len(dockqs) else None
                irmsd = irmsds[i] if i < len(irmsds) else None
                lrmsd = lrmsds[i] if i < len(lrmsds) else None
                if dockq is not None:
                    return {
                        "dockq_score": float(dockq),
                        "lrmsd": float(lrmsd) if lrmsd is not None else None,
                        "irmsd": float(irmsd) if irmsd is not None else None,
                        "fnat": None,
                        "fnonnat": None,
                        "f1_score": None,
                        "nat_correct": None,
                        "nat_total": None,
                        "nonnat_count": None,
                        "model_total": None,
                        "clashes": None,
                    }
        return None
    except Exception:
        return None
    finally:
        if os.path.exists(out_path):
            try:
                os.unlink(out_path)
            except OSError:
                pass


def _collect_numeric_leaves_from_sequence(value: Any) -> List[float]:
    """Recursively collect int/float leaves from nested lists/tuples (JSON-style arrays)."""
    out: List[float] = []
    if isinstance(value, (list, tuple)):
        for x in value:
            out.extend(_collect_numeric_leaves_from_sequence(x))
    elif isinstance(value, bool):
        return out
    elif isinstance(value, (int, float, np.integer, np.floating)):
        out.append(float(value))
    return out


def _is_numeric_leaf_dict_tree(d: Any) -> bool:
    """
    True if ``d`` is a non-empty dict whose values are recursively only dicts or
    numeric scalars (any string keys). Used for OpenFold3 ``chain_ptm`` /
    ``chain_pair_iptm`` / ``bespoke_iptm`` maps like ``{\"(A, B)\": 0.4, ...}``.
    """
    if not isinstance(d, dict) or not d:
        return False
    for v in d.values():
        if isinstance(v, dict):
            if not _is_numeric_leaf_dict_tree(v):
                return False
        elif isinstance(v, bool):
            return False
        elif isinstance(v, (int, float, np.integer, np.floating)):
            continue
        else:
            return False
    return True


def _is_numeric_index_tree(d: Any) -> bool:
    """
    True if ``d`` is a non-empty dict whose keys are digit-only strings and whose
    values are recursively either such dicts or numeric scalars (Boltz-style
    chains_ptm / pair_chains_iptm matrices in JSON object form).
    """
    if not isinstance(d, dict) or not d:
        return False
    for k, v in d.items():
        if not isinstance(k, str) or not k.isdigit():
            return False
        if isinstance(v, dict):
            if not _is_numeric_index_tree(v):
                return False
        elif isinstance(v, bool):
            return False
        elif isinstance(v, (int, float, np.integer, np.floating)):
            continue
        else:
            return False
    return True


def _collect_numeric_leaves_from_index_tree(value: Any) -> List[float]:
    """Collect all numeric leaves from a dict tree that passed _is_numeric_index_tree."""
    out: List[float] = []
    if isinstance(value, dict):
        for v in value.values():
            out.extend(_collect_numeric_leaves_from_index_tree(v))
    elif isinstance(value, bool):
        return out
    elif isinstance(value, (int, float, np.integer, np.floating)):
        out.append(float(value))
    return out


def flatten_dict(data: Dict[str, Any], parent_key: str = '', sep: str = '_') -> Dict[str, Any]:
    """
    将嵌套字典和列表展开为扁平字典

    列表（含嵌套列表）、「键全为数字字符串」的嵌套数字字典（Boltz 矩阵），以及
    任意键名、仅含数值叶子的嵌套字典（OpenFold3 的 ``chain_ptm`` / ``chain_pair_iptm`` /
    ``bespoke_iptm``），均不再按元素展开为多列，而是对该键下所有数值叶子计算
    max / min，生成 ``{key}_max``、``{key}_min``（不写入平均值）。

    Args:
        data: 要展开的字典
        parent_key: 父键名
        sep: 分隔符

    Returns:
        展开后的字典
    """
    items = []
    for key, value in data.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else key

        if isinstance(value, dict):
            if _is_numeric_index_tree(value):
                nums = _collect_numeric_leaves_from_index_tree(value)
                if nums:
                    arr = np.asarray(nums, dtype=float)
                    items.append((f"{new_key}_max", float(np.max(arr))))
                    items.append((f"{new_key}_min", float(np.min(arr))))
            elif _is_numeric_leaf_dict_tree(value):
                nums = _collect_numeric_leaves_from_index_tree(value)
                if nums:
                    arr = np.asarray(nums, dtype=float)
                    items.append((f"{new_key}_max", float(np.max(arr))))
                    items.append((f"{new_key}_min", float(np.min(arr))))
            else:
                items.extend(flatten_dict(value, new_key, sep=sep).items())
        elif isinstance(value, list):
            nums = _collect_numeric_leaves_from_sequence(value)
            if nums:
                arr = np.asarray(nums, dtype=float)
                items.append((f"{new_key}_max", float(np.max(arr))))
                items.append((f"{new_key}_min", float(np.min(arr))))
        else:
            items.append((new_key, value))

    return dict(items)


def _json_tree_flat_numeric(data: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten nested JSON (Boltz/OpenFold3/Protenix-style); keep bool and numeric leaves."""
    row: Dict[str, Any] = {}
    for k, v in flatten_dict(data).items():
        if isinstance(v, bool):
            row[k] = v
        elif isinstance(v, (int, float, np.number)):
            row[k] = float(v)
    return row


def _chai1_scores_npz_to_result_dict(data: Any) -> Dict[str, Any]:
    """
    将 Chai-1 ``scores.model_idx_*.npz`` 转为扁平结果：标量保持原键名；
    多维数值 / bool 数组整体压缩为 ``{key}_max``、``{key}_min``（bool 按 0/1 统计；不写入 mean）。
    """
    result_dict: Dict[str, Any] = {}
    for key in data.files:
        if key.startswith("_"):
            continue
        arr = data[key]
        if not isinstance(arr, np.ndarray) or arr.dtype == object:
            continue
        if arr.size == 0:
            continue
        if arr.size == 1:
            v = arr.item()
            if isinstance(v, (bool, np.bool_)):
                result_dict[key] = bool(v)
            else:
                try:
                    result_dict[key] = float(v)
                except (TypeError, ValueError):
                    pass
            continue
        if not (
            np.issubdtype(arr.dtype, np.number)
            or arr.dtype == bool
            or arr.dtype == np.bool_
        ):
            continue
        vals = arr.astype(np.float64, copy=False).ravel()
        if vals.size == 0:
            continue
        result_dict[f"{key}_max"] = float(np.max(vals))
        result_dict[f"{key}_min"] = float(np.min(vals))
    return result_dict


def _apply_ppi_chain_metric_aliases(row: Dict[str, Any]) -> None:
    """
    In-place: add AF3-style keys (chain_ptm_*, chain_pair_iptm_*, chain_iptm_*)
    next to backend-native names so PPI CSVs line up across models.

    Covers Boltz (chains_ptm_*, pair_chains_iptm_*), Chai-1（展开列 per_chain_* 或
    npz 汇总后的 per_chain_*_{max,min}）, OpenFold3（chain_ptm_* / chain_pair_iptm_* 汇总列）。
    Protenix / AF3 JSON already use AF3-like names; no-op when present.
    """
    if not row:
        return

    for k, v in list(row.items()):
        if k.startswith("pair_chains_iptm_"):
            rest = k[len("pair_chains_iptm_"):]
            nk = f"chain_pair_iptm_{rest}"
            if nk not in row:
                row[nk] = v
        elif k.startswith("chains_ptm_"):
            rest = k[len("chains_ptm_"):]
            if rest.isdigit() or rest in ("max", "min"):
                nk = f"chain_ptm_{rest}"
                if nk not in row:
                    row[nk] = v

    for k, v in list(row.items()):
        if not isinstance(v, (int, float, np.number)):
            continue
        if k.startswith("per_chain_ptm_"):
            parts = k.split("_")
            if len(parts) == 5 and parts[0] == "per" and parts[1] == "chain" and parts[2] == "ptm":
                chain_idx = parts[4]
                if parts[3].isdigit() and chain_idx.isdigit():
                    nk = f"chain_ptm_{chain_idx}"
                    if nk not in row:
                        row[nk] = float(v)
        elif k.startswith("per_chain_pair_iptm_"):
            parts = k.split("_")
            if len(parts) == 7 and parts[0] == "per" and parts[4].isdigit():
                i, j = parts[5], parts[6]
                nk = f"chain_pair_iptm_{i}_{j}"
                if nk not in row:
                    row[nk] = float(v)

    if row.get("chain_ptm_A") is not None and "chain_ptm_0" not in row:
        row["chain_ptm_0"] = row["chain_ptm_A"]
    if row.get("chain_ptm_B") is not None and "chain_ptm_1" not in row:
        row["chain_ptm_1"] = row["chain_ptm_B"]
    for ab_key in ("chain_pair_iptm_(A, B)", "chain_pair_iptm_(A,B)"):
        if ab_key not in row:
            continue
        v = row[ab_key]
        if isinstance(v, (int, float, np.number)):
            fv = float(v)
            if "chain_pair_iptm_0_1" not in row:
                row["chain_pair_iptm_0_1"] = fv
            if "chain_pair_iptm_1_0" not in row:
                row["chain_pair_iptm_1_0"] = fv
        break
    for ab_key in ("bespoke_iptm_(A, B)", "bespoke_iptm_(A,B)"):
        if ab_key not in row:
            continue
        v = row[ab_key]
        if isinstance(v, (int, float, np.number)):
            fv = float(v)
            if "chain_iptm_0" not in row:
                row["chain_iptm_0"] = fv
            if "chain_iptm_1" not in row:
                row["chain_iptm_1"] = fv
        break

    # Chai-1：npz 汇总后的 per_chain_ptm_* / per_chain_pair_iptm_* 与 OpenFold/Boltz 列对齐
    for agg in ("max", "min"):
        pk = f"per_chain_ptm_{agg}"
        if pk in row and isinstance(row[pk], (int, float, np.number)) and not isinstance(row[pk], bool):
            nk = f"chain_ptm_{agg}"
            if nk not in row:
                row[nk] = float(row[pk])
        pk2 = f"per_chain_pair_iptm_{agg}"
        if pk2 in row and isinstance(row[pk2], (int, float, np.number)) and not isinstance(row[pk2], bool):
            nk2 = f"chain_pair_iptm_{agg}"
            if nk2 not in row:
                row[nk2] = float(row[pk2])


def _merge_af3_ranking_scores_csv(protein_dir: Path, protein_name: str, result: Dict[str, Any]) -> None:
    """
    Merge per-seed/sample ranking_score from AF3 ranking_scores.csv (full float precision).
    Adds ranking_scores_n, ranking_score_max/min; overwrites ranking_score with max when CSV exists.
    Preserves JSON aggregate in ranking_score_summary_json when overwritten.
    """
    rs_csv = protein_dir / f"{protein_name}_ranking_scores.csv"
    if not rs_csv.is_file():
        return
    try:
        rdf = pd.read_csv(rs_csv)
        if "ranking_score" not in rdf.columns:
            return
        s = pd.to_numeric(rdf["ranking_score"], errors="coerce").dropna()
        if s.empty:
            return
        if "ranking_score" in result:
            result["ranking_score_summary_json"] = result["ranking_score"]
        result["ranking_scores_n"] = int(len(s))
        result["ranking_score_max"] = float(s.max())
        result["ranking_score_min"] = float(s.min())
        result["ranking_score"] = float(s.max())
    except (OSError, ValueError, TypeError, KeyError):
        return


def parse_protein_name(protein_name: str) -> Tuple[str, Optional[str], Optional[str]]:
    """
    从蛋白质名称中解析pdb_id和链ID

    Args:
        protein_name: 蛋白质名称，例如 '7qrj_A_B' 或 '7qrj-assembly1_A_B'

    Returns:
        (pdb_id, chain_id_1, chain_id_2) 元组
    """
    # 移除 -assembly1 后缀（如果存在）
    name = protein_name.replace('-assembly1', '')

    # *_all_chains 表示“所有链”，链 ID 应从 targets CSV 获取，不解析为 chain1=all, chain2=chains
    if name.endswith('_all_chains'):
        pdb_id = name[:-len('_all_chains')].lower()
        return pdb_id, None, None

    # 尝试匹配格式：pdbid_chain1_chain2
    parts = name.split('_')
    if len(parts) >= 3:
        pdb_id = parts[0].lower()  # 统一转为小写
        chain_id_1 = parts[1]
        chain_id_2 = parts[2]
        return pdb_id, chain_id_1, chain_id_2
    elif len(parts) == 2:
        pdb_id = parts[0].lower()
        return pdb_id, None, None
    else:
        return name.lower(), None, None


def get_chain_pair_for_protenix(
    protein_name: str, targets_df: Optional[pd.DataFrame] = None
) -> Optional[Tuple[str, str, str]]:
    """
    从 targets 中查找与 protenix 目录名匹配的链对。
    protenix 目录名为 '8zmm_A_B'，匹配 targets 中的 8zmm-assembly1,A,B。
    返回 (display_name, chain1, chain2) 或 None。
    """
    if targets_df is None or targets_df.empty:
        return None
    parts = str(protein_name).split('_')
    if len(parts) < 3:
        return None
    pdb_base = _norm_pdb_token(parts[0])
    c1, c2 = parts[1], parts[2]
    matching = targets_df[
        (targets_df['pdb_id'].map(_norm_pdb_token) == pdb_base) &
        (targets_df['interface_chain_id_1'].astype(str).str.strip() == c1) &
        (targets_df['interface_chain_id_2'].astype(str).str.strip() == c2)
    ]
    if matching.empty:
        return None
    row = matching.iloc[0]
    display_name = f"{row['pdb_id']}_{c1}_{c2}"
    return (display_name, c1, c2)


def _norm_pdb_token(s: str) -> str:
    return str(s).lower().replace('-assembly1', '').strip()


def _chain_pairs_fallback_by_pdb_only(
    protein_name: str, targets_df: pd.DataFrame
) -> List[Tuple[str, str, str]]:
    """
    当目录名中的链（如 7spq_A_B）与 targets 中 FoldBench 官方 interface 链（如 A,A-2）不一致、
    get_chain_pair_for_protenix 无法命中时，按 pdb 取 targets 中该结构的所有 interface 行。
    """
    parts = str(protein_name).split('_')
    if len(parts) < 3:
        return []
    pdb_key = _norm_pdb_token(parts[0])
    matching = targets_df[targets_df['pdb_id'].map(_norm_pdb_token) == pdb_key]
    if matching.empty:
        return []
    out: List[Tuple[str, str, str]] = []
    for _, row in matching.iterrows():
        c1 = row.get('interface_chain_id_1')
        c2 = row.get('interface_chain_id_2')
        if pd.isna(c1) or pd.isna(c2):
            continue
        c1s, c2s = str(c1).strip(), str(c2).strip()
        pdb = row['pdb_id']
        display_name = f"{pdb}_{c1s}_{c2s}"
        out.append((display_name, c1s, c2s))
    return out


def _bio_pdb_first_model_chain_ids(structure_path: str) -> Optional[set]:
    """读取 mmCIF/PDB 第一条 model 的链 ID 集合；失败返回 None。"""
    try:
        from Bio.PDB import MMCIFParser, PDBParser
    except ImportError:
        return None
    p = str(structure_path)
    try:
        if p.lower().endswith('.cif') or p.lower().endswith('.cif.gz'):
            struct = MMCIFParser(QUIET=True).get_structure('n', p)
        else:
            struct = PDBParser(QUIET=True).get_structure('n', p)
        m0 = next(struct.get_models())
        return set(m0.child_dict.keys())
    except Exception:
        return None


def _native_interface_candidate_pairs(
    native_chain_ids: set,
    target_c1: str,
    target_c2: str,
) -> List[Tuple[str, str]]:
    """
    生成要在 native 上评估的 (chain1, chain2) 候选。
    mmCIF 中链 ID 常与 targets CSV（作者链名）不一致：如仅两条链时用文件内 ID；
    仅命中一条 target 链时与 native 中其余链逐一配对；两链皆不命中且链数不太多时枚举部分二元组。
    """
    N = sorted(native_chain_ids)
    nset = set(N)
    out: List[Tuple[str, str]] = []
    seen_pair = set()

    def add_pair(a: str, b: str) -> None:
        key = frozenset((a, b))
        if key not in seen_pair:
            seen_pair.add(key)
            out.append((a, b))

    if target_c1 in nset and target_c2 in nset:
        add_pair(target_c1, target_c2)
        return out

    if len(N) == 2:
        add_pair(N[0], N[1])
        return out

    if target_c1 in nset:
        for x in N:
            if x != target_c1:
                add_pair(target_c1, x)
    if target_c2 in nset:
        for x in N:
            if x != target_c2:
                add_pair(x, target_c2)

    if not out and target_c1 not in nset and target_c2 not in nset:
        combos = list(itertools.combinations(N, 2))
        if len(N) <= 6:
            chosen = combos
        elif len(N) <= 10:
            chosen = combos[:36]
        else:
            chosen = []
        for a, b in chosen:
            add_pair(a, b)

    return out


def get_chain_pairs_from_targets(
    protein_name: str, targets_df: Optional[pd.DataFrame] = None
) -> List[Tuple[str, str, str]]:
    """
    从 targets CSV 中获取与当前蛋白质匹配的所有链对。
    当 targets 中同一 pdb_id 有多条记录（如 8zmw-assembly1 有 A-B, A-C, B-C）时，
    返回每一对 (protein_name_with_chains, chain1, chain2)，便于为每对单独计算 DockQ 并输出一行。

    Args:
        protein_name: 当前结构名称，如 '8zmw-assembly1_all_chains' 或 '8zmw_all_chains'
        targets_df: targets CSV 的 DataFrame（列：pdb_id, interface_chain_id_1, interface_chain_id_2）

    Returns:
        [(display_name, chain1, chain2), ...]，例如
        [('8zmw-assembly1_A_B', 'A', 'B'), ('8zmw-assembly1_A_C', 'A', 'C'), ('8zmw-assembly1_B_C', 'B', 'C')]
    """
    if targets_df is None or targets_df.empty:
        return []
    # AF3 等：目录名 8b46_A_B_C（≥4 段）表示多条链，应展开为该 pdb 在 targets 中、且两条链均属于目录名中列出的链的 interface
    parts_nc = str(protein_name).split('_')
    if len(parts_nc) >= 4 and not str(protein_name).endswith('_all_chains'):
        pdb_id_for_match = _norm_pdb_token(parts_nc[0])
        chain_set = set(parts_nc[1:])

        matching = targets_df[targets_df['pdb_id'].map(_norm_pdb_token) == pdb_id_for_match]
        out_mc: List[Tuple[str, str, str]] = []
        for _, row in matching.iterrows():
            c1 = row.get('interface_chain_id_1')
            c2 = row.get('interface_chain_id_2')
            if pd.isna(c1) or pd.isna(c2):
                continue
            c1s, c2s = str(c1).strip(), str(c2).strip()
            if c1s in chain_set and c2s in chain_set:
                pdb = row['pdb_id']
                display_name = f"{pdb}_{c1s}_{c2s}"
                out_mc.append((display_name, c1s, c2s))
        if out_mc:
            return out_mc
    # protenix 格式：8zmm_A_B，匹配 targets 中单条记录
    pair = get_chain_pair_for_protenix(protein_name, targets_df)
    if pair is not None:
        return [pair]
    if not str(protein_name).endswith('_all_chains'):
        fb = _chain_pairs_fallback_by_pdb_only(protein_name, targets_df)
        return fb if fb else []
    # 从 protein_name 如 '7wr3_A_C_all_chains' 提取 pdb_id（第一个下划线前的部分）用于匹配
    # targets 中 pdb_id 为 '7wr3-assembly1'，norm 后为 '7wr3'
    name_without_suffix = str(protein_name).replace('_all_chains', '').strip()
    parts = name_without_suffix.split('_')
    if not parts:
        return []
    pdb_id_for_match = _norm_pdb_token(parts[0])
    matching = targets_df[targets_df['pdb_id'].map(_norm_pdb_token) == pdb_id_for_match]
    out = []
    for _, row in matching.iterrows():
        pdb = row['pdb_id']
        c1 = row.get('interface_chain_id_1')
        c2 = row.get('interface_chain_id_2')
        if pd.isna(c1) or pd.isna(c2):
            continue
        c1, c2 = str(c1).strip(), str(c2).strip()
        display_name = f"{pdb}_{c1}_{c2}"
        out.append((display_name, c1, c2))
    return out


def find_ground_truth_file(pdb_id: str, ground_truth_dir: str) -> Optional[str]:
    """
    查找ground truth文件

    Args:
        pdb_id: PDB ID（小写）
        ground_truth_dir: ground truth目录路径

    Returns:
        ground truth文件路径，如果找不到则返回None
    """
    ground_truth_path = Path(ground_truth_dir)

    # 尝试不同的文件名格式
    possible_names = [
        f"{pdb_id}-assembly1.cif",
        f"{pdb_id}-assembly1.pdb",
        f"{pdb_id}.cif",
        f"{pdb_id}.pdb",
        f"{pdb_id.upper()}-assembly1.cif",
        f"{pdb_id.upper()}-assembly1.pdb",
        f"{pdb_id.upper()}.cif",
        f"{pdb_id.upper()}.pdb",
    ]

    for name in possible_names:
        file_path = ground_truth_path / name
        if file_path.exists():
            return str(file_path)

    # 如果找不到，尝试在目录中搜索（不区分大小写）
    pdb_id_lower = pdb_id.lower()
    for file_path in ground_truth_path.glob("*.cif"):
        if file_path.stem.lower().startswith(pdb_id_lower):
            return str(file_path)
    for file_path in ground_truth_path.glob("*.pdb"):
        if file_path.stem.lower().startswith(pdb_id_lower):
            return str(file_path)

    return None


def find_prediction_file(protein_dir: Path, protein_name: str, model_type: str = "af3") -> Optional[str]:
    """
    查找预测结构文件

    Args:
        protein_dir: 蛋白质目录路径
        protein_name: 蛋白质名称
        model_type: 模型类型 ('af3', 'boltz', 'protenix', 'chai1', 'openfold3')

    Returns:
        预测文件路径，如果找不到则返回None
    """
    # 不同模型的文件位置和命名规则
    if model_type == "af3":
        # AF3: 直接在主目录中查找
        model_file = protein_dir / f"{protein_name}_model.cif"
        if model_file.exists():
            return str(model_file)
        model_file = protein_dir / f"{protein_name}_model.pdb"
        if model_file.exists():
            return str(model_file)
        # 也检查seed文件夹（使用第一个找到的）
        for seed_dir in sorted(protein_dir.glob("seed-*")):
            for pattern in [f"{protein_name}_*_model.cif", f"{protein_name}_*_model.pdb"]:
                matches = list(seed_dir.glob(pattern))
                if matches:
                    return str(matches[0])
    elif model_type in ["boltz", "boltz2"]:
        # Boltz: 支持多种结构
        # 1) output/boltz_results_<name>/ 或 output/<name>/boltz_results_<name>/
        # 2) predictions/<protein_name>/ 直接包含 *_model_*.cif（boltz1 新结构）
        BOLTZ_PREFIX = "boltz_results_"
        if protein_dir.name.startswith(BOLTZ_PREFIX):
            boltz_results_dir = protein_dir
        else:
            boltz_results_dir = protein_dir / f"boltz_results_{protein_name}"
        if boltz_results_dir.exists():
            # 查找predictions文件夹中的结构文件
            for pattern in ["**/*.cif", "**/*.pdb"]:
                matches = list(boltz_results_dir.glob(pattern))
                if matches:
                    # 优先选择包含model或prediction的文件
                    for match in matches:
                        if "model" in match.name.lower() or "prediction" in match.name.lower():
                            return str(match)
                    return str(matches[0])
        # boltz1 新结构：protein_dir 直接包含 *_model_*.cif
        for pattern in [f"*_model_*.cif", f"*_model_*.pdb", "*.cif", "*.pdb"]:
            matches = list(protein_dir.glob(pattern))
            if matches:
                for match in matches:
                    if "model" in match.name.lower():
                        return str(match)
                return str(matches[0])
    elif model_type == "protenix":
        # Protenix: 在seed文件夹中
        seed_dirs = sorted(protein_dir.glob("seed_*"))
        for seed_dir in seed_dirs:
            for pattern in ["predictions/**/*.cif", "predictions/**/*.pdb"]:
                matches = list(seed_dir.glob(pattern))
                if matches:
                    # 优先选择包含model的文件
                    for match in matches:
                        if "model" in match.name.lower():
                            return str(match)
                    return str(matches[0])
    elif model_type == "chai1":
        # Chai-1: 在主目录中，查找结构文件（排除scores文件）
        for pattern in ["*.cif", "*.pdb"]:
            matches = [f for f in protein_dir.glob(pattern) if "score" not in f.name.lower()]
            if matches:
                return str(matches[0])
    elif model_type == "openfold3":
        # OpenFold3: 支持两种结构
        # 1) output/<protein_name>/<complex_id>/seed_*/ 下
        # 2) all_queries/<protein_name>/seed_*/ 下（seed_* 直接在 protein 目录下）
        for subdir in protein_dir.iterdir():
            if not subdir.is_dir():
                continue
            seed_dirs = sorted(subdir.glob("seed_*"))
            if not seed_dirs:
                # subdir 本身可能是 seed_* 目录
                if subdir.name.startswith("seed_"):
                    seed_dirs = [subdir]
            for seed_dir in seed_dirs:
                for pattern in ["*.cif", "*.pdb"]:
                    matches = list(seed_dir.glob(pattern))
                    if matches:
                        return str(matches[0])
    return None


def calculate_dockq_for_protein(
    protein_name: str,
    protein_dir: Path,
    ground_truth_dir: str,
    model_type: str = "af3",
    chain_id_1: Optional[str] = None,
    chain_id_2: Optional[str] = None,
    targets_df: Optional[pd.DataFrame] = None,
    is_protein_dna: bool = False,
    prediction_file_name: Optional[str] = None,
    prediction_file_path: Optional[str] = None,
    quiet: bool = False,
    allowed_mismatches: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """
    为单个蛋白质计算DockQ分数

    Args:
        protein_name: 蛋白质名称（用于结果标识，如 8zmw-assembly1_A_B）
        protein_dir: 蛋白质目录路径
        ground_truth_dir: ground truth目录路径
        model_type: 模型类型
        chain_id_1: 第一个链ID（如果为None，将从protein_name或targets_df中获取）
        chain_id_2: 第二个链ID（如果为None，将从protein_name或targets_df中获取）
        targets_df: targets CSV的DataFrame，用于查找链ID信息
        is_protein_dna: 是否为protein-dna复合物（如果是，将使用small_molecule=True）
        prediction_file_name: 用于查找预测文件的名称；若为 None 则使用 protein_name（展开链对时传原目录名如 xxx_all_chains）

    Returns:
        DockQ结果字典，如果计算失败则返回None
    """
    if not DOCKQ_AVAILABLE:
        return None
    name_for_file = prediction_file_name if prediction_file_name is not None else protein_name

    # 解析 protein_name 得到 pdb_id（及可选的解析链）
    pdb_id, parsed_chain_1, parsed_chain_2 = parse_protein_name(protein_name)

    # 若调用方已传入链 ID（如 load_af3 / targets 展开），必须与 targets 一致，不得被 protein_name 再解析覆盖
    caller_c1 = chain_id_1
    caller_c2 = chain_id_2
    if (
        caller_c1 is not None
        and caller_c2 is not None
        and str(caller_c1).strip() != ""
        and str(caller_c2).strip() != ""
    ):
        chain_id_1 = str(caller_c1).strip()
        chain_id_2 = str(caller_c2).strip()
        if not quiet:
            print(f"Using caller/targets chain IDs for {protein_name}: {chain_id_1}, {chain_id_2}")
    elif parsed_chain_1 and parsed_chain_2:
        chain_id_1 = parsed_chain_1
        chain_id_2 = parsed_chain_2
        if not quiet:
            print(f"Parsed chain IDs from filename {protein_name}: {chain_id_1}, {chain_id_2}")
    else:
        if targets_df is not None:
            matching_rows = targets_df[
                targets_df['pdb_id'].str.lower().str.replace('-assembly1', '').str.startswith(pdb_id)
            ]
            if not matching_rows.empty:
                row = matching_rows.iloc[0]
                chain_id_1 = chain_id_1 or row.get('interface_chain_id_1') or parsed_chain_1
                chain_id_2 = chain_id_2 or row.get('interface_chain_id_2') or parsed_chain_2
                if not quiet:
                    print(f"Found chain IDs from targets CSV: {chain_id_1}, {chain_id_2}")

        chain_id_1 = chain_id_1 or parsed_chain_1
        chain_id_2 = chain_id_2 or parsed_chain_2

    if chain_id_1 is None or chain_id_2 is None:
        if not quiet:
            print(f"Warning: Could not determine chain IDs for {protein_name}")
            print(f"  Parsed: pdb_id={pdb_id}, chain1={parsed_chain_1}, chain2={parsed_chain_2}")
        return None

    # 确保链ID是字符串列表格式（DockQ需要）
    if not isinstance(chain_id_1, str) or not isinstance(chain_id_2, str):
        if not quiet:
            print(f"Warning: Chain IDs must be strings, got {type(chain_id_1)} and {type(chain_id_2)}")
        return None

    # 查找ground truth文件
    ground_truth_file = find_ground_truth_file(pdb_id, ground_truth_dir)
    if ground_truth_file is None:
        if not quiet:
            print(f"Warning: Could not find ground truth file for {pdb_id}")
        return None

    # 查找预测文件（多链对展开时用 prediction_file_name 指向实际目录名；或直接传入 prediction_file_path）
    if prediction_file_path and Path(prediction_file_path).exists():
        prediction_file = prediction_file_path
    else:
        prediction_file = find_prediction_file(protein_dir, name_for_file, model_type)
    if prediction_file is None:
        if not quiet:
            print(f"Warning: Could not find prediction file for {name_for_file}")
        return None

    native_ids = _bio_pdb_first_model_chain_ids(ground_truth_file)
    if native_ids is not None:
        native_pairs = _native_interface_candidate_pairs(native_ids, chain_id_1, chain_id_2)
    else:
        native_pairs = [(chain_id_1, chain_id_2)]
    if not native_pairs:
        if not quiet:
            print(
                f"Warning: skip DockQ for {protein_name}: no native interface candidates for "
                f"targets {chain_id_1!r}/{chain_id_2!r}; native chains={sorted(native_ids) if native_ids else '?'}"
            )
        return None

    try:
        if not quiet:
            dataset_type_str = "protein-dna" if is_protein_dna else "protein-protein"
            print(f"Calculating DockQ for {protein_name} ({dataset_type_str}): target chains {chain_id_1}, {chain_id_2}")
            print(f"  Model: {prediction_file}")
            print(f"  Native: {ground_truth_file}")
            print(f"  Native interface candidates: {native_pairs}")
            print(f"  Small molecule mode: {is_protein_dna}")

        if allowed_mismatches is not None:
            am = allowed_mismatches
            fallback_am = None
        else:
            am = 10 if is_protein_dna else 4
            fallback_am = None if is_protein_dna else 10

        best_result: Optional[Dict[str, Any]] = None
        best_score = -1.0

        def _try_eval_pair(nc1: str, nc2: str) -> Optional[Dict[str, Any]]:
            # protein-dna 在不同样本上对齐策略敏感：
            # - 某些样本 no_align=True 才能避免空链/广播错误；
            # - 某些样本 no_align=False 才能正确建立链映射。
            # 因此这里按顺序尝试并取可用结果。
            no_align_candidates = [is_protein_dna]
            if is_protein_dna:
                no_align_candidates.append(False)

            res = None
            for no_align_flag in no_align_candidates:
                res = calculate_dockq_for_interface(
                    model_path=prediction_file,
                    native_path=ground_truth_file,
                    interface_chain_1=nc1,
                    interface_chain_2=nc2,
                    model_chain_1=chain_id_1,
                    model_chain_2=chain_id_2,
                    small_molecule=is_protein_dna,
                    allowed_mismatches=am,
                    no_align=no_align_flag,
                )
                if res is not None:
                    break

            if res is None and fallback_am is not None:
                res = calculate_dockq_for_interface(
                    model_path=prediction_file,
                    native_path=ground_truth_file,
                    interface_chain_1=nc1,
                    interface_chain_2=nc2,
                    model_chain_1=chain_id_1,
                    model_chain_2=chain_id_2,
                    small_molecule=False,
                    allowed_mismatches=fallback_am,
                    no_align=False,
                )
            return res

        attempted_pair_count = 0
        tried_native_pairs = set()
        for nc1, nc2 in native_pairs:
            attempted_pair_count += 1
            tried_native_pairs.add(frozenset((nc1, nc2)))
            res = _try_eval_pair(nc1, nc2)
            if res is None:
                continue
            sc = res.get('DockQ')
            if sc is None:
                continue
            try:
                sf = float(sc)
            except (TypeError, ValueError):
                continue
            if sf > best_score:
                best_score = sf
                best_result = res

        # 对于链名完全重标注的样本（target 链名在 native 中失真），
        # 初始候选可能全部失败。此时做一次受限全组合兜底，尽量避免空 DockQ。
        if (
            best_result is None
            and native_ids is not None
            and len(native_ids) <= 8
        ):
            all_pairs = list(itertools.combinations(sorted(native_ids), 2))
            for nc1, nc2 in all_pairs:
                key = frozenset((nc1, nc2))
                if key in tried_native_pairs:
                    continue
                attempted_pair_count += 1
                res = _try_eval_pair(nc1, nc2)
                if res is None:
                    continue
                sc = res.get('DockQ')
                if sc is None:
                    continue
                try:
                    sf = float(sc)
                except (TypeError, ValueError):
                    continue
                if sf > best_score:
                    best_score = sf
                    best_result = res

        if best_result is None:
            if not quiet:
                print(
                    f"Warning: DockQ calculation returned None for {protein_name} "
                    f"(tried {attempted_pair_count} native pair(s))"
                )
            return None

        result = best_result
        dockq_result = {
            'dockq_score': result.get('DockQ', None),
            'lrmsd': result.get('LRMSD', None),
            'irmsd': result.get('iRMSD', None),
            'fnat': result.get('fnat', None),
            'fnonnat': result.get('fnonnat', None),
            'f1_score': result.get('F1', None),
            'nat_correct': result.get('nat_correct', None),
            'nat_total': result.get('nat_total', None),
            'nonnat_count': result.get('nonnat_count', None),
            'model_total': result.get('model_total', None),
            'clashes': result.get('clashes', None),
        }
        return dockq_result

    except SystemExit:
        return None
    except KeyboardInterrupt:
        raise
    except Exception as e:
        if not quiet:
            print(f"Error calculating DockQ for {protein_name}: {e}")
        return None


def _get_all_af3_prediction_paths(protein_dir: Path, name_for_file: str) -> List[str]:
    """
    收集 AF3 目录下所有可作为 DockQ 输入的结构文件（与 find_prediction_file 搜索范围一致，但返回全部）。
    含顶层 {name}_model.cif/pdb 与各 seed-* 下 {name}_*_model.cif/pdb。
    """
    paths: List[str] = []
    seen: set = set()

    def add(p: Path) -> None:
        if not p.is_file():
            return
        r = str(p.resolve())
        if r not in seen:
            seen.add(r)
            paths.append(r)

    for ext in (".cif", ".pdb"):
        fp = protein_dir / f"{name_for_file}_model{ext}"
        if fp.exists():
            add(fp)
    for seed_dir in sorted(protein_dir.glob("seed-*")):
        for pattern in (f"{name_for_file}_*_model.cif", f"{name_for_file}_*_model.pdb"):
            for f in sorted(seed_dir.glob(pattern)):
                add(f)
    return paths


def _get_all_chai1_prediction_paths(protein_dir: Path) -> List[str]:
    """Chai-1：目录下所有 .cif/.pdb（排除文件名含 score），与 find_prediction_file 范围一致。"""
    paths: List[str] = []
    seen: set = set()
    for pattern in ("*.cif", "*.pdb"):
        for f in sorted(protein_dir.glob(pattern)):
            if "score" in f.name.lower():
                continue
            r = str(f.resolve())
            if r not in seen:
                seen.add(r)
                paths.append(r)
    return paths


def _get_all_openfold3_prediction_paths(protein_dir: Path) -> List[str]:
    """OpenFold3：各 complex 子目录下 seed_* 中的 .cif/.pdb，与 find_prediction_file 范围一致。"""
    paths: List[str] = []
    seen: set = set()
    for subdir in protein_dir.iterdir():
        if not subdir.is_dir():
            continue
        seed_dirs = sorted(subdir.glob("seed_*"))
        if not seed_dirs and subdir.name.startswith("seed_"):
            seed_dirs = [subdir]
        for seed_dir in seed_dirs:
            for pattern in ("*.cif", "*.pdb"):
                for f in sorted(seed_dir.glob(pattern)):
                    r = str(f.resolve())
                    if r not in seen:
                        seen.add(r)
                        paths.append(r)
    return paths


def _compute_best_dockq_across_paths(
    protein_name: str,
    protein_dir: Path,
    ground_truth_dir: str,
    model_type: str,
    paths: List[str],
    chain_id_1: Optional[str] = None,
    chain_id_2: Optional[str] = None,
    targets_df: Optional[pd.DataFrame] = None,
    is_protein_dna: bool = False,
    prediction_file_name: Optional[str] = None,
    quiet: bool = True,
    allowed_mismatches: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """对多个预测结构分别算 DockQ，取 dockq_score 最高的一条（与 Protenix / Boltz 多结构逻辑一致）。"""
    if not paths:
        return None
    best_result: Optional[Dict[str, Any]] = None
    best_score = -1.0
    for pred_path in paths:
        dockq_result = calculate_dockq_for_protein(
            protein_name=protein_name,
            protein_dir=protein_dir,
            ground_truth_dir=ground_truth_dir,
            model_type=model_type,
            chain_id_1=chain_id_1,
            chain_id_2=chain_id_2,
            targets_df=targets_df,
            is_protein_dna=is_protein_dna,
            prediction_file_name=prediction_file_name,
            prediction_file_path=pred_path,
            quiet=quiet,
            allowed_mismatches=allowed_mismatches,
        )
        if dockq_result:
            score = dockq_result.get("dockq_score")
            if score is not None and float(score) > best_score:
                best_score = float(score)
                best_result = dockq_result
    return best_result


def _run_one_dockq_task(item: Tuple[int, dict]) -> Tuple[int, Optional[Dict[str, Any]]]:
    """Worker: run one DockQ task (index, kwargs), return (index, result)."""
    idx, kwargs = item
    kwargs = dict(kwargs)
    if isinstance(kwargs.get("protein_dir"), str):
        kwargs["protein_dir"] = Path(kwargs["protein_dir"])
    if kwargs.pop("use_multi_dockq", False):
        dockq_quiet = kwargs.pop("dockq_quiet", True)
        try:
            res = _compute_best_dockq_from_multiple_boltz(
                protein_name=kwargs["protein_name"],
                protein_dir=kwargs["protein_dir"],
                protein_name_for_file=kwargs["protein_name_for_file"],
                ground_truth_dir=kwargs["ground_truth_dir"],
                model_type=kwargs["model_type"],
                chain_id_1=kwargs.get("chain_id_1"),
                chain_id_2=kwargs.get("chain_id_2"),
                is_protein_dna=kwargs.get("is_protein_dna", False),
                quiet=dockq_quiet,
                targets_df=kwargs.get("targets_df"),
                allowed_mismatches=kwargs.get("allowed_mismatches"),
            )
        except SystemExit:
            res = None
        except KeyboardInterrupt:
            raise
        except Exception:
            res = None
    elif kwargs.pop("use_multi_dockq_protenix", False):
        dockq_quiet = kwargs.pop("dockq_quiet", True)
        try:
            res = _compute_best_dockq_from_multiple_protenix(
                protein_name=kwargs["protein_name"],
                protein_dir=kwargs["protein_dir"],
                ground_truth_dir=kwargs["ground_truth_dir"],
                chain_id_1=kwargs["chain_id_1"],
                chain_id_2=kwargs["chain_id_2"],
                is_protein_dna=kwargs.get("is_protein_dna", False),
                quiet=dockq_quiet,
                allowed_mismatches=kwargs.get("allowed_mismatches"),
            )
        except SystemExit:
            res = None
        except KeyboardInterrupt:
            raise
        except Exception:
            res = None
    elif kwargs.pop("use_multi_dockq_paths", False):
        dockq_quiet = kwargs.pop("dockq_quiet", True)
        model_type = kwargs["model_type"]
        protein_dir = kwargs["protein_dir"]
        protein_name = kwargs["protein_name"]
        name_ff = kwargs.get("prediction_file_name")
        if model_type == "af3":
            plist = _get_all_af3_prediction_paths(
                protein_dir, name_ff if name_ff is not None else protein_name
            )
        elif model_type == "chai1":
            plist = _get_all_chai1_prediction_paths(protein_dir)
        elif model_type == "openfold3":
            plist = _get_all_openfold3_prediction_paths(protein_dir)
        else:
            plist = []
        try:
            if not plist:
                kw2 = dict(kwargs)
                kw2["quiet"] = dockq_quiet
                res = calculate_dockq_for_protein(**kw2)
            else:
                res = _compute_best_dockq_across_paths(
                    protein_name=protein_name,
                    protein_dir=protein_dir,
                    ground_truth_dir=kwargs["ground_truth_dir"],
                    model_type=model_type,
                    paths=plist,
                    chain_id_1=kwargs.get("chain_id_1"),
                    chain_id_2=kwargs.get("chain_id_2"),
                    targets_df=kwargs.get("targets_df"),
                    is_protein_dna=kwargs.get("is_protein_dna", False),
                    prediction_file_name=kwargs.get("prediction_file_name"),
                    quiet=dockq_quiet,
                    allowed_mismatches=kwargs.get("allowed_mismatches"),
                )
        except SystemExit:
            res = None
        except KeyboardInterrupt:
            raise
        except Exception:
            res = None
    else:
        kwargs["quiet"] = True
        try:
            res = calculate_dockq_for_protein(**kwargs)
        except SystemExit:
            res = None
        except KeyboardInterrupt:
            raise
        except Exception:
            res = None
    return (idx, res)


def _dockq_process_worker_init() -> None:
    """多进程池子进程启动时调用：每个进程内数值库单线程，避免 N 进程 × M OpenMP 线程抢核。"""
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[key] = "1"


def run_dockq_tasks_parallel(
    tasks: List[Tuple[int, dict]],
    n_workers: int = 4,
    parallel_mode: Optional[str] = None,
) -> List[Tuple[int, Optional[Dict[str, Any]]]]:
    """
    并行执行 DockQ 任务（默认多进程以绕过 GIL，提高 CPU 利用率），带进度条。
    parallel_mode: \"process\"（默认）| \"thread\"；也可用环境变量 AF3SPEED_DOCKQ_PARALLEL。
    返回 [(result_index, dockq_result), ...]。
    """
    if not tasks or not DOCKQ_AVAILABLE:
        return []
    mode = (parallel_mode or os.environ.get("AF3SPEED_DOCKQ_PARALLEL", "process")).strip().lower()
    if mode not in ("process", "thread"):
        mode = "process"
    results_by_idx: Dict[int, Optional[Dict[str, Any]]] = {}
    n_workers = max(1, min(n_workers, len(tasks)))
    use_processes = mode == "process" and n_workers > 1
    label = f"{n_workers} procs" if use_processes else f"{n_workers} threads"
    Executor = ProcessPoolExecutor if use_processes else ThreadPoolExecutor
    init_kw: Dict[str, Any] = {"max_workers": n_workers}
    if use_processes:
        init_kw["initializer"] = _dockq_process_worker_init
    with Executor(**init_kw) as executor:
        futures = {executor.submit(_run_one_dockq_task, t): t[0] for t in tasks}
        with tqdm(
            total=len(tasks),
            desc=f"DockQ ({label})",
            unit="task",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        ) as pbar:
            for fut in as_completed(futures):
                try:
                    idx, res = fut.result()
                except Exception:
                    idx = futures[fut]
                    results_by_idx[idx] = None
                else:
                    results_by_idx[idx] = res
                pbar.update(1)
    return [(i, results_by_idx[i]) for i in sorted(results_by_idx)]


def calculate_dockq_for_protein_dna(
    protein_name: str,
    protein_dir: Path,
    ground_truth_dir: str,
    model_type: str = "af3",
    chain_id_1: Optional[str] = None,
    chain_id_2: Optional[str] = None,
    targets_df: Optional[pd.DataFrame] = None
) -> Optional[Dict[str, Any]]:
    """
    为protein-dna复合物计算DockQ分数（专用函数）

    这是calculate_dockq_for_protein的便捷包装函数，专门用于protein-dna复合物。
    它会自动设置small_molecule=True。

    Args:
        protein_name: 蛋白质名称
        protein_dir: 蛋白质目录路径
        ground_truth_dir: ground truth目录路径
        model_type: 模型类型
        chain_id_1: 第一个链ID（如果为None，将从protein_name或targets_df中获取）
        chain_id_2: 第二个链ID（如果为None，将从protein_name或targets_df中获取）
        targets_df: targets CSV的DataFrame，用于查找链ID信息

    Returns:
        DockQ结果字典，如果计算失败则返回None
    """
    return calculate_dockq_for_protein(
        protein_name=protein_name,
        protein_dir=protein_dir,
        ground_truth_dir=ground_truth_dir,
        model_type=model_type,
        chain_id_1=chain_id_1,
        chain_id_2=chain_id_2,
        targets_df=targets_df,
        is_protein_dna=True
    )


def average_results(results_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    对多个结果字典取平均值

    Args:
        results_list: 结果字典列表

    Returns:
        平均后的结果字典
    """
    if not results_list:
        return {}

    if len(results_list) == 1:
        return results_list[0]

    # 获取所有键
    all_keys = set()
    for result in results_list:
        all_keys.update(result.keys())

    averaged = {}

    for key in all_keys:
        values = [result.get(key) for result in results_list if key in result]

        if not values:
            continue

        # 检查第一个值是否为数值类型
        first_val = values[0]
        if isinstance(first_val, (int, float, np.number)) and not isinstance(first_val, bool):
            # 数值类型，取平均值
            try:
                averaged[key] = np.mean([float(v) for v in values if v is not None])
            except (ValueError, TypeError):
                # 如果无法转换为数值，使用第一个值
                averaged[key] = first_val
        elif isinstance(first_val, bool):
            # 布尔值，使用第一个值
            averaged[key] = first_val
        else:
            # 非数值类型，使用第一个值
            averaged[key] = first_val

    return averaged


def load_af3_results(
    output_dir: str,
    output_csv: Optional[str] = None,
    calculate_dockq: bool = False,
    ground_truth_dir: Optional[str] = None,
    targets_csv: Optional[str] = None,
    is_protein_dna: bool = False,
    allowed_mismatches: Optional[int] = None,
    dockq_workers: Optional[int] = None,
    dockq_quiet: bool = True,
) -> pd.DataFrame:
    """
    加载AF3模型的结果

    Args:
        output_dir: 结果文件夹路径，例如 'outputs/protein-protein/af3/output'
        output_csv: 输出CSV文件路径，如果为None则不保存
        calculate_dockq: 是否计算DockQ分数
        ground_truth_dir: ground truth目录路径，如果为None则使用默认路径
        targets_csv: targets CSV文件路径，用于获取链ID信息
        is_protein_dna: 是否为protein-dna复合物
        dockq_workers: DockQ 并行线程数（>=2 时多线程跨样本）
        dockq_quiet: DockQ 是否静默（默认 True，批量跑不刷屏）

    Returns:
        DataFrame包含所有结果

    多 seed / 多 model 结构时，DockQ 在全部候选结构上计算并取最高分（confidence 行仍来自 summary JSON，与 Protenix 一致）。
    """
    results = []
    dockq_tasks: List[Tuple[int, dict]] = []
    output_path = Path(output_dir)

    # 加载targets CSV（如果提供）
    targets_df = None
    if targets_csv and Path(targets_csv).exists():
        try:
            targets_df = pd.read_csv(targets_csv)
        except Exception as e:
            print(f"Warning: Could not load targets CSV: {e}")

    # 设置默认ground_truth_dir（工具在 main/util 下，data 在 main 下）
    if ground_truth_dir is None:
        main_dir = Path(__file__).parent.parent
        ground_truth_dir = str(main_dir / 'data' / 'ground_truth_20250520')

    protein_dirs = sorted([d for d in output_path.iterdir() if d.is_dir()])
    dir_iter = protein_dirs
    if protein_dirs:
        dir_iter = tqdm(
            protein_dirs,
            desc="AF3 results",
            unit="dir",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        )
    for protein_dir in dir_iter:
        protein_name = protein_dir.name

        # 查找summary_confidences.json文件
        summary_file = protein_dir / f"{protein_name}_summary_confidences.json"

        if summary_file.exists():
            try:
                with open(summary_file, 'r') as f:
                    data = json.load(f)

                # 展开嵌套结构
                flattened = flatten_dict(data)

                # 添加蛋白质名称作为第一列
                result = {'protein_name': protein_name, **flattened}
                _merge_af3_ranking_scores_csv(protein_dir, protein_name, result)
                chain_pairs = get_chain_pairs_from_targets(protein_name, targets_df)
                if chain_pairs:
                    for display_name, c1, c2 in chain_pairs:
                        row = {**result, 'protein_name': display_name}
                        if calculate_dockq:
                            if dockq_workers and dockq_workers > 1:
                                pass
                            else:
                                plist = _get_all_af3_prediction_paths(protein_dir, protein_name)
                                if not plist:
                                    dockq_result = calculate_dockq_for_protein(
                                        protein_name=display_name,
                                        protein_dir=protein_dir,
                                        ground_truth_dir=ground_truth_dir,
                                        model_type="af3",
                                        chain_id_1=c1,
                                        chain_id_2=c2,
                                        targets_df=None,
                                        is_protein_dna=is_protein_dna,
                                        prediction_file_name=protein_name,
                                        allowed_mismatches=allowed_mismatches,
                                        quiet=dockq_quiet,
                                    )
                                else:
                                    dockq_result = _compute_best_dockq_across_paths(
                                        protein_name=display_name,
                                        protein_dir=protein_dir,
                                        ground_truth_dir=ground_truth_dir,
                                        model_type="af3",
                                        paths=plist,
                                        chain_id_1=c1,
                                        chain_id_2=c2,
                                        targets_df=None,
                                        is_protein_dna=is_protein_dna,
                                        prediction_file_name=protein_name,
                                        quiet=dockq_quiet,
                                        allowed_mismatches=allowed_mismatches,
                                    )
                                if dockq_result:
                                    row.update(dockq_result)
                        results.append(row)
                        if calculate_dockq and dockq_workers and dockq_workers > 1:
                            dockq_tasks.append((len(results) - 1, {
                                "use_multi_dockq_paths": True,
                                "protein_name": display_name,
                                "protein_dir": protein_dir,
                                "ground_truth_dir": ground_truth_dir,
                                "model_type": "af3",
                                "chain_id_1": c1,
                                "chain_id_2": c2,
                                "targets_df": None,
                                "is_protein_dna": is_protein_dna,
                                "prediction_file_name": protein_name,
                                "allowed_mismatches": allowed_mismatches,
                                "dockq_quiet": dockq_quiet,
                            }))
                else:
                    if calculate_dockq:
                        if dockq_workers and dockq_workers > 1:
                            pass
                        else:
                            plist = _get_all_af3_prediction_paths(protein_dir, protein_name)
                            if not plist:
                                dockq_result = calculate_dockq_for_protein(
                                    protein_name=protein_name,
                                    protein_dir=protein_dir,
                                    ground_truth_dir=ground_truth_dir,
                                    model_type="af3",
                                    targets_df=targets_df,
                                    is_protein_dna=is_protein_dna,
                                    allowed_mismatches=allowed_mismatches,
                                    quiet=dockq_quiet,
                                )
                            else:
                                dockq_result = _compute_best_dockq_across_paths(
                                    protein_name=protein_name,
                                    protein_dir=protein_dir,
                                    ground_truth_dir=ground_truth_dir,
                                    model_type="af3",
                                    paths=plist,
                                    chain_id_1=None,
                                    chain_id_2=None,
                                    targets_df=targets_df,
                                    is_protein_dna=is_protein_dna,
                                    prediction_file_name=None,
                                    quiet=dockq_quiet,
                                    allowed_mismatches=allowed_mismatches,
                                )
                            if dockq_result:
                                result.update(dockq_result)
                    results.append(result)
                    if calculate_dockq and dockq_workers and dockq_workers > 1:
                        dockq_tasks.append((len(results) - 1, {
                            "use_multi_dockq_paths": True,
                            "protein_name": protein_name,
                            "protein_dir": protein_dir,
                            "ground_truth_dir": ground_truth_dir,
                            "model_type": "af3",
                            "chain_id_1": None,
                            "chain_id_2": None,
                            "targets_df": targets_df,
                            "is_protein_dna": is_protein_dna,
                            "allowed_mismatches": allowed_mismatches,
                            "dockq_quiet": dockq_quiet,
                        }))
            except Exception as e:
                print(f"Error loading {summary_file}: {e}")
                continue

    if dockq_tasks and dockq_workers and dockq_workers > 1:
        outcomes = run_dockq_tasks_parallel(dockq_tasks, dockq_workers)
        for idx, res in outcomes:
            if res and idx < len(results):
                results[idx].update(res)

    if not results:
        print(f"No results found in {output_dir}")
        return pd.DataFrame()

    df = pd.DataFrame(results)

    if calculate_dockq:
        # 对无法计算 DockQ 的样本，统一将空值落为 0.0，避免 CSV 中出现空字段。
        if 'dockq_score' not in df.columns:
            df['dockq_score'] = 0.0
        else:
            df['dockq_score'] = pd.to_numeric(df['dockq_score'], errors='coerce').fillna(0.0)

    # 重新排列列，确保protein_name在第一列
    cols = ['protein_name'] + [c for c in df.columns if c != 'protein_name']
    df = df[cols]

    if output_csv:
        df.to_csv(output_csv, index=False)
        _load_info_print(f"Results saved to {output_csv}")

    return df


def _load_boltz_aligned_to_targets(
    output_path: Path,
    targets_df: pd.DataFrame,
    ground_truth_dir: str,
    model_name: str,
    calculate_dockq: bool,
    is_protein_dna: bool,
    dockq_workers: Optional[int],
    dockq_quiet: bool,
    allowed_mismatches: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """以 targets 为基准加载 Boltz，输出与 targets 一致；多结构 DockQ 取最高；dockq_workers>1 时跨 target 多线程。"""
    results = []
    dockq_tasks: List[Tuple[int, dict]] = []
    BOLTZ_PREFIX = "boltz_results_"

    row_iter = targets_df.iterrows()
    if not targets_df.empty:
        row_iter = tqdm(
            row_iter,
            total=len(targets_df),
            desc=f"Boltz/{model_name} load",
            unit="target",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        )
    for _, row in row_iter:
        pdb_id = row['pdb_id']
        c1 = str(row.get('interface_chain_id_1', '')).strip()
        c2 = str(row.get('interface_chain_id_2', '')).strip()
        if pd.isna(row.get('interface_chain_id_1')) or pd.isna(row.get('interface_chain_id_2')):
            continue
        display_name = f"{pdb_id}_{c1}_{c2}"
        pdb_base = str(pdb_id).replace('-assembly1', '').strip()
        protein_dir = _find_boltz_dir_for_target(output_path, pdb_base, c1, c2)
        if protein_dir is None:
            results.append({'protein_name': display_name})
            continue

        if protein_dir.name.startswith(BOLTZ_PREFIX):
            protein_name = protein_dir.name[len(BOLTZ_PREFIX):]
            boltz_results_dir = protein_dir
            confidence_files = sorted(boltz_results_dir.glob(f"predictions/{protein_name}/confidence_{protein_name}_model_*.json"))
        else:
            protein_name = protein_dir.name
            boltz_results_dir = protein_dir / f"boltz_results_{protein_name}"
            confidence_files = sorted(boltz_results_dir.glob(f"predictions/{protein_name}/confidence_{protein_name}_model_*.json"))
            if not confidence_files:
                confidence_files = sorted(protein_dir.glob(f"confidence_{protein_name}_model_*.json"))

        if not confidence_files:
            results.append({'protein_name': display_name})
            continue

        protein_results = []
        for confidence_file in confidence_files:
            try:
                with open(confidence_file, 'r') as f:
                    data = json.load(f)
                result_dict = _json_tree_flat_numeric(data)
                protein_results.append(result_dict)
            except Exception:
                continue
        if not protein_results:
            results.append({'protein_name': display_name})
            continue

        averaged = average_results(protein_results)
        _apply_ppi_chain_metric_aliases(averaged)
        out_row = {'protein_name': display_name, **averaged}
        results.append(out_row)
        row_idx = len(results) - 1
        if calculate_dockq:
            if dockq_workers and dockq_workers > 1:
                dockq_tasks.append((row_idx, {
                    "use_multi_dockq": True,
                    "protein_name": display_name,
                    "protein_dir": protein_dir,
                    "protein_name_for_file": protein_name,
                    "ground_truth_dir": ground_truth_dir,
                    "model_type": model_name,
                    "chain_id_1": c1,
                    "chain_id_2": c2,
                    "is_protein_dna": is_protein_dna,
                    "dockq_quiet": dockq_quiet,
                    "allowed_mismatches": allowed_mismatches,
                }))
            else:
                dockq_result = _compute_best_dockq_from_multiple_boltz(
                    protein_name=display_name,
                    protein_dir=protein_dir,
                    protein_name_for_file=protein_name,
                    ground_truth_dir=ground_truth_dir,
                    model_type=model_name,
                    chain_id_1=c1,
                    chain_id_2=c2,
                    is_protein_dna=is_protein_dna,
                    quiet=dockq_quiet,
                    allowed_mismatches=allowed_mismatches,
                )
                if dockq_result:
                    results[row_idx].update(dockq_result)
    if dockq_tasks and dockq_workers and dockq_workers > 1:
        outcomes = run_dockq_tasks_parallel(dockq_tasks, dockq_workers)
        for idx, res in outcomes:
            if res and idx < len(results):
                results[idx].update(res)
    return results


def load_boltz_results(
    output_dir: str,
    output_csv: Optional[str] = None,
    model_name: str = "boltz",
    calculate_dockq: bool = False,
    ground_truth_dir: Optional[str] = None,
    targets_csv: Optional[str] = None,
    is_protein_dna: bool = False,
    dockq_workers: Optional[int] = None,
    dockq_quiet: bool = True,
    align_to_targets: bool = True,
    allowed_mismatches: Optional[int] = None,
) -> pd.DataFrame:
    """
    加载Boltz/Boltz2模型的结果

    Args:
        output_dir: 结果文件夹路径
        output_csv: 输出CSV文件路径，如果为None则不保存
        model_name: 模型名称，用于区分boltz和boltz2
        calculate_dockq: 是否计算DockQ分数
        ground_truth_dir: ground truth目录路径，如果为None则使用默认路径
        targets_csv: targets CSV文件路径，用于获取链ID信息
        is_protein_dna: 是否为protein-dna复合物
        dockq_quiet: 为 True（默认）时不逐条打印 DockQ 路径/链信息，仅保留 tqdm 进度条

    Returns:
        DataFrame包含所有结果
    """
    results = []
    output_path = Path(output_dir)

    # 加载targets CSV（如果提供）
    targets_df = None
    if targets_csv and Path(targets_csv).exists():
        try:
            targets_df = pd.read_csv(targets_csv)
        except Exception as e:
            print(f"Warning: Could not load targets CSV: {e}")

    # 设置默认ground_truth_dir（工具在 main/util 下，data 在 main 下）
    if ground_truth_dir is None:
        main_dir = Path(__file__).parent.parent
        ground_truth_dir = str(main_dir / 'data' / 'ground_truth_20250520')

    # 若 align_to_targets 且提供了 targets，则以 targets 为基准（279 行），多结构选 iptm 最高计算 DockQ
    if align_to_targets and targets_df is not None and not targets_df.empty:
        results = _load_boltz_aligned_to_targets(
            output_path, targets_df, ground_truth_dir, model_name,
            calculate_dockq, is_protein_dna, dockq_workers, dockq_quiet,
            allowed_mismatches=allowed_mismatches,
        )
        if not results:
            print(f"No results found in {output_dir}")
            return pd.DataFrame()
        df = pd.DataFrame(results)
        cols = ['protein_name'] + [c for c in df.columns if c != 'protein_name']
        df = df[cols]
        if output_csv:
            df.to_csv(output_csv, index=False)
            _load_info_print(f"Results saved to {output_csv}")
        return df

    dockq_tasks: List[Tuple[int, dict]] = []
    BOLTZ_RESULTS_PREFIX = "boltz_results_"
    protein_dirs = sorted([d for d in output_path.iterdir() if d.is_dir()])
    dir_iter = protein_dirs
    if protein_dirs:
        dir_iter = tqdm(
            protein_dirs,
            desc=f"Boltz/{model_name} results",
            unit="dir",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        )
    for protein_dir in dir_iter:

        # 支持三种结构：
        # 1) output/<protein_name>/boltz_results_<protein_name>/predictions/...
        # 2) output/boltz_results_<protein_name>/predictions/...（当前实际结构）
        # 3) predictions/<protein_name>/confidence_*.json（boltz1 新结构：直接传入 predictions 路径）
        if protein_dir.name.startswith(BOLTZ_RESULTS_PREFIX):
            protein_name = protein_dir.name[len(BOLTZ_RESULTS_PREFIX):]
            boltz_results_dir = protein_dir
            confidence_files = sorted(boltz_results_dir.glob(f"predictions/{protein_name}/confidence_{protein_name}_model_*.json"))
        else:
            protein_name = protein_dir.name
            boltz_results_dir = protein_dir / f"boltz_results_{protein_name}"
            confidence_files = sorted(boltz_results_dir.glob(f"predictions/{protein_name}/confidence_{protein_name}_model_*.json"))
            if not confidence_files:
                # boltz1 新结构：confidence 文件直接在 protein_dir 下
                confidence_files = sorted(protein_dir.glob(f"confidence_{protein_name}_model_*.json"))

        if not confidence_files:
            continue

        if confidence_files:
            # 加载全部 confidence 标量与嵌套展平字段（与 AF3 flatten 一致）
            protein_results = []
            for confidence_file in confidence_files:
                try:
                    with open(confidence_file, 'r') as f:
                        data = json.load(f)
                    result_dict = _json_tree_flat_numeric(data)
                    result = {'protein_name': protein_name, **result_dict}
                    protein_results.append(result)
                except Exception as e:
                    print(f"Error loading {confidence_file}: {e}")
                    continue

            # 对多个结果取平均
            if protein_results:
                averaged_result = average_results(protein_results)
                _apply_ppi_chain_metric_aliases(averaged_result)
                # 若为 *_all_chains 且 targets 中有多条链对，则按链对展开多行，避免漏算 DockQ
                chain_pairs = get_chain_pairs_from_targets(protein_name, targets_df)
                if chain_pairs:
                    for display_name, c1, c2 in chain_pairs:
                        row = {**averaged_result, 'protein_name': display_name}
                        if calculate_dockq:
                            if dockq_workers and dockq_workers > 1:
                                pass  # 先 append 再记入 task
                            else:
                                dockq_result = _compute_best_dockq_from_multiple_boltz(
                                    protein_name=display_name,
                                    protein_dir=protein_dir,
                                    protein_name_for_file=protein_name,
                                    ground_truth_dir=ground_truth_dir,
                                    model_type=model_name,
                                    chain_id_1=c1,
                                    chain_id_2=c2,
                                    is_protein_dna=is_protein_dna,
                                    quiet=dockq_quiet,
                                    allowed_mismatches=allowed_mismatches,
                                )
                                if dockq_result:
                                    row.update(dockq_result)
                        results.append(row)
                        if calculate_dockq and dockq_workers and dockq_workers > 1:
                            dockq_tasks.append((len(results) - 1, {
                                "use_multi_dockq": True,
                                "protein_name": display_name,
                                "protein_dir": protein_dir,
                                "protein_name_for_file": protein_name,
                                "ground_truth_dir": ground_truth_dir,
                                "model_type": model_name,
                                "chain_id_1": c1,
                                "chain_id_2": c2,
                                "is_protein_dna": is_protein_dna,
                                "dockq_quiet": dockq_quiet,
                                "allowed_mismatches": allowed_mismatches,
                            }))
                else:
                    # 无 targets 或仅单链对：多结构分别计算 DockQ 取最高
                    if calculate_dockq:
                        if dockq_workers and dockq_workers > 1:
                            pass
                        else:
                            dockq_result = _compute_best_dockq_from_multiple_boltz(
                                protein_name=protein_name,
                                protein_dir=protein_dir,
                                protein_name_for_file=protein_name,
                                ground_truth_dir=ground_truth_dir,
                                model_type=model_name,
                                chain_id_1=None,
                                chain_id_2=None,
                                is_protein_dna=is_protein_dna,
                                quiet=dockq_quiet,
                                targets_df=targets_df,
                                allowed_mismatches=allowed_mismatches,
                            )
                            if dockq_result:
                                averaged_result.update(dockq_result)
                    results.append(averaged_result)
                    if calculate_dockq and dockq_workers and dockq_workers > 1:
                            dockq_tasks.append((len(results) - 1, {
                                "use_multi_dockq": True,
                                "protein_name": protein_name,
                                "protein_dir": protein_dir,
                                "protein_name_for_file": protein_name,
                                "ground_truth_dir": ground_truth_dir,
                                "model_type": model_name,
                                "chain_id_1": None,
                                "chain_id_2": None,
                                "is_protein_dna": is_protein_dna,
                                "dockq_quiet": dockq_quiet,
                                "targets_df": targets_df,
                                "allowed_mismatches": allowed_mismatches,
                            }))

    if dockq_tasks and dockq_workers and dockq_workers > 1:
        outcomes = run_dockq_tasks_parallel(dockq_tasks, dockq_workers)
        for idx, res in outcomes:
            if res and idx < len(results):
                results[idx].update(res)

    if not results:
        print(f"No results found in {output_dir}")
        return pd.DataFrame()

    df = pd.DataFrame(results)

    # 重新排列列，确保protein_name在第一列
    cols = ['protein_name'] + [c for c in df.columns if c != 'protein_name']
    df = df[cols]

    if output_csv:
        df.to_csv(output_csv, index=False)
        _load_info_print(f"Results saved to {output_csv}")

    return df


def load_boltz2_results(
    output_dir: str,
    output_csv: Optional[str] = None,
    calculate_dockq: bool = False,
    ground_truth_dir: Optional[str] = None,
    targets_csv: Optional[str] = None,
    is_protein_dna: bool = False,
    dockq_workers: Optional[int] = None,
    dockq_quiet: bool = True,
    align_to_targets: bool = True,
    allowed_mismatches: Optional[int] = None,
) -> pd.DataFrame:
    """
    加载Boltz2模型的结果（使用boltz函数）
    """
    return load_boltz_results(
        output_dir,
        output_csv,
        model_name="boltz2",
        calculate_dockq=calculate_dockq,
        ground_truth_dir=ground_truth_dir,
        targets_csv=targets_csv,
        is_protein_dna=is_protein_dna,
        dockq_workers=dockq_workers,
        dockq_quiet=dockq_quiet,
        align_to_targets=align_to_targets,
        allowed_mismatches=allowed_mismatches,
    )


def _protenix_dir_for_target(pdb_id: str, c1: str, c2: str) -> str:
    """将 target 的 pdb_id, c1, c2 转为 protenix 目录名，如 8zmm-assembly1,A,B -> 8zmm_A_B"""
    base = str(pdb_id).replace('-assembly1', '').strip()
    return f"{base}_{c1}_{c2}"


def _find_boltz_dir_for_target(output_path: Path, pdb_base: str, c1: str, c2: str) -> Optional[Path]:
    """
    查找与 target 匹配的 Boltz 目录。
    支持 boltz_results_xxx、xxx_all_chains 等命名。
    """
    pdb_lower = pdb_base.lower()
    BOLTZ_PREFIX = "boltz_results_"
    # 精确匹配 xxx_A_B_all_chains 或 boltz_results_xxx_A_B_all_chains
    for suffix in [f"{pdb_base}_{c1}_{c2}_all_chains", f"{pdb_base}_{c1}_{c2}"]:
        for prefix in ["", BOLTZ_PREFIX]:
            d = output_path / f"{prefix}{suffix}"
            if d.exists() and d.is_dir():
                return d
    # 模糊匹配：如 8zmw_A_B_C_all_chains 包含 A,B
    for d in output_path.iterdir():
        if not d.is_dir():
            continue
        name = d.name
        if name.startswith(BOLTZ_PREFIX):
            name = name[len(BOLTZ_PREFIX):]
        if not name.endswith("_all_chains"):
            continue
        parts = name[:-len("_all_chains")].split("_")
        if not parts or parts[0].lower() != pdb_lower:
            continue
        chains = parts[1:]
        if c1 in chains and c2 in chains:
            return d
    return None


def _get_all_boltz_cif_paths(protein_dir: Path, protein_name: str) -> List[str]:
    """
    获取所有 Boltz 结构的 CIF 路径（model_0, model_1, ...）。
    """
    BOLTZ_PREFIX = "boltz_results_"
    if protein_dir.name.startswith(BOLTZ_PREFIX):
        boltz_results_dir = protein_dir
        conf_dir = boltz_results_dir / "predictions" / protein_name
    else:
        boltz_results_dir = protein_dir / f"boltz_results_{protein_name}"
        conf_dir = boltz_results_dir / "predictions" / protein_name if boltz_results_dir.exists() else protein_dir
    confidence_files = sorted(conf_dir.glob(f"confidence_{protein_name}_model_*.json")) if conf_dir.exists() else []
    if not confidence_files:
        confidence_files = sorted(protein_dir.glob(f"confidence_{protein_name}_model_*.json"))
    cif_paths = []
    for cf in confidence_files:
        try:
            stem = cf.stem
            if stem.startswith("confidence_") and "_model_" in stem:
                model_part = stem.split("_model_")[-1]
                cif_path = cf.parent / f"{protein_name}_model_{model_part}.cif"
                if cif_path.exists():
                    cif_paths.append(str(cif_path))
        except Exception:
            continue
    return cif_paths


def _select_best_boltz_by_iptm(protein_dir: Path, protein_name: str) -> Optional[str]:
    """
    在多个 Boltz 结构中选取 iptm 最高的，返回对应 CIF 路径。
    """
    BOLTZ_PREFIX = "boltz_results_"
    if protein_dir.name.startswith(BOLTZ_PREFIX):
        boltz_results_dir = protein_dir
        conf_dir = boltz_results_dir / "predictions" / protein_name
    else:
        boltz_results_dir = protein_dir / f"boltz_results_{protein_name}"
        conf_dir = boltz_results_dir / "predictions" / protein_name if boltz_results_dir.exists() else protein_dir
    confidence_files = list(conf_dir.glob(f"confidence_{protein_name}_model_*.json")) if conf_dir.exists() else []
    if not confidence_files:
        confidence_files = list(protein_dir.glob(f"confidence_{protein_name}_model_*.json"))
    if not confidence_files:
        return None
    best_iptm = -1.0
    best_cif: Optional[str] = None
    for cf in confidence_files:
        try:
            with open(cf, 'r') as f:
                data = json.load(f)
            iptm = data.get("iptm")
            if iptm is None:
                continue
            iptm = float(iptm)
            if iptm > best_iptm:
                best_iptm = iptm
                stem = cf.stem
                if stem.startswith("confidence_") and "_model_" in stem:
                    model_part = stem.split("_model_")[-1]
                    cif_path = cf.parent / f"{protein_name}_model_{model_part}.cif"
                    if cif_path.exists():
                        best_cif = str(cif_path)
        except Exception:
            continue
    return best_cif


def _compute_best_dockq_from_multiple_boltz(
    protein_name: str,
    protein_dir: Path,
    protein_name_for_file: str,
    ground_truth_dir: str,
    model_type: str,
    chain_id_1: Optional[str],
    chain_id_2: Optional[str],
    is_protein_dna: bool,
    quiet: bool,
    targets_df: Optional[pd.DataFrame] = None,
    allowed_mismatches: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """
    对多个 Boltz 结构分别计算 DockQ，返回 DockQ 最高的结果。
    """
    cif_paths = _get_all_boltz_cif_paths(protein_dir, protein_name_for_file)
    if not cif_paths:
        return None
    best_result: Optional[Dict[str, Any]] = None
    best_score = -1.0
    for cif_path in cif_paths:
        dockq_result = calculate_dockq_for_protein(
            protein_name=protein_name,
            protein_dir=protein_dir,
            ground_truth_dir=ground_truth_dir,
            model_type=model_type,
            chain_id_1=chain_id_1,
            chain_id_2=chain_id_2,
            targets_df=targets_df,
            is_protein_dna=is_protein_dna,
            prediction_file_name=protein_name_for_file,
            prediction_file_path=cif_path,
            quiet=quiet,
            allowed_mismatches=allowed_mismatches,
        )
        if dockq_result:
            score = dockq_result.get("dockq_score")
            if score is not None and float(score) > best_score:
                best_score = float(score)
                best_result = dockq_result
    return best_result


def _get_all_protenix_prediction_paths(protein_dir: Path) -> List[str]:
    """
    收集 Protenix 目录下所有预测结构文件（所有 seed 下 predictions/ 及其子目录中的 .cif / .pdb），
    用于对每个结构算 DockQ 后取最高分。与 find_prediction_file 的查找范围一致。
    排除已后处理的 *_postprocessed.cif，避免重复后处理。
    """
    out: List[str] = []
    seed_dirs = sorted(protein_dir.glob("seed_*"))
    for seed_dir in seed_dirs:
        for pattern in ["predictions/**/*.cif", "predictions/**/*.pdb"]:
            for f in sorted(seed_dir.glob(pattern)):
                if not f.is_file():
                    continue
                # 排除 *_postprocessed.cif，避免重复后处理
                if f.stem.endswith("_postprocessed"):
                    continue
                out.append(str(f))
    return out


# -------- DockQ 计算流程简要说明（Protenix / 通用）--------
# 1) Protenix：_get_all_protenix_prediction_paths 收集 seed_*/predictions/**/*.cif(.pdb)，
#    对每个 CIF 用 postprocess_protenix_cif 补全 _entity.type 后调用 FoldBench dockq；
#    native 路径为 ground_truth_dir/{pdb_id}.cif（支持 .pdb 及去掉 -assembly1 的变体）；
#    多种子/多样本取 DockQ 最高的一条。默认 allowed_mismatches=4，失败或得分<0.01 时自动重试 10。
# 2) 提高 DockQ 结果建议：确保 --ground-truth-dir 指向含 {pdb_id}.cif 的目录；安装 biotite 以启用
#    Protenix CIF 后处理；序列错配较多时可传 --allowed-mismatches 10。
# 3) AF3 / Chai-1 / OpenFold3：收集目录下全部预测结构路径，对每个结构算 DockQ 后取 dockq_score 最高者
#    （与 Protenix、Boltz 多模型一致）；走 calculate_dockq_for_protein + find_ground_truth_file。


def _resolve_native_for_protenix(ground_truth_dir: str, pdb_id: str) -> Optional[str]:
    """解析 native 路径，与 DockQ._resolve_native_path 一致。"""
    for pid in (pdb_id, pdb_id.replace("-assembly1", "").strip("-")):
        if not pid:
            continue
        for ext in (".cif", ".pdb"):
            p = os.path.join(ground_truth_dir, f"{pid}{ext}")
            if os.path.exists(p):
                return p
    return None


def _compute_best_dockq_from_multiple_protenix(
    protein_name: str,
    protein_dir: Path,
    ground_truth_dir: str,
    chain_id_1: str,
    chain_id_2: str,
    is_protein_dna: bool,
    quiet: bool,
    allowed_mismatches: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """
    对 Protenix 目录下所有预测结构分别计算 DockQ，返回 DockQ 最高的结果。
    protein-protein：优先使用 OpenStructure（与 FoldBench 官方一致）；不可用时回退到 DockQv2。
    protein-dna/rna：使用 DockQv2。
    未指定 allowed_mismatches 时，会在失败或得分极低时用 10 重试一次。
    """
    paths = _get_all_protenix_prediction_paths(protein_dir)
    if not paths:
        return None
    # FoldBench 约定：pdb_id 带 -assembly1，native 为 ground_truth_dir/{pdb_id}.cif
    parts = protein_name.split("_")
    if len(parts) >= 3:
        pdb_id_assembly = "_".join(parts[: len(parts) - 2])
    else:
        pdb_id_assembly = protein_name
    native_path = _resolve_native_for_protenix(ground_truth_dir, pdb_id_assembly)
    if not native_path:
        return None
    best_result: Optional[Dict[str, Any]] = None
    best_score = -1.0
    am_primary = 4 if allowed_mismatches is None else allowed_mismatches
    am_fallback = None if allowed_mismatches is not None else 10
    use_ost = not is_protein_dna and _ost_available()

    path_iter = paths
    if len(paths) > 1:
        path_iter = tqdm(
            paths,
            desc="DockQ structures",
            unit="file",
            leave=False,
        )
    for pred_path in path_iter:
        raw_path = pred_path
        candidate_paths: List[str] = [raw_path]
        if pred_path.endswith(".cif"):
            pp_path = postprocess_protenix_cif(pred_path)
            # postprocess 失败时回退到 raw；postprocess 成功但 DockQ 失败也会在后续逻辑回退到 raw
            if pp_path is not None:
                candidate_paths = [pp_path, raw_path]

        # 尝试 postprocessed（优先）-> raw（兜底）
        for use_path in candidate_paths:
            dockq_result: Optional[Dict[str, Any]] = None
            if use_ost:
                dockq_result = _dockq_via_ost(
                    model_path=use_path,
                    native_path=native_path,
                    chain_id_1=chain_id_1,
                    chain_id_2=chain_id_2,
                )
            if dockq_result is None and DOCKQ_AVAILABLE and calculate_dockq_foldbench_style is not None:
                dockq_result = calculate_dockq_foldbench_style(
                    model_path=use_path,
                    ground_truth_dir=ground_truth_dir,
                    pdb_id=pdb_id_assembly,
                    interface_chain_1=chain_id_1,
                    interface_chain_2=chain_id_2,
                    small_molecule=is_protein_dna,
                    allowed_mismatches=am_primary,
                )
            # 未显式指定时：若失败或得分极低，用 allowed_mismatches=10 再试一次（序列少量错配的边界情况）
            if am_fallback is not None and (
                dockq_result is None
                or (dockq_result.get("dockq_score") is not None and float(dockq_result.get("dockq_score", 0)) < 0.01)
            ):
                fallback_result = calculate_dockq_foldbench_style(
                    model_path=use_path,
                    ground_truth_dir=ground_truth_dir,
                    pdb_id=pdb_id_assembly,
                    interface_chain_1=chain_id_1,
                    interface_chain_2=chain_id_2,
                    small_molecule=is_protein_dna,
                    allowed_mismatches=am_fallback,
                )
                if fallback_result and (
                    dockq_result is None
                    or (fallback_result.get("dockq_score") or 0) > (dockq_result.get("dockq_score") or 0)
                ):
                    dockq_result = fallback_result
            # 若使用 DockQv2 且 nat_correct=0、model_total=0，用 no_align 重试（OST 结果无此字段，跳过）
            if (
                dockq_result
                and not use_ost
                and (dockq_result.get("nat_correct") or 0) == 0
                and (dockq_result.get("model_total") or 0) == 0
            ):
                no_align_result = calculate_dockq_foldbench_style(
                    model_path=use_path,
                    ground_truth_dir=ground_truth_dir,
                    pdb_id=pdb_id_assembly,
                    interface_chain_1=chain_id_1,
                    interface_chain_2=chain_id_2,
                    small_molecule=is_protein_dna,
                    allowed_mismatches=am_primary,
                    no_align=True,
                )
                if no_align_result and (
                    (no_align_result.get("nat_correct") or 0) > 0
                    or (no_align_result.get("model_total") or 0) > 0
                ):
                    if (no_align_result.get("dockq_score") or 0) > (dockq_result.get("dockq_score") or 0):
                        dockq_result = no_align_result

            if dockq_result:
                score = dockq_result.get("dockq_score")
                if score is not None and float(score) > best_score:
                    best_score = float(score)
                    best_result = dockq_result
                # 当前 pred_path 已经成功计算到 dockq，后续 raw/postprocess 不需要再算
                break
    return best_result


def _find_protenix_dir_for_target(output_path: Path, pdb_base: str, c1: str, c2: str) -> Optional[Path]:
    """
    查找与 target 匹配的 protenix 目录。
    优先精确匹配 8zmw_A_B；若无则查找包含 c1,c2 的目录如 8zmw_A_B_C。
    """
    exact = output_path / _protenix_dir_for_target(f"{pdb_base}-assembly1", c1, c2)
    if exact.exists() and exact.is_dir():
        return exact
    pdb_lower = pdb_base.lower()
    for d in output_path.iterdir():
        if not d.is_dir():
            continue
        parts = d.name.split('_')
        if not parts or parts[0].lower() != pdb_lower:
            continue
        chains = parts[1:]
        if c1 in chains and c2 in chains:
            return d
    # Fallback: protenix1 跑出来的目录可能只有 pdb_base（例如 `8osw`），
    # 而不会在目录名里体现 `_A_B`。这种情况下仍然可以用 target 里的
    # chain_id_1/chain_id_2 去对 cif 做 DockQ 计算。
    unlabeled = [d for d in output_path.iterdir() if d.is_dir() and d.name.lower() == pdb_lower]
    if len(unlabeled) == 1:
        return unlabeled[0]
    return None


def _load_protenix_aligned_to_targets(
    output_path: Path,
    targets_df: pd.DataFrame,
    ground_truth_dir: str,
    calculate_dockq: bool,
    is_protein_dna: bool,
    dockq_workers: Optional[int],
    dockq_quiet: bool,
    allowed_mismatches: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """以 targets 为基准加载 protenix，输出 279 行，缺失处填 NaN。"""
    results = []
    dockq_tasks: List[Tuple[int, dict]] = []
    row_iter = targets_df.iterrows()
    if not targets_df.empty:
        row_iter = tqdm(
            row_iter,
            total=len(targets_df),
            desc="Protenix targets",
            unit="target",
        )
    for _, row in row_iter:
        pdb_id = row['pdb_id']
        c1 = str(row.get('interface_chain_id_1', '')).strip()
        c2 = str(row.get('interface_chain_id_2', '')).strip()
        if pd.isna(row.get('interface_chain_id_1')) or pd.isna(row.get('interface_chain_id_2')):
            continue
        display_name = f"{pdb_id}_{c1}_{c2}"
        pdb_base = str(pdb_id).replace('-assembly1', '').strip()
        protein_dir = _find_protenix_dir_for_target(output_path, pdb_base, c1, c2)
        if protein_dir is None:
            results.append({'protein_name': display_name})
            continue
        seed_dirs = sorted(protein_dir.glob("seed_*"))
        if not seed_dirs:
            results.append({'protein_name': display_name})
            continue
        seed_dir = seed_dirs[0]
        protenix_dirname = protein_dir.name
        summary_files = sorted(seed_dir.glob(f"predictions/{protenix_dirname}_summary_confidence_sample_*.json"))
        if not summary_files:
            results.append({'protein_name': display_name})
            continue
        protein_results = []
        for summary_file in summary_files:
            try:
                with open(summary_file, 'r') as f:
                    data = json.load(f)
                result_dict = _json_tree_flat_numeric(data)
                protein_results.append(result_dict)
            except Exception:
                continue
        if not protein_results:
            results.append({'protein_name': display_name})
            continue
        averaged = average_results(protein_results)
        _apply_ppi_chain_metric_aliases(averaged)
        out_row = {'protein_name': display_name, **averaged}
        results.append(out_row)
        row_idx = len(results) - 1
        if calculate_dockq:
            # 与 Boltz 对齐逻辑一致：dockq_workers>1 时并行，否则每个 target 串行（极慢）
            if dockq_workers and dockq_workers > 1:
                dockq_tasks.append((row_idx, {
                    "use_multi_dockq_protenix": True,
                    "protein_name": display_name,
                    "protein_dir": protein_dir,
                    "ground_truth_dir": ground_truth_dir,
                    "chain_id_1": c1,
                    "chain_id_2": c2,
                    "is_protein_dna": is_protein_dna,
                    "dockq_quiet": dockq_quiet,
                    "allowed_mismatches": allowed_mismatches,
                }))
            else:
                dockq_result = _compute_best_dockq_from_multiple_protenix(
                    protein_name=display_name,
                    protein_dir=protein_dir,
                    ground_truth_dir=ground_truth_dir,
                    chain_id_1=c1,
                    chain_id_2=c2,
                    is_protein_dna=is_protein_dna,
                    quiet=dockq_quiet,
                    allowed_mismatches=allowed_mismatches,
                )
                if dockq_result:
                    results[row_idx].update(dockq_result)
    if dockq_tasks and dockq_workers and dockq_workers > 1:
        outcomes = run_dockq_tasks_parallel(dockq_tasks, dockq_workers)
        for idx, res in outcomes:
            if res and idx < len(results):
                results[idx].update(res)
    return results


def _target_row_to_display_name(row: pd.Series) -> str:
    """从 targets 的一行生成 display_name，格式与 _load_protenix_aligned_to_targets 一致。"""
    pdb_id = row.get("pdb_id", "")
    c1 = str(row.get("interface_chain_id_1", "")).strip()
    c2 = str(row.get("interface_chain_id_2", "")).strip()
    return f"{pdb_id}_{c1}_{c2}"


def _filter_targets_df(targets_df: pd.DataFrame, target_filter: Optional[List[str]]) -> pd.DataFrame:
    """仅保留 display_name 在 target_filter 中的行；target_filter 为空则返回原 df。"""
    if not target_filter or targets_df is None or targets_df.empty:
        return targets_df
    names = targets_df.apply(_target_row_to_display_name, axis=1)
    mask = names.isin(target_filter)
    return targets_df.loc[mask].reset_index(drop=True)


def load_protenix_results(
    output_dir: str,
    output_csv: Optional[str] = None,
    calculate_dockq: bool = False,
    ground_truth_dir: Optional[str] = None,
    targets_csv: Optional[str] = None,
    is_protein_dna: bool = False,
    dockq_workers: Optional[int] = None,
    dockq_quiet: bool = True,
    align_to_targets: bool = True,
    target_filter: Optional[List[str]] = None,
    allowed_mismatches: Optional[int] = None,
) -> pd.DataFrame:
    """
    加载Protenix模型的结果

    Args:
        output_dir: 结果文件夹路径
        output_csv: 输出CSV文件路径，如果为None则不保存
        calculate_dockq: 是否计算DockQ分数
        ground_truth_dir: ground truth目录路径，如果为None则使用默认路径
        targets_csv: targets CSV文件路径，用于获取链ID信息
        is_protein_dna: 是否为protein-dna复合物
        target_filter: 若提供，仅处理这些 protein_name（如 8osw-assembly1_A_B），用于单样本计算

    Returns:
        DataFrame包含所有结果
    """
    results = []
    output_path = Path(output_dir)

    # 加载targets CSV（如果提供）
    targets_df = None
    if targets_csv and Path(targets_csv).exists():
        try:
            targets_df = pd.read_csv(targets_csv)
        except Exception as e:
            print(f"Warning: Could not load targets CSV: {e}")

    # 设置默认ground_truth_dir（工具在 main/util 下，data 在 main 下）
    if ground_truth_dir is None:
        main_dir = Path(__file__).parent.parent
        ground_truth_dir = str(main_dir / 'data' / 'ground_truth_20250520')

    # 仅处理指定 target 时过滤
    if targets_df is not None and not targets_df.empty and target_filter:
        targets_df = _filter_targets_df(targets_df, target_filter)
        if targets_df.empty:
            print(f"No targets match --target {target_filter}. Check names (e.g. 8osw-assembly1_A_B).")
            return pd.DataFrame()
        _load_info_print(
            f"Processing {len(targets_df)} target(s): "
            f"{list(targets_df.apply(_target_row_to_display_name, axis=1))}"
        )

    # 若 align_to_targets 且提供了 targets，则以 targets 为基准（279 行）
    if align_to_targets and targets_df is not None and not targets_df.empty:
        results = _load_protenix_aligned_to_targets(
            output_path, targets_df, ground_truth_dir, calculate_dockq,
            is_protein_dna, dockq_workers, dockq_quiet,
            allowed_mismatches=allowed_mismatches,
        )
        if not results:
            print(f"No results found in {output_dir}")
            return pd.DataFrame()
        df = pd.DataFrame(results)
        cols = ['protein_name'] + [c for c in df.columns if c != 'protein_name']
        df = df[cols]
        if output_csv:
            df.to_csv(output_csv, index=False)
            _load_info_print(f"Results saved to {output_csv}")
        return df

    dockq_tasks: List[Tuple[int, dict]] = []
    # 遍历所有预测蛋白文件夹
    protein_dirs = sorted([d for d in output_path.iterdir() if d.is_dir()])
    dir_iter = tqdm(protein_dirs, desc="Protenix dirs", unit="dir") if protein_dirs else []
    for protein_dir in dir_iter:
        protein_name = protein_dir.name

        # 查找seed文件夹
        seed_dirs = list(protein_dir.glob("seed_*"))

        if not seed_dirs:
            continue

        # 使用第一个seed文件夹
        seed_dir = sorted(seed_dirs)[0]

        # 查找所有summary_confidence文件
        summary_files = sorted(seed_dir.glob(f"predictions/{protein_name}_summary_confidence_sample_*.json"))

        if summary_files:
            # 加载 summary JSON 全部可展平数值字段
            protein_results = []
            for summary_file in summary_files:
                try:
                    with open(summary_file, 'r') as f:
                        data = json.load(f)
                    result_dict = _json_tree_flat_numeric(data)
                    result = {'protein_name': protein_name, **result_dict}
                    protein_results.append(result)
                except Exception as e:
                    print(f"Error loading {summary_file}: {e}")
                    continue

            # 对多个结果取平均
            if protein_results:
                averaged_result = average_results(protein_results)
                _apply_ppi_chain_metric_aliases(averaged_result)
                chain_pairs = get_chain_pairs_from_targets(protein_name, targets_df)
                if chain_pairs:
                    for display_name, c1, c2 in chain_pairs:
                        row = {**averaged_result, 'protein_name': display_name}
                        if calculate_dockq:
                            if dockq_workers and dockq_workers > 1:
                                pass
                            else:
                                dockq_result = _compute_best_dockq_from_multiple_protenix(
                                    protein_name=display_name,
                                    protein_dir=protein_dir,
                                    ground_truth_dir=ground_truth_dir,
                                    chain_id_1=c1,
                                    chain_id_2=c2,
                                    is_protein_dna=is_protein_dna,
                                    quiet=dockq_quiet,
                                    allowed_mismatches=allowed_mismatches,
                                )
                                if dockq_result:
                                    row.update(dockq_result)
                        results.append(row)
                        if calculate_dockq and dockq_workers and dockq_workers > 1:
                            dockq_tasks.append((len(results) - 1, {
                                "use_multi_dockq_protenix": True,
                                "protein_name": display_name,
                                "protein_dir": protein_dir,
                                "ground_truth_dir": ground_truth_dir,
                                "chain_id_1": c1,
                                "chain_id_2": c2,
                                "is_protein_dna": is_protein_dna,
                                "dockq_quiet": dockq_quiet,
                                "allowed_mismatches": allowed_mismatches,
                            }))
                else:
                    _, pc1, pc2 = parse_protein_name(protein_name)
                    if calculate_dockq and pc1 and pc2:
                        if dockq_workers and dockq_workers > 1:
                            pass
                        else:
                            dockq_result = _compute_best_dockq_from_multiple_protenix(
                                protein_name=protein_name,
                                protein_dir=protein_dir,
                                ground_truth_dir=ground_truth_dir,
                                chain_id_1=pc1,
                                chain_id_2=pc2,
                                is_protein_dna=is_protein_dna,
                                quiet=dockq_quiet,
                                allowed_mismatches=allowed_mismatches,
                            )
                            if dockq_result:
                                averaged_result.update(dockq_result)
                    results.append(averaged_result)
                    if calculate_dockq and dockq_workers and dockq_workers > 1 and pc1 and pc2:
                        dockq_tasks.append((len(results) - 1, {
                            "use_multi_dockq_protenix": True,
                            "protein_name": protein_name,
                            "protein_dir": protein_dir,
                            "ground_truth_dir": ground_truth_dir,
                            "chain_id_1": pc1,
                            "chain_id_2": pc2,
                            "is_protein_dna": is_protein_dna,
                            "dockq_quiet": dockq_quiet,
                            "allowed_mismatches": allowed_mismatches,
                        }))

    if dockq_tasks and dockq_workers and dockq_workers > 1:
        outcomes = run_dockq_tasks_parallel(dockq_tasks, dockq_workers)
        for idx, res in outcomes:
            if res and idx < len(results):
                results[idx].update(res)

    if not results:
        print(f"No results found in {output_dir}")
        return pd.DataFrame()

    df = pd.DataFrame(results)

    # 重新排列列，确保protein_name在第一列
    cols = ['protein_name'] + [c for c in df.columns if c != 'protein_name']
    df = df[cols]

    if output_csv:
        df.to_csv(output_csv, index=False)
        _load_info_print(f"Results saved to {output_csv}")

    return df


def load_chai1_results(
    output_dir: str,
    output_csv: Optional[str] = None,
    calculate_dockq: bool = False,
    ground_truth_dir: Optional[str] = None,
    targets_csv: Optional[str] = None,
    is_protein_dna: bool = False,
    dockq_workers: Optional[int] = None,
    dockq_quiet: bool = True,
    allowed_mismatches: Optional[int] = None,
) -> pd.DataFrame:
    """
    加载Chai-1模型的结果

    Args:
        output_dir: 结果文件夹路径
        output_csv: 输出CSV文件路径，如果为None则不保存
        calculate_dockq: 是否计算DockQ分数
        ground_truth_dir: ground truth目录路径，如果为None则使用默认路径
        targets_csv: targets CSV文件路径，用于获取链ID信息
        is_protein_dna: 是否为protein-dna复合物

    Returns:
        DataFrame包含所有结果

    多个结构文件时 DockQ 取各结构得分之最大。confidence：优先读 ``scores.model_idx_*.npz``，
    若无 npz 则读 ``scores.model_idx_*.json``；多维数组与 JSON 嵌套一致，压缩为各键的
    ``_max`` / ``_min``（见 ``_chai1_scores_npz_to_result_dict`` / ``flatten_dict``）。
    """
    results = []
    output_path = Path(output_dir)

    # 加载targets CSV（如果提供）
    targets_df = None
    if targets_csv and Path(targets_csv).exists():
        try:
            targets_df = pd.read_csv(targets_csv)
        except Exception as e:
            print(f"Warning: Could not load targets CSV: {e}")

    # 设置默认ground_truth_dir（工具在 main/util 下，data 在 main 下）
    if ground_truth_dir is None:
        main_dir = Path(__file__).parent.parent
        ground_truth_dir = str(main_dir / 'data' / 'ground_truth_20250520')

    dockq_tasks: List[Tuple[int, dict]] = []
    protein_dirs = sorted([d for d in output_path.iterdir() if d.is_dir()])
    dir_iter = protein_dirs
    if protein_dirs:
        dir_iter = tqdm(
            protein_dirs,
            desc="Chai-1 results",
            unit="dir",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        )
    for protein_dir in dir_iter:
        protein_name = protein_dir.name

        # 查找所有 scores：优先 npz，否则 JSON（与 flatten_dict 一致，多维为 max/min）
        scores_files = sorted(protein_dir.glob("scores.model_idx_*.npz"))
        json_scores = sorted(protein_dir.glob("scores.model_idx_*.json"))

        protein_results: List[Dict[str, Any]] = []
        if scores_files:
            for scores_file in scores_files:
                try:
                    data = np.load(scores_file, allow_pickle=True)
                    result_dict = _chai1_scores_npz_to_result_dict(data)
                    protein_results.append({"protein_name": protein_name, **result_dict})
                except Exception as e:
                    print(f"Error loading {scores_file}: {e}")
                    continue
        elif json_scores:
            for jf in json_scores:
                try:
                    with open(jf, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    result_dict = _json_tree_flat_numeric(data)
                    protein_results.append({"protein_name": protein_name, **result_dict})
                except Exception as e:
                    print(f"Error loading {jf}: {e}")
                    continue

        # 对多个 model_idx / 文件取平均
        if protein_results:
                averaged_result = average_results(protein_results)
                _apply_ppi_chain_metric_aliases(averaged_result)
                chain_pairs = get_chain_pairs_from_targets(protein_name, targets_df)
                if chain_pairs:
                    for display_name, c1, c2 in chain_pairs:
                        row = {**averaged_result, 'protein_name': display_name}
                        if calculate_dockq:
                            if dockq_workers and dockq_workers > 1:
                                pass
                            else:
                                plist = _get_all_chai1_prediction_paths(protein_dir)
                                if not plist:
                                    dockq_result = calculate_dockq_for_protein(
                                        protein_name=display_name,
                                        protein_dir=protein_dir,
                                        ground_truth_dir=ground_truth_dir,
                                        model_type="chai1",
                                        chain_id_1=c1,
                                        chain_id_2=c2,
                                        targets_df=None,
                                        is_protein_dna=is_protein_dna,
                                        prediction_file_name=protein_name,
                                        quiet=dockq_quiet,
                                        allowed_mismatches=allowed_mismatches,
                                    )
                                else:
                                    dockq_result = _compute_best_dockq_across_paths(
                                        protein_name=display_name,
                                        protein_dir=protein_dir,
                                        ground_truth_dir=ground_truth_dir,
                                        model_type="chai1",
                                        paths=plist,
                                        chain_id_1=c1,
                                        chain_id_2=c2,
                                        targets_df=None,
                                        is_protein_dna=is_protein_dna,
                                        prediction_file_name=protein_name,
                                        quiet=dockq_quiet,
                                        allowed_mismatches=allowed_mismatches,
                                    )
                                if dockq_result:
                                    row.update(dockq_result)
                        results.append(row)
                        if calculate_dockq and dockq_workers and dockq_workers > 1:
                            dockq_tasks.append((len(results) - 1, {
                                "use_multi_dockq_paths": True,
                                "protein_name": display_name,
                                "protein_dir": protein_dir,
                                "ground_truth_dir": ground_truth_dir,
                                "model_type": "chai1",
                                "chain_id_1": c1,
                                "chain_id_2": c2,
                                "targets_df": None,
                                "is_protein_dna": is_protein_dna,
                                "prediction_file_name": protein_name,
                                "allowed_mismatches": allowed_mismatches,
                                "dockq_quiet": dockq_quiet,
                            }))
                else:
                    if calculate_dockq:
                        if dockq_workers and dockq_workers > 1:
                            pass
                        else:
                            plist = _get_all_chai1_prediction_paths(protein_dir)
                            if not plist:
                                dockq_result = calculate_dockq_for_protein(
                                    protein_name=protein_name,
                                    protein_dir=protein_dir,
                                    ground_truth_dir=ground_truth_dir,
                                    model_type="chai1",
                                    targets_df=targets_df,
                                    is_protein_dna=is_protein_dna,
                                    quiet=dockq_quiet,
                                    allowed_mismatches=allowed_mismatches,
                                )
                            else:
                                dockq_result = _compute_best_dockq_across_paths(
                                    protein_name=protein_name,
                                    protein_dir=protein_dir,
                                    ground_truth_dir=ground_truth_dir,
                                    model_type="chai1",
                                    paths=plist,
                                    chain_id_1=None,
                                    chain_id_2=None,
                                    targets_df=targets_df,
                                    is_protein_dna=is_protein_dna,
                                    prediction_file_name=None,
                                    quiet=dockq_quiet,
                                    allowed_mismatches=allowed_mismatches,
                                )
                            if dockq_result:
                                averaged_result.update(dockq_result)
                    results.append(averaged_result)
                    if calculate_dockq and dockq_workers and dockq_workers > 1:
                        dockq_tasks.append((len(results) - 1, {
                            "use_multi_dockq_paths": True,
                            "protein_name": protein_name,
                            "protein_dir": protein_dir,
                            "ground_truth_dir": ground_truth_dir,
                            "model_type": "chai1",
                            "targets_df": targets_df,
                            "is_protein_dna": is_protein_dna,
                            "allowed_mismatches": allowed_mismatches,
                            "dockq_quiet": dockq_quiet,
                        }))

    if dockq_tasks and dockq_workers and dockq_workers > 1:
        outcomes = run_dockq_tasks_parallel(dockq_tasks, dockq_workers)
        for idx, res in outcomes:
            if res and idx < len(results):
                results[idx].update(res)

    if not results:
        print(f"No results found in {output_dir}")
        return pd.DataFrame()

    df = pd.DataFrame(results)

    # 重新排列列，确保protein_name在第一列
    cols = ['protein_name'] + [c for c in df.columns if c != 'protein_name']
    df = df[cols]

    if output_csv:
        df.to_csv(output_csv, index=False)
        _load_info_print(f"Results saved to {output_csv}")

    return df


def load_openfold3_results(
    output_dir: str,
    output_csv: Optional[str] = None,
    calculate_dockq: bool = False,
    ground_truth_dir: Optional[str] = None,
    targets_csv: Optional[str] = None,
    is_protein_dna: bool = False,
    dockq_workers: Optional[int] = None,
    dockq_quiet: bool = True,
    allowed_mismatches: Optional[int] = None,
) -> pd.DataFrame:
    """
    加载OpenFold3模型的结果

    Args:
        output_dir: 结果文件夹路径
        output_csv: 输出CSV文件路径，如果为None则不保存
        calculate_dockq: 是否计算DockQ分数
        ground_truth_dir: ground truth目录路径，如果为None则使用默认路径
        targets_csv: targets CSV文件路径，用于获取链ID信息
        is_protein_dna: 是否为protein-dna复合物

    Returns:
        DataFrame包含所有结果

    多 seed 多结构时 DockQ 取最高分；aggregated JSON 指标仍为多文件平均。
    """
    results = []
    output_path = Path(output_dir)

    # 加载targets CSV（如果提供）
    targets_df = None
    if targets_csv and Path(targets_csv).exists():
        try:
            targets_df = pd.read_csv(targets_csv)
        except Exception as e:
            print(f"Warning: Could not load targets CSV: {e}")

    # 设置默认ground_truth_dir（工具在 main/util 下，data 在 main 下）
    if ground_truth_dir is None:
        main_dir = Path(__file__).parent.parent
        ground_truth_dir = str(main_dir / 'data' / 'ground_truth_20250520')

    dockq_tasks: List[Tuple[int, dict]] = []
    protein_dirs = sorted([d for d in output_path.iterdir() if d.is_dir()])
    dir_iter = protein_dirs
    if protein_dirs:
        dir_iter = tqdm(
            protein_dirs,
            desc="OpenFold3 results",
            unit="dir",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        )
    for protein_dir in dir_iter:

        protein_name = protein_dir.name  # 用于结果表，如 7qrj_all_chains

        # 支持两种结构：
        # 1) output/<protein_name>/<complex_id>/seed_*/<*_confidences_aggregated.json>
        # 2) all_queries/<protein_name>/seed_*/<*_confidences_aggregated.json>（seed_* 直接在 protein 下）
        aggregated_files = []
        for subdir in protein_dir.iterdir():
            if not subdir.is_dir():
                continue
            seed_dirs = sorted(subdir.glob("seed_*"))
            if not seed_dirs and subdir.name.startswith("seed_"):
                # subdir 本身是 seed_* 目录（all_queries 结构）
                seed_dirs = [subdir]
            for seed_dir in seed_dirs:
                files = list(seed_dir.glob("*_confidences_aggregated.json"))
                aggregated_files.extend(files)
        aggregated_files = sorted(aggregated_files)

        if aggregated_files:
            # 加载 aggregated JSON 全部可展平数值字段
            protein_results = []
            for aggregated_file in aggregated_files:
                try:
                    with open(aggregated_file, 'r') as f:
                        data = json.load(f)
                    result_dict = _json_tree_flat_numeric(data)
                    result = {'protein_name': protein_name, **result_dict}
                    protein_results.append(result)
                except Exception as e:
                    print(f"Error loading {aggregated_file}: {e}")
                    continue

            # 对多个结果取平均
            if protein_results:
                averaged_result = average_results(protein_results)
                _apply_ppi_chain_metric_aliases(averaged_result)
                chain_pairs = get_chain_pairs_from_targets(protein_name, targets_df)
                if chain_pairs:
                    for display_name, c1, c2 in chain_pairs:
                        row = {**averaged_result, 'protein_name': display_name}
                        if calculate_dockq:
                            if dockq_workers and dockq_workers > 1:
                                pass
                            else:
                                plist = _get_all_openfold3_prediction_paths(protein_dir)
                                if not plist:
                                    dockq_result = calculate_dockq_for_protein(
                                        protein_name=display_name,
                                        protein_dir=protein_dir,
                                        ground_truth_dir=ground_truth_dir,
                                        model_type="openfold3",
                                        chain_id_1=c1,
                                        chain_id_2=c2,
                                        targets_df=None,
                                        is_protein_dna=is_protein_dna,
                                        prediction_file_name=protein_name,
                                        quiet=dockq_quiet,
                                        allowed_mismatches=allowed_mismatches,
                                    )
                                else:
                                    dockq_result = _compute_best_dockq_across_paths(
                                        protein_name=display_name,
                                        protein_dir=protein_dir,
                                        ground_truth_dir=ground_truth_dir,
                                        model_type="openfold3",
                                        paths=plist,
                                        chain_id_1=c1,
                                        chain_id_2=c2,
                                        targets_df=None,
                                        is_protein_dna=is_protein_dna,
                                        prediction_file_name=protein_name,
                                        quiet=dockq_quiet,
                                        allowed_mismatches=allowed_mismatches,
                                    )
                                if dockq_result:
                                    row.update(dockq_result)
                        results.append(row)
                        if calculate_dockq and dockq_workers and dockq_workers > 1:
                            dockq_tasks.append((len(results) - 1, {
                                "use_multi_dockq_paths": True,
                                "protein_name": display_name,
                                "protein_dir": protein_dir,
                                "ground_truth_dir": ground_truth_dir,
                                "model_type": "openfold3",
                                "chain_id_1": c1,
                                "chain_id_2": c2,
                                "targets_df": None,
                                "is_protein_dna": is_protein_dna,
                                "prediction_file_name": protein_name,
                                "allowed_mismatches": allowed_mismatches,
                                "dockq_quiet": dockq_quiet,
                            }))
                else:
                    if calculate_dockq:
                        if dockq_workers and dockq_workers > 1:
                            pass
                        else:
                            plist = _get_all_openfold3_prediction_paths(protein_dir)
                            if not plist:
                                dockq_result = calculate_dockq_for_protein(
                                    protein_name=protein_name,
                                    protein_dir=protein_dir,
                                    ground_truth_dir=ground_truth_dir,
                                    model_type="openfold3",
                                    targets_df=targets_df,
                                    is_protein_dna=is_protein_dna,
                                    quiet=dockq_quiet,
                                    allowed_mismatches=allowed_mismatches,
                                )
                            else:
                                dockq_result = _compute_best_dockq_across_paths(
                                    protein_name=protein_name,
                                    protein_dir=protein_dir,
                                    ground_truth_dir=ground_truth_dir,
                                    model_type="openfold3",
                                    paths=plist,
                                    chain_id_1=None,
                                    chain_id_2=None,
                                    targets_df=targets_df,
                                    is_protein_dna=is_protein_dna,
                                    prediction_file_name=None,
                                    quiet=dockq_quiet,
                                    allowed_mismatches=allowed_mismatches,
                                )
                            if dockq_result:
                                averaged_result.update(dockq_result)
                    results.append(averaged_result)
                    if calculate_dockq and dockq_workers and dockq_workers > 1:
                        dockq_tasks.append((len(results) - 1, {
                            "use_multi_dockq_paths": True,
                            "protein_name": protein_name,
                            "protein_dir": protein_dir,
                            "ground_truth_dir": ground_truth_dir,
                            "model_type": "openfold3",
                            "targets_df": targets_df,
                            "is_protein_dna": is_protein_dna,
                            "allowed_mismatches": allowed_mismatches,
                            "dockq_quiet": dockq_quiet,
                        }))

    if dockq_tasks and dockq_workers and dockq_workers > 1:
        outcomes = run_dockq_tasks_parallel(dockq_tasks, dockq_workers)
        for idx, res in outcomes:
            if res and idx < len(results):
                results[idx].update(res)

    if not results:
        print(f"No results found in {output_dir}")
        return pd.DataFrame()

    df = pd.DataFrame(results)

    # 重新排列列，确保protein_name在第一列
    cols = ['protein_name'] + [c for c in df.columns if c != 'protein_name']
    df = df[cols]

    if output_csv:
        df.to_csv(output_csv, index=False)
        _load_info_print(f"Results saved to {output_csv}")

    return df

"""
使用示例（计算 DockQ，使用 boltz_design conda 环境）:

# boltz1
python -m util.load_result --base-dir ./TC-PPI/stage2/outputs/foldbench/protein-protein/boltz1/output/baseline/model/boltz_results_input_msa/predictions --model boltz --output-dir util/results/baseline --calculate-dockq --targets-csv ./TC-PPI/stage2/data/targets/interface_protein_protein.csv

# boltz2
python -m util.load_result --base-dir ./TC-PPI/stage2/outputs/foldbench/protein-protein/boltz2/output/baseline-42/model/boltz_results_input_msa/predictions --model boltz2 --output-dir util/results --calculate-dockq --targets-csv ./TC-PPI/stage2/data/targets/interface_protein_protein.csv --target 8osw-assembly1_A_B

# protein-dna（路径中包含 protein-dna 时会自动启用 protein-dna DockQ 逻辑）
python -m util.load_result --base-dir ./TC-PPI/stage2/outputs/foldbench/protein-dna/af3/output/baseline-42/model --model af3 --output-dir util/results --calculate-dockq --targets-csv ./TC-PPI/stage2/data/targets/interface_protein_dna.csv

# chai1
python -m util.load_result --base-dir ./TC-PPI/stage2/outputs/foldbench/protein-protein/chai-1/output/baseline/model --model chai1 --output-dir util/results --calculate-dockq --targets-csv ./TC-PPI/stage2/data/targets/interface_protein_protein.csv

# openfold3
python -m util.load_result --base-dir ./TC-PPI/stage2/outputs/foldbench/protein-protein/openfold3/output/baseline/model/all_queries --model openfold3 --output-dir util/results --calculate-dockq --targets-csv ./TC-PPI/stage2/data/targets/interface_protein_protein.csv

# protenix05
python -m util.load_result --base-dir ./TC-PPI/stage2/outputs/foldbench/protein-protein/protenix-05/output/baseline-66/model --model protenix --output-dir util/results --output-csv util/results/protein-protein-protenix05_66.csv --calculate-dockq --targets-csv ./TC-PPI/stage2/data/targets/interface_protein_protein.csv

python -m util.load_result --base-dir ./TC-PPI/stage2/outputs/8osw --model protenix --output-dir util/results --output-csv util/results/protein-protein-protenix10_results_8osw.csv --calculate-dockq --targets-csv ./TC-PPI/stage2/data/targets/interface_protein_protein.csv  --target 8osw-assembly1_A_B

# 我们的单个测试
python -m util.load_result --base-dir ./TC-PPI/stage2/outputs/test/protenix1/model --model protenix --output-dir util/results --output-csv util/results/protein-protein-protenix10_results_8osw.csv --calculate-dockq --targets-csv ./TC-PPI/stage2/data/targets/interface_protein_protein.csv  --target 8osw-assembly1_A_B

# 官方的protenix05
python -m util.load_result --base-dir ./TC-PPI/stage2/outputs/test_protenix/protenix05 --model protenix --output-dir util/results --output-csv util/results/guanfang_8osw.csv --calculate-dockq --targets-csv ./TC-PPI/stage2/data/targets/interface_protein_protein.csv  --target 8osw-assembly1_A_B

# protenix10
python -m util.load_result --base-dir ./TC-PPI/stage2/outputs/test/protenix1/model --model protenix --output-dir util/results --output-csv util/results/protein-protein-protenix10_results.csv --calculate-dockq --targets-csv ./TC-PPI/stage2/data/targets/interface_protein_protein.csv

# protenixpre
python -m util.load_result --base-dir ./TC-PPI/stage2/outputs/foldbench/protein-protein/protenix-pre/output/baseline/model --model protenix --output-dir util/results --output-csv util/results/protein-protein-protenixpre_results.csv --calculate-dockq --targets-csv ./TC-PPI/stage2/data/targets/interface_protein_protein.csv

# 仅计算单个样本 DockQ（如 8osw-assembly1_A_B）
python -m util.load_result --base-dir .../protenix-05/output/baseline/model --model protenix --output-csv out.csv --calculate-dockq --targets-csv .../interface_protein_protein.csv --target 8osw-assembly1_A_B
"""


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="加载不同蛋白质预测模型的结果文件并转换为CSV格式")
    parser.add_argument("--base-dir", required=True, help="模型存储路径（直接传入预测结果所在目录）。例如：boltz1的.../model/boltz_results_input_msa/predictions，chai1的.../model，openfold3的.../model/all_queries，protenix的.../model")
    parser.add_argument("--output-dir", default="results", help="输出CSV文件保存目录")
    parser.add_argument("--output-csv", help="输出CSV文件完整路径（覆盖默认命名，用于 protenix05 等变体）")
    parser.add_argument("--targets-csv", help="targets CSV文件路径（用于获取链ID信息）")
    parser.add_argument("--target", nargs="*", metavar="NAME", help="仅处理指定蛋白，如 8osw-assembly1_A_B，可多个")
    parser.add_argument("--ground-truth-dir", help="ground truth目录路径")
    parser.add_argument("--calculate-dockq", action="store_true", help="计算DockQ分数")
    parser.add_argument(
        "--dockq-workers",
        type=int,
        default=16,
        metavar="N",
        help="DockQ 并行 worker 数（默认多进程，见 --dockq-parallel）。>=2 时跨 target/样本并行；设为 1 则串行",
    )
    parser.add_argument(
        "--dockq-parallel",
        choices=["process", "thread"],
        default=None,
        help="DockQ 并行方式：process=多进程（推荐，吃满多核）；thread=多线程。不传则读环境变量 AF3SPEED_DOCKQ_PARALLEL，未设置时默认 process",
    )
    parser.add_argument("--allowed-mismatches", type=int, default=10, metavar="N",
                        help="DockQ 计算时允许的序列错配数量（映射 model 到 native 时），不指定则使用默认值（蛋白-蛋白 4，失败时尝试 10）")
    parser.add_argument(
        "--dockq-verbose",
        action="store_true",
        help="DockQ 逐条打印 model/native 路径与链信息（默认关闭；各模型批量跑建议保持关闭）",
    )
    parser.add_argument("--model", choices=["af3", "boltz", "boltz1", "boltz2", "protenix", "chai1", "openfold3"],
                       required=True, help="要加载的模型（boltz1 与 boltz 使用相同加载逻辑）")

    args = parser.parse_args()

    if getattr(args, "dockq_parallel", None) is not None:
        os.environ["AF3SPEED_DOCKQ_PARALLEL"] = args.dockq_parallel

    base_dir = args.base_dir
    output_dir = args.output_dir
    output_csv_override = args.output_csv
    targets_csv = args.targets_csv
    ground_truth_dir = args.ground_truth_dir
    calculate_dockq = args.calculate_dockq
    allowed_mismatches = getattr(args, "allowed_mismatches", None)
    model = args.model
    if model == "boltz1":
        model = "boltz"

    dockq_workers = args.dockq_workers
    dockq_quiet = not getattr(args, "dockq_verbose", False)
    if calculate_dockq and dockq_workers is None and model == "protenix":
        dockq_workers = min(8, max(2, (os.cpu_count() or 4)))
        _load_info_print(
            f"Protenix DockQ: using {dockq_workers} parallel workers by default "
            f"(override with --dockq-workers N; use 1 to force single-threaded)."
        )

    # 从base_dir自动检测类型（protein-protein或protein-dna）
    if "protein-dna" in base_dir.lower():
        dataset_type = "protein-dna"
        is_protein_dna = True
    else:
        dataset_type = "protein-protein"
        is_protein_dna = False

    # 确保输出目录存在
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 如果没有指定targets_csv，尝试使用默认路径（根据类型选择）
    if targets_csv is None:
        main_dir = Path(__file__).parent.parent
        if dataset_type == "protein-dna":
            default_targets = main_dir / 'data' / 'targets' / 'interface_protein_dna.csv'
        else:
            default_targets = main_dir / 'data' / 'targets' / 'interface_protein_protein.csv'
        if default_targets.exists():
            targets_csv = str(default_targets)
            _load_info_print(f"Using default targets CSV: {targets_csv}")

    def _output_csv(name: str) -> str:
        if output_csv_override:
            return output_csv_override
        return str(output_path / f"{dataset_type}-{name}_results.csv")

    # 直接使用 base_dir 作为模型存储路径加载结果
    if model == "af3":
        _load_info_print("Loading AF3 results...")
        load_af3_results(
            base_dir,
            _output_csv("af3"),
            calculate_dockq=calculate_dockq,
            ground_truth_dir=ground_truth_dir,
            targets_csv=targets_csv,
            is_protein_dna=is_protein_dna,
            allowed_mismatches=allowed_mismatches,
            dockq_workers=dockq_workers,
            dockq_quiet=dockq_quiet,
        )

    elif model == "boltz":
        _load_info_print("Loading Boltz/Boltz1 results...")
        load_boltz_results(
            base_dir,
            _output_csv("boltz"),
            model_name="boltz",
            calculate_dockq=calculate_dockq,
            ground_truth_dir=ground_truth_dir,
            targets_csv=targets_csv,
            is_protein_dna=is_protein_dna,
            dockq_workers=dockq_workers,
            dockq_quiet=dockq_quiet,
            allowed_mismatches=allowed_mismatches,
        )

    elif model == "boltz2":
        _load_info_print("Loading Boltz2 results...")
        load_boltz2_results(
            base_dir,
            _output_csv("boltz2"),
            calculate_dockq=calculate_dockq,
            ground_truth_dir=ground_truth_dir,
            targets_csv=targets_csv,
            is_protein_dna=is_protein_dna,
            dockq_workers=dockq_workers,
            dockq_quiet=dockq_quiet,
            allowed_mismatches=allowed_mismatches,
        )

    elif model == "protenix":
        _load_info_print("Loading Protenix results...")
        load_protenix_results(
            base_dir,
            _output_csv("protenix"),
            calculate_dockq=calculate_dockq,
            ground_truth_dir=ground_truth_dir,
            targets_csv=targets_csv,
            is_protein_dna=is_protein_dna,
            dockq_workers=dockq_workers,
            dockq_quiet=dockq_quiet,
            target_filter=args.target if args.target else None,
            allowed_mismatches=allowed_mismatches,
        )

    elif model == "chai1":
        _load_info_print("Loading Chai-1 results...")
        load_chai1_results(
            base_dir,
            _output_csv("chai1"),
            calculate_dockq=calculate_dockq,
            ground_truth_dir=ground_truth_dir,
            targets_csv=targets_csv,
            is_protein_dna=is_protein_dna,
            dockq_workers=dockq_workers,
            dockq_quiet=dockq_quiet,
            allowed_mismatches=allowed_mismatches,
        )

    elif model == "openfold3":
        _load_info_print("Loading OpenFold3 results...")
        load_openfold3_results(
            base_dir,
            _output_csv("openfold3"),
            calculate_dockq=calculate_dockq,
            ground_truth_dir=ground_truth_dir,
            targets_csv=targets_csv,
            is_protein_dna=is_protein_dna,
            dockq_workers=dockq_workers,
            dockq_quiet=dockq_quiet,
            allowed_mismatches=allowed_mismatches,
        )
