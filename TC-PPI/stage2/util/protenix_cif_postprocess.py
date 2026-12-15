"""
Protenix CIF 后处理：与 FoldBench algorithms/Protenix/postprocess.py 一致。

FoldBench 论文 Methods 说明：Protenix 输出的 CIF 缺少 _entity.type 字段，而 OpenStructure
需要该字段区分 polymer 与 non-polymer 实体。评测前需补全 _entity.type（根据 group_PDB：
ATOM -> polymer，HETATM -> non-polymer）。此为元数据修补，不改变分数算法或阈值。

同时补齐 occupancy、B_iso_or_equiv 若缺失。
"""

from pathlib import Path
from typing import Optional

try:
    import biotite.structure.io.pdbx as pdbx
    BIOTITE_AVAILABLE = True
except ImportError:
    BIOTITE_AVAILABLE = False


def postprocess_protenix_cif(cif_path: str) -> Optional[str]:
    """
    对 Protenix 输出的 CIF 做官方后处理：根据 group_PDB (ATOM/HETATM) 设置 _entity.type，
    并补齐 occupancy、B_iso_or_equiv。写入同目录下 {stem}_postprocessed.cif，若已存在则直接返回该路径。

    Returns:
        后处理后的 CIF 路径；若失败或 biotite 不可用则返回 None（调用方应使用原始路径）。
    """
    if not BIOTITE_AVAILABLE:
        return None
    path = Path(cif_path)
    if not path.exists():
        return None
    # Properly detect .cif and .cif.gz (Path.suffix returns only last suffix)
    name_lower = path.name.lower()
    is_cif = name_lower.endswith(".cif") or name_lower.endswith(".cif.gz")
    if not is_cif:
        return None
    # Derive base name without extensions for output
    if name_lower.endswith(".cif.gz"):
        base = path.name[:-len(".cif.gz")]
    else:
        base = path.name[:-len(".cif")]
    out_path = path.parent / f"{base}_postprocessed.cif"
    if out_path.exists():
        return str(out_path)
    try:
        cif_file = pdbx.CIFFile.read(str(path))
    except Exception:
        return None
    block = cif_file.block
    if block is None:
        return None
    atom_site = block.get("atom_site")
    if atom_site is None:
        return None
    try:
        group_pdbs = atom_site["group_PDB"].as_array().tolist()
    except (KeyError, AttributeError):
        return None
    try:
        label_entity_ids = atom_site["label_entity_id"].as_array().tolist()
    except (KeyError, AttributeError):
        return None
    dict_entity_id = {}
    for entity_id, group_pdb in zip(label_entity_ids, group_pdbs):
        if entity_id not in dict_entity_id:
            dict_entity_id[entity_id] = ("polymer", group_pdb) if group_pdb == "ATOM" else ("non-polymer", group_pdb)
        else:
            if dict_entity_id[entity_id][1] != group_pdb:
                dict_entity_id[entity_id] = ("polymer", group_pdb)
    n = len(group_pdbs)
    if "occupancy" not in atom_site:
        atom_site["occupancy"] = pdbx.CIFColumn(pdbx.CIFData(["1"] * n))
    if "B_iso_or_equiv" not in atom_site:
        atom_site["B_iso_or_equiv"] = pdbx.CIFColumn(pdbx.CIFData(["0"] * n))
    block["entity"] = pdbx.CIFCategory({
        "id": list(dict_entity_id.keys()),
        "type": [dict_entity_id[k][0] for k in dict_entity_id.keys()],
    })
    try:
        cif_file.write(str(out_path))
    except Exception:
        return None
    return str(out_path)
