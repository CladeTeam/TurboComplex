#!/usr/bin/env python3
"""
Build a pilot DDI dataset following the agreed RF2-PPI-inspired workflow.

This script implements:
1) rep->original->taxon indexing
2) pilot sampling (non-NA taxa)
3) optional ColabFold structure prediction hooks
4) InterPro direct domain parsing from InterProScan XML
5) positive DDI construction from same-protein domain pairs with PAE/contact filters
6) pair-level 50% dedup + 30% clustering for positives
7) STRING-guided negative DDI construction + 30% clustering + 1:1 cluster downsampling
8) NA handling (positive only; excluded from negatives)
9) output tables + QC report

Notes:
- Pair clustering is implemented in pure Python with SequenceMatcher similarity,
  intended for pilot-scale data.
- ColabFold execution is optional. If not enabled or not available, structure
  failures are recorded and the pipeline still completes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import numpy as np


XML_NS = "{https://ftp.ebi.ac.uk/pub/software/unix/iprscan/5/schemas}"

ALLOWED_SIG_TYPES = {"DOMAIN", "FAMILY", "HOMOLOGOUS_SUPERFAMILY"}
TYPE_PRIORITY = {"DOMAIN": 0, "FAMILY": 1, "HOMOLOGOUS_SUPERFAMILY": 2}

# InterProScan signature libraries to keep (paper-compatible six sources)
LIB_TO_SOURCE_DB = {
    "PFAM": "PFAM",
    "GENE3D": "CATH-Gene3D",
    "SUPERFAMILY": "SSF",
    "SMART": "SMART",
    "PROSITE_PROFILES": "PROFILE",
    "CDD": "CDD",
}


@dataclass
class DomainAnn:
    rep_id: str
    start: int
    end: int
    source_db: str
    source_type: str
    ann_id: str
    sig_ac: str
    evalue: float

    @property
    def length(self) -> int:
        return self.end - self.start + 1


@dataclass
class Domain:
    rep_id: str
    domain_id: str
    start: int
    end: int
    source_db: str
    source_type: str
    ann_id: str
    evalue: float
    sequence: str

    @property
    def length(self) -> int:
        return self.end - self.start + 1


@dataclass
class PosPair:
    pairid: str
    hash_value: str
    length_pair: str
    taxon: str
    rep_id: str
    mean_pae_a: float
    mean_pae_b: float
    mean_pae_ab: float
    inter_contacts: int
    intra_a: int
    intra_b: int
    seq_a: str
    seq_b: str
    cluster: int = -1


@dataclass
class NegPair:
    pairid: str
    hash_value: str
    length_pair: str
    taxon: str
    rep_id_a: str
    rep_id_b: str
    string_filter_pass: int
    seq_a: str
    seq_b: str
    cluster: int = -1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build pilot DDI dataset.")
    parser.add_argument(
        "--base-dir",
        default="./ecoli-phage",
        help="Base directory for ecoli-phage data.",
    )
    parser.add_argument(
        "--pilot-date",
        default="pilot_20260210",
        help="Pilot run name/date used under ddi_build.",
    )
    parser.add_argument(
        "--per-taxon",
        type=int,
        default=200,
        help="Number of original IDs sampled per non-NA taxon.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260210,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--run-colabfold",
        action="store_true",
        help="Try running colabfold_batch for missing structures.",
    )
    parser.add_argument(
        "--colabfold-bin",
        default="colabfold_batch",
        help="colabfold_batch executable name/path.",
    )
    parser.add_argument(
        "--rep-fasta",
        default="./ecoli-phage/rep_sequences.fasta",
        help="Representative FASTA path.",
    )
    parser.add_argument(
        "--mapping-tsv",
        default="./ecoli-phage/seq_id_mapping.tsv",
        help="Mapping TSV path (original_id, rep_id).",
    )
    parser.add_argument(
        "--interpro-xml",
        default="./RoseTTAFold2-PPI/training_data/my_interproscan/results_micro/rep_sequences.fasta.xml",
        help="InterProScan XML path.",
    )
    parser.add_argument(
        "--string-dir",
        default="./ecoli-phage/my_data/STRING",
        help="Directory containing *.protein.links.full.v12.0.txt files.",
    )
    parser.add_argument(
        "--links-threshold",
        type=int,
        default=700,
        help="combined_score threshold for links.full.",
    )
    parser.add_argument(
        "--physical-threshold",
        type=int,
        default=500,
        help="combined_score threshold for physical.links.full.",
    )
    return parser.parse_args()


def ensure_dirs(root: Path) -> Dict[str, Path]:
    dirs = {
        "root": root,
        "index": root / "index",
        "outputs": root / "outputs",
        "structures": root / "structures",
        "reports": root / "reports",
        "tmp": root / "tmp",
        "domain_slices": root / "outputs" / "domain_slices",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def read_fasta(path: Path) -> Dict[str, str]:
    seqs: Dict[str, str] = {}
    cur_id: Optional[str] = None
    cur_seq: List[str] = []
    with path.open() as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    seqs[cur_id] = "".join(cur_seq)
                cur_id = line[1:].split()[0]
                cur_seq = []
            else:
                cur_seq.append(line)
    if cur_id is not None:
        seqs[cur_id] = "".join(cur_seq)
    return seqs


def parse_taxon(original_id: str) -> str:
    if "." not in original_id:
        return "NA"
    prefix = original_id.split(".", 1)[0]
    if prefix.isdigit():
        return prefix
    return "NA"


def load_mapping(mapping_tsv: Path, valid_reps: set[str]) -> Tuple[List[dict], Dict[str, List[dict]]]:
    rows: List[dict] = []
    rep_to_rows: Dict[str, List[dict]] = defaultdict(list)
    with mapping_tsv.open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            original_id = row["original_id"].strip()
            rep_id = row["rep_id"].strip()
            if rep_id not in valid_reps:
                continue
            taxon = parse_taxon(original_id)
            rec = {"original_id": original_id, "rep_id": rep_id, "taxon": taxon}
            rows.append(rec)
            rep_to_rows[rep_id].append(rec)
    return rows, rep_to_rows


def write_tsv(path: Path, rows: Iterable[dict], fieldnames: Sequence[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, delimiter="\t", fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def sample_originals(index_rows: List[dict], per_taxon: int, seed: int) -> List[dict]:
    by_taxon: Dict[str, List[dict]] = defaultdict(list)
    for row in index_rows:
        if row["taxon"] == "NA":
            continue
        by_taxon[row["taxon"]].append(row)

    rng = random.Random(seed)
    sampled: List[dict] = []
    for taxon in sorted(by_taxon):
        candidates = sorted(by_taxon[taxon], key=lambda x: x["original_id"])
        k = min(per_taxon, len(candidates))
        sampled.extend(rng.sample(candidates, k))
    return sampled


def extract_evalue(attrib: dict) -> float:
    keys = ("evalue", "e-value", "e_value", "score")
    for k in keys:
        if k in attrib and attrib[k] not in ("", "-", None):
            try:
                return float(attrib[k])
            except ValueError:
                pass
    return float("inf")


def parse_interpro_domains(
    interpro_xml: Path,
    target_rep_ids: set[str],
) -> Dict[str, List[DomainAnn]]:
    rep_to_ann: Dict[str, List[DomainAnn]] = defaultdict(list)

    for _, protein in ET.iterparse(str(interpro_xml), events=("end",)):
        if protein.tag != f"{XML_NS}protein":
            continue

        xref = protein.find(f"{XML_NS}xref")
        rep_id = xref.attrib.get("id", "").strip() if xref is not None else ""
        if not rep_id or rep_id not in target_rep_ids:
            protein.clear()
            continue

        matches = protein.find(f"{XML_NS}matches")
        if matches is None:
            protein.clear()
            continue

        for match in matches:
            signature = match.find(f"{XML_NS}signature")
            if signature is None:
                continue
            sig_type = signature.attrib.get("type", "").strip()
            if sig_type not in ALLOWED_SIG_TYPES:
                continue

            sig_lib = signature.find(f"{XML_NS}signature-library-release")
            lib = sig_lib.attrib.get("library", "").strip() if sig_lib is not None else ""
            if lib not in LIB_TO_SOURCE_DB:
                continue
            source_db = LIB_TO_SOURCE_DB[lib]

            sig_ac = signature.attrib.get("ac", "").strip()
            entry = signature.find(f"{XML_NS}entry")
            ann_id = entry.attrib.get("ac", "").strip() if entry is not None else sig_ac

            locations = match.find(f"{XML_NS}locations")
            if locations is None:
                continue
            for loc in locations:
                start_s = loc.attrib.get("start")
                end_s = loc.attrib.get("end")
                if not start_s or not end_s:
                    continue
                try:
                    start = int(start_s)
                    end = int(end_s)
                except ValueError:
                    continue
                if end < start:
                    continue
                evalue = extract_evalue(loc.attrib)
                rep_to_ann[rep_id].append(
                    DomainAnn(
                        rep_id=rep_id,
                        start=start,
                        end=end,
                        source_db=source_db,
                        source_type=sig_type,
                        ann_id=ann_id,
                        sig_ac=sig_ac,
                        evalue=evalue,
                    )
                )

        protein.clear()

    return rep_to_ann


def overlap_len(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    s = max(a_start, b_start)
    e = min(a_end, b_end)
    return max(0, e - s + 1)


def reciprocal_overlap(a: DomainAnn, b: DomainAnn) -> float:
    ov = overlap_len(a.start, a.end, b.start, b.end)
    return ov / min(a.length, b.length) if min(a.length, b.length) > 0 else 0.0


def clean_domains(
    rep_to_ann: Dict[str, List[DomainAnn]],
    rep_seqs: Dict[str, str],
) -> Tuple[Dict[str, List[Domain]], Dict[str, List[DomainAnn]]]:
    cleaned: Dict[str, List[Domain]] = {}
    raw_filtered: Dict[str, List[DomainAnn]] = {}

    for rep_id, anns in rep_to_ann.items():
        seq = rep_seqs.get(rep_id, "")
        if not seq:
            continue

        valid = [a for a in anns if a.length >= 30 and a.end <= len(seq)]
        raw_filtered[rep_id] = valid
        if not valid:
            continue

        # Build graph by high overlap (reciprocal >= 0.5), keep best annotation per component.
        n = len(valid)
        adj = [[] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if reciprocal_overlap(valid[i], valid[j]) >= 0.5:
                    adj[i].append(j)
                    adj[j].append(i)

        comp_id = [-1] * n
        cid = 0
        for i in range(n):
            if comp_id[i] != -1:
                continue
            stack = [i]
            comp_id[i] = cid
            while stack:
                u = stack.pop()
                for v in adj[u]:
                    if comp_id[v] == -1:
                        comp_id[v] = cid
                        stack.append(v)
            cid += 1

        groups: Dict[int, List[DomainAnn]] = defaultdict(list)
        for idx, comp in enumerate(comp_id):
            groups[comp].append(valid[idx])

        def ann_rank(a: DomainAnn) -> Tuple[int, float, int, int]:
            return (
                TYPE_PRIORITY.get(a.source_type, 9),
                a.evalue,
                -a.length,
                a.start,
            )

        selected_anns = [min(group, key=ann_rank) for group in groups.values()]
        selected_anns.sort(key=lambda a: (a.start, a.end, a.ann_id))

        domains: List[Domain] = []
        for i, ann in enumerate(selected_anns, start=1):
            dom_id = f"D{i}"
            dom_seq = seq[ann.start - 1 : ann.end]
            domains.append(
                Domain(
                    rep_id=rep_id,
                    domain_id=dom_id,
                    start=ann.start,
                    end=ann.end,
                    source_db=ann.source_db,
                    source_type=ann.source_type,
                    ann_id=ann.ann_id,
                    evalue=ann.evalue,
                    sequence=dom_seq,
                )
            )
        cleaned[rep_id] = domains

    return cleaned, raw_filtered


def find_structure_assets(rep_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
    if not rep_dir.exists():
        return None, None
    pdbs = sorted(rep_dir.rglob("*.pdb"))
    jsons = sorted(rep_dir.rglob("*.json"))
    if not pdbs:
        return None, None

    def pdb_rank(p: Path) -> Tuple[int, str]:
        name = p.name.lower()
        if "rank_001" in name or "ranked_0" in name:
            return (0, name)
        if "model_1" in name:
            return (1, name)
        return (9, name)

    def json_rank(p: Path) -> Tuple[int, str]:
        name = p.name.lower()
        if "pae" in name:
            return (0, name)
        if "predicted_aligned_error" in name:
            return (1, name)
        return (9, name)

    pdb_path = sorted(pdbs, key=pdb_rank)[0]
    if not jsons:
        return pdb_path, None
    pae_path = sorted(jsons, key=json_rank)[0]
    return pdb_path, pae_path


def run_colabfold_for_missing(
    rep_ids: Sequence[str],
    rep_seqs: Dict[str, str],
    structures_root: Path,
    tmp_dir: Path,
    run_colabfold: bool,
    colabfold_bin: str,
) -> List[dict]:
    failures: List[dict] = []
    colabfold_path = shutil.which(colabfold_bin)

    for rep_id in rep_ids:
        rep_dir = structures_root / rep_id
        rep_dir.mkdir(parents=True, exist_ok=True)
        pdb_path, pae_path = find_structure_assets(rep_dir)
        if pdb_path and pae_path:
            continue

        if not run_colabfold:
            failures.append(
                {
                    "rep_id": rep_id,
                    "reason": "prediction_skipped",
                    "detail": "run_colabfold is false",
                }
            )
            continue

        if not colabfold_path:
            failures.append(
                {
                    "rep_id": rep_id,
                    "reason": "colabfold_batch_not_found",
                    "detail": f"binary={colabfold_bin}",
                }
            )
            continue

        seq = rep_seqs.get(rep_id, "")
        if not seq:
            failures.append({"rep_id": rep_id, "reason": "missing_sequence", "detail": ""})
            continue

        fasta = tmp_dir / f"{rep_id}.fa"
        with fasta.open("w") as f:
            f.write(f">{rep_id}\n{seq}\n")

        cmd = [colabfold_path, str(fasta), str(rep_dir)]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        except subprocess.CalledProcessError as exc:
            failures.append(
                {
                    "rep_id": rep_id,
                    "reason": "colabfold_failed",
                    "detail": (exc.stderr or exc.stdout or "").strip()[:400],
                }
            )
            continue

        pdb_path, pae_path = find_structure_assets(rep_dir)
        if not (pdb_path and pae_path):
            failures.append(
                {
                    "rep_id": rep_id,
                    "reason": "structure_or_pae_missing_after_colabfold",
                    "detail": "",
                }
            )

    return failures


def load_pae_matrix(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except Exception:
        return None

    def find_matrix(obj) -> Optional[np.ndarray]:
        if isinstance(obj, dict):
            for key in ("predicted_aligned_error", "pae"):
                if key in obj:
                    try:
                        arr = np.array(obj[key], dtype=float)
                        if arr.ndim == 2:
                            return arr
                    except Exception:
                        pass
            for v in obj.values():
                found = find_matrix(v)
                if found is not None:
                    return found
        elif isinstance(obj, list):
            try:
                arr = np.array(obj, dtype=float)
                if arr.ndim == 2:
                    return arr
            except Exception:
                pass
            for v in obj:
                found = find_matrix(v)
                if found is not None:
                    return found
        return None

    return find_matrix(data)


def parse_pdb_coords(path: Path) -> Dict[int, np.ndarray]:
    coords: Dict[int, np.ndarray] = {}
    with path.open() as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            try:
                resseq = int(line[22:26].strip())
                x = float(line[30:38].strip())
                y = float(line[38:46].strip())
                z = float(line[46:54].strip())
            except ValueError:
                continue
            if resseq not in coords:
                coords[resseq] = np.array([x, y, z], dtype=float)
    return coords


def count_contacts_between(
    residues_a: Sequence[int],
    residues_b: Sequence[int],
    coords: Dict[int, np.ndarray],
    threshold: float = 6.0,
) -> int:
    left = [(r, coords[r]) for r in residues_a if r in coords]
    right = [(r, coords[r]) for r in residues_b if r in coords]
    if not left or not right:
        return 0
    idx_a = np.array([x[0] for x in left], dtype=int)
    idx_b = np.array([x[0] for x in right], dtype=int)
    xyz_a = np.stack([x[1] for x in left], axis=0)
    xyz_b = np.stack([x[1] for x in right], axis=0)
    dists = np.linalg.norm(xyz_a[:, None, :] - xyz_b[None, :, :], axis=2)
    sep = np.abs(idx_a[:, None] - idx_b[None, :]) >= 6
    mask = (dists < threshold) & sep
    return int(mask.sum())


def count_contacts_within(
    residues: Sequence[int],
    coords: Dict[int, np.ndarray],
    threshold: float = 6.0,
) -> int:
    valid = [(r, coords[r]) for r in residues if r in coords]
    if len(valid) < 2:
        return 0
    idx = np.array([x[0] for x in valid], dtype=int)
    xyz = np.stack([x[1] for x in valid], axis=0)
    dists = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
    sep = np.abs(idx[:, None] - idx[None, :]) >= 6
    tri = np.triu(np.ones_like(dists, dtype=bool), k=1)
    mask = (dists < threshold) & sep & tri
    return int(mask.sum())


def mean_pae_within(residues: Sequence[int], pae: np.ndarray) -> float:
    n = pae.shape[0]
    idx = [r - 1 for r in residues if 1 <= r <= n]
    if not idx:
        return float("inf")
    sub = pae[np.ix_(idx, idx)]
    return float(np.mean(sub))


def mean_pae_between(residues_a: Sequence[int], residues_b: Sequence[int], pae: np.ndarray) -> float:
    n = pae.shape[0]
    idx_a = [r - 1 for r in residues_a if 1 <= r <= n]
    idx_b = [r - 1 for r in residues_b if 1 <= r <= n]
    if not idx_a or not idx_b:
        return float("inf")
    sub = pae[np.ix_(idx_a, idx_b)]
    return float(np.mean(sub))


def overlap_fraction(interval: Tuple[int, int], domain: Domain) -> float:
    ov = overlap_len(interval[0], interval[1], domain.start, domain.end)
    dom_len = domain.length
    if dom_len <= 0:
        return 0.0
    return ov / dom_len


def interpro_separation_pass(
    rep_raw: List[DomainAnn],
    dom_a: Domain,
    dom_b: Domain,
) -> bool:
    a_hits = []
    b_hits = []
    for ann in rep_raw:
        ann_iv = (ann.start, ann.end)
        ov_a = overlap_fraction(ann_iv, dom_a)
        ov_b = overlap_fraction(ann_iv, dom_b)
        if ov_a > 0.5 and overlap_len(ann.start, ann.end, dom_b.start, dom_b.end) == 0:
            a_hits.append(ann.ann_id)
        if ov_b > 0.5 and overlap_len(ann.start, ann.end, dom_a.start, dom_a.end) == 0:
            b_hits.append(ann.ann_id)
    for aa in a_hits:
        for bb in b_hits:
            if aa != bb:
                return True
    return False


def write_domain_slices(
    rep_id: str,
    domains: List[Domain],
    pdb_path: Path,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    atoms = []
    with pdb_path.open() as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM", "TER", "END")):
                atoms.append(line)

    for dom in domains:
        target = out_dir / f"{rep_id}_{dom.domain_id}.pdb"
        with target.open("w") as w:
            for line in atoms:
                if not line.startswith(("ATOM", "HETATM")):
                    continue
                try:
                    resseq = int(line[22:26].strip())
                except ValueError:
                    continue
                if dom.start <= resseq <= dom.end:
                    w.write(line)
            w.write("END\n")


def build_positive_pairs(
    rep_to_domains: Dict[str, List[Domain]],
    rep_to_raw: Dict[str, List[DomainAnn]],
    positive_originals_by_rep: Dict[str, List[dict]],
    structures_root: Path,
    domain_slices_root: Path,
) -> Tuple[List[PosPair], Dict[str, int], List[dict]]:
    positives: List[PosPair] = []
    stats = Counter()
    structure_status: List[dict] = []

    for rep_id, original_rows in positive_originals_by_rep.items():
        domains = rep_to_domains.get(rep_id, [])
        if len(domains) < 2:
            continue
        rep_dir = structures_root / rep_id
        pdb_path, pae_path = find_structure_assets(rep_dir)
        if not pdb_path or not pae_path:
            stats["rep_missing_structure_or_pae"] += 1
            structure_status.append(
                {
                    "rep_id": rep_id,
                    "status": "missing_structure_or_pae",
                    "pdb_path": str(pdb_path) if pdb_path else "",
                    "pae_path": str(pae_path) if pae_path else "",
                }
            )
            continue

        pae = load_pae_matrix(pae_path)
        if pae is None or pae.ndim != 2:
            stats["rep_bad_pae"] += 1
            structure_status.append(
                {
                    "rep_id": rep_id,
                    "status": "bad_pae",
                    "pdb_path": str(pdb_path),
                    "pae_path": str(pae_path),
                }
            )
            continue
        coords = parse_pdb_coords(pdb_path)
        if not coords:
            stats["rep_no_coords"] += 1
            structure_status.append(
                {
                    "rep_id": rep_id,
                    "status": "no_coords",
                    "pdb_path": str(pdb_path),
                    "pae_path": str(pae_path),
                }
            )
            continue

        write_domain_slices(rep_id, domains, pdb_path, domain_slices_root / rep_id)
        structure_status.append(
            {
                "rep_id": rep_id,
                "status": "ok",
                "pdb_path": str(pdb_path),
                "pae_path": str(pae_path),
            }
        )

        rep_raw = rep_to_raw.get(rep_id, [])
        for dom_a, dom_b in combinations(domains, 2):
            residues_a = list(range(dom_a.start, dom_a.end + 1))
            residues_b = list(range(dom_b.start, dom_b.end + 1))

            mean_a = mean_pae_within(residues_a, pae)
            mean_b = mean_pae_within(residues_b, pae)
            mean_ab = mean_pae_between(residues_a, residues_b, pae)
            inter_c = count_contacts_between(residues_a, residues_b, coords)
            intra_a = count_contacts_within(residues_a, coords)
            intra_b = count_contacts_within(residues_b, coords)
            sep_ok = interpro_separation_pass(rep_raw, dom_a, dom_b)

            stats["pair_total_checked"] += 1
            if not (mean_a < 8 and mean_b < 8 and mean_ab < 8):
                stats["pair_fail_pae"] += 1
                continue
            if inter_c <= 25:
                stats["pair_fail_inter_contacts"] += 1
                continue
            if not (inter_c > intra_a and inter_c > intra_b):
                stats["pair_fail_inter_vs_intra"] += 1
                continue
            if not sep_ok:
                stats["pair_fail_interpro_sep"] += 1
                continue

            stats["pair_pass_filters"] += 1
            for row in original_rows:
                original_id = row["original_id"]
                taxon = row["taxon"]
                pairid = f"{original_id}_{dom_a.domain_id}:{original_id}_{dom_b.domain_id}"
                positives.append(
                    PosPair(
                        pairid=pairid,
                        hash_value=f"{rep_id[-2:]}:{rep_id[-2:]}",
                        length_pair=f"{dom_a.length}:{dom_b.length}",
                        taxon=taxon,
                        rep_id=rep_id,
                        mean_pae_a=mean_a,
                        mean_pae_b=mean_b,
                        mean_pae_ab=mean_ab,
                        inter_contacts=inter_c,
                        intra_a=intra_a,
                        intra_b=intra_b,
                        seq_a=dom_a.sequence,
                        seq_b=dom_b.sequence,
                    )
                )
    return positives, dict(stats), structure_status


def read_string_edges(
    path: Path,
    threshold: int,
) -> List[Tuple[str, str]]:
    edges: List[Tuple[str, str]] = []
    if not path.exists():
        return edges
    with path.open() as f:
        header = f.readline().strip().split()
        if not header:
            return edges
        idx_map = {c: i for i, c in enumerate(header)}
        required = ("protein1", "protein2", "combined_score")
        if any(c not in idx_map for c in required):
            return edges
        i1, i2, iscore = idx_map["protein1"], idx_map["protein2"], idx_map["combined_score"]
        for raw in f:
            parts = raw.strip().split()
            if len(parts) <= max(i1, i2, iscore):
                continue
            try:
                score = int(parts[iscore])
            except ValueError:
                continue
            if score < threshold:
                continue
            a = parts[i1]
            b = parts[i2]
            if a == b:
                continue
            if a > b:
                a, b = b, a
            edges.append((a, b))
    return edges


def build_string_graph(
    string_dir: Path,
    taxids: Sequence[str],
    links_threshold: int,
    physical_threshold: int,
) -> Dict[str, Dict[str, set]]:
    graph_by_taxon: Dict[str, Dict[str, set]] = {}
    for taxid in sorted(set(taxids)):
        if taxid == "NA":
            continue
        links_file = string_dir / f"{taxid}.protein.links.full.v12.0.txt"
        phys_file = string_dir / f"{taxid}.protein.physical.links.full.v12.0.txt"
        edges = read_string_edges(links_file, links_threshold)
        edges.extend(read_string_edges(phys_file, physical_threshold))
        adj: Dict[str, set] = defaultdict(set)
        for a, b in edges:
            adj[a].add(b)
            adj[b].add(a)
        graph_by_taxon[taxid] = adj
    return graph_by_taxon


def deterministic_pick_domain(domains: List[Domain], key: str) -> Domain:
    if len(domains) == 1:
        return domains[0]
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    idx = int(digest[:16], 16) % len(domains)
    return domains[idx]


def build_negative_candidates(
    sampled_original_rows: List[dict],
    rep_to_domains: Dict[str, List[Domain]],
    string_graph: Dict[str, Dict[str, set]],
) -> Tuple[List[NegPair], Dict[str, int], Dict[str, List[str]]]:
    stats = Counter()
    by_taxon: Dict[str, List[dict]] = defaultdict(list)
    for row in sampled_original_rows:
        by_taxon[row["taxon"]].append(row)

    negs: List[NegPair] = []
    eligible_by_taxon: Dict[str, List[str]] = defaultdict(list)

    for taxon, rows in sorted(by_taxon.items()):
        if taxon == "NA":
            continue
        adj = string_graph.get(taxon, {})
        for row in rows:
            original_id = row["original_id"]
            rep_id = row["rep_id"]
            if rep_id not in rep_to_domains or len(rep_to_domains[rep_id]) == 0:
                continue
            deg = len(adj.get(original_id, set()))
            if deg >= 5:
                eligible_by_taxon[taxon].append(original_id)
        eligible = sorted(set(eligible_by_taxon[taxon]))
        stats[f"eligible_{taxon}"] = len(eligible)

        orig_to_rep = {r["original_id"]: r["rep_id"] for r in rows}
        for a, b in combinations(eligible, 2):
            if b in adj.get(a, set()):
                continue
            rep_a = orig_to_rep[a]
            rep_b = orig_to_rep[b]
            dom_a = deterministic_pick_domain(rep_to_domains[rep_a], f"{a}|{b}|A")
            dom_b = deterministic_pick_domain(rep_to_domains[rep_b], f"{a}|{b}|B")
            pairid = f"{a}_{dom_a.domain_id}:{b}_{dom_b.domain_id}"
            negs.append(
                NegPair(
                    pairid=pairid,
                    hash_value=f"{rep_a[-2:]}:{rep_b[-2:]}",
                    length_pair=f"{dom_a.length}:{dom_b.length}",
                    taxon=taxon,
                    rep_id_a=rep_a,
                    rep_id_b=rep_b,
                    string_filter_pass=1,
                    seq_a=dom_a.sequence,
                    seq_b=dom_b.sequence,
                )
            )
    stats["negative_candidates_total"] = len(negs)
    return negs, dict(stats), eligible_by_taxon


def seq_identity_cov(seq_a: str, seq_b: str) -> Tuple[float, float]:
    if not seq_a or not seq_b:
        return 0.0, 0.0
    len_a = len(seq_a)
    len_b = len(seq_b)
    cov = min(len_a, len_b) / max(len_a, len_b)
    sim = SequenceMatcher(None, seq_a, seq_b).ratio()
    return sim, cov


def cluster_unique_sequences(unique_sequences: Sequence[str], threshold: float) -> Dict[str, int]:
    reps: List[Tuple[int, str]] = []
    seq_to_cluster: Dict[str, int] = {}
    next_cid = 1
    for seq in unique_sequences:
        assigned = None
        for cid, rep_seq in reps:
            sim, cov = seq_identity_cov(seq, rep_seq)
            if cov >= 0.8 and sim >= threshold:
                assigned = cid
                break
        if assigned is None:
            assigned = next_cid
            next_cid += 1
            reps.append((assigned, seq))
        seq_to_cluster[seq] = assigned
    return seq_to_cluster


def pair_cluster_ids_from_sequences(
    pair_seq_tuples: Sequence[Tuple[str, str]],
    threshold: float,
) -> List[int]:
    uniq = sorted(set([s for tup in pair_seq_tuples for s in tup]))
    seq_to_c = cluster_unique_sequences(uniq, threshold)
    key_to_cluster: Dict[Tuple[int, int], int] = {}
    next_cid = 1
    out = []
    for a, b in pair_seq_tuples:
        ca = seq_to_c[a]
        cb = seq_to_c[b]
        key = (ca, cb) if ca <= cb else (cb, ca)
        if key not in key_to_cluster:
            key_to_cluster[key] = next_cid
            next_cid += 1
        out.append(key_to_cluster[key])
    return out


def dedup_positive_pairs_at_50(positives: List[PosPair]) -> List[PosPair]:
    if not positives:
        return []
    seq_pairs = [(p.seq_a, p.seq_b) for p in positives]
    clusters = pair_cluster_ids_from_sequences(seq_pairs, threshold=0.5)
    keep_by_cluster: Dict[int, PosPair] = {}
    for p, cid in zip(positives, clusters):
        if cid not in keep_by_cluster:
            keep_by_cluster[cid] = p
    return list(keep_by_cluster.values())


def assign_pair_clusters_30_pos(positives: List[PosPair]) -> None:
    if not positives:
        return
    seq_pairs = [(p.seq_a, p.seq_b) for p in positives]
    clusters = pair_cluster_ids_from_sequences(seq_pairs, threshold=0.3)
    for p, cid in zip(positives, clusters):
        p.cluster = cid


def assign_pair_clusters_30_neg(negatives: List[NegPair]) -> None:
    if not negatives:
        return
    seq_pairs = [(p.seq_a, p.seq_b) for p in negatives]
    clusters = pair_cluster_ids_from_sequences(seq_pairs, threshold=0.3)
    for p, cid in zip(negatives, clusters):
        p.cluster = cid


def downsample_neg_clusters(
    negatives: List[NegPair],
    target_cluster_count: int,
    seed: int,
) -> List[NegPair]:
    if target_cluster_count <= 0 or not negatives:
        return []
    by_cluster: Dict[int, List[NegPair]] = defaultdict(list)
    for p in negatives:
        by_cluster[p.cluster].append(p)
    all_c = sorted(by_cluster.keys())
    if len(all_c) <= target_cluster_count:
        return negatives
    rng = random.Random(seed)
    selected = set(rng.sample(all_c, target_cluster_count))
    out = []
    for c in selected:
        out.extend(by_cluster[c])
    return out


def write_outputs(
    outputs_dir: Path,
    domain_rows: List[dict],
    positives: List[PosPair],
    negatives: List[NegPair],
) -> None:
    domain_path = outputs_dir / "domain_table.tsv"
    write_tsv(
        domain_path,
        domain_rows,
        [
            "protein_id",
            "rep_id",
            "taxon",
            "domain_id",
            "start",
            "end",
            "source_db",
            "source_type",
        ],
    )

    pos_path = outputs_dir / "posi_all.csv"
    with pos_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "PAIRID",
                "HASH",
                "CLUSTER",
                "LEN",
                "TAXON",
                "REP_ID",
                "MEAN_PAE_A",
                "MEAN_PAE_B",
                "MEAN_PAE_AB",
                "INTER_CONTACTS",
                "INTRA_A",
                "INTRA_B",
            ],
        )
        writer.writeheader()
        for p in positives:
            writer.writerow(
                {
                    "PAIRID": p.pairid,
                    "HASH": p.hash_value,
                    "CLUSTER": p.cluster,
                    "LEN": p.length_pair,
                    "TAXON": p.taxon,
                    "REP_ID": p.rep_id,
                    "MEAN_PAE_A": f"{p.mean_pae_a:.4f}",
                    "MEAN_PAE_B": f"{p.mean_pae_b:.4f}",
                    "MEAN_PAE_AB": f"{p.mean_pae_ab:.4f}",
                    "INTER_CONTACTS": p.inter_contacts,
                    "INTRA_A": p.intra_a,
                    "INTRA_B": p.intra_b,
                }
            )

    neg_path = outputs_dir / "nega_all.csv"
    with neg_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "PAIRID",
                "HASH",
                "CLUSTER",
                "LEN",
                "TAXON",
                "REP_ID_A",
                "REP_ID_B",
                "STRING_FILTER_PASS",
            ],
        )
        writer.writeheader()
        for p in negatives:
            writer.writerow(
                {
                    "PAIRID": p.pairid,
                    "HASH": p.hash_value,
                    "CLUSTER": p.cluster,
                    "LEN": p.length_pair,
                    "TAXON": p.taxon,
                    "REP_ID_A": p.rep_id_a,
                    "REP_ID_B": p.rep_id_b,
                    "STRING_FILTER_PASS": p.string_filter_pass,
                }
            )


def build_domain_rows(
    positive_original_rows: List[dict],
    rep_to_domains: Dict[str, List[Domain]],
) -> List[dict]:
    rows: List[dict] = []
    for row in positive_original_rows:
        original = row["original_id"]
        rep_id = row["rep_id"]
        taxon = row["taxon"]
        domains = rep_to_domains.get(rep_id, [])
        for d in domains:
            rows.append(
                {
                    "protein_id": original,
                    "rep_id": rep_id,
                    "taxon": taxon,
                    "domain_id": d.domain_id,
                    "start": d.start,
                    "end": d.end,
                    "source_db": d.source_db,
                    "source_type": d.source_type,
                }
            )
    return rows


def write_qc_report(
    report_path: Path,
    counts: Dict[str, int],
    struct_failures: List[dict],
    struct_status: List[dict],
    pos_stats: Dict[str, int],
    neg_stats: Dict[str, int],
    validations: Dict[str, dict],
) -> None:
    total_rep = counts.get("pilot_rep_count", 0)
    ok_rep = sum(1 for r in struct_status if r.get("status") == "ok")
    cov = (ok_rep / total_rep * 100.0) if total_rep else 0.0

    lines = []
    lines.append("# Pilot DDI QC Report")
    lines.append("")
    lines.append("## Summary")
    lines.append(f"- Pilot sampled originals (non-NA): {counts.get('pilot_original_non_na', 0)}")
    lines.append(f"- Pilot reps: {total_rep}")
    lines.append(f"- Positive original universe (includes NA sharing pilot reps): {counts.get('positive_original_universe', 0)}")
    lines.append(f"- NA originals in positive universe: {counts.get('positive_na_originals', 0)}")
    lines.append(f"- Structure+PAE coverage on pilot reps: {ok_rep}/{total_rep} ({cov:.2f}%)")
    lines.append(f"- Positive pairs final: {counts.get('positive_final', 0)}")
    lines.append(f"- Negative pairs final: {counts.get('negative_final', 0)}")
    lines.append(f"- Reps with >=2 cleaned domains: {counts.get('multi_domain_rep_count', 0)}")
    lines.append(f"- Domain rows in output: {counts.get('domain_rows', 0)}")
    lines.append("")
    lines.append("## Positive Filters")
    for k in sorted(pos_stats):
        lines.append(f"- {k}: {pos_stats[k]}")
    lines.append("")
    lines.append("## Negative Construction")
    for k in sorted(neg_stats):
        lines.append(f"- {k}: {neg_stats[k]}")
    lines.append("")
    lines.append("## Structure Failures")
    lines.append(f"- failures recorded: {len(struct_failures)}")
    for row in struct_failures[:30]:
        lines.append(f"- {row.get('rep_id','')} | {row.get('reason','')} | {row.get('detail','')}")
    if len(struct_failures) > 30:
        lines.append(f"- ... ({len(struct_failures)-30} more)")
    lines.append("")
    lines.append("## Notes")
    lines.append("- NA proteins are excluded from negative sampling by design in this pilot.")
    lines.append("- Pair clustering is implemented with SequenceMatcher similarity for pilot practicality.")
    lines.append("")
    lines.append("## Acceptance Checks")
    for key in sorted(validations):
        info = validations[key]
        lines.append(
            f"- {key}: status={info.get('status','unknown')} detail={info.get('detail','')}"
        )
    report_path.write_text("\n".join(lines) + "\n")


def parse_pairid_side(side: str) -> Tuple[str, str]:
    # side format: {original_id}_{domain_id}, where original_id can contain dots.
    if "_" not in side:
        return side, ""
    original_id, domain_id = side.rsplit("_", 1)
    return original_id, domain_id


def run_validations(
    positives: List[PosPair],
    negatives: List[NegPair],
    counts: Dict[str, int],
    string_graph: Dict[str, Dict[str, set]],
) -> Dict[str, dict]:
    out: Dict[str, dict] = {}

    total_rep = counts.get("pilot_rep_count", 0)
    struct_ok_rep = counts.get("structure_ok_rep", 0)
    cov = (struct_ok_rep / total_rep * 100.0) if total_rep else 0.0
    out["structure_coverage_ge_95pct"] = {
        "status": "pass" if cov >= 95.0 else "fail",
        "detail": f"{struct_ok_rep}/{total_rep} ({cov:.2f}%)",
    }

    min_domain_len = counts.get("min_domain_len", 0)
    out["domain_length_ge_30"] = {
        "status": "pass" if (min_domain_len >= 30 or counts.get("domain_rows", 0) == 0) else "fail",
        "detail": f"min_domain_len={min_domain_len}",
    }

    if positives:
        sample = positives[: min(100, len(positives))]
        ok = True
        for p in sample:
            left, right = p.pairid.split(":")
            o1, _ = parse_pairid_side(left)
            o2, _ = parse_pairid_side(right)
            cond = (
                (o1 == o2)
                and (p.mean_pae_a < 8)
                and (p.mean_pae_b < 8)
                and (p.mean_pae_ab < 8)
                and (p.inter_contacts > 25)
                and (p.inter_contacts > p.intra_a)
                and (p.inter_contacts > p.intra_b)
            )
            if not cond:
                ok = False
                break
        out["positive_pair_rule_check"] = {
            "status": "pass" if ok else "fail",
            "detail": f"checked={len(sample)}",
        }
    else:
        out["positive_pair_rule_check"] = {"status": "skip", "detail": "no positive pairs"}

    if negatives:
        sample = negatives[: min(100, len(negatives))]
        ok = True
        for n in sample:
            left, right = n.pairid.split(":")
            o1, _ = parse_pairid_side(left)
            o2, _ = parse_pairid_side(right)
            if o1 == o2:
                ok = False
                break
            tax = n.taxon
            adj = string_graph.get(tax, {})
            if o2 in adj.get(o1, set()) or o1 in adj.get(o2, set()):
                ok = False
                break
        out["negative_pair_rule_check"] = {
            "status": "pass" if ok else "fail",
            "detail": f"checked={len(sample)}",
        }
    else:
        out["negative_pair_rule_check"] = {"status": "skip", "detail": "no negative pairs"}

    pos_clusters = len(set([p.cluster for p in positives])) if positives else 0
    neg_clusters = len(set([n.cluster for n in negatives])) if negatives else 0
    if pos_clusters == 0 and neg_clusters == 0:
        status = "skip"
    elif pos_clusters == 0:
        status = "fail"
    else:
        ratio_diff = abs(neg_clusters - pos_clusters) / pos_clusters
        status = "pass" if ratio_diff <= 0.05 else "fail"
    out["cluster_ratio_1_to_1_pm5pct"] = {
        "status": status,
        "detail": f"pos_clusters={pos_clusters}, neg_clusters={neg_clusters}",
    }

    return out


def main() -> None:
    args = parse_args()

    base_dir = Path(args.base_dir)
    run_root = base_dir / "ddi_build" / args.pilot_date
    dirs = ensure_dirs(run_root)

    rep_fasta = Path(args.rep_fasta)
    mapping_tsv = Path(args.mapping_tsv)
    interpro_xml = Path(args.interpro_xml)
    string_dir = Path(args.string_dir)

    rep_seqs = read_fasta(rep_fasta)
    valid_reps = set(rep_seqs.keys())

    index_rows, rep_to_rows = load_mapping(mapping_tsv, valid_reps)
    write_tsv(
        dirs["index"] / "rep_original_taxon.tsv",
        index_rows,
        ["original_id", "rep_id", "taxon"],
    )

    sampled_non_na = sample_originals(index_rows, args.per_taxon, args.seed)
    sampled_non_na_sorted = sorted(sampled_non_na, key=lambda x: (x["taxon"], x["original_id"]))
    write_tsv(
        dirs["index"] / "pilot_original_ids.tsv",
        sampled_non_na_sorted,
        ["original_id", "rep_id", "taxon"],
    )

    pilot_rep_ids = sorted({r["rep_id"] for r in sampled_non_na_sorted})
    write_tsv(
        dirs["index"] / "pilot_rep_ids.tsv",
        [{"rep_id": rid} for rid in pilot_rep_ids],
        ["rep_id"],
    )

    # Positive universe: all original IDs (including NA) sharing sampled pilot reps.
    positive_original_rows = []
    for rep_id in pilot_rep_ids:
        positive_original_rows.extend(rep_to_rows.get(rep_id, []))
    positive_original_rows = sorted(
        positive_original_rows, key=lambda x: (x["taxon"], x["original_id"], x["rep_id"])
    )
    write_tsv(
        dirs["index"] / "positive_original_ids_with_na.tsv",
        positive_original_rows,
        ["original_id", "rep_id", "taxon"],
    )

    # Structure stage
    failures = run_colabfold_for_missing(
        rep_ids=pilot_rep_ids,
        rep_seqs=rep_seqs,
        structures_root=dirs["structures"],
        tmp_dir=dirs["tmp"],
        run_colabfold=args.run_colabfold,
        colabfold_bin=args.colabfold_bin,
    )
    write_tsv(
        dirs["structures"] / "failed_structure.tsv",
        failures,
        ["rep_id", "reason", "detail"],
    )

    # Parse domains from InterPro XML for pilot reps only.
    rep_to_ann = parse_interpro_domains(interpro_xml, set(pilot_rep_ids))
    rep_to_domains, rep_to_raw = clean_domains(rep_to_ann, rep_seqs)

    # Domain table rows for positive universe (includes NA).
    domain_rows = build_domain_rows(positive_original_rows, rep_to_domains)

    # Build positives.
    pos_originals_by_rep: Dict[str, List[dict]] = defaultdict(list)
    for row in positive_original_rows:
        pos_originals_by_rep[row["rep_id"]].append(row)
    positives_raw, pos_stats, struct_status = build_positive_pairs(
        rep_to_domains=rep_to_domains,
        rep_to_raw=rep_to_raw,
        positive_originals_by_rep=pos_originals_by_rep,
        structures_root=dirs["structures"],
        domain_slices_root=dirs["domain_slices"],
    )

    positives_50 = dedup_positive_pairs_at_50(positives_raw)
    assign_pair_clusters_30_pos(positives_50)

    # Build negatives from sampled non-NA originals.
    sampled_taxa = sorted({r["taxon"] for r in sampled_non_na_sorted if r["taxon"] != "NA"})
    string_graph = build_string_graph(
        string_dir=string_dir,
        taxids=sampled_taxa,
        links_threshold=args.links_threshold,
        physical_threshold=args.physical_threshold,
    )
    negatives_raw, neg_stats, _eligible = build_negative_candidates(
        sampled_original_rows=sampled_non_na_sorted,
        rep_to_domains=rep_to_domains,
        string_graph=string_graph,
    )
    assign_pair_clusters_30_neg(negatives_raw)
    pos_cluster_count = len(set([p.cluster for p in positives_50])) if positives_50 else 0
    negatives_final = downsample_neg_clusters(negatives_raw, pos_cluster_count, args.seed)

    # Write outputs.
    write_outputs(
        outputs_dir=dirs["outputs"],
        domain_rows=domain_rows,
        positives=positives_50,
        negatives=negatives_final,
    )

    counts = {
        "pilot_original_non_na": len(sampled_non_na_sorted),
        "pilot_rep_count": len(pilot_rep_ids),
        "positive_original_universe": len(positive_original_rows),
        "positive_na_originals": sum(1 for r in positive_original_rows if r["taxon"] == "NA"),
        "multi_domain_rep_count": sum(1 for rep in rep_to_domains if len(rep_to_domains[rep]) >= 2),
        "domain_rows": len(domain_rows),
        "min_domain_len": min((int(row["end"]) - int(row["start"]) + 1 for row in domain_rows), default=0),
        "structure_ok_rep": sum(1 for r in struct_status if r.get("status") == "ok"),
        "positive_raw": len(positives_raw),
        "positive_final": len(positives_50),
        "negative_raw": len(negatives_raw),
        "negative_final": len(negatives_final),
    }
    validations = run_validations(
        positives=positives_50,
        negatives=negatives_final,
        counts=counts,
        string_graph=string_graph,
    )
    with (dirs["reports"] / "summary_counts.json").open("w") as f:
        json.dump(
            {
                "counts": counts,
                "positive_stats": pos_stats,
                "negative_stats": neg_stats,
                "validations": validations,
            },
            f,
            indent=2,
            sort_keys=True,
        )

    write_qc_report(
        report_path=dirs["reports"] / "qc_report.md",
        counts=counts,
        struct_failures=failures,
        struct_status=struct_status,
        pos_stats=pos_stats,
        neg_stats=neg_stats,
        validations=validations,
    )

    print("DDI pilot build completed.")
    print(f"Run root: {dirs['root']}")
    print(f"Positive pairs final: {len(positives_50)}")
    print(f"Negative pairs final: {len(negatives_final)}")


if __name__ == "__main__":
    main()
