#!/usr/bin/env python3
"""Assign traceable broad functional classes to exact-sequence atlas nodes."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("./ecoli-phage/neibu/protein_atlas")
FUNCTIONS = (
    "Genome maintenance",
    "Gene expression",
    "Defense and stress",
    "Membrane and transport",
    "Metabolism",
    "Cell processes and signaling",
    "Other characterized",
    "Uncharacterized",
)
COG_GROUPS = {
    "Defense and stress": set("V"),
    "Genome maintenance": set("BLX"),
    "Gene expression": set("AJK"),
    "Membrane and transport": set("MNPUW"),
    "Metabolism": set("CEFGHIQ"),
    "Cell processes and signaling": set("DOT"),
    "Other characterized": set("R"),
}
KEYWORDS = {
    "Defense and stress": (
        r"\bdefen[cs]e\b",
        r"\brestriction\b",
        r"\bcrispr\b",
        r"\bcas\d*\b",
        r"\btoxin\b",
        r"\bantitoxin\b",
        r"\bimmunity\b",
        r"\babortive infection\b",
        r"\bbacteriocin\b",
        r"\bretron\b",
        r"\bcbass\b",
        r"\bgabija\b",
        r"\bshedu\b",
        r"\bbrex\b",
        r"\bdisarm\b",
    ),
    "Genome maintenance": (
        r"\bdna\b",
        r"\breplication\b",
        r"\brecombin",
        r"\brepair\b",
        r"\bhelicase\b",
        r"\bnuclease\b",
        r"\bendonuclease\b",
        r"\bexonuclease\b",
        r"\btopoisomerase\b",
        r"\bgyrase\b",
        r"\btranspos",
        r"\bintegrase\b",
        r"\bresolvase\b",
        r"\bchromosome\b",
        r"\bplasmid\b",
        r"\bmobile element\b",
        r"\bprophage\b",
    ),
    "Gene expression": (
        r"\brna\b",
        r"\bribosom",
        r"\btranscription",
        r"\btranslation",
        r"\btrna\b",
        r"\brrna\b",
        r"\baminoacyl",
        r"\belongation factor\b",
        r"\brelease factor\b",
        r"\bribosome\b",
        r"\bhelix-turn-helix\b",
        r"\btranscriptional regulator\b",
        r"\bdna-binding protein\b",
        r"\blys[rR]\b",
    ),
    "Membrane and transport": (
        r"\bmembrane\b",
        r"\btransport",
        r"\bpermease\b",
        r"\bchannel\b",
        r"\befflux\b",
        r"\bporin\b",
        r"\bsecretion\b",
        r"\blipoprotein\b",
        r"\bcell wall\b",
        r"\bpeptidoglycan\b",
        r"\bflagell",
        r"\bfimbri",
        r"\bpilin\b",
        r"\bpilus\b",
        r"\bchemotaxis\b",
        r"\batp-binding cassette\b",
        r"\bcytochrome\b",
        r"\bsurface protein\b",
    ),
    "Cell processes and signaling": (
        r"\bsignal",
        r"\bsensor\b",
        r"\bresponse regulator\b",
        r"\bregulatory protein\b",
        r"\btwo-component\b",
        r"\bggdef\b",
        r"\beal domain\b",
        r"\bcell division\b",
        r"\bcell cycle\b",
        r"\bchaperon",
        r"\bheat shock\b",
        r"\bprotease\b",
        r"\bprotein turnover\b",
    ),
    "Metabolism": (
        r"\bmetabol",
        r"\bbiosynth",
        r"\bcatabol",
        r"\bdehydrogenase\b",
        r"\breductase\b",
        r"\boxidase\b",
        r"\boxidoreductase\b",
        r"\btransferase\b",
        r"\bsynthase\b",
        r"\bsynthetase\b",
        r"\bhydrolase\b",
        r"\blyase\b",
        r"\bisomerase\b",
        r"\bepimerase\b",
        r"\bphosphatase\b",
        r"\bkinase\b",
        r"\bligase\b",
        r"\bdeaminase\b",
        r"\bdecarboxylase\b",
        r"\boxygenase\b",
        r"\baldolase\b",
        r"\b[a-z0-9-]+ase\b",
    ),
}
UNKNOWN_PATTERNS = (
    r"\bhypothetical protein\b",
    r"\buncharacteri[sz]ed protein\b",
    r"\bprotein of unknown function\b",
    r"\bunknown function\b",
    r"\bduf\d*\b",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all-proteins",
        type=Path,
        default=ROOT / "data/all_proteins.csv",
    )
    parser.add_argument(
        "--node-csv",
        type=Path,
        default=ROOT / "analysis/atlas_nodes_esm2.csv",
    )
    parser.add_argument("--name", default="esm2")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "analysis")
    return parser.parse_args()


def split_values(value: str) -> list[str]:
    return [item.strip() for item in value.split(";") if item.strip()]


def joined_unique(values: list[str], limit: int = 30) -> str:
    unique = sorted(
        {
            item
            for value in values
            for item in split_values(value)
            if item and item != "-"
        }
    )
    return ";".join(unique[:limit])


def classify(
    cog_category: str,
    description: str,
    preferred_name: str,
    pfams: str,
    kegg_pathway: str,
) -> tuple[str, str]:
    cog_letters = {
        letter
        for letter in cog_category.upper()
        if "A" <= letter <= "Z"
    }
    informative_cog = cog_letters - {"S"}
    for function in (
        "Defense and stress",
        "Genome maintenance",
        "Gene expression",
        "Membrane and transport",
        "Metabolism",
        "Cell processes and signaling",
        "Other characterized",
    ):
        hits = sorted(informative_cog & COG_GROUPS[function])
        if hits:
            return function, f"COG:{''.join(hits)}"

    text = " ".join(
        (description, preferred_name, pfams, kegg_pathway)
    ).lower()
    for function in (
        "Defense and stress",
        "Genome maintenance",
        "Gene expression",
        "Membrane and transport",
        "Cell processes and signaling",
        "Metabolism",
    ):
        for pattern in KEYWORDS[function]:
            if re.search(pattern, text, flags=re.IGNORECASE):
                return function, f"keyword:{pattern}"

    has_annotation = bool(
        description.strip()
        or preferred_name.strip()
        or pfams.strip()
        or kegg_pathway.strip()
    )
    unknown_only = (
        not has_annotation
        or any(
            re.search(pattern, text, flags=re.IGNORECASE)
            for pattern in UNKNOWN_PATTERNS
        )
        or cog_letters == {"S"}
    )
    if unknown_only:
        return "Uncharacterized", "unknown_or_missing"
    return "Other characterized", "characterized_other"


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    by_representative: dict[str, list[dict[str, str]]] = defaultdict(list)
    with args.all_proteins.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            by_representative[row["exact_representative_id"]].append(row)

    with args.node_csv.open("r", encoding="utf-8", newline="") as handle:
        nodes = list(csv.DictReader(handle))
    if not nodes:
        raise ValueError(f"No atlas nodes found in {args.node_csv}")

    output_rows: list[dict[str, object]] = []
    for node in nodes:
        representative_id = node["representative_id"]
        members = by_representative.get(representative_id, [])
        if not members:
            raise ValueError(f"No source annotations for {representative_id}")
        aggregate = {
            field: joined_unique([member[field] for member in members])
            for field in (
                "description",
                "preferred_name",
                "cog_category",
                "pfams",
                "eggnog_ogs",
                "gos",
                "kegg_ko",
                "kegg_pathway",
                "defense_annotation",
            )
        }
        primary_function, evidence = classify(
            aggregate["cog_category"],
            aggregate["description"],
            aggregate["preferred_name"],
            aggregate["pfams"],
            aggregate["kegg_pathway"],
        )
        output_rows.append(
            {
                "representative_id": representative_id,
                "species": node["species"],
                "umap_1": node["umap_1"],
                "umap_2": node["umap_2"],
                "member_count": node["member_count"],
                "strain_count": node["strain_count"],
                "ppi_degree": node["ppi_degree"],
                "ppi_weighted_degree": node["ppi_weighted_degree"],
                "ppi_max_probability": node["ppi_max_probability"],
                "primary_function": primary_function,
                "classification_evidence": evidence,
                **aggregate,
                "member_ids": node["member_ids"],
            }
        )

    output_path = (
        args.output_dir / f"functional_annotations_{args.name}.csv"
    )
    fieldnames = list(output_rows[0])
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)

    by_species = {
        species: Counter(
            str(row["primary_function"])
            for row in output_rows
            if row["species"] == species
        )
        for species in ("BL21", "KP", "VP")
    }
    evidence_counts = Counter(
        str(row["classification_evidence"]).split(":", 1)[0]
        for row in output_rows
    )
    summary = {
        "atlas_name": args.name,
        "node_count": len(output_rows),
        "represented_original_proteins": sum(
            int(row["member_count"]) for row in output_rows
        ),
        "functions": list(FUNCTIONS),
        "counts_by_species": {
            species: dict(counter) for species, counter in by_species.items()
        },
        "classification_evidence_type": dict(evidence_counts),
        "annotation_sources": {
            "BL21": "exact sequence matches to the local BL21 reference protein FASTA",
            "KP_VP": (
                "local eggNOG workbooks: COG, description, PFAM, GO, KEGG, "
                "and defense annotations"
            ),
        },
        "output": str(output_path),
    }
    summary_path = (
        args.output_dir / f"functional_annotations_summary_{args.name}.json"
    )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
