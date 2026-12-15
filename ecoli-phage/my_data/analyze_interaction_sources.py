#!/usr/bin/env python3
"""Summarize interaction sources and evidence directness for my_data.

This script intentionally uses only the Python standard library because the
current runtime does not have pandas/openpyxl installed.
"""

from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile


BASE = Path(__file__).resolve().parent
OUT = BASE / "source_analysis"

ECOLI_TAXIDS = {
    "562",      # Escherichia coli
    "83333",    # E. coli K-12
    "316407",   # E. coli K-12 W3110
    "511145",
    "595496",   # E. coli BW2952
    "199310",
    "386585",
    "155864",
    "585034",
    "585056",
    "585057",
}

CANONICAL_TSVS = [
    ("BIOGRID", BASE / "BIOGRID" / "BIOGRID_phage_bacteria.txt"),
    ("IMEx phage-bacteria", BASE / "IMEx" / "ppi_phage_bacteria_old_format_processed.tsv"),
    ("IMEx phage-phage", BASE / "IMEx" / "ppi_phage_phage_old_format_processed.tsv"),
    ("IntAct Ecoli-Ecoli", BASE / "IntAct" / "ppi_ecoli_ecoli_processed.tsv"),
    ("IntAct Ecoli-Phage", BASE / "IntAct" / "ppi_ecoli_phage_strict.tsv"),
    ("IntAct Phage-Phage", BASE / "IntAct" / "ppi_phage_phage.tsv"),
    ("STRING links700+physical500", BASE / "STRING" / "ppi_filtered" / "ALL_ppi_links700_plus_physical500.tsv"),
]


def clean_header(value: str) -> str:
    return (value or "").lstrip("\ufeff#").strip()


def unique_headers(headers: list[str]) -> list[str]:
    seen: Counter[str] = Counter()
    out: list[str] = []
    for header in headers:
        header = clean_header(header)
        seen[header] += 1
        out.append(header if seen[header] == 1 else f"{header}__{seen[header]}")
    return out


def read_tsv(path: Path):
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        try:
            headers = unique_headers(next(reader))
        except StopIteration:
            return
        for row in reader:
            if not any(cell.strip() for cell in row):
                continue
            if len(row) < len(headers):
                row += [""] * (len(headers) - len(row))
            yield dict(zip(headers, row))


def first_value(row: dict[str, str], *names: str) -> str:
    lower_map = {k.lower(): k for k in row}
    for name in names:
        key = lower_map.get(name.lower())
        if key is not None and row.get(key, "").strip():
            return row[key].strip()
    return ""


def load_phage_taxids() -> set[str]:
    candidates = [
        BASE / "BIOGRID" / "taxdum" / "phage_taxids_from_dump.txt",
        BASE / "BIOGRID" / "phage_taxids.txt",
    ]
    taxids: set[str] = set()
    for path in candidates:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                match = re.search(r"\b(\d+)\b", line)
                if match:
                    taxids.add(match.group(1))
    return taxids


PHAGE_TAXIDS = load_phage_taxids()


def parse_taxids(text: str) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for tid, name in re.findall(r"taxid:(-?\d+)(?:\(([^)]*)\))?", text or "", flags=re.I):
        items.append((tid, name.strip('"')))
    if not items and text and str(text).strip().isdigit():
        items.append((str(text).strip(), ""))
    return items


def tax_field(row: dict[str, str], side: str) -> str:
    if side == "A":
        return first_value(row, "Taxid interactor A", "Taxid Interactor A", "Taxid_A", "TaxidA_num", "taxid")
    return first_value(row, "Taxid interactor B", "Taxid Interactor B", "Taxid_B", "TaxidB_num", "taxid")


def is_ecoli_tax(text: str) -> bool:
    for tid, name in parse_taxids(text):
        if tid in ECOLI_TAXIDS or "escherichia coli" in name.lower():
            return True
    return False


def is_phage_tax(text: str) -> bool:
    for tid, name in parse_taxids(text):
        lowered = name.lower()
        if tid in PHAGE_TAXIDS or "phage" in lowered or "bacteriophage" in lowered:
            return True
    return False


def interaction_category(row: dict[str, str]) -> str:
    tax_a = tax_field(row, "A")
    tax_b = tax_field(row, "B")
    ecoli_a, ecoli_b = is_ecoli_tax(tax_a), is_ecoli_tax(tax_b)
    phage_a, phage_b = is_phage_tax(tax_a), is_phage_tax(tax_b)
    if ecoli_a and ecoli_b:
        return "ecoli_ecoli"
    if (ecoli_a and phage_b) or (ecoli_b and phage_a):
        return "ecoli_phage"
    if phage_a and phage_b:
        return "phage_phage"
    if (phage_a or phage_b) and not (phage_a and phage_b):
        return "phage_non_ecoli"
    return "other_or_unclassified"


def strip_mi(text: str) -> str:
    if not text:
        return ""
    labels: list[str] = []
    for match in re.finditer(r"MI:\d+", text):
        start = text.find("(", match.end())
        if start < 0:
            continue
        depth = 0
        end = None
        for idx in range(start, len(text)):
            char = text[idx]
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    end = idx
                    break
        if end is None:
            continue
        label = text[start + 1 : end].strip().strip('"').strip()
        if label and label != "-":
            labels.append(label)
    if labels:
        return "|".join(labels)
    return text.strip()


def directness(row: dict[str, str], source_name: str) -> str:
    interaction_type = first_value(row, "Interaction type(s)", "Interaction Types", "Interaction_type")
    method = first_value(row, "Interaction detection method(s)", "Interaction Detection Method", "Detection_method")
    expansion = first_value(row, "Expansion method(s)")
    string_source = first_value(row, "source")
    text = " ".join([interaction_type, method, expansion, string_source]).lower()

    if source_name.startswith("STRING"):
        if "physical" in string_source.lower():
            return "STRING physical-score network"
        return "STRING functional-score network"

    genetic_terms = [
        "genetic",
        "phenotypic",
        "synthetic",
        "dosage",
        "suppression",
        "enhancement",
        "suppressive",
        "epistatic",
    ]
    if any(term in text for term in genetic_terms):
        return "indirect genetic/phenotypic"

    strict_type_terms = [
        "direct interaction",
        "disulfide bond",
        "covalent binding",
        "protein cleavage",
        "enzymatic reaction",
    ]
    if any(term in text for term in strict_type_terms):
        return "strict direct/biochemical"

    structural_terms = [
        "x-ray crystallography",
        "nmr",
        "surface plasmon resonance",
        "isothermal titration calorimetry",
        "electron microscopy",
        "cross-linking",
        "protease assay",
        "enzyme assay",
    ]
    if any(term in text for term in structural_terms):
        return "direct-supporting structural/biophysical"

    binary_terms = ["two hybrid", "bacterial display", "protein complementation assay"]
    if any(term in text for term in binary_terms):
        return "binary physical assay"

    association_terms = [
        "physical association",
        "association",
        "colocalization",
        "affinity chromatography",
        "coimmunoprecipitation",
        "coimmunoprecipitation",
        "pull down",
        "tandem affinity purification",
        "proximity-dependent biotin identification",
        "spoke expansion",
    ]
    if any(term in text for term in association_terms):
        return "physical association/co-complex"

    if not text.strip():
        return "no evidence fields"
    return "other evidence"


def pair_key(row: dict[str, str]) -> tuple[str, str]:
    a = first_value(row, "A_uniprot", "A_uniprot_std", "ID(s) interactor A", "ID(s)interactorA", "ID Interactor A", "ID_A", "protein1")
    b = first_value(row, "B_uniprot", "B_uniprot_std", "ID(s) interactor B", "ID(s)interactorB", "ID Interactor B", "ID_B", "protein2")
    return tuple(sorted((a, b)))


def pubmed_id(row: dict[str, str]) -> str:
    pub = first_value(row, "Publication Identifier(s)", "Publication Identifiers", "Publication", "pmid")
    match = re.search(r"pubmed:(\d+)|\b(\d{7,9})\b", pub, flags=re.I)
    return (match.group(1) or match.group(2)) if match else ""


def update_stats(stats: dict, source_name: str, row: dict[str, str]) -> None:
    source = stats[source_name]
    source["rows"] += 1
    source["pairs"].add(pair_key(row))
    source["categories"][interaction_category(row)] += 1
    dclass = directness(row, source_name)
    source["directness"][dclass] += 1
    method = strip_mi(first_value(row, "Interaction detection method(s)", "Interaction Detection Method", "Detection_method"))
    itype = strip_mi(first_value(row, "Interaction type(s)", "Interaction Types", "Interaction_type"))
    db = strip_mi(first_value(row, "Source database(s)", "Source Database", "Source_DB"))
    if not method and source_name.startswith("STRING"):
        method = "STRING score"
    if not itype and source_name.startswith("STRING"):
        itype = first_value(row, "source") or "STRING links"
    source["methods"][method or "-"] += 1
    source["types"][itype or "-"] += 1
    source["dbs"][db or source_name] += 1
    pmid = pubmed_id(row)
    if pmid:
        source["pmids"].add(pmid)

    if dclass.startswith("strict direct") and stats["_direct_example_counts"][source_name] < 10:
        stats["_direct_example_counts"][source_name] += 1
        stats["_direct_examples"].append(
            {
                "source": source_name,
                "category": interaction_category(row),
                "A": pair_key(row)[0],
                "B": pair_key(row)[1],
                "interaction_type": itype,
                "method": method,
                "pmid": pmid,
            }
        )


def new_stats() -> dict:
    return defaultdict(
        lambda: {
            "rows": 0,
            "pairs": set(),
            "categories": Counter(),
            "directness": Counter(),
            "methods": Counter(),
            "types": Counter(),
            "dbs": Counter(),
            "pmids": set(),
        }
    )


XLSX_NS = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REL_NS = {"rel": "http://schemas.openxmlformats.org/package/2006/relationships"}
REL_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def column_index(cell_ref: str) -> int:
    match = re.match(r"([A-Z]+)", cell_ref or "A")
    letters = match.group(1) if match else "A"
    value = 0
    for char in letters:
        value = value * 26 + ord(char) - 64
    return value - 1


def normalize_xlsx_target(target: str) -> str:
    if target.startswith("/"):
        return target.lstrip("/")
    if target.startswith("xl/"):
        return target
    return "xl/" + target.lstrip("/")


def read_xlsx_first_sheet(path: Path) -> list[dict[str, str]]:
    with ZipFile(path) as archive:
        strings: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for si in root.findall("a:si", XLSX_NS):
                strings.append("".join(t.text or "" for t in si.findall(".//a:t", XLSX_NS)))

        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {
            rel.attrib["Id"]: rel.attrib["Target"]
            for rel in rels.findall("rel:Relationship", REL_NS)
        }
        sheet = workbook.find(".//a:sheet", XLSX_NS)
        if sheet is None:
            return []
        target = normalize_xlsx_target(rid_to_target[sheet.attrib[REL_ID]])
        root = ET.fromstring(archive.read(target))
        rows: list[list[str]] = []
        for row in root.findall(".//a:sheetData/a:row", XLSX_NS):
            values: list[str] = []
            for cell in row.findall("a:c", XLSX_NS):
                idx = column_index(cell.attrib.get("r", "A"))
                while len(values) <= idx:
                    values.append("")
                value_node = cell.find("a:v", XLSX_NS)
                value = "" if value_node is None else value_node.text or ""
                if cell.attrib.get("t") == "s" and value:
                    value = strings[int(value)]
                elif cell.attrib.get("t") == "inlineStr":
                    value = "".join(t.text or "" for t in cell.findall(".//a:t", XLSX_NS))
                values[idx] = value
            rows.append(values)
    if not rows:
        return []
    headers = unique_headers(rows[0])
    out = []
    for row in rows[1:]:
        if not any(str(cell).strip() for cell in row):
            continue
        if len(row) < len(headers):
            row += [""] * (len(headers) - len(row))
        out.append(dict(zip(headers, row)))
    return out


def receptor_type(text: str) -> str:
    lowered = (text or "").lower()
    if any(term in lowered for term in ["sugar", "lipopolysaccharide", "lps", "polysaccharide", "teichoic acid", "glycan"]):
        return "non-protein receptor"
    if any(term in lowered for term in ["protein", "outer membrane", "omp", "porin", "receptor", "transporter"]):
        return "protein receptor"
    return "unknown receptor"


def analyze_phage_receptor(path: Path) -> dict:
    rows = read_xlsx_first_sheet(path) if path.exists() else []
    summary = {
        "rows": len(rows),
        "ecoli_rows": 0,
        "receptor_types": Counter(),
        "ecoli_receptor_types": Counter(),
        "rows_with_host_uniprot": 0,
        "ecoli_rows_with_host_uniprot": 0,
        "pmids": set(),
    }
    for row in rows:
        rtype = receptor_type(first_value(row, "Receptor"))
        summary["receptor_types"][rtype] += 1
        host_name = first_value(row, "Host Name").lower()
        host_taxid = first_value(row, "Host Taxonomy ID")
        is_ecoli = host_taxid in ECOLI_TAXIDS or "escherichia coli" in host_name
        accession = first_value(row, "UniProtKB Accession Number")
        if accession and accession != "-":
            summary["rows_with_host_uniprot"] += 1
        for pmid in re.findall(r"PMID:\s*(\d+)", first_value(row, "Reference"), flags=re.I):
            summary["pmids"].add(pmid)
        if is_ecoli:
            summary["ecoli_rows"] += 1
            summary["ecoli_receptor_types"][rtype] += 1
            if accession and accession != "-":
                summary["ecoli_rows_with_host_uniprot"] += 1
    return summary


def analyze_virhostnet_raw(path: Path) -> dict:
    summary = {
        "rows": 0,
        "ecoli_any": 0,
        "phage_any": 0,
        "ecoli_phage": 0,
        "phage_phage": 0,
        "ecoli_ecoli": 0,
    }
    if not path.exists():
        return summary
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if len(row) < 15:
                continue
            summary["rows"] += 1
            tax_a = row[9]
            tax_b = row[10]
            ecoli_a, ecoli_b = is_ecoli_tax(tax_a), is_ecoli_tax(tax_b)
            phage_a, phage_b = is_phage_tax(tax_a), is_phage_tax(tax_b)
            if ecoli_a or ecoli_b:
                summary["ecoli_any"] += 1
            if phage_a or phage_b:
                summary["phage_any"] += 1
            if (ecoli_a and phage_b) or (ecoli_b and phage_a):
                summary["ecoli_phage"] += 1
            if phage_a and phage_b:
                summary["phage_phage"] += 1
            if ecoli_a and ecoli_b:
                summary["ecoli_ecoli"] += 1
    return summary


def write_counter_table(path: Path, rows: list[tuple[str, str, int]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["source", "item", "count"])
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stats = new_stats()
    stats["_direct_examples"] = []
    stats["_direct_example_counts"] = Counter()

    duplicate_note = "BIOGRID_phage_bacteria.txt and BIOGRID_phage_phage.txt are byte-identical; only the former is counted."
    for source_name, path in CANONICAL_TSVS:
        if not path.exists():
            continue
        for row in read_tsv(path):
            update_stats(stats, source_name, row)

    receptor = analyze_phage_receptor(BASE / "phageReceptor" / "phageReceptor.xlsx")
    virhostnet = analyze_virhostnet_raw(BASE / "VirHostNet" / "*")

    source_rows = []
    directness_rows = []
    category_rows = []
    method_rows = []
    type_rows = []
    db_rows = []
    for source_name in [name for name, _ in CANONICAL_TSVS]:
        if source_name not in stats:
            continue
        item = stats[source_name]
        source_rows.append(
            [
                source_name,
                item["rows"],
                len(item["pairs"]),
                len(item["pmids"]),
                "; ".join(f"{k}:{v}" for k, v in item["categories"].most_common()),
            ]
        )
        for key, value in item["directness"].most_common():
            directness_rows.append((source_name, key, value))
        for key, value in item["categories"].most_common():
            category_rows.append((source_name, key, value))
        for key, value in item["methods"].most_common(50):
            method_rows.append((source_name, key, value))
        for key, value in item["types"].most_common(50):
            type_rows.append((source_name, key, value))
        for key, value in item["dbs"].most_common(50):
            db_rows.append((source_name, key, value))

    with (OUT / "source_summary.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["source", "rows", "unique_pairs", "unique_pmids", "categories"])
        writer.writerows(source_rows)
    write_counter_table(OUT / "directness_summary.tsv", directness_rows)
    write_counter_table(OUT / "category_summary.tsv", category_rows)
    write_counter_table(OUT / "method_counts_top50.tsv", method_rows)
    write_counter_table(OUT / "interaction_type_counts_top50.tsv", type_rows)
    write_counter_table(OUT / "source_database_counts_top50.tsv", db_rows)

    with (OUT / "strict_direct_examples.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            delimiter="\t",
            fieldnames=["source", "category", "A", "B", "interaction_type", "method", "pmid"],
        )
        writer.writeheader()
        writer.writerows(stats["_direct_examples"])

    report_lines = [
        "# Interaction data source analysis",
        "",
        f"Generated from `{BASE}`.",
        "",
        "## Scope and caveats",
        "",
        f"- {duplicate_note}",
        "- `rem_*` files are not counted as independent sources because they are representative-ID remaps of the corresponding PPI tables.",
        "- STRING rows are score-network edges. They are useful positives for training, but they do not carry experiment-level method/PMID evidence per edge.",
        "- `phageReceptor.xlsx` is receptor-usage metadata. It supports host receptor binding context, but it is not automatically a protein-protein interaction unless both host receptor protein and phage binding protein are curated.",
        "",
        "## Source summary",
        "",
        "| source | rows | unique pairs | unique PMIDs | main categories |",
        "|---|---:|---:|---:|---|",
    ]
    for source_name, rows, pairs, pmids, categories in source_rows:
        report_lines.append(f"| {source_name} | {rows} | {pairs} | {pmids} | {categories} |")

    report_lines += [
        "",
        "## Directness summary",
        "",
        "| source | evidence class | rows |",
        "|---|---|---:|",
    ]
    for source_name, key, value in directness_rows:
        report_lines.append(f"| {source_name} | {key} | {value} |")

    report_lines += [
        "",
        "## phageReceptor.xlsx",
        "",
        f"- Rows: {receptor['rows']}",
        f"- E. coli host rows: {receptor['ecoli_rows']}",
        f"- Rows with host UniProt accession: {receptor['rows_with_host_uniprot']}",
        f"- E. coli rows with host UniProt accession: {receptor['ecoli_rows_with_host_uniprot']}",
        f"- Receptor types: {dict(receptor['receptor_types'])}",
        f"- E. coli receptor types: {dict(receptor['ecoli_receptor_types'])}",
        f"- Unique PMIDs parsed from references: {len(receptor['pmids'])}",
        "",
        "## VirHostNet",
        "",
        "- Filtered local files `virhostnet_ecoli_ecoli.tsv`, `virhostnet_ecoli_phage.tsv`, and `virhostnet_phage_phage.tsv` contain headers only.",
        f"- Raw `VirHostNet/*` rows scanned: {virhostnet['rows']}",
        f"- Raw rows with any E. coli side: {virhostnet['ecoli_any']}",
        f"- Raw rows with any phage side: {virhostnet['phage_any']}",
        f"- Raw E. coli-phage rows: {virhostnet['ecoli_phage']}",
        f"- Raw phage-phage rows: {virhostnet['phage_phage']}",
        "",
        "## Interpretation",
        "",
        "- Strict direct interactions are present in IntAct/IMEx and include PSI-MI `direct interaction`, `protein cleavage`, and `disulfide bond` records, often supported by x-ray crystallography, cross-linking, protease assay, or related structural/biochemical evidence.",
        "- Indirect evidence is also present, especially BIOGRID genetic/phenotypic interactions and STRING functional links. These should not be mixed with strict direct PPIs without an evidence flag.",
        "- Physical association/co-complex records sit between these classes: they are physical evidence, but can represent same-complex or spoke-expanded associations rather than direct residue-level contact.",
        "",
        "## Output files",
        "",
        "- `source_summary.tsv`: rows, unique pairs, PMIDs, and organism category per source.",
        "- `directness_summary.tsv`: direct/indirect evidence class counts.",
        "- `method_counts_top50.tsv`: top detection methods per source.",
        "- `interaction_type_counts_top50.tsv`: top interaction types per source.",
        "- `source_database_counts_top50.tsv`: source database labels.",
        "- `strict_direct_examples.tsv`: first strict-direct examples for manual inspection.",
        "",
    ]
    (OUT / "interaction_source_analysis.md").write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote analysis to {OUT}")


if __name__ == "__main__":
    main()
