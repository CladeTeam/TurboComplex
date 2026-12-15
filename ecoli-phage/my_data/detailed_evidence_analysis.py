#!/usr/bin/env python3
"""Detailed evidence/method/score audit for local interaction datasets."""

from __future__ import annotations

import csv
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from analyze_interaction_sources import (
    BASE,
    OUT,
    CANONICAL_TSVS,
    directness,
    first_value,
    interaction_category,
    pair_key,
    pubmed_id,
    read_tsv,
    strip_mi,
)


DETAIL_OUT = OUT / "detailed"
STRING_TAXIDS = ["199310", "386585", "511145", "155864", "585034", "585057", "585056"]


METHOD_EXPLANATIONS = {
    "genetic interference": ("indirect genetic/phenotypic", "遗传扰动/组合突变后观察表型增强、抑制或适应度变化；说明功能关联，不证明蛋白直接接触。"),
    "two hybrid": ("binary physical assay", "二杂交体系，通常检测两个蛋白在细胞内重构转录/报告信号；属于二元物理互作证据，但可能有假阳性，需要结合其他证据。"),
    "two hybrid array": ("binary physical assay", "高通量二杂交阵列；二元物理互作筛查，直接性强于共复合物证据，但仍建议保留方法标签。"),
    "lambda repressor two hybrid": ("binary physical assay", "lambda repressor 二杂交变体；用于检测两个蛋白靠近/结合导致报告信号。"),
    "x-ray crystallography": ("strict structural", "晶体结构中同一复合体/界面；若 interaction type 为 direct interaction，通常是最强直接互作证据之一。"),
    "3D electron microscopy": ("structural/co-complex", "三维电镜结构；可支持复合体或空间邻近，是否直接接触取决于 interaction type 和结构分辨率。"),
    "electron microscopy": ("structural/co-complex", "电镜观察复合体或组装状态；通常支持物理关联，直接性低于原子结构界面。"),
    "cross-linking study": ("direct-supporting", "交联实验捕获空间邻近残基/蛋白；支持直接或近距离接触，但需注意交联距离和复合物上下文。"),
    "pull down": ("physical association", "pull-down/亲和捕获；支持同一复合物或强结合，不能单独证明直接接触。"),
    "affinity chromatography technology": ("physical association", "亲和层析捕获相互作用组分；常为共复合物/物理关联证据。"),
    "tandem affinity purification": ("physical association", "TAP 共纯化；支持复合物成员关系，常需 spoke expansion，直接接触不确定。"),
    "anti tag coimmunoprecipitation": ("physical association", "抗标签共免疫沉淀；支持物理关联或复合物共存，不必然直接结合。"),
    "anti bait coimmunoprecipitation": ("physical association", "以 bait 抗体做共免疫沉淀；支持物理关联或复合物共存。"),
    "protease assay": ("strict biochemical", "蛋白酶切/底物反应；interaction type 为 protein cleavage 时属于明确生化作用关系。"),
    "enzymatic study": ("strict biochemical", "酶学实验；在 direct interaction/enzymatic reaction 上可作为直接生化证据。"),
    "protein kinase assay": ("strict biochemical", "激酶反应；说明酶-底物作用或调控关系，直接性取决于实验设计。"),
    "isothermal titration calorimetry": ("biophysical binding", "ITC 直接测量结合热力学；强支持直接结合。"),
    "surface plasmon resonance": ("biophysical binding", "SPR 直接测量结合动力学/亲和力；强支持直接结合。"),
    "nuclear magnetic resonance": ("structural/biophysical", "NMR 可给出结构或结合扰动信息；常支持直接结合或界面邻近。"),
    "molecular sieving": ("physical association", "凝胶过滤/分子筛共迁移；支持复合体或寡聚状态，直接性依赖额外证据。"),
    "comigration in non denaturing gel electrophoresis": ("physical association", "非变性胶共迁移；支持复合物形成或同迁移。"),
    "comigration in sds page": ("physical association", "SDS-PAGE 共迁移/复合物相关证据；直接性通常需额外验证。"),
    "mass spectrometry studies of complexes": ("physical association", "复合物质谱；支持共复合物组成，不默认直接接触。"),
    "blue native page": ("physical association", "蓝色非变性 PAGE；支持复合体状态。"),
    "STRING score": ("score network", "STRING 综合或物理网络分数，范围 0-1000；是证据整合得分，不是单条实验验证方法。"),
}


STRING_CHANNELS_LINKS = [
    "neighborhood",
    "neighborhood_transferred",
    "fusion",
    "cooccurence",
    "homology",
    "coexpression",
    "coexpression_transferred",
    "experiments",
    "experiments_transferred",
    "database",
    "database_transferred",
    "textmining",
    "textmining_transferred",
]

STRING_CHANNELS_PHYSICAL = [
    "homology",
    "experiments",
    "experiments_transferred",
    "database",
    "database_transferred",
    "textmining",
    "textmining_transferred",
]


def numeric_score(text: str) -> float | None:
    if not text:
        return None
    match = re.search(r"(-?\d+(?:\.\d+)?)", text)
    return float(match.group(1)) if match else None


def score_bin(score: float | None, scale: str) -> str:
    if score is None:
        return "NA"
    if scale == "miscore":
        if score < 0.2:
            return "0.00-0.19"
        if score < 0.4:
            return "0.20-0.39"
        if score < 0.6:
            return "0.40-0.59"
        if score < 0.8:
            return "0.60-0.79"
        return "0.80-1.00"
    if scale == "biogrid_score":
        if score <= -10:
            return "<=-10"
        if score < -1:
            return "-10--1"
        if score < 0:
            return "-1-0"
        if score == 0:
            return "0"
        if score < 1:
            return "0-1"
        if score < 5:
            return "1-5"
        if score < 10:
            return "5-10"
        return ">=10"
    if score < 500:
        return "000-499"
    if score < 700:
        return "500-699"
    if score < 900:
        return "700-899"
    if score < 1000:
        return "900-999"
    return "1000"


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    frac = pos - lo
    return values[lo] * (1 - frac) + values[hi] * frac


def fmt_num(value: float | None) -> str:
    if value is None:
        return ""
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.4g}"


def source_scale(source_name: str) -> str:
    if source_name.startswith("BIOGRID"):
        return "biogrid_score"
    return "string" if source_name.startswith("STRING") else "miscore"


def confidence_score(row: dict[str, str], source_name: str) -> float | None:
    if source_name.startswith("STRING"):
        return numeric_score(first_value(row, "combined_score"))
    confidence = first_value(row, "Confidence value(s)", "Confidence Values", "Confidence")
    if not confidence or confidence == "-":
        return None
    if "intact-miscore:" in confidence:
        match = re.search(r"intact-miscore:([0-9.]+)", confidence)
        return float(match.group(1)) if match else None
    if "score:" in confidence or "author-confidence:" in confidence or "author score:" in confidence:
        return numeric_score(confidence)
    return numeric_score(confidence)


def explanation_for_method(method: str) -> tuple[str, str]:
    if method in METHOD_EXPLANATIONS:
        return METHOD_EXPLANATIONS[method]
    lowered = method.lower()
    for key, value in METHOD_EXPLANATIONS.items():
        if key in lowered:
            return value
    return ("other/uncurated", "本地统计中未内置说明；需按 PSI-MI 方法名回查原始记录或文献。")


def write_rows(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)


def collect_evidence_details():
    method_stats = defaultdict(lambda: {"rows": 0, "pairs": set(), "pmids": set(), "scores": []})
    method_type_stats = defaultdict(lambda: {"rows": 0, "pairs": set(), "pmids": set(), "scores": []})
    evidence_score_stats = defaultdict(list)
    evidence_score_bins = Counter()
    expansion_stats = Counter()
    negative_stats = Counter()
    role_stats = Counter()

    for source_name, path in CANONICAL_TSVS:
        if not path.exists():
            continue
        for row in read_tsv(path):
            dclass = directness(row, source_name)
            category = interaction_category(row)
            method = strip_mi(first_value(row, "Interaction detection method(s)", "Interaction Detection Method", "Detection_method"))
            itype = strip_mi(first_value(row, "Interaction type(s)", "Interaction Types", "Interaction_type"))
            if not method and source_name.startswith("STRING"):
                method = "STRING score"
            if not itype and source_name.startswith("STRING"):
                itype = first_value(row, "source") or "STRING links"
            method = method or "-"
            itype = itype or "-"
            score = confidence_score(row, source_name)
            scale = source_scale(source_name)
            pkey = pair_key(row)
            pmid = pubmed_id(row)

            mkey = (source_name, category, dclass, method)
            method_stats[mkey]["rows"] += 1
            method_stats[mkey]["pairs"].add(pkey)
            if pmid:
                method_stats[mkey]["pmids"].add(pmid)
            if score is not None:
                method_stats[mkey]["scores"].append(score)

            mtkey = (source_name, category, dclass, method, itype)
            method_type_stats[mtkey]["rows"] += 1
            method_type_stats[mtkey]["pairs"].add(pkey)
            if pmid:
                method_type_stats[mtkey]["pmids"].add(pmid)
            if score is not None:
                method_type_stats[mtkey]["scores"].append(score)

            ekey = (source_name, category, dclass, scale)
            if score is not None:
                evidence_score_stats[ekey].append(score)
            evidence_score_bins[(source_name, category, dclass, score_bin(score, scale))] += 1

            expansion = strip_mi(first_value(row, "Expansion method(s)")) or "-"
            if expansion != "-" or "IntAct" in source_name or "IMEx" in source_name:
                expansion_stats[(source_name, category, dclass, expansion)] += 1

            negative = first_value(row, "Negative")
            if negative:
                negative_stats[(source_name, category, dclass, negative)] += 1

            roles = (
                strip_mi(first_value(row, "Experimental role(s) interactor A")) or "-",
                strip_mi(first_value(row, "Experimental role(s) interactor B")) or "-",
            )
            if roles != ("-", "-"):
                role_stats[(source_name, category, dclass, roles[0], roles[1])] += 1

    method_rows = []
    for key, item in method_stats.items():
        source_name, category, dclass, method = key
        scores = item["scores"]
        family, explanation = explanation_for_method(method)
        method_rows.append(
            [
                source_name,
                category,
                dclass,
                method,
                family,
                item["rows"],
                len(item["pairs"]),
                len(item["pmids"]),
                fmt_num(min(scores) if scores else None),
                fmt_num(statistics.median(scores) if scores else None),
                fmt_num(max(scores) if scores else None),
                explanation,
            ]
        )
    method_rows.sort(key=lambda r: (r[0], r[1], r[2], -int(r[5]), r[3]))

    method_type_rows = []
    for key, item in method_type_stats.items():
        source_name, category, dclass, method, itype = key
        scores = item["scores"]
        method_type_rows.append(
            [
                source_name,
                category,
                dclass,
                method,
                itype,
                item["rows"],
                len(item["pairs"]),
                len(item["pmids"]),
                fmt_num(min(scores) if scores else None),
                fmt_num(statistics.median(scores) if scores else None),
                fmt_num(max(scores) if scores else None),
            ]
        )
    method_type_rows.sort(key=lambda r: (r[0], r[1], r[2], -int(r[5]), r[3], r[4]))

    score_rows = []
    for key, values in evidence_score_stats.items():
        source_name, category, dclass, scale = key
        score_rows.append(
            [
                source_name,
                category,
                dclass,
                scale,
                len(values),
                fmt_num(min(values)),
                fmt_num(percentile(values, 0.25)),
                fmt_num(statistics.median(values)),
                fmt_num(percentile(values, 0.75)),
                fmt_num(max(values)),
            ]
        )
    score_rows.sort(key=lambda r: (r[0], r[1], r[2]))

    score_bin_rows = [
        [source_name, category, dclass, bin_name, count]
        for (source_name, category, dclass, bin_name), count in evidence_score_bins.items()
    ]
    score_bin_rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))

    expansion_rows = [[*key, count] for key, count in expansion_stats.items()]
    expansion_rows.sort(key=lambda r: (r[0], r[1], r[2], -r[4], r[3]))
    negative_rows = [[*key, count] for key, count in negative_stats.items()]
    negative_rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
    role_rows = [[*key, count] for key, count in role_stats.items()]
    role_rows.sort(key=lambda r: (r[0], r[1], r[2], -r[5], r[3], r[4]))

    return method_rows, method_type_rows, score_rows, score_bin_rows, expansion_rows, negative_rows, role_rows


def load_retained_string_pairs(path: Path) -> dict[str, dict[tuple[str, str], str]]:
    retained: dict[str, dict[tuple[str, str], str]] = defaultdict(dict)
    for row in read_tsv(path):
        taxid = first_value(row, "taxid")
        a = first_value(row, "protein1")
        b = first_value(row, "protein2")
        source = first_value(row, "source")
        retained[taxid][tuple(sorted((a, b)))] = source
    return retained


def scan_string_raw(retained: dict[str, dict[tuple[str, str], str]]):
    source_rows = []
    channel_rows = []
    threshold_rows = []
    source_score_values = defaultdict(list)
    channel_counts = Counter()
    channel_score_values = defaultdict(list)
    raw_counts = Counter()
    retained_counts = Counter()

    for taxid in STRING_TAXIDS:
        retained_pairs = retained.get(taxid, {})
        for network, filename, threshold, channels in [
            ("links.full", f"{taxid}.protein.links.full.v12.0.txt", 700, STRING_CHANNELS_LINKS),
            ("physical.links.full", f"{taxid}.protein.physical.links.full.v12.0.txt", 500, STRING_CHANNELS_PHYSICAL),
        ]:
            path = BASE / "STRING" / filename
            if not path.exists():
                continue
            total = 0
            above = 0
            retained_seen = 0
            retained_seen_above = 0
            with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
                reader = csv.DictReader(handle, delimiter=" ")
                for row in reader:
                    total += 1
                    score = int(row["combined_score"])
                    if score > threshold:
                        above += 1
                    pkey = tuple(sorted((row["protein1"], row["protein2"])))
                    if pkey not in retained_pairs:
                        continue
                    retained_seen += 1
                    if score > threshold:
                        retained_seen_above += 1
                    merged_source = retained_pairs[pkey]
                    source_score_values[(taxid, network, merged_source)].append(score)
                    for channel in channels:
                        value = int(row.get(channel) or 0)
                        if value > 0:
                            channel_counts[(taxid, network, channel)] += 1
                            channel_score_values[(taxid, network, channel)].append(value)
            raw_counts[(taxid, network)] = total
            retained_counts[(taxid, network)] = retained_seen
            threshold_rows.append([taxid, network, f"combined_score > {threshold}", total, above, retained_seen, retained_seen_above])

    for key, values in source_score_values.items():
        taxid, network, merged_source = key
        source_rows.append(
            [
                taxid,
                network,
                merged_source,
                len(values),
                fmt_num(min(values)),
                fmt_num(percentile(values, 0.25)),
                fmt_num(statistics.median(values)),
                fmt_num(percentile(values, 0.75)),
                fmt_num(max(values)),
            ]
        )
    source_rows.sort(key=lambda r: (r[0], r[1], r[2]))

    for key, count in channel_counts.items():
        taxid, network, channel = key
        values = channel_score_values[key]
        channel_rows.append(
            [
                taxid,
                network,
                channel,
                count,
                fmt_num(min(values)),
                fmt_num(statistics.median(values)),
                fmt_num(max(values)),
            ]
        )
    channel_rows.sort(key=lambda r: (r[0], r[1], -r[3], r[2]))
    threshold_rows.sort()
    return threshold_rows, source_rows, channel_rows


def write_markdown_summary(method_rows, score_rows, threshold_rows, channel_rows):
    top_direct = [r for r in method_rows if r[2] in {"strict direct/biochemical", "direct-supporting structural/biophysical", "binary physical assay"}]
    top_indirect = [r for r in method_rows if r[2] in {"indirect genetic/phenotypic", "STRING functional-score network", "STRING physical-score network", "physical association/co-complex"}]

    lines = [
        "# Detailed evidence and score audit",
        "",
        "## Local score settings",
        "",
        "- STRING `ALL_ppi_links700_plus_physical500.tsv` comes from `get_pair_phage.py`: `links.full` keeps `combined_score > 700`, `physical.links.full` keeps `combined_score > 500`, then undirected pairs are merged and duplicate pairs keep max `combined_score`.",
        "- STRING `ALL_ppi_links1000_plus_physical700.tsv` comes from `get_pair.py`: `links.full` keeps `combined_score > 1000`, `physical.links.full` keeps `combined_score > 700`. Because STRING scores are 0-1000, `links > 1000` yields no links-derived rows; that file is effectively stringent physical-only plus merged physical evidence.",
        "- IntAct/IMEx confidence is parsed preferentially from `intact-miscore:*` in `Confidence value(s)`, usually 0-1. If an author score is also present, it is not used as MIscore.",
        "- BIOGRID confidence is parsed from `Confidence Values=score:*` when present. These BIOGRID scores are source-specific genetic/physical evidence scores and are not comparable to IntAct MIscore.",
        "",
        "## Top direct-supporting validation methods",
        "",
        "| source | category | evidence class | method | rows | unique pairs | score median | method note |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for row in sorted(top_direct, key=lambda r: -int(r[5]))[:35]:
        lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[5]} | {row[6]} | {row[9]} | {row[11]} |")

    lines += [
        "",
        "## Top indirect / non-strict methods",
        "",
        "| source | category | evidence class | method | rows | unique pairs | score median | method note |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for row in sorted(top_indirect, key=lambda r: -int(r[5]))[:35]:
        lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[5]} | {row[6]} | {row[9]} | {row[11]} |")

    lines += [
        "",
        "## Score distribution by evidence class",
        "",
        "| source | category | evidence class | scale | n | min | p25 | median | p75 | max |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in score_rows:
        lines.append("| " + " | ".join(map(str, row)) + " |")

    lines += [
        "",
        "## STRING threshold audit",
        "",
        "| taxid | network | retained rule | raw rows | raw above threshold | retained output pairs found in raw network | retained output pairs above this threshold |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in threshold_rows:
        lines.append("| " + " | ".join(map(str, row)) + " |")

    lines += [
        "",
        "## STRING evidence channels, top rows",
        "",
        "| taxid | network | channel | retained rows with channel > 0 | channel min | channel median | channel max |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in sorted(channel_rows, key=lambda r: -int(r[3]))[:50]:
        lines.append("| " + " | ".join(map(str, row)) + " |")

    lines += [
        "",
        "## Generated tables",
        "",
        "- `method_evidence_summary.tsv`: validation method counts with directness class, unique pairs, PMIDs, score min/median/max, and method explanation.",
        "- `method_interaction_type_cross.tsv`: validation method crossed with PSI-MI interaction type.",
        "- `score_distribution_by_evidence.tsv`: score distribution by source/category/directness.",
        "- `score_bins_by_evidence.tsv`: MIscore or STRING score bins.",
        "- `expansion_method_summary.tsv`: spoke expansion / no expansion summary for IntAct/IMEx-like data.",
        "- `experimental_role_summary.tsv`: bait/prey/enzyme/target role counts where present.",
        "- `string_threshold_audit.tsv`: local STRING raw-row threshold check.",
        "- `string_source_score_distribution.tsv`: STRING retained score distribution by taxid/network/source.",
        "- `string_channel_contribution.tsv`: STRING evidence channel counts among retained pairs.",
    ]
    (DETAIL_OUT / "detailed_evidence_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    DETAIL_OUT.mkdir(parents=True, exist_ok=True)
    (
        method_rows,
        method_type_rows,
        score_rows,
        score_bin_rows,
        expansion_rows,
        negative_rows,
        role_rows,
    ) = collect_evidence_details()

    write_rows(
        DETAIL_OUT / "method_evidence_summary.tsv",
        [
            "source",
            "category",
            "evidence_class",
            "method",
            "method_family",
            "rows",
            "unique_pairs",
            "unique_pmids",
            "score_min",
            "score_median",
            "score_max",
            "method_explanation",
        ],
        method_rows,
    )
    write_rows(
        DETAIL_OUT / "method_interaction_type_cross.tsv",
        [
            "source",
            "category",
            "evidence_class",
            "method",
            "interaction_type",
            "rows",
            "unique_pairs",
            "unique_pmids",
            "score_min",
            "score_median",
            "score_max",
        ],
        method_type_rows,
    )
    write_rows(
        DETAIL_OUT / "score_distribution_by_evidence.tsv",
        ["source", "category", "evidence_class", "score_scale", "n", "min", "p25", "median", "p75", "max"],
        score_rows,
    )
    write_rows(
        DETAIL_OUT / "score_bins_by_evidence.tsv",
        ["source", "category", "evidence_class", "score_bin", "rows"],
        score_bin_rows,
    )
    write_rows(
        DETAIL_OUT / "expansion_method_summary.tsv",
        ["source", "category", "evidence_class", "expansion_method", "rows"],
        expansion_rows,
    )
    write_rows(
        DETAIL_OUT / "negative_flag_summary.tsv",
        ["source", "category", "evidence_class", "negative_flag", "rows"],
        negative_rows,
    )
    write_rows(
        DETAIL_OUT / "experimental_role_summary.tsv",
        ["source", "category", "evidence_class", "role_A", "role_B", "rows"],
        role_rows,
    )

    retained = load_retained_string_pairs(BASE / "STRING" / "ppi_filtered" / "ALL_ppi_links700_plus_physical500.tsv")
    threshold_rows, source_score_rows, channel_rows = scan_string_raw(retained)
    write_rows(
        DETAIL_OUT / "string_threshold_audit.tsv",
        [
            "taxid",
            "network",
            "retained_rule",
            "raw_rows",
            "raw_above_threshold",
            "retained_output_pairs_found_in_raw_network",
            "retained_output_pairs_above_this_threshold",
        ],
        threshold_rows,
    )
    write_rows(
        DETAIL_OUT / "string_source_score_distribution.tsv",
        ["taxid", "network", "merged_source", "n", "min", "p25", "median", "p75", "max"],
        source_score_rows,
    )
    write_rows(
        DETAIL_OUT / "string_channel_contribution.tsv",
        ["taxid", "network", "channel", "retained_rows_with_channel_gt0", "channel_min", "channel_median", "channel_max"],
        channel_rows,
    )
    write_markdown_summary(method_rows, score_rows, threshold_rows, channel_rows)
    print(f"Wrote detailed evidence audit to {DETAIL_OUT}")


if __name__ == "__main__":
    main()
