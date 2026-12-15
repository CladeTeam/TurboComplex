# IPMS

Run scripts from the TurboComplex repository root. This directory contains analysis code. Raw spectra, protein sequences, experimental tables, model weights and reference databases are separate inputs.

| Directory | Purpose |
| --- | --- |
| dataset_construction | Source reconciliation, sequence deduplication, identifier mapping and splits |
| phage_screening | Pair tables, prediction consolidation and metadata |
| functional_annotation | Annotation tables and functional summaries |
| overlap_analysis | AP-MS agreement statistics, expression normalization and ranking comparisons |
| structure_prediction | Interfaces to an external Af3Speed installation and shared MSA data |
| protein_atlas | [Manifest, embeddings, graph and validation](protein_atlas/README.md) |

The overlap scripts expect input tables under `IPMS/mass_spectrometry/`. The abundance workbook is named `protein_abundance.xlsx`. Results are written under its `overlap/` directory. The control-filtered summary derives excluded counts from the input table. Pure plotting programs and figure output have been omitted.

Some launchers depend on external tools, databases or helper programs from the original research environment. Review their inputs and paths before use.
