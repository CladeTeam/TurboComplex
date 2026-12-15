#!/usr/bin/env bash
TC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
######################################
### Phage Gene Function Annotation ###
######################################


###--------Pharokka--------###
### Precise functional annotations

### install
conda install -c bioconda -c conda-forge pharokka

### database download
wget "https://zenodo.org/records/17110353/files/pharokka_v1.8.0_databases.tar.gz"
tar -xzf pharokka_v1.8.0_databases.tar.gz

### ORF prediction & Function annotation
mkdir pharokka
pharokka.py -g prodigal -i ${GENOME_DIR:-data/genomes}/${id}.fa -o pharokka/$id -d ${DATABASE_DIR:-.}/pharokka_v1.8.0_databases -t 20
# -g prodigal/prodigal-gv, different prediction methods
# output: including pharokka.gff, prodigal.faa


###--------empathi--------###
### SVM method, possible function annotations of hypothetical proteins
### git clone: see https://github.com/hzaurzli/Empathi-prott5/blob/main/README.md


### Function annotation
mkdir empathi_anno/
python3.11 ${EMPATHI_DIR:-external/empathi}/src/empathi/empathi.py pharokka/$id/prodigal.faa $id --models_folder ${EMPATHI_DIR:-external/empathi}/models -o empathi_anno/ -t 10
