# PPI baselines

Run from the TurboComplex repository root. The homology filtering script requires MMseqs2. The calibration scripts import the shared [Stage 2 utilities](../TC-PPI/stage2/util) and expect prediction tables and fitted estimator bundles supplied separately.

- `homology_filtering/` contains the train and validation filtering script.
- `calibration/` contains six programs for classifier metrics, threshold comparisons, top-ranked subsets and DockQ analysis.
- `scripts/` contains environment setup, FASTA splitting, baseline runs and OpenFold3 retries.

The shell launchers are research workflow examples. They reference external backbone runtimes, the Af3Speed prediction program, model databases and additional runners under `PPI-baseline/infer_script/`. These are external prerequisites. Configure `AF3SPEED_MAIN` and `AF3_DATABASES` where applicable. Check the selected commands, GPU assignments and output directories before running.
