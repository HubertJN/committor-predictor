#!/bin/bash
# The whole pipeline after training: datasets, MSMs, tables and figures, for every condition.
# Run from the repository root with the environment active. Every step skips or overwrites
# what it wrote before, so the script can be rerun; the dataset build resumes per coordinate.
set -e
python scripts/build_database.py --all
python scripts/scan_size_perimeter.py --all
python -W ignore scripts/run_msm.py --all
python scripts/tables/fidelity.py
python scripts/tables/rate_table.py
for figure in nucleation conditional_committor fidelity_ladder lagtime its_diagnostic \
              transition_path_time mle parameter_search saliency size_perimeter; do
    python -W ignore scripts/figures/$figure.py
done
