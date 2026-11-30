#!/usr/bin/env bash
# Analyses requested in peer review (BMC Research Notes). Run from the project root.
# Usage: bash scripts/run_revision.sh [n_jobs]
set -e
J=${1:-4}
python3 -m dtmon.revision bench   --n-patients 500 --seed 2026 --n-jobs "$J"
python3 -m dtmon.revision equiv   --n-patients 300 --seed 2026
python3 -m dtmon.revision acf     --n-patients 300 --seed 2026
python3 -m dtmon.revision mouse   --csv data/tumor.csv --k-burn 5
python3 -m dtmon.revision analyze --n-boot 2000
