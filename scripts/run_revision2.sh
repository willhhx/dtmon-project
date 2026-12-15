#!/usr/bin/env bash
# Second and third revision analyses (BMC Research Notes). Run from the project root.
# Usage: bash scripts/run_revision2.sh [n_jobs]
set -e
J=${1:-4}
python3 -m dtmon.revision2 bench    --n-patients 500 --seed 2026 --n-jobs "$J"
python3 -m dtmon.revision2 transfer --n-patients 300 --seed 2026
python3 -m dtmon.revision2 resid    --n-patients 300 --seed 2026
python3 -m dtmon.revision2 equiv    --n-patients 300 --seed 2026
python3 -m dtmon.revision2 mouse    --csv data/tumor.csv --k-burn 5
python3 -m dtmon.revision2 analyze  --n-boot 2000
python3 scripts/far_by_scheme.py    --out results/revision3 --n-jobs "$J"
