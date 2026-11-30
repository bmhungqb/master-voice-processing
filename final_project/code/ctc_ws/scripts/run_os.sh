#!/usr/bin/env bash
# oracle verifier sweep (labels instead of the classifier): standard resolution vs. verify-then-resolve -> results_v4/oracle_sweep.csv
cd "$(dirname "$0")/.."   # paths below are relative to code/ctc_ws/
set -e; PY=${PY:-work/venv/bin/python}; WORK=${WORK:-work}; OUT=${OUT:-runs/os}
$PY ctcws_verifier.py eval --work $WORK --out $OUT --configs configs/configs_oracle_sweep.json
echo OS_DONE
