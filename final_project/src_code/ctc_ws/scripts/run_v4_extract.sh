#!/usr/bin/env bash
# features of spotted hyps on train-clean-100 (11 chunks of ~2600 utts, list = chunk rare words + 1000 distractors), no LM yet
cd "$(dirname "$0")/.."   # paths below are relative to code/ctc_ws/
set -e; PY=${PY:-work/venv/bin/python}; WORK=${WORK:-work}; OUT=${OUT:-runs/v4}
for sp in "4 1.0" "3 0.6"; do set -- $sp
  $PY ctcws_verifier.py extract --work $WORK --out $OUT --cs $1 --ali $2 --ns 1000 --subsets train-clean-100 --chunk 2600 --lm none --procs 20
done
echo EXTRACT_DONE
