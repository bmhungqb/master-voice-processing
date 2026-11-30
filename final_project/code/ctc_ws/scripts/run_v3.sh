#!/usr/bin/env bash
# CTC-WS+V2/V3: full-sum CTC features (v2) and GPT-2 LM features (v3) -> results_v3/
cd "$(dirname "$0")/.."   # paths below are relative to code/ctc_ws/
set -e; PY=${PY:-work/venv/bin/python}; WORK=${WORK:-work}; OUT=${OUT:-runs/v3}
for sp in "4 1.0" "3 0.6" "4 0.6"; do set -- $sp
  $PY ctcws_verifier.py extract --work $WORK --out $OUT --cs $1 --ali $2 --ns 1000 5000
  $PY ctcws_verifier.py train --out $OUT --cs $1 --ali $2 --feats v1
  $PY ctcws_verifier.py train --out $OUT --cs $1 --ali $2 --feats v2
  $PY ctcws_verifier.py train --out $OUT --cs $1 --ali $2 --feats v3
done
$PY ctcws_verifier.py eval --work $WORK --out $OUT --configs configs/configs_v3_eval.json
echo V3_DONE
