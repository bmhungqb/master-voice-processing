#!/usr/bin/env bash
# CTC-WS+V2: full-sum CTC evidence features. Run from code dir; WORK=/work/work OUT=/work/v3
set -e; PY=${PY:-/work/work/venv/bin/python}; WORK=${WORK:-/work/work}; OUT=${OUT:-/work/v3}
for sp in "4 1.0" "3 0.6" "4 0.6"; do set -- $sp
  $PY ctcws_verifier.py extract --work $WORK --out $OUT --cs $1 --ali $2 --ns 1000 5000
  $PY ctcws_verifier.py train --out $OUT --cs $1 --ali $2 --feats v1
  $PY ctcws_verifier.py train --out $OUT --cs $1 --ali $2 --feats v2
  $PY ctcws_verifier.py train --out $OUT --cs $1 --ali $2 --feats v3
done
$PY ctcws_verifier.py eval --work $WORK --out $OUT --configs configs_v3_eval.json
echo V3_DONE
