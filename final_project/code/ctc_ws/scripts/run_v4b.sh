#!/usr/bin/env bash
# evaluation of the v4 verifiers on more operating points (4-gram LM and Qwen2.5-7B features)
cd "$(dirname "$0")/.."   # paths below are relative to code/ctc_ws/
set -e; PY=${PY:-work/venv/bin/python}; WORK=${WORK:-work}; OUT=${OUT:-runs/v4}
$PY ctcws_verifier.py eval --work $WORK --out $OUT --configs configs/configs_v4b_4gram.json --lm kenlm:$WORK/4-gram.bin
$PY ctcws_verifier.py eval --work $WORK --out $OUT --configs configs/configs_v4b_qwen7b.json --lm Qwen/Qwen2.5-7B
echo V4B_DONE
