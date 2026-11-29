#!/usr/bin/env bash
set -e; PY=/work/work/venv/bin/python; WORK=/work/work; OUT=/work/v4
until grep -aq V4_DONE /work/v4.log; do sleep 10; done
$PY ctcws_verifier.py eval --work $WORK --out $OUT --configs configs_v4b_4gram.json --lm kenlm:$WORK/4-gram.bin
$PY ctcws_verifier.py eval --work $WORK --out $OUT --configs configs_v4b_qwen7b.json --lm Qwen/Qwen2.5-7B
echo V4B_DONE
