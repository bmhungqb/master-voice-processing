#!/usr/bin/env bash
# CTC-WS+VR: verify-then-resolve. Features of ALL spotter candidates (dev + train-clean-100), LibriSpeech 4-gram LM, eval.
cd "$(dirname "$0")/.."   # paths below are relative to code/ctc_ws/
set -e; PY=${PY:-work/venv/bin/python}; WORK=${WORK:-work}; OUT=${OUT:-runs/vr}; LM=kenlm:$WORK/4-gram.bin
for cs in 3 4; do
  $PY ctcws_verifier.py extract --raw --work $WORK --out $OUT --cs $cs --ali 0.6 --ns 1000 --lm none --procs 20
  $PY ctcws_verifier.py extract --raw --work $WORK --out $OUT --cs $cs --ali 0.6 --ns 1000 --subsets train-clean-100 --chunk 2600 --lm none --procs 20
  $PY ctcws_verifier.py addlm --lm $LM --files $OUT/dev_feats_raw_cs$cs.0_ali0.6.csv $OUT/feats_raw_train-clean-100_cs$cs.0_ali0.6.csv
  $PY ctcws_verifier.py train --out $OUT --cs $cs --ali 0.6 --feats v3 --vtag _4gram --dev $OUT/dev_feats_raw_cs$cs.0_ali0.6.4-gram.bin.csv \
      --train_extra $OUT/feats_raw_train-clean-100_cs$cs.0_ali0.6.4-gram.bin.csv
done
$PY ctcws_verifier.py eval --work $WORK --out $OUT --configs configs/configs_vr_eval.json --lm $LM
echo VR_DONE
