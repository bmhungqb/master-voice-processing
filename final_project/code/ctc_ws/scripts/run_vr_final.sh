#!/usr/bin/env bash
# final checks for CTC-WS+VR: robustness (seeds, list size), component ablation, zero-shot hybrid model, bootstrap
cd "$(dirname "$0")/.."   # paths below are relative to code/ctc_ws/
set -e; PY=${PY:-work/venv/bin/python}; WORK=${WORK:-work}; OUT=${OUT:-runs/vr}; LM=kenlm:$WORK/4-gram.bin
D=$OUT/dev_feats_raw_cs3.0_ali0.6; X=$OUT/feats_raw_train-clean-100_cs3.0_ali0.6
$PY ctcws_verifier.py train --out $OUT --cs 3 --ali 0.6 --feats v1 --dev $D.4-gram.bin.csv --train_extra $X.4-gram.bin.csv
$PY ctcws_verifier.py train --out $OUT --cs 3 --ali 0.6 --feats v2 --dev $D.4-gram.bin.csv --train_extra $X.4-gram.bin.csv
$PY ctcws_verifier.py train --out $OUT --cs 3 --ali 0.6 --feats v3 --vtag _4gram --dev $D.4-gram.bin.csv
$PY ctcws_verifier.py eval --work $WORK --out $OUT --configs configs/configs_vr_final.json --lm $LM
$PY ctcws_verifier.py eval --work $WORK --out $OUT --configs configs/configs_vr_hybrid.json --lm $LM --model hybrid
mkdir -p $OUT/runs/v && cp -rn ${V4_OUT:-runs/v4}/runs/v/test-*_v1_cs4_ali1.0_t0.5 $OUT/runs/v/
$PY bootstrap_v3.py $OUT/runs/v $WORK $OUT/bootstrap_vr_t0.03.txt vr_4gram+tr_cs3_ali0.6_t0.03 greedy default v1_cs4_ali1.0_t0.5 vr_4gram+tr_cs3_ali0.6_t0.2
$PY bootstrap_v3.py $OUT/runs/v $WORK $OUT/bootstrap_vr_t0.2.txt vr_4gram+tr_cs3_ali0.6_t0.2 greedy default v1_cs4_ali1.0_t0.5
echo FINAL_DONE
