#!/usr/bin/env bash
# clean protocol: verifier trained on train-clean-100 only; tau chosen on dev-clean+dev-other; test evaluated with every tau (choice fixed on dev)
cd "$(dirname "$0")/.."   # paths below are relative to code/ctc_ws/
set -e; PY=${PY:-work/venv/bin/python}; WORK=${WORK:-work}; OUT=${OUT:-runs/vr}; LM=kenlm:$WORK/4-gram.bin
$PY make_dev_tsv.py $WORK
$PY ctcws_verifier.py train --out $OUT --cs 3 --ali 0.6 --feats v3 --vtag _4gram --dev $OUT/dev_feats_raw_cs3.0_ali0.6.4-gram.bin.csv \
    --train_extra $OUT/feats_raw_train-clean-100_cs3.0_ali0.6.4-gram.bin.csv --no_dev
$PY ctcws_verifier.py eval --work $WORK --out $OUT --configs configs/configs_vr_dev.json --lm $LM
$PY ctcws_verifier.py eval --work $WORK --out $OUT --configs configs/configs_vr_test_nodev.json --lm $LM
echo VR2_DONE
