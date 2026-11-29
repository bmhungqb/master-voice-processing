#!/usr/bin/env bash
# cross-fitting: tau chosen on dev-X with a verifier trained on (other dev set + train-clean-100); final verifier (all) on test
set -e; PY=/work/work/venv/bin/python; WORK=/work/work; OUT=/work/vr; LM=kenlm:$WORK/4-gram.bin
until grep -aq VR2_DONE /work/vr2.log; do sleep 10; done
for h in dev-clean dev-other; do
  $PY ctcws_verifier.py train --out $OUT --cs 3 --ali 0.6 --feats v3 --vtag _4gram --dev $OUT/dev_feats_raw_cs3.0_ali0.6.4-gram.bin.csv \
      --train_extra $OUT/feats_raw_train-clean-100_cs3.0_ali0.6.4-gram.bin.csv --hold $h
done
$PY ctcws_verifier.py eval --work $WORK --out $OUT --configs configs_vr_cf.json --lm $LM
echo VR3_DONE
