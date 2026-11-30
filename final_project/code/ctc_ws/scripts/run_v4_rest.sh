#!/usr/bin/env bash
# after run_v4_extract.sh: LM features (LibriSpeech 4-gram; Qwen2.5-7B), verifiers with/without train-clean-100, evaluation
cd "$(dirname "$0")/.."   # paths below are relative to code/ctc_ws/
set -e; PY=${PY:-work/venv/bin/python}; WORK=${WORK:-work}; OUT=${OUT:-runs/v4}
cp -n ${V3_OUT:-runs/v3}/dev_feats_cs4.0_ali1.0.csv ${V3_OUT:-runs/v3}/dev_feats_cs3.0_ali0.6.csv ${V3_OUT:-runs/v3}/verifier_cs4.0_ali1.0.joblib $OUT/
for lm in "kenlm:$WORK/4-gram.bin 4gram 4-gram.bin" "Qwen/Qwen2.5-7B qwen7b Qwen2.5-7B"; do set -- $lm
  $PY ctcws_verifier.py addlm --lm $1 --files $OUT/dev_feats_cs4.0_ali1.0.csv $OUT/dev_feats_cs3.0_ali0.6.csv \
      $OUT/feats_train-clean-100_cs4.0_ali1.0.csv $OUT/feats_train-clean-100_cs3.0_ali0.6.csv
  for sp in "4.0 1.0" "3.0 0.6"; do
    c=${sp% *}; a=${sp#* }
    $PY ctcws_verifier.py train --out $OUT --cs $c --ali $a --feats v3 --vtag _$2 --dev $OUT/dev_feats_cs${c}_ali${a}.$3.csv
    $PY ctcws_verifier.py train --out $OUT --cs $c --ali $a --feats v3 --vtag _$2 --dev $OUT/dev_feats_cs${c}_ali${a}.$3.csv \
        --train_extra $OUT/feats_train-clean-100_cs${c}_ali${a}.$3.csv
  done
done
$PY ctcws_verifier.py eval --work $WORK --out $OUT --configs configs/configs_v4_4gram.json --lm kenlm:$WORK/4-gram.bin
$PY ctcws_verifier.py eval --work $WORK --out $OUT --configs configs/configs_v4_qwen7b.json --lm Qwen/Qwen2.5-7B
echo V4_DONE
