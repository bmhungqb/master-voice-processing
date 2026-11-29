# CTC-WS demo: how to re-run

CTC-based Word Spotter (Interspeech 2024), using the **official NeMo implementation** (no model code written by us).
Upstream: <https://github.com/NVIDIA/NeMo>, tag `v3.0.0`, commit `fd6a877539710e2b98f28c43272ff81312f83417`
(script: `scripts/asr_context_biasing/eval_greedy_decoding_with_context_biasing.py`). License: Apache-2.0.

**Status (27 Nov 2026): executed on molab (NVIDIA RTX PRO 6000 Blackwell). Not yet tried on Colab T4 / Kaggle.**
Results of that run are in `results/`.

## Quick start

```bash
bash setup_env.sh work            # clone NeMo v3.0.0, Python 3.11 venv, torch cu128, nemo_toolkit[asr]==3.0.0
work/venv/bin/python run_demo.py --work work --out results
```
Or open `01_ctcws_setup_baseline.ipynb`. A CUDA GPU is needed (CPU may work but was not tested). Total time on molab: about 5 min after setup.

## What is evaluated

Model `stt_en_fastconformer_ctc_large` (pretrained, no training). Data: the NeMo tutorial set `context_biasing_data`
(10 GTC talks, 20 words such as gpu, nvidia, nvlink, omniverse). Metrics are printed by the official script:
WER/CER (greedy) and precision / recall / F-score of the context-biasing words.

`run_demo.py` runs: (1) greedy CTC without biasing, (2) CTC-WS with the tutorial defaults
(`beam_threshold=7`, `context_score=3`, `ctc_ali_token_weight=0.5`), (3) a one-factor-at-a-time sweep of those three parameters.

## Results (our run, `results/summary.csv`)

| Setting | WER % | CER % | Precision | Recall | F1 |
|---|---|---|---|---|---|
| No biasing (greedy CTC) | 34.17 | 7.98 | 1.00 | 0.067 | 0.125 |
| CTC-WS, defaults | 17.09 | 4.43 | 1.00 | 0.700 | 0.824 |
| `context_score=5` | 10.05 | 3.19 | 1.00 | 0.900 | 0.947 |
| `ctc_ali_token_weight=1.0` | 19.60 | 5.14 | 1.00 | 0.633 | 0.776 |

Full sweep: `results/summary.csv`. Examples where biasing changes the output: `results/qualitative.md`.
Run environment: `results/env.txt`. Per-run logs and prediction manifests: `results/<run>/`.

## Caveats

- The NeMo tutorial text states a baseline of 35.68 % WER and recall 0.033; we get 34.17 % and 0.067 with NeMo v3.0.0
  (the tutorial numbers probably come from an older release; we have not verified this). Our numbers are `\ours{}`, the tutorial's are not paper numbers.
- Only 10 utterances and 20 words, with all 20 words in the list (no distractors): the sweep shows trends, not statistically reliable differences.
  Precision is 1.0 everywhere, so false alarms are not stressed; larger lists with distractors are still to do.
- The tutorial manifest uses relative audio paths; `run_demo.py` rewrites them to absolute paths.
- The paper's LibriSpeech (rare-word lists with 100/500/1000 distractors) evaluation is not reproduced yet; it needs a manifest built from `is21_deep_bias` and the same NeMo script.

## Improvement: CTC-WS+

A training-free post-filter (stem / insertion guard) on the official spotter output lowers WER vs the default CTC-WS by about 2.5 points on LibriSpeech (significant, paired bootstrap) and is below greedy WER. See `ctcws_plus.md`; code `ctcws_plus.py`; results `results_plus/`.

A learned verifier (CTC-WS+V, gradient boosting trained on dev-clean/dev-other, no ASR training) lowers WER by ~18-20% vs greedy and ~50-60% vs the default CTC-WS on the full test-clean / test-other, and transfers zero-shot to a second acoustic model. Its rare-word error stays above the default CTC-WS (a trade-off). See `ctcws_plus.md` part 2.

**Final improvement: CTC-WS+VR (verify-then-resolve), `ctcws_plus.md` part 3, `results_vr/`.** NeMo's spotter resolves overlapping
candidates by spotter score before any verification, so a verifier can only reject. CTC-WS+VR takes all spotter candidates, scores each
with a verifier (spotter/greedy scores + full-sum CTC likelihood + LibriSpeech 4-gram LM context, trained on dev + train-clean-100) and
resolves overlaps by verifier probability. With tau chosen on dev by cross-fitting (tau=0.03) it beats the default CTC-WS on both WER and
B-WER on test-clean (1.94 / 2.79 vs 4.22 / 3.11) and test-other (3.67 / 6.77 vs 6.46 / 7.48), significant in a paired bootstrap, and
keeps winning on both metrics across distractor seeds, list sizes 0-10000 and zero-shot on the hybrid FastConformer CTC head.
