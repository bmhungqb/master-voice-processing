# CTC-WS: demo, ablation study and CTC-WS+VR

Code for everything about the CTC-based Word Spotter (CTC-WS, Andrusenko et al., Interspeech 2024) in the report:
the demo (Section 3.3), the ablation study (Section 3.4) and the in-depth analysis with our improvement CTC-WS+VR (Section 4).

CTC-WS itself is **not re-implemented**: all decoding uses the official NeMo code (<https://github.com/NVIDIA/NeMo>, tag `v3.0.0`,
commit `fd6a877`, Apache-2.0), mainly `scripts/asr_context_biasing/eval_greedy_decoding_with_context_biasing.py` and the
spotter in `nemo.collections.asr.parts.context_biasing`. No acoustic model is trained.

## Folder layout

```
ctc_ws/
├── README.md                      this file
├── setup_env.sh                   NeMo v3.0.0 + Python 3.11 venv in work/
├── 01_ctcws_setup_baseline.ipynb  notebook version of setup + demo (Colab / Kaggle)
│
├── run_demo.py                    Demo: NeMo tutorial set, greedy vs CTC-WS + parameter sweep      -> results/
├── ablation.py                    Ablation E1-E9 on LibriSpeech (official NeMo script)            -> results_ablation/
├── make_report.py                 tables + figures of the ablation
├── make_ablation_figs.py          extra ablation figures used in the report (E2b, E3, E9, E4-E7)
│
├── analyze_fa.py                  false-alarm taxonomy (word variants, insertions, ...)           -> results_plus/fa_taxonomy.txt
├── ctcws_plus.py                  CTC-WS+  : rule guard (stem / insertion guard)                   -> results_plus/
├── make_report_plus.py, bootstrap_wer.py
├── ctcws_verifier.py              CTC-WS+V (learned verifier) and CTC-WS+VR (verify-then-resolve): extract / addlm / train / eval
├── make_report_v.py, bootstrap_v.py         reports for CTC-WS+V (v1)                              -> results_v/
├── make_report_v3.py, bootstrap_v3.py       reports for v2/v3 features + paired bootstrap          -> results_v3/, results_v4/
├── make_report_vr.py              final tables + frontier figure of CTC-WS+VR                      -> results_vr/
├── make_analysis_figs.py          figures of report Section 4                                     -> results_vr/figures/
├── make_dev_tsv.py                is21-style reference files for dev-clean / dev-other (to score dev like test)
├── hfdl.py                        download LibriSpeech train-clean-100 from the HF parquet mirror
│
├── configs/                       one JSON per evaluation (list of systems / operating points)
├── scripts/                       shell pipelines used for the CTC-WS+V / CTC-WS+VR runs (see below)
├── ablation_ws_ctc.md             detailed guide for the ablation (Vietnamese)
├── ctcws_plus.md                  detailed write-up of CTC-WS+, CTC-WS+V and CTC-WS+VR (Vietnamese)
│
└── checkpoints/                   verifiers trained by us (see "Checkpoints")
```

`work/` (NeMo clone, venv, datasets, caches; ~2 GB) and `runs/` (intermediate features and per-utterance outputs) are created
when you run the code and are not part of the submission.

## Requirements

- Linux with a CUDA GPU (we used an NVIDIA RTX PRO 6000 on the molab cloud; a T4 should work for the demo and the ablation).
- `uv` (used by `setup_env.sh`), about 3 GB of disk for `work/`, internet access for NeMo, the model and the datasets.
- For CTC-WS+VR additionally: `pip install rapidfuzz scikit-learn joblib https://github.com/kpu/kenlm/archive/master.zip`
  (kenlm needs `make`), the LibriSpeech 4-gram LM as a KenLM binary at `work/4-gram.bin`
  (e.g. `language_model/4-gram.bin` of the HF repo `patrickvonplaten/wav2vec2-large-960h-lv60-self-4-gram`), and LibriSpeech
  dev-clean, dev-other and train-clean-100 (`python hfdl.py work` downloads train-clean-100).
- For the figures: `matplotlib`, `pandas`, `tabulate` (any Python 3.10+).

## How to re-run

All commands are run from `code/ctc_ws/`.

### 0. Environment

```bash
bash setup_env.sh work            # clone NeMo v3.0.0, create work/venv (Python 3.11), install torch + nemo_toolkit[asr]==3.0.0
# check: the last line printed must be "OK: NeMo v3.0.0 at fd6a877..."
```

### 1. Demo (report Section 3.3)

```bash
work/venv/bin/python run_demo.py --work work --out results      # about 5 min on a GPU
```

Greedy CTC vs CTC-WS on the NeMo tutorial set (10 GTC segments, 20 terms), plus a one-factor sweep of `context_score`,
`ctc_ali_token_weight` and `beam_threshold`. Output: `results/summary.csv`, `results/qualitative.md`, per-run logs.

### 2. Ablation study (report Section 3.4)

```bash
work/venv/bin/python ablation.py --work work --out results_ablation --device cuda \
    --exp size grid grid_size minlen targets model other scope scope_grid      # about 1.5-2 h on a GPU
work/venv/bin/python make_report.py results_ablation                           # tables.md + figures/
python make_ablation_figs.py results_ablation                                   # extra report figures
```

| `--exp` | Report | What changes |
|---|---|---|
| `size` | E1 | number of distractors, one global list |
| `grid`, `grid_size` | E2, E3 | `context_score` x `ctc_ali_token_weight`, beam threshold, at several list sizes |
| `minlen`, `targets` | E4, E5 | minimum word length; distractors only |
| `model`, `other` | E6, E7 | hybrid FastConformer CTC head; test-other |
| `scope`, `scope_grid` | E8, E9 | one list per speaker; `context_score` with per-speaker lists |

Details (parameters, CSV columns, run times): `ablation_ws_ctc.md`.

### 3. In-depth analysis and improvements (report Section 4)

The three improvements were built in this order; only the last one is the final method.

| Step | Method | Commands | Results |
|---|---|---|---|
| 1 | **CTC-WS+** rule guard | `work/venv/bin/python ctcws_plus.py --work work --out results_plus --configs configs/configs_eval.json` (and `configs_eval_other.json`, `configs_frontier.json`), then `python make_report_plus.py results_plus`, `python bootstrap_wer.py`, `python analyze_fa.py --work work <runs>` | `results_plus/` |
| 2 | **CTC-WS+V** verifier v1 | `ctcws_verifier.py extract / train / eval` with `configs/configs_v_*.json` (see `ctcws_plus.md`, part 2), then `make_report_v.py`, `bootstrap_v.py` | `results_v/` |
| 3 | **CTC-WS+VR** (final) | `bash scripts/run_vr.sh`, `bash scripts/run_vr2.sh`, `bash scripts/run_vr3.sh`, `bash scripts/run_vr_final.sh`, then `python make_report_vr.py` and `python make_analysis_figs.py results_vr` | `results_vr/` |

What the CTC-WS+VR scripts do:

| Script | Purpose |
|---|---|
| `scripts/run_vr.sh` | features of **all** spotter candidates on dev + train-clean-100, 4-gram LM features, train the verifier, evaluate on test |
| `scripts/run_vr2.sh` | dev reference files; verifier trained without dev data; dev and test evaluation for every threshold τ |
| `scripts/run_vr3.sh` | cross-fitting: choose τ on dev-clean with a verifier trained without dev-clean (and vice versa) |
| `scripts/run_vr_final.sh` | robustness (distractor seeds, list sizes 0-10000), component ablation, zero-shot hybrid model, paired bootstrap |
| `scripts/run_os.sh` | oracle verifiers (labels instead of the classifier) -> upper bounds |
| `scripts/run_v3.sh`, `run_v4_extract.sh`, `run_v4_rest.sh`, `run_v4b.sh` | intermediate steps: full-sum CTC and LM features (GPT-2, 4-gram, Qwen2.5-7B) with standard resolution -> `results_v3/`, `results_v4/` |

The scripts read `PY` (Python of the NeMo venv, default `work/venv/bin/python`), `WORK` (default `work`) and `OUT`
(default `runs/<step>`) from the environment, e.g. `OUT=/data/vr bash scripts/run_vr.sh`. The full write-up, including the
choice of τ and all intermediate results, is in `ctcws_plus.md`, part 3.

## Checkpoints (trained by us)

The only models we trained are the small verifiers (gradient boosting, scikit-learn) in `checkpoints/`:

| File | Model | Used for |
|---|---|---|
| `verifierv3_4gram+tr_cs3.0_ali0.6.joblib` | **CTC-WS+VR final verifier** (v3 features: spotter/greedy scores, full-sum CTC, 4-gram LM; trained on dev + train-clean-100) | final results |
| `verifier_cs4.0_ali1.0.joblib` | CTC-WS+V verifier v1 (`cs=4, ali=1.0`) | verifier v1 baseline |
| `verifier_cs5.0_ali0.6.joblib`, `verifier_v2_N1000-10000.joblib` | other CTC-WS+V variants | robustness / frontier runs |

`ctcws_verifier.py eval` loads `verifier<tag>_cs<cs>_ali<ali>.joblib` from its `--out` folder, so to evaluate with a saved
verifier without retraining:

```bash
mkdir -p runs/vr && cp checkpoints/verifierv3_4gram+tr_cs3.0_ali0.6.joblib runs/vr/
work/venv/bin/python ctcws_verifier.py eval --work work --out runs/vr --configs configs/configs_vr_eval.json --lm kenlm:work/4-gram.bin
```

The acoustic model (`stt_en_fastconformer_ctc_large`) is the pretrained NeMo model and is downloaded automatically.

## Outputs

This package contains source code only. The scripts write their outputs to `results/`, `results_ablation/`,
`results_plus/`, `results_v*/` and `runs/` (created on first run); the saved outputs used in the report are kept in the
project repository, not in this package.

## Notes

- All numbers are our own runs. The NeMo tutorial text states a 35.68 % greedy WER on the demo set; with NeMo v3.0.0 we get 34.17 %.
- Greedy decoding is deterministic, so each setting is run once; the distractor seed is 0 unless stated.
- The is21 bias lists are built from the reference transcripts (standard protocol), so absolute B-WER is optimistic; all systems share the same lists.
- The runs were done on a molab cloud sandbox; long jobs were started with `nohup` and results copied back after each step.
