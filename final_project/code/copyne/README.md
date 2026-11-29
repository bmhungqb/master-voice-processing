# CopyNE demo: how to re-run

Reproduces and evaluates CopyNE (Zhou et al., ACL 2024) using the released `avg.model` checkpoint on AISHELL-1.
Upstream code: <https://github.com/zsLin177/CopyNE>, pinned at commit `e6c0c574421f4b251e7693d9fc3bf4749e29aeeb`.

**Status (29 Nov 2026): executed end-to-end on WSL2 `Ubuntu-24.04` (NVIDIA GeForce RTX 2060 SUPER, 8 GB VRAM).** Not yet re-run on Colab T4 / Kaggle. All compact tables, qualitative examples, environment freeze, and figures are stored under [`results/`](results/).

## Quick start (Linux / WSL2 CUDA or Colab T4)

```bash
# 1. Build Python 3.10 venv, clone pinned upstream CopyNE, and download avg.model (236,477,669 bytes)
WORK=/home/tqhung/copyne_work DOWNLOAD_CKPT=1 bash setup_env.sh

# 2. Download AISHELL-1 via HF mirror (or --tarballs-dir if S0764..S0916 are cached), extract test speakers,
#    verify 0 missing wavs across test-ne (2,244 utts) and test_addne (7,176 utts), and delete the 15.58 GB .tgz
/home/tqhung/copyne_work/venv310/bin/python prepare_data.py \
  --repo /home/tqhung/copyne_work/CopyNE --source hf --delete-archive

# 3. 50-utterance smoke test (4 modes)
/home/tqhung/copyne_work/venv310/bin/python run_demo.py \
  --repo /home/tqhung/copyne_work/CopyNE --venv /home/tqhung/copyne_work/venv310 \
  --model-dir /home/tqhung/copyne_work/ckpt --manifest test-ne --limit 50 --batch-size 16 --seed 1 --out /home/tqhung/copyne_work/runs/smoke

# 4. Stage A: Core Demo on test-ne (2,244 utts) and test_addne (7,176 utts)
/home/tqhung/copyne_work/venv310/bin/python run_demo.py \
  --repo /home/tqhung/copyne_work/CopyNE --venv /home/tqhung/copyne_work/venv310 \
  --model-dir /home/tqhung/copyne_work/ckpt --manifest test-ne --batch-size 16 --seed 1 --out /home/tqhung/copyne_work/runs/test_ne
/home/tqhung/copyne_work/venv310/bin/python run_demo.py \
  --repo /home/tqhung/copyne_work/CopyNE --venv /home/tqhung/copyne_work/venv310 \
  --model-dir /home/tqhung/copyne_work/ckpt --manifest test_addne --batch-size 16 --seed 1 --out /home/tqhung/copyne_work/runs/test_addne

# 5. Stage B: Threshold gamma (0.0..0.99) & dictionary scale (x0.85..x4) sweeps on test-ne
/home/tqhung/copyne_work/venv310/bin/python run_sweeps.py \
  --repo /home/tqhung/copyne_work/CopyNE --venv /home/tqhung/copyne_work/venv310 \
  --model-dir /home/tqhung/copyne_work/ckpt --stage-a-dir /home/tqhung/copyne_work/runs/test_ne \
  --batch-size 16 --x4-batch-size 8 --seed 1 --out /home/tqhung/copyne_work/runs/sweeps

# 6. Build compact tables, qualitative examples, and PNG plots into results/
/home/tqhung/copyne_work/venv310/bin/python make_report.py \
  --repo /home/tqhung/copyne_work/CopyNE --runs /home/tqhung/copyne_work/runs --out results
```

For Google Colab / Kaggle, open [`01_copyne_setup_baseline.ipynb`](01_copyne_setup_baseline.ipynb) with a GPU runtime (T4 or higher). The notebook auto-detects Colab vs. Kaggle (using `/tmp/copyne_work` on Kaggle to fit its 20 GB disk cap) and clones this repository automatically if `CODE_DIR` is not already mounted on Drive. A CUDA GPU is required because upstream `main.py` initializes NCCL DDP even for one GPU.

## Interactive Web Demo (Gradio)

Upstream `main.py api` crashes on blank dictionaries or `gradio==3.50.2` file uploads, initializes `threshold=0.0`, and runs only one decoding mode in a Chinese UI. [`demo_app.py`](demo_app.py) wraps the same released `avg.model` checkpoint on a single CUDA GPU with all four decoding modes (`ctc_greedy_search`, `attention_nodict`, `attention`, `copy_attention`) side by side, a live `γ` threshold slider (default `0.90`), editable entity dictionary with safe null-context fallback, and four one-click AISHELL-1 showcase presets:

```bash
# Verify all 4 presets, empty-dict guard, live removal, and gamma suppression on GPU
/home/tqhung/copyne_work/venv310/bin/python demo_app.py \
  --repo /home/tqhung/copyne_work/CopyNE --model-dir /home/tqhung/copyne_work/ckpt --self-test

# Launch the interactive English web UI at http://127.0.0.1:7860 (add --share on Colab/Kaggle)
/home/tqhung/copyne_work/venv310/bin/python demo_app.py \
  --repo /home/tqhung/copyne_work/CopyNE --model-dir /home/tqhung/copyne_work/ckpt --port 7860
```

## Scripts

| File | Purpose |
|---|---|
| `requirements-eval.txt` | Pinned packages for Python 3.10 (`torch==2.0.1`, `torchaudio==2.0.2`, `gradio==3.50.2`, `matplotlib==3.10.9`, `huggingface_hub==0.36.2`, ...) |
| `setup_env.sh` | Clones upstream CopyNE at pinned commit, builds Python 3.10 venv with `uv`, optionally downloads & verifies `avg.model` (`DOWNLOAD_CKPT=1`) |
| `prepare_data.py` | Downloads AISHELL-1 (`--source hf` default via `JazerJu/aishell1-full-slr33`, `--source openslr` mirrors, or reuses `--tarballs-dir`), extracts the 20 test speakers (`S0764..S0916`), rewrites manifest `wav` paths, writes gold `.text`, checks 0 missing wavs |
| `run_demo.py` | Runs `evaluate` across up to 4 modes, archives per-run `ne_gold.text`/`ne_pred.text`, computes CER, NE-CER, NE exact match, NE/non-NE utterance CER, and dictionary false alarms |
| `demo_app.py` | Single-GPU 4-mode English Gradio web demo with 4 AISHELL-1 presets, empty-dict guard, live dictionary editor, and `γ` slider |
| `run_sweeps.py` | Sweeps `copy_threshold` (`0.0..0.99`) and dictionary scale (`x0.85`, `x1`, `x2`, `x4` using disjoint `train_ne.vocab` distractors) on `test-ne` |
| `make_report.py` | Aggregates Stage A + Stage B CSVs into `results/tables.md`, `results/qualitative.md`, and `results/figures/*.png` |
| `01_copyne_setup_baseline.ipynb` | Colab/Kaggle 1-click notebook with runtime detection, repo auto-clone, sweeps, and optional live Gradio launcher |

## Decoding modes

All modes evaluate the **same released `avg.model` checkpoint** (`conf/copyne-conformer.yaml`, `data_to_upload/multi_char.vocab`, beam size 10 for attention modes, `seed=1`):

| Mode | Meaning |
|---|---|
| `ctc_greedy_search` | Acoustic-only CTC greedy decoding; ignores the NE dictionary |
| `attention_nodict` | Beam-10 attention decoding (`copy_forward=False`) with 1-entry zero-occurrence placeholder `{"上交所": 0}` (equivalent to exact null-only context $E=\{\emptyset\}$) |
| `attention` | Beam-10 attention decoding with `test_ne.vocab` (`1,186` NEs), token by token using dictionary representation $r_u$ |
| `copy_attention` | Full CopyNE: dictionary representation $r_u$ + whole-entity span copying ($\gamma = 0.9$) |

## Results (our runs, `\ours{}`)

> Numbers below are **our own runs** (`\ours{}`). Author-reported ACL 2024 numbers (`\authorrep{}`) are shown only in explicit notes; the released checkpoint `avg.model` corresponds to **`CopyNE†`** (12-layer Conformer encoder + averaged checkpoints: `\authorrep{5.05%}` CER on `test-ne`, `\authorrep{5.03%}` CER on `test_addne` in Table 1; NE-CER for `CopyNE†` is not reported in Table 2).

### 1. Core Demo — `test-ne` (2,244 utterances, 3,082 entity mentions, 1,186 NEs)

| Mode | Dict size | CER (%) | NE-CER (%) | NE Exact (%) | FA count | FA utts | Speed (sents/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ctc_greedy_search` | 1186 | 6.69 | 10.45 | 76.90 | 18 | 18 | 155.03 |
| `attention_nodict` | 1 | 8.69 | 18.61 | 65.02 | 22 | 22 | 26.16 |
| `attention` | 1186 | 5.21 | 6.47 | 84.30 | 48 | 46 | 26.67 |
| `copy_attention` | 1186 | **4.66** | **2.50** | **94.52** | 131 | 128 | 24.33 |

### 2. Core Demo — `test_addne` (7,176 utterances: 2,376 with `ne_lst` [3,393 mentions incl. 311 1-char NEs] + 4,800 without NEs)

| Mode | CER (%) | NE-utt CER (%) | NonNE-utt CER (%) | NE-CER (%) | NE Exact (%) | FA count | FA non-NE utts |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ctc_greedy_search` | 5.07 | 6.67 | 4.18 | 10.36 | 78.34 | 20 | 1 |
| `attention_nodict` | 5.39 | 8.54 | **3.64** | 18.31 | 67.37 | 25 | 2 |
| `attention` | **4.39** | 5.26 | 3.90 | 6.56 | 84.85 | 94 | 39 |
| `copy_attention` | 4.72 | **4.77** | 4.70 | **2.73** | **94.11** | 369 | 220 |

Key finding on `test_addne`: span copying lowers entity-utterance CER (`5.26% -> 4.77%`) and cuts `NE-CER` by more than half (`6.56% -> 2.73%`), but introduces `224` false-alarm dictionary insertions across `220` entity-free utterances (`NonNE-utt CER` rises from `3.90%` to `4.70%`), making token-level `attention` slightly better on aggregate `test_addne` CER (`4.39%` vs `4.72%`).

### 3. Copy confidence threshold `gamma` sweep (`test-ne`, `copy_attention`)

| `gamma` | CER (%) | NE-CER (%) | NE Exact (%) | FA count | FA utts |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 8.69 | 3.76 | 94.68 | 735 | 630 |
| 0.5 | 6.89 | 2.97 | 95.33 | 498 | 457 |
| 0.7 | 5.38 | **2.37** | **95.68** | 260 | 250 |
| 0.9 | 4.66 | 2.50 | 94.52 | 131 | 128 |
| 0.99 | **4.48** | 3.23 | 92.31 | **63** | **61** |

### 4. Dictionary size & OOD sweep (`test-ne`, `copy_attention`, `gamma=0.9`)

| Scale | Dict size | OOD (%) | Distractors | CER (%) | NE-CER (%) | NE Exact (%) | FA count | FA utts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `x0.85` | 1008 | 15.01 | 0 | 4.79 | 3.30 | 93.02 | 138 | 135 |
| `x1` | 1186 | 0.0 | 0 | **4.66** | **2.50** | **94.52** | **131** | **128** |
| `x2` | 2372 | 0.0 | 1186 | 5.40 | 2.90 | 93.96 | 196 | 189 |
| `x4` | 4744 | 0.0 | 3558 | 6.08 | 3.71 | 92.28 | 261 | 248 |

Full tables, qualitative examples (`6` wins + `2` honest failure/false-alarm cases), and plots are in [`results/tables.md`](results/tables.md), [`results/qualitative.md`](results/qualitative.md), and [`results/figures/`](results/figures/).

## Upstream issues found and engineering notes

1. **Upstream audio download issues:** Hugging Face `AISHELL/AISHELL-1` only hosts speakers `S0002..S0101` (404 on test speakers `S0764..S0916`), and `https://us.openslr.org/resources/33/data_aishell.tgz` fails TLS verification (`RemoteCertificateNameMismatch`). `prepare_data.py` defaults to `--source hf` (`JazerJu/aishell1-full-slr33`, verified against `15,582,913,665` bytes and `SHA256SUMS`), falls back to working OpenSLR mirrors (`www.openslr.org`, `openslr.elda.org`, `openslr.magicdatatech.com`), extracts the 20 test speaker tarballs, and optionally deletes `data_aishell.tgz` (`--delete-archive`) after verifying 0 missing `.wav` files.
2. **Checkpoint download & vocabulary:** The Google Drive folder `1KP6JD7vFNkeo9ZWKba0ToDpQzd4Z1lhT` contains a single `avg.model` file (`1lXElJhlHkhMv9c_teUy9w2u-y_pnIF25`, `236,477,669` bytes), downloaded directly in `setup_env.sh` (`DOWNLOAD_CKPT=1`) with exact byte-size verification and `gdown` fallback. `avg.model` uses `conf/copyne-conformer.yaml` and `data_to_upload/multi_char.vocab` (`4419` tokens), automatically detected by `run_demo.py`.
3. **Requirements conflicts & Python version:** Upstream `requirements.txt` conflicts on `torch==2.0.1` + `torchaudio==2.0.0` and omits `gradio`, Python 3.12+ removes `imp`, and `gradio==3.50.2` crashes with `starlette>=1.0` (`TemplateResponse` signature change). `requirements-eval.txt` uses Python 3.10 and pins `torchaudio==2.0.2`, `gradio==3.50.2`, `fastapi==0.110.3`, `starlette==0.37.2`, and `pydantic==2.9.2`.
4. **WSL2 `LD_LIBRARY_PATH`:** On WSL2, `libcudnn_cnn_infer.so.8` fails to `dlopen("libcuda.so")` unless `/usr/lib/wsl/lib` is in `LD_LIBRARY_PATH`; `run_demo.py` prepends `/usr/lib/wsl/lib` and the venv `nvidia/*/lib` directories automatically.
5. **Eval non-determinism (`dither=0.1`):** Upstream `CLASDataset` (`utils/data.py:682`) applies `torchaudio.compliance.kaldi.fbank(..., dither=0.1)` even when `is_test=True`, so `--seed` affects evaluation. All runs here pass `--seed 1` and record it in `results/env.txt`.
6. **Zero-context attention behavior (`attention_nodict`):** CopyNE's `LSTMContextCoder` crashes on an empty `{}` dictionary, while an `<unk>` dummy token (`{"※": 0}`) causes out-of-distribution `concoder` states (18 empty outputs, `CER=9.88%`). `run_demo.py` uses `{"上交所": 0}` (an in-vocab entity with 0 occurrences in `test-ne` and `test_addne`), verified identical to exact null-only context $E=\{\emptyset\}$. Even under exact $E=\{\emptyset\}$, `CopyNE†`'s co-trained `output_layer([d_u, r_u])` occasionally terminates with `<eos>` right before entity spans (`D=285`, `CER=8.69%` on `test-ne`), demonstrating strong coupling between decoder predictions and $r_u$.
7. **Upstream `compute-necer.sh` footer assumption:** `compute-necer.sh` runs `head -n -7` before `build_file_for_ne_cer.py` (`lst[0:-1]`), which assumes an 8-line `compute-wer.py` footer (`Mandarin` + `Other`). On pure-Mandarin subsets (e.g. the 50-utt smoke test, 7-line footer) it drops the last utterance (`70` of `71` mentions). Full `test-ne` (`3,082` mentions) and `test_addne` (`3,393` mentions) both have an 8-line footer and evaluated 100% of mentions.
8. **License:** No `LICENSE` file in upstream `zsLin177/CopyNE`; code and checkpoint are used strictly for academic evaluation.
