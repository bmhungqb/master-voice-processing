# Source code: Context-aware ASR (final project)

Source code and the checkpoints we trained, for the experiments in the report. Each folder has its own README with the
exact commands to re-run it. Datasets, pretrained models, virtual environments and saved results are not included; the
setup scripts download what is needed.

| Folder | What it contains | Report section |
|---|---|---|
| [`copyne/`](copyne/) | **Demo 1: CopyNE** (Group B, ACL 2024) on Mandarin AISHELL-1 with the released checkpoint: four decoding modes, copy-threshold and dictionary-size sweeps, Gradio demo app | 3.2 |
| [`ctc_ws/`](ctc_ws/) | **Demo 2: CTC-WS** (Group C, Interspeech 2024) with the official NeMo code; **ablation study** E1-E9 on LibriSpeech; **in-depth analysis** and our improvement **CTC-WS+VR** | 3.3, 3.4, 4 |

## Checkpoints

- **Trained by us:** the CTC-WS+V / CTC-WS+VR verifiers in [`ctc_ws/checkpoints/`](ctc_ws/checkpoints/) (scikit-learn
  `.joblib`, < 1 MB each). `verifierv3_4gram+tr_cs3.0_ali0.6.joblib` is the final CTC-WS+VR verifier.
- **Not trained by us (downloaded by the setup scripts):** the CopyNE checkpoint `avg.model` released by the authors
  (`copyne/setup_env.sh` with `DOWNLOAD_CKPT=1`), the NeMo FastConformer models (downloaded by NeMo), and the LibriSpeech
  4-gram LM used as a verifier feature.

## Quick start

```bash
# CopyNE (Python 3.10, CUDA GPU, ~20 GB disk for AISHELL-1)
cd copyne && export WORK=$HOME/copyne_work && DOWNLOAD_CKPT=1 bash setup_env.sh      # then follow copyne/README.md

# CTC-WS (Python 3.11, CUDA GPU, ~3 GB disk)
cd ctc_ws && bash setup_env.sh work
work/venv/bin/python run_demo.py --work work --out results                          # demo, ~5 min
work/venv/bin/python ablation.py --work work --out results_ablation --exp size       # one ablation experiment
```

No acoustic model is trained or fine-tuned; both papers are run with their released code and checkpoints.
