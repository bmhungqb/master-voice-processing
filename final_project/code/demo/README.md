# Live demo: CopyNE · CTC-WS · CTC-WS+VR on one page

One Gradio page runs the three contextual-biasing systems on curated test utterances, and also on uploaded or recorded audio:

| Side | Model / data | Systems shown |
|---|---|---|
| English | NeMo `stt_en_fastconformer_ctc_large`, LibriSpeech test-clean, list = all is21 rare words of test-clean + 1,000 distractors (5,250 words) | greedy CTC → **CTC-WS** (official NeMo spotter, cs=3, ali=0.6, beam=5) → **CTC-WS+VR** (ours, τ=0.03) |
| Mandarin | CopyNE `avg.model`, AISHELL-1 test | CTC greedy → attention (+dict) → **CopyNE** (copy_attention, γ=0.90) |

CTC-WS and CTC-WS+VR get exactly the same audio, log-probs and list; only the decision step differs. The page also has a table with
every spotter candidate, its verifier probability and whether CTC-WS+VR kept it.

Demo video (recorded on molab, RTX PRO 6000 Blackwell): [`demo.mp4`](demo.mp4) (3:26, 1600×1000, four cases, audio of every clip played in the video).

## Cases (`presets.json`)

| Case | English (test-clean) | Mandarin (AISHELL-1) |
|---|---|---|
| 1 · rare name rescued | `237-134493-0000`: greedy *burkson*; CTC-WS and CTC-WS+VR both give **bergson** | `W0179`: CTC/attention give the homophone 邓玉松; CopyNE copies **邓郁松** |
| 2 · false alarm | `1580-141083-0008`: CTC-WS turns *proof* into list word *proofs*; CTC-WS+VR rejects it (p=0.008) | `W0220`: no entity, yet CopyNE copies 建设银行 at γ=0.90 |
| 3 · gain + false alarm, big lists | `2961-961-0000`: CTC-WS fixes *timaeus* but makes *republic → republican*; CTC-WS+VR keeps the fix only | `W0281`: with all 1,186 entities, CTC 特朗, attention 拓览, CopyNE **拓朗** |
| 4 · one audio file for all three | the same `237-134493-0000.flac` as case 1 → CTC-WS and CTC-WS+VR give **bergson** | the **same file** goes into CopyNE (dictionary BERGSON / 柏格森). The released model is Mandarin-only, so it outputs letter noise and copies nothing at γ=0.90 (at γ=0.3 it copies BERGSON in the wrong place). This shows its language limit, not a score. |

The English cases were picked from the per-utterance outputs of a full test-clean run made in the same session
(`configs_demo_eval.json`). That run reproduced the canonical numbers exactly: CTC-WS WER 4.22 / B-WER 3.11 / 1,482 false alarms,
CTC-WS+VR WER 1.94 / B-WER 2.79 / 316 false alarms (see `../ctc_ws/results_vr/tables.md`). `demo_all.py --self-test` checks that the
single-utterance path in the app gives the same outputs as that run.

## Opening it from the molab notebook

A public `--share` link was not used. Instead the marimo notebook in the sandbox (`molab_notebook.py`, copied here) is a front-end
for the running app: pick a case, listen to both inputs (`mo.audio`), press **Run all three methods** (it uploads the clips and calls
the app's `run_all` API on localhost:7860), and see the same result cards plus the recorded video (`mo.video`).

## Files

| File | Purpose |
|---|---|
| `demo_all.py` | the Gradio app (NeMo venv); the CTC-WS / CTC-WS+VR engine reuses `ctc_ws/ctcws_verifier.py` (`spot`, `hyp_rows`, `add_lm`, `resolve`) |
| `copyne_worker.py` | CopyNE in its own Python 3.10 venv, one JSON request per line over stdin/stdout (wraps `copyne/demo_app.py:CopyNEDemoEngine`) |
| `demo_prep.py` | writes LibriSpeech test-clean from the HF parquet shard, saves the biasing list, picks showcase utterances (`candidates.json`) |
| `configs_demo_eval.json` | the two eval configs (default, VR τ=0.03) on test-clean |
| `presets.json`, `biasing_list.txt` | the three cases and the 5,250-word list |
| `molab_notebook.py` | the marimo front-end cells used on molab (needs the app running on localhost:7860) |
| `record_demo.py` | Playwright recording (captions in the page) + ffmpeg mux of the clips played, at the logged times |

## Re-run (molab layout)

```bash
bash ctc_ws/setup_env.sh /work/work                                   # NeMo 3.0.0 venv (Python 3.11)
uv pip install --python /work/work/venv/bin/python https://github.com/kpu/kenlm/archive/master.zip rapidfuzz soundfile pyarrow joblib gradio playwright
# LibriSpeech 4-gram (openslr 11; openslr.trmal.net was by far the fastest mirror) -> KenLM binary
curl -L https://openslr.trmal.net/resources/11/4-gram.arpa.gz | gunzip > /work/work/4-gram.arpa && build_binary /work/work/4-gram.arpa /work/work/4-gram.bin
# CopyNE: Python 3.10 venv; torch 2.0.1 has no Blackwell (sm_120) kernels, torch 2.7.1+cu128 runs the released checkpoint unchanged
uv pip install --python /work/copyne_work/venv310/bin/python torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python demo_prep.py layout --work /work/work                          # test-clean parquet -> LibriSpeech layout
python ../ctc_ws/ctcws_verifier.py eval --work /work/work --out /work/vrdemo --configs configs_demo_eval.json --lm kenlm:/work/work/4-gram.bin
python demo_prep.py pick --work /work/work --runs /work/vrdemo/runs/v --out /work/demo
cp presets.json biasing_list.txt /work/demo/                          # or edit presets from candidates.json
python demo_all.py --self-test                                        # every case through all systems
python demo_all.py --port 7860                                        # add --share for a public gradio.live link
python record_demo.py --url http://127.0.0.1:7860 --out /work/demo/video
```

CopyNE falls back to CPU if the GPU cannot run it (`--copyne-device cpu`). `--no-copyne` runs the English side only.
