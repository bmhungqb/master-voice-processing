#!/usr/bin/env python3
"""CopyNE inference worker for demo_all.py (runs inside the CopyNE Python 3.10 venv).

Loads the released avg.model once through copyne/demo_app.py:CopyNEDemoEngine and answers one JSON request per stdin line:
  {"audio": "/path.wav", "dict": "e1\ne2", "full": false, "gamma": 0.9}
Each reply is one stdout line "@@JSON {...}" with the four decoding modes (copy_attention, attention, attention_nodict,
ctc_greedy_search). Other stdout lines (warnings) are ignored by the caller.

  python copyne_worker.py --repo /work/copyne_work/CopyNE --model-dir /work/copyne_work/ckpt [--device cpu]
"""
import argparse, json, sys, time, traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "copyne"))
import demo_app as D  # noqa: E402  (re-execs once to set LD_LIBRARY_PATH, then imports torch/gradio)
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True); ap.add_argument("--model-dir", required=True)
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    a = ap.parse_args()
    eng = D.CopyNEDemoEngine(repo=a.repo, model_dir=a.model_dir, config_rel="conf/copyne-conformer.yaml",
                             char_dict_rel="data_to_upload/multi_char.vocab", cmvn_rel="data_to_upload/aishell1_global_cmvn_mel80",
                             ne_dict_rel="data_to_upload/aishell_vocab/test_ne.vocab", device=a.device)
    out = lambda d: print("@@JSON " + json.dumps(d, ensure_ascii=False), flush=True)
    out(dict(ready=True, device=str(eng.device), ckpt=eng.ckpt_name, full_vocab=len(eng.full_vocab_entries),
             presets={p["key"]: eng.preset_audio_path(p["wav_rel"]) for p in D.PRESETS}))
    for line in sys.stdin:
        if not line.strip(): continue
        try:
            q = json.loads(line); t0 = time.monotonic()
            copy, attn, nodict, ctc, _ = eng.transcribe_all(q["audio"], q.get("dict", ""), bool(q.get("full")), float(q.get("gamma", 0.9)))
            out(dict(copy=copy, attn=attn, nodict=nodict, ctc=ctc, ms=round((time.monotonic() - t0) * 1000)))
        except Exception as e:  # keep the worker alive, report the error to the app
            out(dict(error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:]))


if __name__ == "__main__":
    main()
