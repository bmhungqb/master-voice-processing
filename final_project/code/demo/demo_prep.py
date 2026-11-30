#!/usr/bin/env python3
"""Prepare the CTC-WS side of the demo (run in the NeMo venv, from final_project/code/demo).

1. Write LibriSpeech test-clean (HF parquet shards in --work) in the original folder layout, if missing.
2. Build the evaluation biasing list exactly as in the paper setting (all is21 rare words of test-clean + 1000 distractors,
   seed 0) and save it to <out>/biasing_list.txt.
3. Pick showcase utterances from the per-utterance predictions of the full evaluation run (greedy, CTC-WS default,
   CTC-WS+VR tau=0.03; run beforehand with ctcws_verifier.py eval) and write <out>/candidates.json.

  python demo_prep.py layout --work /work/work
  python demo_prep.py pick --work /work/work --runs /work/vrdemo/runs/v --out /work/demo
"""
import argparse, collections, difflib, glob, io, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ctc_ws"))


def layout(work):
    import pyarrow.parquet as pq
    root = Path(work) / "LibriSpeech" / "test-clean"
    if root.exists() and any(root.glob("*/*/*.flac")): print("layout exists", root); return
    trans = collections.defaultdict(list); n = 0
    for f in sorted(glob.glob(f"{work}/*.parquet")):
        for r in pq.read_table(f).to_pylist():
            spk, ch = str(r["speaker_id"]), str(r["chapter_id"]); d = root / spk / ch; d.mkdir(parents=True, exist_ok=True)
            (d / f"{r['id']}.flac").write_bytes(r["audio"]["bytes"]); trans[(spk, ch)].append((r["id"], r["text"])); n += 1
    for (spk, ch), v in trans.items():
        with open(root / spk / ch / f"{spk}-{ch}.trans.txt", "w") as fh:
            for i, t in sorted(v): fh.write(f"{i} {t}\n")
    print("wrote", n, "utterances to", root)


def errs(ref, hyp):
    """word errors (S+D+I) of hyp against ref."""
    r, h = ref.split(), hyp.split(); sm = difflib.SequenceMatcher(a=r, b=h, autojunk=False); e = 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op != "equal": e += max(i2 - i1, j2 - j1)
    return e


def pick(a):
    import ablation as ab
    d = ab.Data(Path(a.work), "test-clean", 0, 0); words = d.biasing_list(1000)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "biasing_list.txt").write_text("\n".join(words) + "\n")
    greedy = json.load(open(Path(a.work) / "cache" / "test-clean.0" / "greedy.json"))
    rd = lambda n: {Path(x["audio_filepath"]).stem: x["pred_text"] for x in map(json.loads, open(Path(a.runs) / n / "preds.json"))}
    dflt, vr = rd(a.default), rd(a.vr); wset = set(words); cands = []
    for r in d.rows:
        uid, ref = r["id"], r["text"]; rare = set(r["rare"]); g, c, v = greedy[uid], dflt[uid], vr[uid]
        if not (3.0 <= r["dur"] <= a.maxdur): continue
        miss = lambda t: sorted(w for w in rare if w not in t.split())
        fa = lambda t: sorted({w for w in t.split() if w in wset and w not in ref.split()})
        row = dict(id=uid, dur=r["dur"], ref=ref, rare=sorted(rare), greedy=g, default=c, vr=v, e_g=errs(ref, g), e_d=errs(ref, c), e_v=errs(ref, v),
                   miss_g=miss(g), miss_d=miss(c), miss_v=miss(v), fa_d=fa(c), fa_v=fa(v), audio=r["audio"])
        if row["miss_g"] and not row["miss_v"] and not row["miss_d"] and row["e_v"] == 0 and row["e_d"] == 0: row["kind"] = "rescue"
        elif not row["miss_g"] and row["fa_d"] and not row["fa_v"] and row["e_v"] == 0 and row["e_g"] == 0: row["kind"] = "false_alarm"
        elif row["miss_g"] and not row["miss_v"] and not row["miss_d"] and row["fa_d"] and row["e_v"] == 0: row["kind"] = "both"
        else: continue
        cands.append(row)
    cands.sort(key=lambda x: (x["kind"], x["dur"]))
    json.dump(cands, open(out / "candidates.json", "w"), indent=1)
    for k in ("rescue", "false_alarm", "both"):
        ks = [x for x in cands if x["kind"] == k]; print(f"\n=== {k}: {len(ks)}")
        for x in ks[:a.show]:
            print(f"{x['id']} {x['dur']}s rare={x['rare']}\n  REF {x['ref']}\n  GRD {x['greedy']}\n  CWS {x['default']}  fa={x['fa_d']}\n  VR  {x['vr']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["layout", "pick"])
    ap.add_argument("--work", default="/work/work"); ap.add_argument("--runs", default="/work/vrdemo/runs/v")
    ap.add_argument("--out", default="/work/demo"); ap.add_argument("--maxdur", type=float, default=12.0)
    ap.add_argument("--default", default="test-clean_N1000_s0_default"); ap.add_argument("--vr", default="test-clean_N1000_s0_vr_t0.03")
    ap.add_argument("--show", type=int, default=12)
    a = ap.parse_args(); layout(a.work) if a.cmd == "layout" else pick(a)
