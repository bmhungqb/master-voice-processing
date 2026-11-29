"""Paired bootstrap over utterances (1000 resamples): WER and rare-word error rate of system X minus OURS.
Rare-word error rate = share of reference rare-word tokens substituted/deleted in a kaldialign alignment (per-utterance proxy
of is21 B-WER). Positive diff = OURS is better.
  python bootstrap_v3.py RUNS_DIR WORK_DIR OUT_TXT OURS SYS1 SYS2 ...      (run folders are <subset>_<sys>)"""
import json, random, sys
from pathlib import Path
from kaldialign import align

runs, work, outp, ours, others = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5:]
random.seed(0); lines = []


def load(sub, name, rare):
    out = {}
    for l in open(runs / f"{sub}_{name}" / "preds.json", encoding="utf8"):
        d = json.loads(l); r = d["text"].split(); h = d["pred_text"].split(); uid = Path(d["audio_filepath"]).stem
        al = align(r, h, "*"); rs = rare[uid]
        out[uid] = (sum(1 for a, b in al if a != b), len(r), sum(1 for a, b in al if a != "*" and a in rs and a != b),
                    sum(1 for w in r if w in rs))
    return out


for sub in ("test-clean", "test-other"):
    rare = {}
    for l in open(work / "is21" / f"{sub}.biasing_100.tsv", encoding="utf8"):
        u, t, rr, _ = l.rstrip("\n").split("\t"); rare[u] = set(json.loads(rr))
    o = load(sub, ours, rare); ids = sorted(o)
    for s in others:
        b = load(sub, s, rare); n = len(ids); dw, dr = [], []
        for _ in range(1000):
            ix = [ids[random.randrange(n)] for _ in range(n)]
            W = sum(o[i][1] for i in ix); R = sum(o[i][3] for i in ix)
            dw.append(100 * (sum(b[i][0] for i in ix) - sum(o[i][0] for i in ix)) / W)
            dr.append(100 * (sum(b[i][2] for i in ix) - sum(o[i][2] for i in ix)) / R)
        dw.sort(); dr.sort(); m = lambda x: sum(x) / len(x)
        lines.append(f"{sub} {s:24s} minus {ours}: WER {m(dw):+.2f} [95% CI {dw[25]:+.2f}, {dw[974]:+.2f}] | "
                     f"rare-word err {m(dr):+.2f} [{dr[25]:+.2f}, {dr[974]:+.2f}]")
open(outp, "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
