"""Paired bootstrap (over utterances) of WER and rare-word error rate: system X minus CTC-WS+V.
Rare-word error rate = share of reference rare-word tokens that are substituted/deleted in a kaldialign alignment (a per-utterance
proxy of is21 B-WER, which score.py only reports in aggregate).   python bootstrap_v.py RUNS_DIR WORK_DIR OUT_TXT [ours_suffix]"""
import json, random, sys
from pathlib import Path
from kaldialign import align

runs, work, outp = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
ours = sys.argv[4] if len(sys.argv) > 4 else "ver_t0.5"
random.seed(0); lines = []

def load(sub, sysname, rare):
    out = []
    for l in open(runs / f"{sub}_N1000_s0_{sysname}" / "preds.json", encoding="utf8"):
        d = json.loads(l); r = d["text"].split(); h = d["pred_text"].split(); uid = Path(d["audio_filepath"]).stem
        al = align(r, h, "*"); we = sum(1 for a, b in al if a != b)
        rs = rare[uid]; re_ = sum(1 for a, b in al if a != "*" and a in rs and a != b); rn = sum(1 for w in r if w in rs)
        out.append((we, len(r), re_, rn))
    return out

for sub in ("test-clean", "test-other"):
    rare = {}
    for l in open(work / "is21" / f"{sub}.biasing_100.tsv", encoding="utf8"):
        u, t, rr, _ = l.rstrip("\n").split("\t"); rare[u] = set(json.loads(rr))
    o = load(sub, ours, rare)
    for s in ("greedy", "default", "tuned", "guard"):
        b = load(sub, s, rare); n = len(o); dw, dr = [], []
        for _ in range(1000):
            ix = [random.randrange(n) for _ in range(n)]
            W = sum(o[i][1] for i in ix); R = sum(o[i][3] for i in ix)
            dw.append(100 * (sum(b[i][0] for i in ix) - sum(o[i][0] for i in ix)) / W)
            dr.append(100 * (sum(b[i][2] for i in ix) - sum(o[i][2] for i in ix)) / R)
        dw.sort(); dr.sort(); m = lambda x: sum(x) / len(x)
        lines.append(f"{sub} {s:8s} minus {ours}: WER diff {m(dw):+.2f} [95% CI {dw[25]:+.2f}, {dw[974]:+.2f}] | rare-word error diff {m(dr):+.2f} [{dr[25]:+.2f}, {dr[974]:+.2f}]")
open(outp, "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
