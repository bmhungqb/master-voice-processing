"""Paired bootstrap (1000 resamples over utterances) of WER: CTC-WS+ (rule guard) vs. default / tuned CTC-WS and greedy
(results_plus/bootstrap_wer.txt).

  python bootstrap_wer.py [RUNS]     # RUNS = folder with <run>/preds.json from ctcws_plus.py (default results_plus/runs/eval)
"""
import json, random, sys
from kaldialign import edit_distance

RUNS = sys.argv[1] if len(sys.argv) > 1 else "results_plus/runs/eval"


def load(run):
    out = []
    for line in open(f"{RUNS}/{run}/preds.json"):
        d = json.loads(line); r = d["text"].split(); h = d["pred_text"].split()
        out.append((edit_distance(r, h)["total"], len(r)))
    return out


random.seed(0)
for sub in ("test-clean", "test-other"):
    g = load(f"{sub}_N1000_guard_only")
    for ref in ("base_default", "base_tuned", "greedy"):
        b = load(f"{sub}_N1000_{ref}"); n = len(g); diffs = []
        for _ in range(1000):
            idx = [random.randrange(n) for _ in range(n)]
            W = sum(g[i][1] for i in idx)
            diffs.append(100 * (sum(b[i][0] for i in idx) - sum(g[i][0] for i in idx)) / W)
        diffs.sort()
        print(f"{sub} WER({ref}) - WER(CTC-WS+): mean {sum(diffs)/1000:.2f}  95% CI [{diffs[25]:.2f}, {diffs[974]:.2f}]  utts={n}")
