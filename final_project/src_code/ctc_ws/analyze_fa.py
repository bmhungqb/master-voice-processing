"""False-alarm taxonomy of CTC-WS outputs (results_plus/fa_taxonomy.txt).

For every list word that appears in a hypothesis but not in the reference of that utterance, the edit is classified as:
insertion (no greedy word replaced), apostrophe-only change, prefix/inflection variant (e.g. coast -> coasts) or other
substitution.

  python analyze_fa.py --work work --runs results_plus/runs/eval test-clean_N1000_base_default test-clean_N1000_guard_only ...

Each run name starts with its subset (test-clean / test-other); the list words are the is21 rare words of that subset.
"""
import argparse, collections, difflib, json

ap = argparse.ArgumentParser()
ap.add_argument("--work", default="work", help="folder with is21/<subset>.biasing_100.tsv")
ap.add_argument("--runs", default="results_plus/runs/eval", help="folder with <run>/preds.json (from ctcws_plus.py)")
ap.add_argument("run", nargs="+")
args = ap.parse_args()


def targets(subset):
    tg = set()
    for line in open(f"{args.work}/is21/{subset}.biasing_100.tsv", encoding="utf8"):
        _, _, rare, _ = line.rstrip("\n").split("\t")
        tg |= set(json.loads(rare))
    return tg


for run in args.run:
    tg = targets(run.split("_")[0])
    c = collections.Counter(); ex = collections.defaultdict(list)
    for line in open(f"{args.runs}/{run}/preds.json"):
        d = json.loads(line); r = d["text"].split(); h = d["pred_text"].split()
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, r, h, autojunk=False).get_opcodes():
            if op == "equal":
                continue
            hw = [w for w in h[j1:j2] if w in tg and w not in r]
            if not hw:
                continue
            rw = r[i1:i2]; g = "".join(rw).replace("'", "")
            for w in hw:
                v = w.replace("'", "")
                if not rw: k = "insertion (no greedy word replaced)"
                elif g == v: k = "same word, apostrophe only"
                elif g.startswith(v) or v.startswith(g): k = "prefix/inflection variant"
                else: k = "other substitution"
                c[k] += 1
                if len(ex[k]) < 4: ex[k].append((" ".join(rw), w))
    print(run, sum(c.values()))
    for k, v in c.most_common(): print("  ", v, k, ex[k])
