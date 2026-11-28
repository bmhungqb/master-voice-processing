"""Ablation study for CTC-WS on LibriSpeech, driven through the OFFICIAL NeMo script
(scripts/asr_context_biasing/eval_greedy_decoding_with_context_biasing.py). This file only builds manifests /
biasing lists, calls that script, and scores its prediction manifests (is21_deep_bias score.py for B-WER/U-WER).

Biasing list = all rare words that occur in the evaluated utterances (targets) + N random distractors
drawn from the is21_deep_bias rare-word vocabulary (nested: the list for N=100 is a subset of the list for N=500, ...).
One list is shared by all utterances (the official script takes one context file per run).

  python ablation.py --work work --out results_ablation --exp size            # one experiment
  python ablation.py --work work --out results_ablation --exp all --limit 0   # everything
"""
import argparse, csv, json, random, re, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

IS21 = "https://raw.githubusercontent.com/facebookresearch/fbai-speech/43cdb3ca9644a755d5c6cc55cbcc91132f85ed44/is21_deep_bias"
OPENSLR = "https://www.openslr.org/resources/12/{s}.tar.gz"
CTC = "stt_en_fastconformer_ctc_large"
HYB = "stt_en_fastconformer_hybrid_large_streaming_multi"
DEF = dict(beam_threshold=5.0, context_score=3.0, ctc_ali_token_weight=0.6)  # defaults of the official script, except beam: see README
DEF["beam_threshold"] = 5.0


def fetch(url, dst):
    dst = Path(dst)
    if not (dst.exists() and dst.stat().st_size > 0):
        dst.parent.mkdir(parents=True, exist_ok=True)
        print("[download]", url, flush=True); urllib.request.urlretrieve(url, dst)
    return dst


class Data:
    """LibriSpeech subset + is21 rare words, prepared once."""
    def __init__(self, work, subset, limit, seed):
        import soundfile as sf
        self.work, self.subset = Path(work), subset
        d = self.work / "is21"
        self.score_py = fetch(f"{IS21}/score.py", d / "score.py")
        ref = fetch(f"{IS21}/ref/{subset}.biasing_100.tsv", d / f"{subset}.biasing_100.tsv")
        rare_all = fetch(f"{IS21}/words/all_rare_words.txt", d / "all_rare_words.txt")
        root = self.work / "LibriSpeech" / subset
        if not root.exists():
            t = fetch(OPENSLR.format(s=subset), self.work / f"{subset}.tar.gz")
            print("[extract]", t, flush=True)
            with tarfile.open(t) as tf: tf.extractall(self.work)
        self.rows = []
        for line in open(ref, encoding="utf8"):
            uid, text, rare, _ = line.rstrip("\n").split("\t")
            spk, ch, _ = uid.split("-"); wav = root / spk / ch / f"{uid}.flac"
            self.rows.append(dict(id=uid, text=text, rare=json.loads(rare), audio=str(wav.resolve()), line=line))
        if limit: self.rows = self.rows[:limit]
        for r in self.rows: r["dur"] = round(sf.info(r["audio"]).duration, 3)
        self.targets = sorted({w for r in self.rows for w in r["rare"]})
        tset = set(self.targets)
        pool = sorted({w.strip().lower() for w in open(rare_all, encoding="utf8") if w.strip()} - tset)
        random.Random(seed).shuffle(pool); self.pool = pool       # nested distractor order
        self.manifest = d / f"{subset}.{len(self.rows)}.manifest.json"
        with open(self.manifest, "w", encoding="utf8") as f:
            for r in self.rows:
                f.write(json.dumps(dict(audio_filepath=r["audio"], duration=r["dur"], text=r["text"])) + "\n")
        self.ref_tsv = d / f"{subset}.{len(self.rows)}.ref.tsv"
        self.ref_tsv.write_text("".join(r["line"] for r in self.rows), encoding="utf8")
        print(f"[data] {subset}: {len(self.rows)} utts, {len(self.targets)} target rare words, pool {len(self.pool)}", flush=True)

    def biasing_list(self, n_distract, min_len=1, with_targets=True):
        words = (self.targets if with_targets else []) + self.pool[:n_distract]
        return [w for w in words if len(w) >= min_len]


def write_list(path, words, spellings=None):
    spellings = spellings or {}
    with open(path, "w", encoding="utf8") as f:
        for w in words:
            f.write("_".join([w] + spellings.get(w, [w])) + "\n")


DEVICE = "cuda"


def run_script(work, model, manifest, ctx, outdir, apply_cb, grid, dec="ctc", bs=64):
    """Call the official script once; returns list of dict(params, WER, CER, P, R, F1) (one per grid point)."""
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    py = Path(work) / "venv/bin/python"
    sc = Path(work) / "NeMo/scripts/asr_context_biasing/eval_greedy_decoding_with_context_biasing.py"
    fl = lambda k: "[" + ",".join(str(v) for v in grid[k]) + "]"
    cmd = [str(py), str(sc), f"nemo_model_file={model}", f"input_manifest={manifest}", f"preds_output_folder={outdir}",
           f"decoder_type={dec}", f"acoustic_batch_size={bs}", f"device={DEVICE}", f"apply_context_biasing={str(apply_cb).lower()}",
           f"context_file={ctx}", f"beam_threshold={fl('beam_threshold')}", f"context_score={fl('context_score')}",
           f"ctc_ali_token_weight={fl('ctc_ali_token_weight')}"]
    t = time.time(); r = subprocess.run(cmd, capture_output=True, text=True); sec = time.time() - t
    log = r.stdout + r.stderr; (outdir / "run.log").write_text(log, encoding="utf8")
    res = []
    for m in re.finditer(r"Greedy WER/CER = ([\d.]+)%/([\d.]+)%\s.*?Precision/Recall/Fscore = ([\d.]+)/([\d.]+)/([\d.]+)\s.*?"
                         r"Params: b_thr = ([\d.]+), cs = ([\d.]+), ctc_ali_weight = ([\d.]+)", log, re.S):
        g = m.groups()
        res.append(dict(WER=float(g[0]), CER=float(g[1]), precision=float(g[2]), recall=float(g[3]), f1=float(g[4]),
                        beam_threshold=float(g[5]), context_score=float(g[6]), ctc_ali_token_weight=float(g[7])))
    if not res: raise RuntimeError(f"no metrics parsed, see {outdir/'run.log'}\n{log[-1500:]}")
    for x in res: x["sec_script"] = round(sec / len(res), 1)
    return res


def pred_file(outdir, p):
    return Path(outdir) / f"preds_out_manifest_bthr-{p['beam_threshold']}_cs-{p['context_score']}ctcw-{p['ctc_ali_token_weight']}.json"


def extra_metrics(data, preds, bias_words):
    """B-WER / U-WER via the official is21 score.py, plus
    - false_alarms: hyp words that are in the biasing list but not in the reference of that utterance
    - rare_hit_rate: share of reference rare-word occurrences that also appear in the hypothesis (multiset overlap)
    bias_words: a set (one global list) or a dict utt_id -> set (list per group)."""
    from collections import Counter
    hyp = {}
    for line in open(preds, encoding="utf8"):
        d = json.loads(line); hyp[Path(d["audio_filepath"]).stem] = d["pred_text"]
    tsv = Path(preds).with_suffix(".hyp.tsv")
    tsv.write_text("".join(f"{r['id']}\t{hyp[r['id']]}\n" for r in data.rows), encoding="utf8")
    out = subprocess.run([sys.executable, str(data.score_py), "--refs", str(data.ref_tsv), "--hyps", str(tsv)],
                         capture_output=True, text=True); txt = out.stdout + out.stderr
    m = {}
    for name in ("WER", "U-WER", "B-WER"):
        mm = re.search(rf"^{name}: error_rate=([\d.]+), ref_words=(\d+)", txt, re.M)
        m[name.replace("-", "_") + "_is21"] = float(mm.group(1)); m[name.replace("-", "_") + "_refwords"] = int(mm.group(2))
    fa = words = hit = tot = 0
    for r in data.rows:
        bw = bias_words[r["id"]] if isinstance(bias_words, dict) else bias_words
        ref = set(r["text"].split()); h = hyp[r["id"]].split(); words += len(r["text"].split())
        fa += sum(1 for w in h if w in bw and w not in ref)
        cr, ch = Counter(w for w in r["text"].split() if w in set(r["rare"])), Counter(h)
        hit += sum(min(c, ch[w]) for w, c in cr.items()); tot += sum(cr.values())
    m["false_alarms"] = fa; m["FA_per_1k_words"] = round(1000 * fa / words, 2)
    m["rare_hit_rate"] = round(hit / max(tot, 1), 4)
    return m


class Runner:
    def __init__(self, a):
        self.a, self.work, self.out = a, Path(a.work).resolve(), Path(a.out).resolve()
        self.out.mkdir(parents=True, exist_ok=True); self._data = {}; self.rows = {}

    def data(self, subset):
        if subset not in self._data: self._data[subset] = Data(self.work, subset, self.a.limit, self.a.seed)
        return self._data[subset]

    def one(self, exp, name, subset, n, model=CTC, apply_cb=True, grid=None, min_len=1, with_targets=True,
            spellings=None, dec="ctc", extra=None):
        d = self.data(subset); grid = grid or {k: [v] for k, v in DEF.items()}
        words = d.biasing_list(n, min_len, with_targets)
        folder = self.out / "runs" / exp / name; folder.mkdir(parents=True, exist_ok=True)
        ctx = folder / "context.txt"; write_list(ctx, words, spellings)
        res = run_script(self.work, model, d.manifest, ctx, folder, apply_cb, grid, dec)
        for x in res:
            row = dict(exp=exp, name=name, subset=subset, model=model, utts=len(d.rows), biasing=apply_cb, distractors=n,
                       list_size=len(words), min_len=min_len, **x, **(extra or {}))
            row.update(extra_metrics(d, pred_file(folder, x), words))
            self.rows.setdefault(exp, []).append(row); print(exp, name, {k: row[k] for k in ("WER", "B_WER_is21", "U_WER_is21", "precision", "recall", "f1", "false_alarms")}, flush=True)
        self.save(exp)

    def grouped(self, exp, name, subset, n, group="speaker", apply_cb=True, model=CTC, grid=None):
        """One list per group (speaker): targets of that group + n distractors. One script call per group, outputs merged."""
        d = self.data(subset); grid = grid or {k: [v] for k, v in DEF.items()}
        folder = self.out / "runs" / exp / name; folder.mkdir(parents=True, exist_ok=True)
        key = (lambda r: r["id"].split("-")[0]) if group == "speaker" else (lambda r: "-".join(r["id"].split("-")[:2]))
        groups = {}
        for r in d.rows: groups.setdefault(key(r), []).append(r)
        merged, bias, sizes, t0 = [], {}, [], time.time()
        wer_params = None
        for g, rows in sorted(groups.items()):
            gd = folder / f"g_{g}"; gd.mkdir(exist_ok=True)
            tg = sorted({w for r in rows for w in r["rare"]}); tset = set(tg)
            words = tg + [w for w in d.pool if w not in tset][:n]; sizes.append(len(words))
            man = gd / "manifest.json"
            with open(man, "w", encoding="utf8") as f:
                for r in rows: f.write(json.dumps(dict(audio_filepath=r["audio"], duration=r["dur"], text=r["text"])) + "\n")
            ctx = gd / "context.txt"; write_list(ctx, words)
            res = run_script(self.work, model, man, ctx, gd, apply_cb, grid)
            merged += [l for l in open(pred_file(gd, res[0]), encoding="utf8")]
            for r in rows: bias[r["id"]] = set(words)
            wer_params = res[0]
        pm = folder / "preds_merged.json"; pm.write_text("".join(merged), encoding="utf8")
        row = dict(exp=exp, name=name, subset=subset, model=model, utts=len(d.rows), biasing=apply_cb, distractors=n,
                   list_size=round(sum(sizes) / len(sizes), 1), scope=group, groups=len(groups), min_len=1,
                   beam_threshold=wer_params["beam_threshold"], context_score=wer_params["context_score"],
                   ctc_ali_token_weight=wer_params["ctc_ali_token_weight"], sec_script=round(time.time() - t0, 1))
        row.update(extra_metrics(d, pm, bias)); row["WER"] = row["WER_is21"]
        self.rows.setdefault(exp, []).append(row); self.save(exp)
        print(exp, name, {k: row[k] for k in ("WER", "B_WER_is21", "U_WER_is21", "rare_hit_rate", "false_alarms")}, flush=True)

    def save(self, exp):
        rows = self.rows[exp]; keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(self.out / f"{exp}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


SIZES = [0, 100, 500, 1000, 2000, 5000, 10000]


def exp_size(R, sub="test-clean"):          # E1: biasing-list size
    R.one("size", "no_biasing", sub, 0, apply_cb=False)
    for n in SIZES: R.one("size", f"N{n}", sub, n)

def exp_grid(R, sub="test-clean"):          # E2: hyper-parameters at N=1000: context_score x ali weight grid, plus beam sweep
    g = dict(context_score=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], beam_threshold=[5.0], ctc_ali_token_weight=[0.0, 0.3, 0.6, 1.0])
    R.one("grid", "N1000_cs_x_ali", sub, 1000, grid=g)
    g = dict(context_score=[3.0], beam_threshold=[2.0, 3.0, 4.0, 5.0, 7.0, 9.0], ctc_ali_token_weight=[0.6])
    R.one("grid", "N1000_beam", sub, 1000, grid=g)

def exp_grid_size(R, sub="test-clean"):     # E3: do the best params change with list size? context_score x ali weight at N in {0,1000,5000}
    g = dict(context_score=[2.0, 3.0, 4.0, 5.0], beam_threshold=[5.0], ctc_ali_token_weight=[0.0, 0.3, 0.6, 1.0])
    for n in (0, 1000, 5000): R.one("grid_size", f"N{n}", sub, n, grid=g)

def exp_minlen(R, sub="test-clean"):        # E4: minimum word length allowed in the list
    for ml in (1, 3, 5, 7): R.one("minlen", f"min{ml}", sub, 1000, min_len=ml, extra=dict(min_len_param=ml))

def exp_targets(R, sub="test-clean"):       # E5: list quality: only distractors (no true target) vs targets+distractors
    R.one("targets", "distractors_only", sub, 1000, with_targets=False)
    R.one("targets", "targets_plus_distractors", sub, 1000)

def exp_model(R, sub="test-clean"):         # E6: acoustic model (CTC vs hybrid CTC head)
    for n in (0, 1000):
        R.one("model", f"ctc_large_N{n}", sub, n, model=CTC)
        R.one("model", f"hybrid_ctc_head_N{n}_nobias", sub, n, model=HYB, apply_cb=False, dec="ctc")
        R.one("model", f"hybrid_ctc_head_N{n}", sub, n, model=HYB, dec="ctc")

def exp_other(R):                           # E7: noisier test set
    R.one("other", "no_biasing", "test-other", 0, apply_cb=False)
    for n in (0, 100, 1000, 5000): R.one("other", f"N{n}", "test-other", n)

def exp_scope(R, sub="test-clean"):          # E8: global list vs list per speaker (closer to the per-utterance protocol of the paper)
    R.grouped("scope", "speaker_no_biasing", sub, 0, apply_cb=False)
    for n in (0, 100, 1000, 5000): R.grouped("scope", f"speaker_N{n}", sub, n)

def exp_scope_grid(R, sub="test-clean"):    # E9: context_score under per-speaker lists (N=1000)
    for cs in (1.0, 2.0, 4.0, 5.0):
        R.grouped("scope_grid", f"speaker_N1000_cs{cs}", sub, 1000, grid=dict(context_score=[cs], beam_threshold=[5.0], ctc_ali_token_weight=[0.6]))

EXPS = dict(scope=exp_scope, scope_grid=exp_scope_grid, size=exp_size, grid=exp_grid, grid_size=exp_grid_size, minlen=exp_minlen, targets=exp_targets, model=exp_model, other=exp_other)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work"); ap.add_argument("--out", default="results_ablation")
    ap.add_argument("--exp", nargs="+", default=["size"], help=f"{list(EXPS)} or 'all'")
    ap.add_argument("--limit", type=int, default=0, help="first N utterances (0 = all)"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda", help="cuda or cpu")
    a = ap.parse_args(); globals()["DEVICE"] = a.device; R = Runner(a)
    for e in (EXPS if "all" in a.exp else a.exp):
        print(f"===== {e} =====", flush=True); EXPS[e](R)
    print("[done]")

if __name__ == "__main__":
    main()
