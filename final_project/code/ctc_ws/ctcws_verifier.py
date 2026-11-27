"""CTC-WS+V : a learned verifier on top of the OFFICIAL NeMo CTC-based Word Spotter.

The spotter runs with a high context_score (many candidates, high recall); a small gradient-boosting classifier then accepts or
rejects each spotted word using features of the acoustic evidence (score margin vs. the greedy words it would replace, greedy
confidence, word frequency, length, inflection relation, ...). The classifier is trained on LibriSpeech dev-clean + dev-other
(labels from the reference text only: is the spotted word in the utterance?), then applied unchanged to test sets.
No acoustic model training; NeMo's spotter and merge code are used as they are.

  python ctcws_verifier.py extract --work work --out results_v      # features on dev-clean/dev-other
  python ctcws_verifier.py train   --out results_v                  # fit + cross-domain check, writes verifier.joblib
  python ctcws_verifier.py eval    --work work --out results_v --configs configs_v_eval.json
"""
import argparse, csv, json, math, multiprocessing as mp, sys, tarfile, random
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation as ab
import ctcws_plus as cp

G = cp.G
FEATS = ["nchar", "ntok", "nfr", "fr_per_char", "logfreq", "score_pt", "raw_pt", "n_ov", "ov_nchar", "ov_lf_min", "ov_raw_pt",
         "margin", "margin_pt", "raw_gap", "raw_gap_pt", "ratio", "rel", "n_hyps", "utt_fr", "ov_min_tok_lp"]
REL = dict(equal=1, ext=2, trunc=3, other=4, none=0)


class DevData:
    """LibriSpeech dev set with is21-style rare words (= not among the 5k most common words)."""
    def __init__(self, work, subset, seed=0):
        import soundfile as sf
        work = Path(work); d = work / "is21"
        self.common = {w.strip() for w in open(ab.fetch(f"{ab.IS21}/words/common_words_5k.txt", d / "common_words_5k.txt"), encoding="utf8")}
        rare_all = ab.fetch(f"{ab.IS21}/words/all_rare_words.txt", d / "all_rare_words.txt")
        root = work / "LibriSpeech" / subset
        if not root.exists():
            t = ab.fetch(ab.OPENSLR.format(s=subset), work / f"{subset}.tar.gz")
            with tarfile.open(t) as tf: tf.extractall(work)
        self.rows = []
        for tr in sorted(root.glob("*/*/*.trans.txt")):
            for line in open(tr, encoding="utf8"):
                uid, text = line.strip().split(" ", 1); text = text.lower(); spk, ch, _ = uid.split("-")
                wav = root / spk / ch / f"{uid}.flac"
                self.rows.append(dict(id=uid, text=text, rare=[w for w in text.split() if w not in self.common], audio=str(wav.resolve()),
                                      dur=round(sf.info(str(wav)).duration, 3)))
        self.targets = sorted({w for r in self.rows for w in r["rare"]}); tset = set(self.targets)
        pool = sorted({w.strip().lower() for w in open(rare_all, encoding="utf8") if w.strip()} - tset)
        random.Random(seed).shuffle(pool); self.pool = pool
        print(f"[dev] {subset}: {len(self.rows)} utts, {len(self.targets)} rare target words", flush=True)

    def biasing_list(self, n, min_len=1, with_targets=True):
        return [w for w in (self.targets if with_targets else []) + self.pool[:n] if len(w) >= min_len]


def load_freq(work):
    p = ab.fetch(f"{ab.IS21}/words/all_words.count.txt", Path(work) / "is21" / "all_words.count.txt")
    f = {}
    for line in open(p, encoding="utf8"):
        w, c = line.split(); f[w] = math.log1p(int(c))
    return f


def hyp_rows(ws, lp, c):
    """feature dict per spotted hypothesis (+ the hypothesis object)."""
    from rapidfuzz import fuzz
    from nemo.collections.asr.parts.context_biasing.ctc_based_word_spotter import get_ctc_word_alignment
    model, blank, freq = G["model"], G["blank"], G["freq"]
    a_w = get_ctc_word_alignment(lp, model, token_weight=c["ali"], blank_idx=blank)
    a_0 = get_ctc_word_alignment(lp, model, token_weight=0.0, blank_idx=blank)
    memo = {}
    nt = lambda w: memo.setdefault(w, max(len(model.tokenizer.text_to_ids(w)), 1))
    out = []
    for h in ws:
        idx = [i for i, (w, l, r, _) in enumerate(a_w) if l <= h.end_frame and r >= h.start_frame]
        ovw = [a_w[i][0] for i in idx]; g = "".join(ovw).replace("'", ""); w = h.word.replace("'", "")
        ntok = nt(h.word); hraw = h.score - ntok * c["cs"]
        ov_s = sum(a_w[i][3] for i in idx); ov_raw = sum(a_0[i][3] for i in idx); nov = sum(nt(x) for x in ovw)
        if not ovw: rel = REL["none"]
        elif g == w: rel = REL["equal"]
        elif w.startswith(g): rel = REL["ext"]
        elif g.startswith(w): rel = REL["trunc"]
        else: rel = REL["other"]
        nfr = h.end_frame - h.start_frame + 1
        f = dict(nchar=len(h.word), ntok=ntok, nfr=nfr, fr_per_char=nfr / len(h.word), logfreq=freq.get(h.word, 0.0),
                 score_pt=h.score / ntok, raw_pt=hraw / ntok, n_ov=len(ovw), ov_nchar=len(g),
                 ov_lf_min=min([freq.get(x, 0.0) for x in ovw]) if ovw else -1.0, ov_raw_pt=ov_raw / max(nov, 1),
                 margin=h.score - ov_s, margin_pt=(h.score - ov_s) / ntok, raw_gap=hraw - ov_raw, raw_gap_pt=(hraw - ov_raw) / ntok,
                 ratio=fuzz.ratio(h.word, "".join(ovw)) if ovw else 0.0, rel=rel, n_hyps=len(ws), utt_fr=len(lp),
                 ov_min_tok_lp=min([a_0[i][3] / nt(a_0[i][0]) for i in idx]) if idx else 0.0)
        out.append((h, f))
    return out


def extract_work(args):
    uid, = args
    import torch; torch.set_num_threads(1)
    from nemo.collections.asr.parts import context_biasing as cb
    c = G["cfg"]; lp = np.load(G["cache"] / f"{uid}.npy").astype(np.float32)
    ws = cb.run_word_spotter(lp, G["graph"], G["model"], blank_idx=G["blank"], beam_threshold=c["beam"], cb_weight=c["cs"],
                             ctc_ali_token_weight=c["ali"])
    ref = set(G["ref"][uid].split()); rows = []
    for h, f in hyp_rows(ws, lp, c):
        rows.append(dict(uid=uid, word=h.word, label=int(h.word in ref), **f))
    return rows


def run_extract(a):
    work = Path(a.work).resolve(); out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    from nemo.collections.asr.parts import context_biasing as cb
    model = cp.load_model("cuda"); freq = load_freq(work); allrows = []
    for sub in ("dev-clean", "dev-other"):
        d = DevData(work, sub)
        greedy = cp.get_cache(d, work / "cache" / f"{sub}.dev", model); model.to("cpu")
        for n in a.ns:
            words = d.biasing_list(n); blank = model.decoding.blank_id
            G.update(cfg=dict(cs=a.cs, ali=a.ali, beam=5.0), model=model, cache=work / "cache" / f"{sub}.dev", blank=blank, freq=freq,
                     ref={r["id"]: r["text"] for r in d.rows}, tok={w: [model.tokenizer.text_to_ids(w)] for w in words})
            g = cb.ContextGraphCTC(blank_id=blank); g.add_to_graph([[w, G["tok"][w]] for w in words]); G["graph"] = g
            with mp.get_context("fork").Pool(a.procs) as p:
                res = p.map(extract_work, [(r["id"],) for r in d.rows], chunksize=8)
            rows = [dict(subset=sub, n=n, **x) for rr in res for x in rr]; allrows += rows
            print(sub, n, len(rows), "hyps, share correct", round(np.mean([r["label"] for r in rows]), 3), flush=True)
    keys = list(allrows[0])
    with open(out / f"dev_feats_cs{a.cs}_ali{a.ali}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(allrows)


def run_train(a):
    import joblib, pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    out = Path(a.out); d = pd.read_csv(out / f"dev_feats_cs{a.cs}_ali{a.ali}.csv")
    d = d[d.rel != REL["equal"]]  # equal-to-greedy hyps are no-ops and always kept
    mk = lambda: HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0, random_state=0)
    log = []
    for tr, te in (("dev-clean", "dev-other"), ("dev-other", "dev-clean")):
        m = mk().fit(d[d.subset == tr][FEATS], d[d.subset == tr].label); t = d[d.subset == te]
        log.append(f"train {tr} -> test {te}: AUC {roc_auc_score(t.label, m.predict_proba(t[FEATS])[:, 1]):.4f} "
                   f"(share correct {t.label.mean():.3f}, n={len(t)})")
    m = mk().fit(d[FEATS], d.label); joblib.dump(m, out / f"verifier_cs{a.cs}_ali{a.ali}.joblib")
    log.append(f"final model trained on {len(d)} spotted hyps (non-trivial)")
    (out / f"train_log_cs{a.cs}_ali{a.ali}.txt").write_text("\n".join(log) + "\n"); print("\n".join(log))


_orig_work = cp.work


def verifier_work(args):
    uid, = args
    c = G["cfg"]
    if c.get("mode") != "verifier": return _orig_work(args)
    import torch; torch.set_num_threads(1)
    from nemo.collections.asr.parts import context_biasing as cb
    lp = np.load(G["cache"] / f"{uid}.npy").astype(np.float32); greedy = G["greedy"][uid]
    ws = cb.run_word_spotter(lp, G["graph"], G["model"], blank_idx=G["blank"], beam_threshold=c["beam"], cb_weight=c["cs"],
                             ctc_ali_token_weight=c["ali"])
    if ws:
        pr = hyp_rows(ws, lp, c); X = np.array([[f[k] for k in FEATS] for _, f in pr])
        p = G["clf"].predict_proba(X)[:, 1]
        ws = [h for (h, f), pp in zip(pr, p) if f["rel"] == REL["equal"] or pp >= c["tau"]]
    if ws:
        text, _ = cb.merge_alignment_with_ws_hyps(np.argmax(lp, axis=1), G["model"], ws, decoder_type="ctc", blank_idx=G["blank"], print_stats=False)
    else:
        text = greedy
    return uid, text, [h.word for h in ws]


def run_eval(a):
    import joblib
    work = Path(a.work).resolve(); out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    cp.work = verifier_work; G["freq"] = load_freq(work)
    cp.MODEL = ab.HYB if a.model == "hybrid" else ab.CTC; tag = "" if a.model == "ctc" else f".{a.model}"
    cfgs = json.load(open(a.configs)); datas = {}; model = None; clfs = {}
    for c in cfgs:
        sub = c.get("subset", "test-clean"); seed = c.get("seed", 0)
        if (sub, seed) not in datas: datas[(sub, seed)] = ab.Data(work, sub, a.limit, seed)
        if model is None: model = cp.load_model("cuda")
        if c.get("mode") == "verifier":
            k = c.get("verifier", f"verifier_cs{float(c['cs'])}_ali{float(c['ali'])}.joblib")
            if k not in clfs: clfs[k] = joblib.load(out / k)
            G["clf"] = clfs[k]
        cp.run({"exp": "v", **c}, datas[(sub, seed)], model, work / "cache" / f"{sub}.{a.limit}{tag}", out, a.procs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["extract", "train", "eval"])
    ap.add_argument("--work", default="work"); ap.add_argument("--out", default="results_v"); ap.add_argument("--configs")
    ap.add_argument("--cs", type=float, default=4.0); ap.add_argument("--ali", type=float, default=1.0)
    ap.add_argument("--ns", type=int, nargs="+", default=[1000, 5000]); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--procs", type=int, default=16); ap.add_argument("--model", choices=["ctc", "hybrid"], default="ctc")
    a = ap.parse_args(); {"extract": run_extract, "train": run_train, "eval": run_eval}[a.cmd](a)
