"""CTC-WS+V : a learned verifier on top of the OFFICIAL NeMo CTC-based Word Spotter.

The spotter runs with a high context_score (many candidates, high recall); a small gradient-boosting classifier then accepts or
rejects each spotted word using features of the acoustic evidence (score margin vs. the greedy words it would replace, greedy
confidence, word frequency, length, inflection relation, ...). The classifier is trained on LibriSpeech dev-clean + dev-other
(labels from the reference text only: is the spotted word in the utterance?), then applied unchanged to test sets.
No acoustic model training; NeMo's spotter and merge code are used as they are.

  python ctcws_verifier.py extract --work work --out results_v      # features on dev-clean/dev-other
  python ctcws_verifier.py train   --out results_v                  # fit + cross-domain check, writes verifier.joblib
  python ctcws_verifier.py eval    --work work --out results_v --configs configs/configs_v_eval.json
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
FEATS2 = FEATS + ["ll_w", "ll_g", "llr", "llr_pt", "llr_pf", "ll_w_pt", "ll_g_pt", "win_fr"]  # + full-sum CTC evidence (v2)
FEATS3 = FEATS2 + ["lm_w", "lm_g", "lm_gap", "lm_gap_pt"]   # + language-model context (v3): does the word fit the sentence?
FEATSETS = dict(v1=FEATS, v2=FEATS2, v3=FEATS3)
LM_NAME = "gpt2-medium"


class KenLMScorer:
    """sentence log-probability (natural log) under an n-gram ARPA LM, e.g. the official LibriSpeech 4-gram (openslr 11),
    trained on the LibriSpeech LM corpus, whose books are disjoint from dev/test."""
    def __init__(self, path):
        import kenlm
        self.m = kenlm.Model(path); self.cache = {}

    def __call__(self, sents):
        for s in sents:
            if s not in self.cache: self.cache[s] = self.m.score(s.upper(), bos=True, eos=True) * math.log(10)
        return [self.cache[s] for s in sents]


def LMScorer(name=LM_NAME):
    return KenLMScorer(name[6:]) if name.startswith("kenlm:") else HFScorer(name)


class HFScorer:
    """sentence log-probability under a causal LM (GPU, batched, cached)."""
    def __init__(self, name=LM_NAME):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name); self.tok.pad_token = self.tok.eos_token
        self.m = AutoModelForCausalLM.from_pretrained(name).to("cuda").eval().half(); self.cache = {}

    def __call__(self, sents, bs=64):
        import torch
        todo = sorted({s for s in sents if s not in self.cache}, key=len)
        for i in range(0, len(todo), bs):
            b = todo[i:i + bs]
            enc = self.tok([self.tok.eos_token + x for x in b], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                lg = self.m(**enc).logits.float().log_softmax(-1)
            ids = enc.input_ids[:, 1:]; msk = enc.attention_mask[:, 1:].float()
            ll = (lg[:, :-1].gather(-1, ids.unsqueeze(-1)).squeeze(-1) * msk).sum(1)
            for x, v in zip(b, ll.tolist()): self.cache[x] = v
        return [self.cache[s] for s in sents]


def add_lm(rows, lm):
    """rows: feature dicts with _sw/_sg (sentence with the spotted word / greedy sentence) -> adds lm_* features in place."""
    if not rows or lm is None: return
    sw = lm([r["_sw"] for r in rows]); sg = lm([r["_sg"] for r in rows])
    for r, a, b in zip(rows, sw, sg):
        r.update(lm_w=a, lm_g=b, lm_gap=a - b, lm_gap_pt=(a - b) / r["ntok"])
REL = dict(equal=1, ext=2, trunc=3, other=4, none=0)


def spot(lp, c):
    """NeMo spotter. With c['raw'] (verify-then-resolve): return ALL spotted candidates, i.e. skip NeMo's overlap resolution by
    spotter score (find_best_hyps) and its greedy-score filter (filter_wb_hyps); keep one occurrence per word and region (NMS).
    The verifier then scores every candidate and the overlaps are resolved by verifier probability (resolve())."""
    from nemo.collections.asr.parts.context_biasing import ctc_based_word_spotter as W
    kw = dict(blank_idx=G["blank"], beam_threshold=c["beam"], cb_weight=c["cs"], ctc_ali_token_weight=c["ali"])
    if not c.get("raw"): return W.run_word_spotter(lp, G["graph"], G["model"], **kw)
    fb, fw = W.find_best_hyps, W.filter_wb_hyps
    W.find_best_hyps, W.filter_wb_hyps = (lambda x: x), (lambda h, a: h)
    try: raw = W.run_word_spotter(lp, G["graph"], G["model"], **kw)
    finally: W.find_best_hyps, W.filter_wb_hyps = fb, fw
    out = []
    for h in sorted(raw, key=lambda h: -h.score):
        if all(not (h.word == o.word and min(h.end_frame, o.end_frame) >= max(h.start_frame, o.start_frame)) for o in out): out.append(h)
    return sorted(out, key=lambda h: h.start_frame)


def resolve(pr, p, tau, min_ov=0.1):
    """keep candidates with p >= tau, best first, skipping any that overlaps (>= min_ov of the shorter span) an accepted one."""
    keep = []
    for (h, f), q in sorted(zip(pr, p), key=lambda x: -x[1]):
        if q < tau: break
        if all(min(h.end_frame, o.end_frame) - max(h.start_frame, o.start_frame) + 1 <
               min_ov * min(h.end_frame - h.start_frame + 1, o.end_frame - o.start_frame + 1) for o in keep): keep.append(h)
    return sorted(keep, key=lambda h: h.start_frame)


def ctc_ll(lp_t, l, r, toks, blank):
    """full-sum CTC log-likelihood log P(toks | frames l..r) (all alignments, not only the best path)."""
    import torch
    x = lp_t[l:r + 1].unsqueeze(1); T = x.shape[0]
    if len(toks) > T: return -1e4
    y = torch.tensor([toks], dtype=torch.long)
    return -float(torch.nn.functional.ctc_loss(x, y, torch.tensor([T]), torch.tensor([len(toks)]), blank=blank,
                                                reduction="sum", zero_infinity=True))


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
    import torch
    memo = {}; tmemo = {}
    nt = lambda w: memo.setdefault(w, max(len(model.tokenizer.text_to_ids(w)), 1))
    tk = lambda t: tmemo.setdefault(t, model.tokenizer.text_to_ids(t) if t else [])
    lp_t = torch.from_numpy(np.ascontiguousarray(lp, dtype=np.float32)); T = len(lp)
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
        # v2: same frame window for both readings = union of the spotted span and the greedy words it overlaps (+1 frame)
        l = min([h.start_frame] + [a_w[i][1] for i in idx]); r = max([h.end_frame] + [a_w[i][2] for i in idx])
        l = max(0, l - 1); r = min(T - 1, r + 1)
        ll_w = ctc_ll(lp_t, l, r, tk(h.word), blank); ll_g = ctc_ll(lp_t, l, r, tk(" ".join(ovw)), blank)
        ng = max(len(tk(" ".join(ovw))), 1)
        f.update(ll_w=ll_w, ll_g=ll_g, llr=ll_w - ll_g, llr_pt=(ll_w - ll_g) / ntok, llr_pf=(ll_w - ll_g) / (r - l + 1),
                 ll_w_pt=ll_w / ntok, ll_g_pt=ll_g / ng, win_fr=r - l + 1)
        # v3: the greedy sentence and the same sentence with the spotted word in place of the words it overlaps
        gw = [x[0] for x in a_w]
        if idx: sw = gw[:idx[0]] + [h.word] + gw[idx[-1] + 1:]
        else: k = sum(1 for x in a_w if x[2] < h.start_frame); sw = gw[:k] + [h.word] + gw[k:]
        f.update(_sg=" ".join(gw), _sw=" ".join(sw))
        out.append((h, f))
    return out


def extract_work(args):
    uid, = args
    import torch; torch.set_num_threads(1)
    from nemo.collections.asr.parts import context_biasing as cb
    c = G["cfg"]; lp = np.load(G["cache"] / f"{uid}.npy").astype(np.float32)
    ws = spot(lp, c)
    ref = set(G["ref"][uid].split()); rows = []
    for h, f in hyp_rows(ws, lp, c):
        rows.append(dict(uid=uid, word=h.word, label=int(h.word in ref), **f))
    return rows


def run_extract(a):
    """features of every spotted hypothesis. A large subset (train-clean-100) is cut into chunks of --chunk utterances (by speaker)
    so that each chunk mimics one test set: its list = the rare words of the chunk + n distractors."""
    work = Path(a.work).resolve(); out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    from nemo.collections.asr.parts import context_biasing as cb
    model = cp.load_model("cuda"); freq = load_freq(work); allrows = []; G["lm"] = None if a.lm == "none" else LMScorer(a.lm)
    for sub in a.subsets:
        d = DevData(work, sub)
        greedy = cp.get_cache(d, work / "cache" / f"{sub}.dev", model); model.to("cpu")
        spk = sorted({r["id"].split("-")[0] for r in d.rows}); per = max(1, round(len(spk) * a.chunk / len(d.rows))) if a.chunk else len(spk)
        groups = [set(spk[i:i + per]) for i in range(0, len(spk), per)]
        for gi, gs in enumerate(groups):
            rows_g = [r for r in d.rows if r["id"].split("-")[0] in gs]
            tg = sorted({w for r in rows_g for w in r["rare"]}); tset = set(tg)
            for n in a.ns:
                words = tg + [w for w in d.pool if w not in tset][:n]; blank = model.decoding.blank_id
                G.update(cfg=dict(cs=a.cs, ali=a.ali, beam=5.0, raw=a.raw), model=model, cache=work / "cache" / f"{sub}.dev", blank=blank, freq=freq,
                         ref={r["id"]: r["text"] for r in rows_g}, tok={w: [model.tokenizer.text_to_ids(w)] for w in words})
                g = cb.ContextGraphCTC(blank_id=blank); g.add_to_graph([[w, G["tok"][w]] for w in words]); G["graph"] = g
                with mp.get_context("fork").Pool(a.procs) as p:
                    res = p.map(extract_work, [(r["id"],) for r in rows_g], chunksize=8)
                rows = [dict(subset=sub, chunk=gi, n=n, **x) for rr in res for x in rr]; add_lm(rows, G["lm"]); allrows += rows
                print(sub, gi, n, len(rows_g), "utts", len(rows), "hyps, share correct", round(np.mean([r["label"] for r in rows]), 3), flush=True)
    rt = "_raw" if a.raw else ""
    keys = list(allrows[0]); name = f"dev_feats{rt}_cs{a.cs}_ali{a.ali}.csv" if a.subsets == ["dev-clean", "dev-other"] else \
        f"feats{rt}_{'+'.join(a.subsets)}_cs{a.cs}_ali{a.ali}.csv"
    with open(out / name, "w", newline="") as fh:  # contains v1, v2 and v3 features
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(allrows)


def run_addlm(a):
    """(re)compute the LM features of stored feature files with another LM (--lm); writes <file stem>.<lm tag>.csv"""
    import pandas as pd
    lm = LMScorer(a.lm); tag = a.lm.replace("kenlm:", "").split("/")[-1]
    for f in a.files:
        d = pd.read_csv(f, keep_default_na=False, na_values=[]); rows = d.to_dict("records"); add_lm(rows, lm)
        o = Path(f).with_suffix(f".{tag}.csv"); pd.DataFrame(rows).to_csv(o, index=False); print("wrote", o, len(rows), flush=True)


def run_train(a):
    """fit the verifier. Cross-domain check dev-clean <-> dev-other; with --train_extra (e.g. train-clean-100 features) the extra
    rows are added to the training side of every split, and the final model is fit on dev + extra."""
    import joblib, pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    out = Path(a.out); d = pd.read_csv(a.dev or out / f"dev_feats_cs{a.cs}_ali{a.ali}.csv"); FE = FEATSETS[a.feats]
    ex = pd.concat([pd.read_csv(f) for f in a.train_extra]) if a.train_extra else d.iloc[:0]
    tag = ("" if a.feats == "v1" else a.feats) + a.vtag + ("+tr" if a.train_extra else "")
    d = d[d.rel != REL["equal"]]; ex = ex[ex.rel != REL["equal"]]  # equal-to-greedy hyps are no-ops and always kept
    big = len(ex) > 0
    mk = lambda: HistGradientBoostingClassifier(max_depth=6 if big else 4, learning_rate=0.05, max_iter=600 if big else 300,
                                                l2_regularization=1.0, random_state=0)
    log = []
    for tr, te in (("dev-clean", "dev-other"), ("dev-other", "dev-clean")):
        T = pd.concat([d[d.subset == tr], ex]); m = mk().fit(T[FE], T.label); t = d[d.subset == te]
        log.append(f"[{tag or 'v1'}] train {tr}{' + extra' if big else ''} -> test {te}: AUC {roc_auc_score(t.label, m.predict_proba(t[FE])[:, 1]):.4f} "
                   f"(share correct {t.label.mean():.3f}, n={len(t)})")
    if a.no_dev: tag += "-nodev"   # dev sets held out entirely (used only to choose tau)
    if a.hold: tag += f"-hold{a.hold}"   # cross-fitting: this dev subset held out (tau is chosen on it with this model)
    T = ex if a.no_dev else pd.concat([d[d.subset != a.hold], ex]); m = mk().fit(T[FE], T.label); joblib.dump(m, out / f"verifier{tag}_cs{a.cs}_ali{a.ali}.joblib")
    if a.no_dev:
        for sub in ("dev-clean", "dev-other"):
            t = d[d.subset == sub]; log.append(f"[{tag}] train train-clean-100 only -> test {sub}: AUC {roc_auc_score(t.label, m.predict_proba(t[FE])[:, 1]):.4f}")
    log.append(f"final model trained on {len(T)} spotted hyps (non-trivial)")
    (out / f"train_log{tag}_cs{a.cs}_ali{a.ali}.txt").write_text("\n".join(log) + "\n"); print("\n".join(log))


_orig_work = cp.work


def verifier_work(args):
    uid, = args
    c = G["cfg"]
    if c.get("mode") not in ("verifier", "oracle"): return _orig_work(args)
    if "pre" in G and G.get("pre_name") == c["name"]: return (uid,) + G["pre"][uid]
    import torch; torch.set_num_threads(1)
    from nemo.collections.asr.parts import context_biasing as cb
    lp = np.load(G["cache"] / f"{uid}.npy").astype(np.float32); greedy = G["greedy"][uid]
    ws = cb.run_word_spotter(lp, G["graph"], G["model"], blank_idx=G["blank"], beam_threshold=c["beam"], cb_weight=c["cs"],
                             ctc_ali_token_weight=c["ali"])
    if ws:
        pr = hyp_rows(ws, lp, c)
        if c["mode"] == "oracle":   # upper bound: keep a spotted word iff it occurs in the reference (uses the labels!)
            ref = set(G["ref"][uid].split()); p = np.array([float(h.word in ref) for h, _ in pr])
        else:
            X = np.array([[f[k] for k in FEATSETS[c.get("feats", "v1")]] for _, f in pr]); p = G["clf"].predict_proba(X)[:, 1]
        ws = [h for (h, f), pp in zip(pr, p) if f["rel"] == REL["equal"] or pp >= c["tau"]]
    if ws:
        text, _ = cb.merge_alignment_with_ws_hyps(np.argmax(lp, axis=1), G["model"], ws, decoder_type="ctc", blank_idx=G["blank"], print_stats=False)
    else:
        text = greedy
    return uid, text, [h.word for h in ws]


def spot_work(args):
    """pass 1 of the v3 verifier: spot + per-hypothesis features (LM features are added in the main process on GPU)."""
    uid, = args
    import torch; torch.set_num_threads(1)
    from nemo.collections.asr.parts import context_biasing as cb
    c = G["cfg"]; lp = np.load(G["cache"] / f"{uid}.npy").astype(np.float32)
    ws = spot(lp, c)
    return uid, hyp_rows(ws, lp, c) if ws else []


def merge_work(args):
    uid, ws = args
    import torch; torch.set_num_threads(1)
    from nemo.collections.asr.parts import context_biasing as cb
    if not ws: return uid, G["greedy"][uid], []
    lp = np.load(G["cache"] / f"{uid}.npy").astype(np.float32)
    text, _ = cb.merge_alignment_with_ws_hyps(np.argmax(lp, axis=1), G["model"], ws, decoder_type="ctc", blank_idx=G["blank"], print_stats=False)
    return uid, text, [h.word for h in ws]


def precompute_v3(c, d, model, cache_dir, procs):
    """two-pass verifier with LM features: spot in CPU workers, LM on GPU, classify, merge in CPU workers -> G['pre']."""
    from nemo.collections.asr.parts import context_biasing as cb
    c = {**cp.DEFAULT_CFG, **c}; rows = cp.split_rows(d.rows, c["split"])
    greedy = cp.get_cache(d, cache_dir, model); model.to("cpu")
    words = d.biasing_list(c["n"], c["minlen"], True); blank = model.decoder.blank_idx if hasattr(model, "ctc_decoder") else model.decoding.blank_id
    G.update(cfg=c, model=model, cache=Path(cache_dir), greedy=greedy, blank=blank, tok={w: [model.tokenizer.text_to_ids(w)] for w in words})
    key = (d.subset, c["n"], c.get("seed", 0), c["cs"], c["ali"], bool(c.get("raw")), c["beam"], G.get("lm") is None)
    if G.get("spot_key") != key:   # spotting does not depend on tau: reuse across thresholds
        g = cb.ContextGraphCTC(blank_id=blank); g.add_to_graph([[w, G["tok"][w]] for w in words]); G["graph"] = g
        with mp.get_context("fork").Pool(procs) as p:
            res = p.map(spot_work, [(r["id"],) for r in rows], chunksize=8)
        add_lm([f for _, pr in res for _, f in pr], G["lm"]); G["spot"] = res; G["spot_key"] = key
    FE = FEATSETS[c.get("feats", "v3")]; todo = []
    for uid, pr in G["spot"]:
        if pr:
            if c["mode"] == "oracle": ref = set(G["ref"][uid].split()); p_ = np.array([float(h.word in ref) for h, _ in pr])
            else: p_ = G["clf"].predict_proba(np.array([[f[k] for k in FE] for _, f in pr]))[:, 1]
            if c.get("raw"):   # verify-then-resolve; a list word equal to the greedy word protects its region (p = 1)
                p_ = np.where([f["rel"] == REL["equal"] for _, f in pr], 1.0, p_); todo.append((uid, resolve(pr, p_, c["tau"])))
            else:
                todo.append((uid, [h for (h, f), q in zip(pr, p_) if f["rel"] == REL["equal"] or q >= c["tau"]]))
        else: todo.append((uid, []))
    with mp.get_context("fork").Pool(procs) as p:
        res = p.map(merge_work, todo, chunksize=8)
    G["pre"] = {uid: (t, w) for uid, t, w in res}; G["pre_name"] = c["name"]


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
        G["ref"] = {r["id"]: r["text"] for r in datas[(sub, seed)].rows}
        if c.get("mode") == "verifier":
            ft = c.get("feats", "v1"); ft = ("" if ft == "v1" else ft) + c.get("vtag", "")
            k = c.get("verifier", f"verifier{ft}_cs{float(c['cs'])}_ali{float(c['ali'])}.joblib")
            if k not in clfs: clfs[k] = joblib.load(out / k)
            G["clf"] = clfs[k]
        if c.get("feats") == "v3" or c.get("raw"):   # LM features and/or verify-then-resolve need the two-pass path
            if "lm" not in G: G["lm"] = None if a.lm == "none" else LMScorer(a.lm)
            precompute_v3(c, datas[(sub, seed)], model, work / "cache" / f"{sub}.{a.limit}{tag}", a.procs)
        cp.run({"exp": "v", **c}, datas[(sub, seed)], model, work / "cache" / f"{sub}.{a.limit}{tag}", out, a.procs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["extract", "train", "eval", "addlm"])
    ap.add_argument("--work", default="work"); ap.add_argument("--out", default="results_v"); ap.add_argument("--configs")
    ap.add_argument("--cs", type=float, default=4.0); ap.add_argument("--ali", type=float, default=1.0)
    ap.add_argument("--ns", type=int, nargs="+", default=[1000, 5000]); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--procs", type=int, default=16); ap.add_argument("--model", choices=["ctc", "hybrid"], default="ctc")
    ap.add_argument("--feats", choices=list(FEATSETS), default="v1")
    ap.add_argument("--subsets", nargs="+", default=["dev-clean", "dev-other"]); ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--train_extra", nargs="*", default=[], help="extra feature csv files (e.g. train-clean-100) added to the training data")
    ap.add_argument("--hold", default="", help="dev subset left out of the final fit (cross-fitting for the choice of tau)")
    ap.add_argument("--no_dev", action="store_true", help="fit the final verifier on --train_extra only (dev held out)")
    ap.add_argument("--raw", action="store_true", help="verify-then-resolve: features of all spotter candidates");
    ap.add_argument("--lm", default=LM_NAME); ap.add_argument("--files", nargs="*", default=[])
    ap.add_argument("--dev", default=None, help="dev feature csv (default: dev_feats_cs{cs}_ali{ali}.csv in --out)")
    ap.add_argument("--vtag", default="", help="extra tag in the verifier file name (e.g. the LM used)")
    a = ap.parse_args(); {"extract": run_extract, "train": run_train, "eval": run_eval, "addlm": run_addlm}[a.cmd](a)
