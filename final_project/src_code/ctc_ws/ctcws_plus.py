"""CTC-WS+ : hypothesis-guided candidate retrieval (HGF) in front of the OFFICIAL NeMo CTC-based Word Spotter.

Idea (from our ablation, finding "list scope matters"): the spotter has no notion of which list words are plausible for the
current utterance, so a long global list produces many false alarms. We shrink the list per utterance, with no oracle:
  1. take the greedy CTC hypothesis of the utterance (already computed, free),
  2. keep a list word w only if it is close (normalised Indel similarity) to some window of 1..W consecutive hypothesis words
     (windows are concatenated without spaces, so "in video" can match "nvidia"); the threshold is stricter for short words,
  3. build a small context graph from those candidates and run the unchanged NeMo `run_word_spotter` + `merge_alignment_with_ws_hyps`.
Nothing is trained. Acoustic model, spotter and merge code are NeMo's.

Usage: python ctcws_plus.py --work work --out results_plus --configs configs.json [--limit N]
Each config is a dict, see DEFAULT_CFG. Results: <out>/<exp>.csv (one row per config), <out>/runs/<exp>/<name>/preds.json.
"""
import argparse, copy, csv, json, multiprocessing as mp, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation as ab  # Data, extra_metrics (is21 score.py wrapper)

MODEL = ab.CTC
DEFAULT_CFG = dict(exp="plus", name="x", subset="test-clean", split="eval", n=1000, minlen=1, hgf=False,
                   th_long=85.0, th_short=100.0, short_len=5, win=3, cs=3.0, ali=0.6, beam=5.0)
TUNE_EVERY = 5  # every 5th speaker (sorted) is the tuning split; the others are the evaluation split

G = {}  # globals shared with forked workers


def speakers(rows):
    return sorted({r["id"].split("-")[0] for r in rows})


def split_rows(rows, split):
    sp = speakers(rows); tune = set(sp[::TUNE_EVERY])
    if split == "all": return rows
    return [r for r in rows if (r["id"].split("-")[0] in tune) == (split == "tune")]


def sub_data(d, rows, tag):
    s = copy.copy(d); s.rows = rows
    s.ref_tsv = d.ref_tsv.with_name(f"{d.ref_tsv.stem}.{tag}.tsv")
    s.ref_tsv.write_text("".join(r["line"] for r in rows), encoding="utf8")
    return s


def load_model(device):
    import torch, nemo.collections.asr as nemo_asr
    return nemo_asr.models.ASRModel.from_pretrained(MODEL, map_location=torch.device(device))


def get_cache(d, cache_dir, model, bs=64):
    """logprobs (float16 npy per utt) + greedy text, computed once per subset."""
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    meta = cache_dir / "greedy.json"
    if meta.exists(): return json.load(open(meta))
    import torch
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    if hasattr(model, "ctc_decoder"): model.change_decoding_strategy(decoder_type="ctc")   # hybrid transducer-CTC: use its CTC head   # run() moves it back to CPU before forking workers
    with torch.no_grad():
        hyps = model.transcribe([r["audio"] for r in d.rows], batch_size=bs, return_hypotheses=True)
    out = {}
    for r, h in zip(d.rows, hyps):
        np.save(cache_dir / f"{r['id']}.npy", h.alignments.cpu().numpy().astype(np.float16)); out[r["id"]] = h.text
    json.dump(out, open(meta, "w")); return out


def candidates(hyp_text, words, th_long, th_short, short_len, win):
    from rapidfuzz import fuzz, process
    hw = hyp_text.split()
    wins = {"".join(hw[i:i + k]) for k in range(1, win + 1) for i in range(len(hw) - k + 1)}
    if not wins: return []
    wins = list(wins); keep = []
    sc = process.cdist(words, wins, scorer=fuzz.ratio, score_cutoff=min(th_long, th_short), workers=1, dtype=np.uint8)
    best = sc.max(axis=1)
    for w, b in zip(words, best):
        if b >= (th_short if len(w) <= short_len else th_long): keep.append(w)
    return keep


def verify(ws, lp, model, blank, th_v, stem_guard=False, no_ins=False, ali_w=0.6, d_ext=None, d_trunc=None):
    """Alignment-aware verification: keep a spotted word only if its spelling is similar (Indel ratio >= th_v) to the greedy
    words it would replace (words of the CTC alignment overlapping it in time). stem_guard: also drop it when it and the replaced
    greedy text are prefix variants of each other (wandering/wander, blessing/blessings): these are the typical false alarms left
    after candidate retrieval. no_ins: drop hyps that overlap no greedy word (pure insertions)."""
    from rapidfuzz import fuzz
    from nemo.collections.asr.parts.context_biasing.ctc_based_word_spotter import get_ctc_word_alignment
    ali = get_ctc_word_alignment(lp, model, token_weight=ali_w, blank_idx=blank)
    keep = []
    for h in ws:
        ovs = [(w, sc) for (w, l, r, sc) in ali if l <= h.end_frame and r >= h.start_frame]; ov = [w for w, _ in ovs]
        if not ov:
            if not no_ins: keep.append(h)
            continue
        g = "".join(ov).replace("'", ""); w = h.word.replace("'", "")
        if stem_guard and g != w and (g.startswith(w) or w.startswith(g)):  # inflection / prefix variant of the greedy word
            delta = d_trunc if g.startswith(w) else d_ext   # list word shorter (wandering->wander) / longer (blessing->blessings)
            if delta is None or h.score - sum(sc for _, sc in ovs) < delta: continue  # keep the greedy word unless acoustic margin >= delta
        if fuzz.ratio(h.word, "".join(ov)) >= th_v: keep.append(h)
    return keep


def work(args):
    uid, = args
    import torch; torch.set_num_threads(1)
    from nemo.collections.asr.parts import context_biasing as cb
    c = G["cfg"]; model = G["model"]
    lp = np.load(G["cache"] / f"{uid}.npy").astype(np.float32)
    greedy = G["greedy"][uid]
    if c.get("nobias"): return uid, greedy, []
    if c["hgf"]:
        cand = candidates(greedy, G["words"], c["th_long"], c["th_short"], c["short_len"], c["win"])
        graph = cb.ContextGraphCTC(blank_id=G["blank"]); graph.add_to_graph([[w, G["tok"][w]] for w in cand])
    else:
        cand, graph = G["words"], G["graph"]
    ws = cb.run_word_spotter(lp, graph, model, blank_idx=G["blank"], beam_threshold=c["beam"], cb_weight=c["cs"],
                             ctc_ali_token_weight=c["ali"]) if (cand or not c["hgf"]) else []
    if ws and (c.get("verify", 0) > 0 or c.get("stem_guard") or c.get("no_ins")):
        ws = verify(ws, lp, model, G["blank"], c.get("verify", 0), c.get("stem_guard", False), c.get("no_ins", False),
                    c["ali"], c.get("d_ext"), c.get("d_trunc"))
    if ws:
        text, _ = cb.merge_alignment_with_ws_hyps(np.argmax(lp, axis=1), model, ws, decoder_type="ctc",
                                                  blank_idx=G["blank"], print_stats=False)
    else:
        text = greedy
    return uid, text, cand


def run(cfg, d, model, cache_dir, out, procs):
    from nemo.collections.asr.parts import context_biasing as cb
    cfg = {**DEFAULT_CFG, **cfg}
    rows = split_rows(d.rows, cfg["split"]); dd = sub_data(d, rows, cfg["split"])
    greedy = get_cache(d, cache_dir, model); model.to("cpu")
    words = d.biasing_list(cfg["n"], cfg["minlen"], True)
    blank = model.decoder.blank_idx if hasattr(model, "ctc_decoder") else model.decoding.blank_id
    G.update(cfg=cfg, model=model, cache=Path(cache_dir), greedy=greedy, words=words, blank=blank,
             tok={w: [model.tokenizer.text_to_ids(w)] for w in words})
    if not cfg["hgf"]:
        g = cb.ContextGraphCTC(blank_id=blank); g.add_to_graph([[w, G["tok"][w]] for w in words]); G["graph"] = g
    t0 = time.time()
    with mp.get_context("fork").Pool(procs) as p:
        res = p.map(work, [(r["id"],) for r in rows], chunksize=8)
    sec = time.time() - t0
    folder = Path(out) / "runs" / cfg["exp"] / cfg["name"]; folder.mkdir(parents=True, exist_ok=True)
    pm = folder / "preds.json"
    with open(pm, "w", encoding="utf8") as f:
        for (uid, text, _), r in zip(res, rows):
            f.write(json.dumps(dict(audio_filepath=r["audio"], text=r["text"], pred_text=text)) + "\n")
    row = dict(cfg); row.update(ab.extra_metrics(dd, pm, set(words)))
    cs = [len(c) for _, _, c in res]
    row["utts"] = len(rows); row["list_size"] = len(words); row["cands_per_utt"] = round(float(np.mean(cs)), 1)
    hit = tot = 0
    for (uid, _, c), r in zip(res, rows):
        refr = [w for w in r["text"].split() if w in set(r["rare"])]; cset = set(c); tot += len(refr)
        hit += sum(1 for w in refr if w in cset)
    row["cand_recall"] = round(hit / max(tot, 1), 4); row["sec"] = round(sec, 1)
    f_ = Path(out) / f"{cfg['exp']}.csv"; new = not f_.exists()
    keys = list(row)
    if not new:
        old = list(csv.DictReader(open(f_))); keys = list(dict.fromkeys(list(old[0]) + keys)) if old else keys
        rows_all = old + [row]
    else:
        rows_all = [row]
    with open(f_, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows_all)
    print(cfg["exp"], cfg["name"], {k: row[k] for k in ("WER_is21", "B_WER_is21", "U_WER_is21", "false_alarms", "cands_per_utt", "cand_recall", "sec")}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work"); ap.add_argument("--out", default="results_plus")
    ap.add_argument("--configs", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--procs", type=int, default=16); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    work_dir = Path(a.work).resolve(); out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    cfgs = json.load(open(a.configs)); datas = {}; model = None
    for c in cfgs:
        sub = c.get("subset", "test-clean")
        if sub not in datas: datas[sub] = ab.Data(work_dir, sub, a.limit, 0)
        if model is None: model = load_model(a.device)
        run(c, datas[sub], model, work_dir / "cache" / f"{sub}.{a.limit}", out, a.procs)
