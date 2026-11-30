#!/usr/bin/env python3
"""One-page Gradio demo: CopyNE vs CTC-WS vs CTC-WS+VR (ours) on curated test utterances, plus free upload.

English side (NeMo stt_en_fastconformer_ctc_large, LibriSpeech test-clean, list = all rare words + 1000 distractors):
  greedy CTC (no biasing) | CTC-WS (official NeMo spotter, cs=3, ali=0.6, beam=5) | CTC-WS+VR (verify-then-resolve, tau=0.03)
  CTC-WS and CTC-WS+VR receive exactly the same audio, log-probs and biasing list; only the decision step differs.
Mandarin side (CopyNE avg.model, AISHELL-1 test): CTC greedy | attention (+dict) | CopyNE copy_attention,
  run by copyne_worker.py in the CopyNE Python 3.10 venv (separate process, JSON over stdin/stdout).

  python demo_all.py --work /work/work --demo /work/demo --verifier .../verifierv3_4gram+tr_cs3.0_ali0.6.joblib \
      --lm /work/work/4-gram.bin --copyne-python /work/copyne_work/venv310/bin/python \
      --copyne-repo /work/copyne_work/CopyNE --copyne-ckpt /work/copyne_work/ckpt --port 7860
"""
import argparse, difflib, html, json, subprocess, sys, threading, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ctc_ws"))
FRAME_SEC = 0.08  # FastConformer: 8x subsampling of 10 ms frames


# ----------------------------------------------------------------------------------------------------------------- engines
class CTCWSEngine:
    """greedy / CTC-WS default / CTC-WS+VR for one utterance, same code paths as the evaluation (ctcws_plus, ctcws_verifier)."""

    def __init__(self, work, verifier, lm, cs=3.0, ali=0.6, beam=5.0):
        import joblib, ctcws_plus as cp, ctcws_verifier as V
        self.cp, self.V = cp, V
        self.model = cp.load_model("cuda").eval()
        self.blank = self.model.decoding.blank_id
        self.clf = joblib.load(verifier); self.lm = V.KenLMScorer(lm)
        V.G.update(model=self.model, blank=self.blank, freq=V.load_freq(work))
        self.cfg = dict(cs=cs, ali=ali, beam=beam); self._graph_key = None

    def _graph(self, words):
        key = tuple(words)
        if key != self._graph_key:
            from nemo.collections.asr.parts import context_biasing as cb
            g = cb.ContextGraphCTC(blank_id=self.blank); g.add_to_graph([[w, [self.model.tokenizer.text_to_ids(w)]] for w in words])
            self.V.G["graph"] = g; self._graph_key = key
        return self.V.G["graph"]

    def logprobs(self, audio):
        import torch
        with torch.no_grad():
            try: h = self.model.transcribe([audio], batch_size=1, return_hypotheses=True, verbose=False)[0]
            except TypeError: h = self.model.transcribe([audio], batch_size=1, return_hypotheses=True)[0]
        # the evaluation cached log-probs as float16; do the same so the demo reproduces the evaluated outputs
        return h.alignments.cpu().numpy().astype(np.float16).astype(np.float32), h.text

    def _merge(self, lp, ws, greedy):
        from nemo.collections.asr.parts import context_biasing as cb
        if not ws: return greedy
        return cb.merge_alignment_with_ws_hyps(np.argmax(lp, axis=1), self.model, ws, decoder_type="ctc", blank_idx=self.blank, print_stats=False)[0]

    def run(self, audio, words, tau=0.03):
        from nemo.collections.asr.parts import context_biasing as cb
        from nemo.collections.asr.parts.context_biasing.ctc_based_word_spotter import get_ctc_word_alignment
        V, c = self.V, self.cfg; t0 = time.monotonic()
        lp, greedy = self.logprobs(audio); t_ac = time.monotonic() - t0
        graph = self._graph(words)
        # CTC-WS (official NeMo): spot, resolve overlaps by spotter score, filter by greedy score, merge
        t1 = time.monotonic()
        ws = cb.run_word_spotter(lp, graph, self.model, blank_idx=self.blank, beam_threshold=c["beam"], cb_weight=c["cs"], ctc_ali_token_weight=c["ali"])
        default = self._merge(lp, ws, greedy); t_d = time.monotonic() - t1
        # CTC-WS+VR (ours): all candidates -> verifier probability -> resolve overlaps by probability -> merge
        t2 = time.monotonic(); cfg = dict(c, raw=True)
        raw = V.spot(lp, cfg); pr = V.hyp_rows(raw, lp, cfg) if raw else []; table = []; keep = []
        if pr:
            V.add_lm([f for _, f in pr], self.lm)
            p = self.clf.predict_proba(np.array([[f[k] for k in V.FEATS3] for _, f in pr]))[:, 1]
            eq = np.array([f["rel"] == V.REL["equal"] for _, f in pr]); p = np.where(eq, 1.0, p)
            keep = V.resolve(pr, p, tau); kept = {id(h) for h in keep}
            a_w = get_ctc_word_alignment(lp, self.model, token_weight=c["ali"], blank_idx=self.blank)
            for (h, f), q, e in zip(pr, p, eq):
                over = " ".join(w for w, l, r, _ in a_w if l <= h.end_frame and r >= h.start_frame)
                table.append(dict(word=h.word, greedy=over or "∅ (insertion)", t=f"{h.start_frame * FRAME_SEC:.2f}–{(h.end_frame + 1) * FRAME_SEC:.2f}s",
                                  p=float(q), equal=bool(e), kept=id(h) in kept, start=h.start_frame))
            table.sort(key=lambda x: x["start"])
        vr = self._merge(lp, keep, greedy); t_v = time.monotonic() - t2
        return dict(greedy=greedy, default=default, vr=vr, spotted_default=[h.word for h in ws], spotted_vr=[h.word for h in keep],
                    table=table, n_cands=len(pr), ms=dict(acoustic=t_ac * 1e3, ctcws=t_d * 1e3, vr=t_v * 1e3))


class CopyNEClient:
    """talks to copyne_worker.py running in the CopyNE venv."""

    def __init__(self, python, repo, ckpt, device="auto"):
        self.p = subprocess.Popen([python, str(HERE / "copyne_worker.py"), "--repo", repo, "--model-dir", ckpt, "--device", device],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, bufsize=1)
        self.lock = threading.Lock(); self.info = self._read()
        if "error" in self.info or not self.info.get("ready"): raise RuntimeError(f"CopyNE worker failed: {self.info}")
        print("[copyne] ready on", self.info["device"], flush=True)

    def _read(self):
        for line in self.p.stdout:
            if line.startswith("@@JSON "): return json.loads(line[7:])
        raise RuntimeError("CopyNE worker exited")

    def __call__(self, audio, dict_text, full, gamma):
        with self.lock:
            self.p.stdin.write(json.dumps(dict(audio=audio, dict=dict_text, full=full, gamma=gamma), ensure_ascii=False) + "\n"); self.p.stdin.flush()
            r = self._read()
        if "error" in r: raise RuntimeError(r["error"])
        return r


# ----------------------------------------------------------------------------------------------------------------- rendering
CSS = """
.card{border:1px solid #d0d7de;border-radius:10px;padding:12px 14px;background:#ffffff;color:#1f2328;min-height:150px}
.card h4{margin:0 0 6px 0;font-size:15px;color:#1f2328}
.card .sub{font-size:12px;color:#57606a;margin-bottom:8px}
.card .txt{font-size:17px;line-height:1.75;color:#1f2328}
.card .met{margin-top:8px;font-size:12.5px;color:#57606a;border-top:1px dashed #d0d7de;padding-top:6px}
.ok{background:#dafbe1;color:#116329;font-weight:700;border-radius:4px;padding:1px 5px}
.bad{background:#ffebe9;color:#a40e26;font-weight:700;border-radius:4px;padding:1px 5px}
.del{color:#8c959f;text-decoration:line-through;font-size:14px}
.ours{border:2px solid #1a7f37;box-shadow:0 0 0 3px #dafbe1}
.hl{border:2px solid #0969da;box-shadow:0 0 0 3px #ddf4ff}
.base{background:#f6f8fa}
.badge{display:inline-block;font-size:11px;font-weight:700;border-radius:10px;padding:1px 8px;margin-left:6px;vertical-align:middle}
.b-ours{background:#1a7f37;color:#fff}.b-base{background:#8c959f;color:#fff}.b-sota{background:#0969da;color:#fff}
.vrt{border-collapse:collapse;font-size:13px;width:100%;color:#1f2328}
.vrt th,.vrt td{border-bottom:1px solid #d0d7de;padding:4px 8px;text-align:left}
.vrt th{background:#f6f8fa}
.legend{font-size:12.5px;color:#57606a}
#caption{position:fixed;left:50%;bottom:22px;transform:translateX(-50%);max-width:80%;z-index:9999;background:rgba(15,23,42,.88);
 color:#fff;font-size:21px;line-height:1.35;padding:10px 20px;border-radius:10px;text-align:center;pointer-events:none}
"""


def diff_html(ref, hyp, special, chars=False):
    """hypothesis with errors vs. the reference marked; special = rare words / entities shown green when correct.
    returns (html, n_errors, n_ref). Adjacent pieces of the same kind are merged into one span."""
    j = "" if chars else " "
    r, h = (list(ref), list(hyp)) if chars else (ref.split(), hyp.split())
    spans = set()
    if chars:   # an entity counts as correct only where it is copied in full
        for ent in sorted(special, key=len, reverse=True):
            if ref and ent not in ref: continue   # an entity that is not in the reference is a false alarm, not a hit
            s = hyp.find(ent)
            while ent and s >= 0: spans.update(range(s, s + len(ent))); s = hyp.find(ent, s + 1)
    good = lambda k: (k in spans) if chars else (h[k] in special)
    pieces, e = [], 0   # (class, token)
    if not ref:
        pieces = [("ok" if good(k) else "", h[k]) for k in range(len(h))]
    else:
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=r, b=h, autojunk=False).get_opcodes():
            if op == "equal": pieces += [("ok" if good(k) else "", h[k]) for k in range(j1, j2)]; continue
            e += max(i2 - i1, j2 - j1)
            pieces += [("del", t) for t in r[i1:i2]] + [("bad", t) for t in h[j1:j2]]
    runs = []
    for c, t in pieces:
        if runs and runs[-1][0] == c: runs[-1][1].append(t)
        else: runs.append([c, [t]])
    out = j.join(f"<span class='{c}'>{html.escape(j.join(ts))}</span>" if c else html.escape(j.join(ts)) for c, ts in runs)
    return out, (e if ref else None), len(r)


def card(title, badge, sub, body, met, cls=""):
    b = {"ours": "b-ours", "base": "b-base", "sota": "b-sota"}[badge[0]]
    return (f"<div class='card {cls}'><h4>{html.escape(title)}<span class='badge {b}'>{html.escape(badge[1])}</span></h4>"
            f"<div class='sub'>{sub}</div><div class='txt'>{body}</div><div class='met'>{met}</div></div>")


def en_cards(res, ref, rare, words):
    wset = set(words); refw = set(ref.split()); rare = set(rare) if rare else set()
    out = []
    for key, title, badge, sub, cls in (
            ("greedy", "Greedy CTC", ("base", "no biasing"), "FastConformer-CTC, no context list", "base"),
            ("default", "CTC-WS", ("sota", "NeMo, Interspeech'24"), f"official spotter · list of {len(words):,} words · cs=3, ali=0.6", ""),
            ("vr", "CTC-WS+VR", ("ours", "ours"), "same spotter + verifier, overlaps resolved by verifier prob. · τ=0.03", "ours")):
        hyp = res[key]; body, e, n = diff_html(ref, hyp, rare or (wset & set(hyp.split())))
        hw = hyp.split()
        if ref:
            hit = sum(1 for w in rare if w in hw); fa = sorted({w for w in hw if w in wset and w not in refw})
            met = (f"<b>WER</b> {100 * e / max(n, 1):.1f}% ({e} err) · <b>rare words</b> {hit}/{len(rare)} · "
                   f"<b>false alarms</b> {len(fa)}" + (f" (<span class='bad'>{html.escape(', '.join(fa))}</span>)" if fa else ""))
        else:
            met = "no reference given · green = list words in the output"
        if key == "default": met += f"<br>spotted &amp; accepted: {html.escape(', '.join(res['spotted_default']) or '—')} · {res['ms']['ctcws']:.0f} ms"
        if key == "vr": met += f"<br>{res['n_cands']} candidates → kept: {html.escape(', '.join(res['spotted_vr']) or '—')} · {res['ms']['vr']:.0f} ms"
        if key == "greedy": met += f"<br>acoustic model {res['ms']['acoustic']:.0f} ms (GPU)"
        out.append(card(title, badge, sub, body, met, cls))
    return out


def vr_table(res):
    if not res["table"]: return "<div class='legend'>The spotter proposed no candidate for this utterance.</div>"
    def row(x):
        prob = "1.00 (= greedy word)" if x["equal"] else f"{x['p']:.3f}"
        dec = "<span class='ok'>accepted</span>" if x["kept"] else "<span class='bad'>rejected</span>"
        return (f"<tr><td><b>{html.escape(x['word'])}</b></td><td>{html.escape(x['greedy'])}</td><td>{x['t']}</td>"
                f"<td>{prob}</td><td>{dec}</td></tr>")
    rows = "".join(row(x) for x in res["table"])
    return ("<table class='vrt'><tr><th>spotted list word</th><th>greedy words it would replace</th><th>time</th>"
            "<th>verifier P(correct)</th><th>CTC-WS+VR decision</th></tr>" + rows + "</table>")


def zh_cards(r, gold, ents):
    out = []
    for key, title, badge, sub, cls in (("ctc", "CTC greedy", ("base", "no context"), "same CopyNE encoder, CTC head", "base"),
                                        ("attn", "Attention (+dict)", ("base", "soft context"), "token-level decoder with dictionary representation", ""),
                                        ("copy", "CopyNE", ("sota", "ACL'24"), "copies whole entities from the dictionary · γ threshold", "hl")):
        body, e, n = diff_html(gold, r[key], set(ents), chars=True)
        hit = sum(1 for x in ents if x in r[key])
        met = (f"<b>CER</b> {100 * e / max(n, 1):.1f}% ({e} err) · <b>dict entries in output</b> {hit}" if gold else "no reference given")
        if key == "copy": met += f" · 4 modes {r['ms']} ms"
        out.append(card(title, badge, sub, body, met, cls))
    return out


# ----------------------------------------------------------------------------------------------------------------- UI
def build(a, en, zh):
    import gradio as gr
    presets = json.load(open(Path(a.demo) / "presets.json", encoding="utf8"))
    base_list = [w.strip() for w in open(Path(a.demo) / "biasing_list.txt", encoding="utf8") if w.strip()]
    labels = [p["label"] for p in presets]; P = {p["label"]: p for p in presets}

    def load(label):
        p = P[label]; e, z = p["en"], p["zh"]
        return (e["audio"], e["ref"], ", ".join(e["rare"]), "\n".join(base_list), z["audio"], z["gold"], z["dict"], z["full"], z["gamma"],
                f"### {p['label']}\n{p['note']}")

    def run(audio_en, ref_en, rare_en, words_txt, tau, audio_zh, gold_zh, dict_zh, full_zh, gamma):
        outs = []
        if audio_en and en is not None:
            words = [w.strip().lower() for w in words_txt.replace(",", "\n").split("\n") if w.strip()]
            words = list(dict.fromkeys(words)); rare = [w.strip() for w in rare_en.split(",") if w.strip()]
            res = en.run(audio_en, words, tau); outs += en_cards(res, ref_en.strip().lower(), rare, words) + [vr_table(res)]
        else:
            off = card("CTC-WS side", ("base", "off"), "", "no English audio or engine not loaded", "—")
            outs += [off] * 3 + [""]
        if audio_zh and zh is not None:
            r = zh(audio_zh, dict_zh, full_zh, gamma)
            ents = [x.strip() for x in dict_zh.replace("，", "\n").replace(",", "\n").split("\n") if x.strip()]
            outs += zh_cards(r, gold_zh.strip(), ents)
        else:
            outs += [card("CopyNE side", ("base", "off"), "", "no Mandarin audio or engine not loaded", "—")] * 3
        return outs

    p0 = presets[0]
    with gr.Blocks(title="Contextual ASR demo: CopyNE · CTC-WS · CTC-WS+VR") as demo:
        gr.HTML(f"<style>{CSS}</style>")
        gr.Markdown("## Contextual biasing for ASR: **CopyNE** · **CTC-WS** · **CTC-WS+VR (ours)**\n"
                    "Each case gives a contextual list (rare words / named entities) to the recogniser. English: NeMo FastConformer-CTC on "
                    "LibriSpeech test-clean; **CTC-WS and CTC-WS+VR get exactly the same audio and list**. Mandarin: CopyNE on AISHELL-1 test.  \n"
                    "<span class='legend'>Legend: <span class='ok'>correct rare word / entity</span> · <span class='bad'>wrong output</span> · "
                    "<span class='del'>missed reference</span></span>", elem_id="title")
        case = gr.Radio(labels, value=labels[0], label="Demo case", elem_id="case_radio")
        note = gr.Markdown(f"### {p0['label']}\n{p0['note']}", elem_id="case_note")
        with gr.Row():
            with gr.Column(elem_id="en_col"):
                gr.Markdown("#### 🇬🇧 English input (CTC-WS / CTC-WS+VR)")
                audio_en = gr.Audio(type="filepath", value=p0["en"]["audio"], label="Audio (preset, upload or microphone)", elem_id="en_audio")
                ref_en = gr.Textbox(value=p0["en"]["ref"], label="Reference transcript (optional, for scoring)", lines=2)
                rare_en = gr.Textbox(value=", ".join(p0["en"]["rare"]), label="Rare words in this utterance (scoring only)")
                with gr.Accordion(f"Context list: {len(base_list):,} words = all rare words of test-clean + 1,000 distractors (editable)", open=False):
                    words_en = gr.Textbox(value="\n".join(base_list), lines=6, show_label=False)
                tau = gr.Slider(0.0, 0.5, value=0.03, step=0.01, label="CTC-WS+VR threshold τ (chosen on dev: 0.03)", elem_id="vr_tau")
            with gr.Column(elem_id="zh_col"):
                gr.Markdown("#### 🇨🇳 Mandarin input (CopyNE)")
                audio_zh = gr.Audio(type="filepath", value=p0["zh"]["audio"], label="Audio (preset, upload or microphone)", elem_id="zh_audio")
                gold_zh = gr.Textbox(value=p0["zh"]["gold"], label="Reference transcript (optional, for scoring)", lines=2)
                dict_zh = gr.Textbox(value=p0["zh"]["dict"], label="Entity dictionary (one per line)", lines=2, elem_id="zh_dict")
                full_zh = gr.Checkbox(value=p0["zh"]["full"], label="Add the full AISHELL-1 test_ne.vocab (1,186 entities)")
                gamma = gr.Slider(0.0, 1.0, value=p0["zh"]["gamma"], step=0.01, label="CopyNE copy threshold γ (paper: 0.90)", elem_id="zh_gamma")
        btn = gr.Button("▶  Run all three methods", variant="primary", elem_id="runbtn")
        gr.Markdown("#### English results: greedy → CTC-WS → CTC-WS+VR", elem_id="en_head")
        with gr.Row(elem_id="en_results"):
            e1, e2, e3 = gr.HTML(), gr.HTML(), gr.HTML()
        with gr.Accordion("Inside CTC-WS+VR: every spotter candidate, its verifier probability and the decision", open=True, elem_id="vr_table"):
            tbl = gr.HTML()
        gr.Markdown("#### Mandarin results: CTC greedy → attention (+dict) → CopyNE", elem_id="zh_head")
        with gr.Row(elem_id="zh_results"):
            z1, z2, z3 = gr.HTML(), gr.HTML(), gr.HTML()
        gr.HTML("<div style='height:170px'></div>")   # room to scroll the last results above the video caption
        case.change(load, [case], [audio_en, ref_en, rare_en, words_en, audio_zh, gold_zh, dict_zh, full_zh, gamma, note], api_name="load_case")
        btn.click(run, [audio_en, ref_en, rare_en, words_en, tau, audio_zh, gold_zh, dict_zh, full_zh, gamma], [e1, e2, e3, tbl, z1, z2, z3],
                  api_name="run_all")
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/work/work"); ap.add_argument("--demo", default="/work/demo")
    ap.add_argument("--verifier", default=str(HERE.parent / "ctc_ws" / "results_vr" / "verifierv3_4gram+tr_cs3.0_ali0.6.joblib"))
    ap.add_argument("--lm", default="/work/work/4-gram.bin")
    ap.add_argument("--copyne-python", default="/work/copyne_work/venv310/bin/python")
    ap.add_argument("--copyne-repo", default="/work/copyne_work/CopyNE"); ap.add_argument("--copyne-ckpt", default="/work/copyne_work/ckpt")
    ap.add_argument("--copyne-device", default="auto"); ap.add_argument("--no-copyne", action="store_true")
    ap.add_argument("--no-ctcws", action="store_true", help="skip the English engine (no LM needed)")
    ap.add_argument("--host", default="0.0.0.0"); ap.add_argument("--port", type=int, default=7860); ap.add_argument("--share", action="store_true")
    ap.add_argument("--self-test", action="store_true", help="run every preset once, print the outputs, exit")
    a = ap.parse_args()
    zh = None if a.no_copyne else CopyNEClient(a.copyne_python, a.copyne_repo, a.copyne_ckpt, a.copyne_device)
    en = None if a.no_ctcws else CTCWSEngine(a.work, a.verifier, a.lm)
    if a.self_test:
        words = [w.strip() for w in open(Path(a.demo) / "biasing_list.txt") if w.strip()]
        for p in json.load(open(Path(a.demo) / "presets.json", encoding="utf8")):
            r = en.run(p["en"]["audio"], words); print(p["label"], "\n REF", p["en"]["ref"], "\n GRD", r["greedy"], "\n CWS", r["default"], "\n VR ", r["vr"])
            if zh: z = zh(p["zh"]["audio"], p["zh"]["dict"], p["zh"]["full"], p["zh"]["gamma"]); print(" ZH gold", p["zh"]["gold"], "\n ZH copy", z["copy"], "\n ZH ctc ", z["ctc"])
        return
    demo = build(a, en, zh).queue(default_concurrency_limit=1); kw = dict(server_name=a.host, server_port=a.port, share=a.share, allowed_paths=["/work"])
    try: demo.launch(css=CSS, **kw)          # gradio >= 6: css is a launch() argument
    except TypeError: demo.launch(**kw)      # older gradio: the <style> block in the page is used


if __name__ == "__main__":
    main()
