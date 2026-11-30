#!/usr/bin/env python3
"""Interactive English Gradio demo for CopyNE (ACL 2024) on a single CUDA GPU.

Runs all four decoding modes side by side without torchrun/DDP overhead:
  1. ctc_greedy_search  (acoustic-only baseline)
  2. attention_nodict   (null context E={empty} via zero-occurrence in-vocab entry)
  3. attention (+dict)  (token-by-token decoder using dictionary representation r_u)
  4. copy_attention     (full CopyNE with live copy-confidence threshold gamma)

Usage:
    python demo_app.py --repo /path/to/CopyNE --model-dir /path/to/ckpt --self-test
    python demo_app.py --repo /path/to/CopyNE --model-dir /path/to/ckpt --port 7860
"""
import argparse
import html
import os
import re
import sys
import time
from pathlib import Path


def _ensure_cuda_ld_library_path():
    """Prepend WSL2 and venv nvidia library paths before importing torch."""
    if os.environ.get("COPYNE_LD_REEXEC") == "1":
        return
    venv = Path(sys.prefix)
    ld_dirs = [str(p) for p in venv.glob("lib/python*/site-packages/nvidia/*/lib") if p.is_dir()]
    if Path("/usr/lib/wsl/lib").is_dir():
        ld_dirs.insert(0, "/usr/lib/wsl/lib")
    existing = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
    missing = [p for p in ld_dirs if p not in existing]
    if missing:
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(missing + existing)
        os.environ["COPYNE_LD_REEXEC"] = "1"
        os.execv(sys.executable, [sys.executable, *sys.argv])


_ensure_cuda_ld_library_path()

import gradio as gr
import torch
import torchaudio as ta
import yaml

SPECIAL_BRACKETS = ("(", ")", "<", ">", "[", "]", "$")
NULL_PLACEHOLDER = {"上交所": 0}

PRESETS = [
    {
        "label": "Win 1: Homophone (W0179 — Deng Yusong)",
        "key": "BAC009S0764W0179",
        "wav_rel": "data_to_upload/data_aishell/wav/test/S0764/BAC009S0764W0179.wav",
        "dict_text": "邓郁松\n国务院发展研究中心市场经济研究所",
        "use_full_vocab": False,
        "gamma": 0.90,
        "gold": "国务院发展研究中心市场经济研究所副所长邓郁松认为",
        "gloss": "Gold NE: **Dèng Yùsōng** (`邓郁松`). CTC & Attn(+dict) produce homophone `邓玉松` (*yù* = jade); CopyNE copies `邓郁松` atomically.",
    },
    {
        "label": "Win 2: Partial Entity (W0281 — Tuolang)",
        "key": "BAC009S0764W0281",
        "wav_rel": "data_to_upload/data_aishell/wav/test/S0764/BAC009S0764W0281.wav",
        "dict_text": "拓朗",
        "use_full_vocab": True,
        "gamma": 0.90,
        "gold": "合并拓朗之后将推出新的产品",
        "gloss": "Gold NE: **Tuòlǎng** (`拓朗`). With 1,186 distractors, CTC writes `特朗` and soft Attn(+dict) blurs to `拓览` (*Tuòlǎn*); CopyNE copies full `拓朗`.",
    },
    {
        "label": "Win 3: LM Prior Override (W0284 — Microchip)",
        "key": "BAC009S0764W0284",
        "wav_rel": "data_to_upload/data_aishell/wav/test/S0764/BAC009S0764W0284.wav",
        "dict_text": "微芯片科技公司",
        "use_full_vocab": False,
        "gamma": 0.90,
        "gold": "微芯片科技公司表示",
        "gloss": "Gold NE: **wēixīnpiàn kējì gōngsī** (`微芯片科技公司`, Microchip Tech). Attention defaults to high-frequency `微信片` (*WeChat chip*). Try deleting the entry live to show zero-retraining control.",
    },
    {
        "label": "Failure: Non-NE False Alarm (W0220 — Construction Bank)",
        "key": "BAC009S0765W0220",
        "wav_rel": "data_to_upload/data_aishell/wav/test/S0765/BAC009S0765W0220.wav",
        "dict_text": "建设银行",
        "use_full_vocab": False,
        "gamma": 0.90,
        "gold": "是一种合理的基础设施投融资建设行为",
        "gloss": "Gold has **no NEs** (`建设行为` = construction activity). At `γ = 0.90`, CopyNE falsely copies `建设银行` (*China Construction Bank*). Raise `γ` to `0.99` (or clear the dictionary) to suppress the false alarm.",
    },
]


def parse_dict_entries(dict_text):
    """Parse comma- or newline-separated entity strings into an ordered unique list."""
    if not dict_text:
        return []
    seen = set()
    entries = []
    for raw in re.split(r"[\n,，]+", dict_text):
        word = raw.strip()
        if word and word not in seen:
            seen.add(word)
            entries.append(word)
    return entries


def checkpoint_path(model_dir):
    """Locate avg.model (preferred) or best.model in model_dir."""
    model_dir = Path(model_dir)
    for name in ("avg.model", "best.model"):
        cand = model_dir / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Neither avg.model nor best.model found in {model_dir}")


def extract_fbank_chunks(audio_path, seed=1, segment_sec=10, target_sr=16000):
    """Load wav, normalize to 16 kHz mono, and compute Kaldi fbank features matching CopyNE."""
    waveform, sr = ta.load(str(audio_path))
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != target_sr:
        waveform = ta.transforms.Resample(orig_freq=sr, new_freq=target_sr)(waveform)
    seg_samples = int(target_sr * segment_sec)
    total = max(1, waveform.size(1))
    chunks = []
    torch.manual_seed(seed)
    for start in range(0, total, seg_samples):
        seg = waveform[:, start : start + seg_samples] * (1 << 15)
        mat = ta.compliance.kaldi.fbank(
            seg,
            num_mel_bins=80,
            frame_length=25,
            frame_shift=10,
            dither=0.1,
            energy_floor=0.0,
            sample_frequency=target_sr,
        )
        chunks.append(mat)
    return chunks


def decode_token_ids(seq, id_to_char, eos_id):
    """Convert predicted token IDs (Tensor or list) to clean text matching upstream CopyNE."""
    ids = seq.tolist() if hasattr(seq, "tolist") else list(seq)
    chars = []
    for tok_id in ids:
        if tok_id == eos_id:
            break
        tok = id_to_char.get(int(tok_id), "<unk>")
        chars.append(tok)
    text = "".join(chars)
    for bracket in SPECIAL_BRACKETS:
        text = text.replace(bracket, "")
    return text


def render_highlight_html(text, sorted_entities, latency_ms, dict_desc):
    """Highlight matched dictionary entities cleanly in an HTML summary card."""
    pieces = []
    i = 0
    n = len(text)
    matched_entities = []
    while i < n:
        hit = None
        for ent in sorted_entities:
            if ent and i + len(ent) <= n and text.startswith(ent, i):
                hit = ent
                break
        if hit is not None:
            matched_entities.append(hit)
            pieces.append(
                "<span style='background:#d1fae5;color:#065f46;font-weight:700;"
                "padding:2px 6px;border-radius:4px;margin:0 1px;'>"
                f"{html.escape(hit)}</span>"
            )
            i += len(hit)
        else:
            pieces.append(html.escape(text[i]))
            i += 1
    body = "".join(pieces) if pieces else "<span style='font-style:italic;color:#64748b;'>(empty hypothesis)</span>"
    matches_str = ", ".join(matched_entities) if matched_entities else "None"
    return (
        "<div style='border:1px solid #cbd5e1;border-radius:8px;padding:12px;background:#f8fafc;color:#0f172a;'>"
        f"<div style='font-size:1.25em;line-height:1.6;color:#0f172a;'>{body}</div>"
        "<div style='margin-top:8px;font-size:0.88em;color:#334155;'>"
        f"<span style='font-weight:700;color:#1e293b;'>Matched dictionary entries:</span> {html.escape(matches_str)} &nbsp;|&nbsp; "
        f"<span style='font-weight:700;color:#1e293b;'>Active dict:</span> {html.escape(dict_desc)} &nbsp;|&nbsp; "
        f"<span style='font-weight:700;color:#1e293b;'>4-mode GPU time:</span> {latency_ms:.0f} ms</div></div>"
    )


def _cuda_usable():
    """True if torch can run a kernel on the GPU (torch 2.0.1 wheels have no kernels for e.g. Blackwell sm_120)."""
    if not torch.cuda.is_available():
        return False
    try:
        (torch.ones(2, device="cuda") * 2).sum().item()
        return True
    except Exception:
        return False


class CopyNEDemoEngine:
    """Single-GPU inference wrapper loading CopyNE once for interactive 4-mode decoding."""

    def __init__(self, repo, model_dir, config_rel, char_dict_rel, cmvn_rel, ne_dict_rel, beam_size=10, seed=1, device="cuda"):
        if device == "auto":
            device = "cuda" if _cuda_usable() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for CopyNE inference (pass device='cpu' to run on CPU).")
        self.repo = Path(repo).resolve()
        if str(self.repo) not in sys.path:
            sys.path.insert(0, str(self.repo))

        from utils.process import build_context_tensor, read_context_table, read_symbol_table
        from wenet.transformer.asr_model import init_asr_model

        self._build_context_tensor = build_context_tensor
        self.beam_size = beam_size
        self.seed = seed
        self.device = torch.device("cuda:0" if device == "cuda" else "cpu")
        torch.set_float32_matmul_precision("high")

        with open(self.repo / config_rel, "r", encoding="utf8") as f:
            configs = yaml.load(f, Loader=yaml.FullLoader)
        input_dim = (
            configs["dataset_conf"]["fbank_conf"]["num_mel_bins"]
            if "fbank_conf" in configs["dataset_conf"]
            else configs["dataset_conf"]["mfcc_conf"]["num_mel_bins"]
        )
        self.symbol_vocab = read_symbol_table(str(self.repo / char_dict_rel))
        self.id_to_char = {v: k for k, v in self.symbol_vocab.items()}
        self.eos_id = len(self.symbol_vocab) - 1

        configs["input_dim"] = input_dim
        configs["output_dim"] = len(self.symbol_vocab)
        configs["cmvn_file"] = str(self.repo / cmvn_rel)
        configs["is_json_cmvn"] = True
        configs["symbol_table"] = self.symbol_vocab
        configs["att_type"] = "simpleatt"
        configs["add_copy_loss"] = True
        configs["no_concat"] = False

        self.model = init_asr_model(configs).to(self.device)
        ckpt_file = checkpoint_path(model_dir)
        checkpoint = torch.load(str(ckpt_file), map_location=self.device)
        state = checkpoint.get("model_state_dict", checkpoint)
        self.model.load_state_dict(state)
        self.model.eval()
        self.ckpt_name = ckpt_file.name

        ne_path = self.repo / ne_dict_rel
        self.full_vocab_entries = list(read_context_table(str(ne_path)).keys()) if ne_path.is_file() else []
        self._ctx_cache = {}
        self.null_ctx_tensor, self.null_ctx = self._encode_dict(tuple(NULL_PLACEHOLDER.keys()))

    def _encode_dict(self, ordered_entries):
        if ordered_entries in self._ctx_cache:
            return self._ctx_cache[ordered_entries]
        vocab_map = {w: idx for idx, w in enumerate(ordered_entries)}
        ctx_tensor = self._build_context_tensor(vocab_map, self.symbol_vocab, pad_value=-1).to(self.device)
        with torch.no_grad():
            ctx = self.model.concoder(ctx_tensor)
        if len(self._ctx_cache) >= 16:
            self._ctx_cache.clear()
        self._ctx_cache[ordered_entries] = (ctx_tensor, ctx)
        return ctx_tensor, ctx

    def preset_audio_path(self, wav_rel):
        p = self.repo / wav_rel
        return str(p) if p.is_file() else None

    @torch.no_grad()
    def transcribe_all(self, audio_path, dict_text, use_full_vocab=False, copy_threshold=0.90):
        """Decode an audio file with all four modes and return text + highlighted HTML."""
        if not audio_path or not Path(audio_path).is_file():
            raise gr.Error("Please upload, record, or load a preset audio file first.")

        t0 = time.monotonic()
        chunks = extract_fbank_chunks(audio_path, seed=self.seed)

        custom_entries = parse_dict_entries(dict_text)
        merged = list(custom_entries)
        if use_full_vocab:
            seen = set(merged)
            for w in self.full_vocab_entries:
                if w not in seen:
                    seen.add(w)
                    merged.append(w)

        if merged:
            ctx_tensor, ctx = self._encode_dict(tuple(merged))
            sorted_entities = sorted(merged, key=len, reverse=True)
            dict_desc = f"{len(merged)} entries" + (" (includes test_ne.vocab)" if use_full_vocab else " (custom only)")
        else:
            # Map empty dictionary to null-context placeholder so LSTMContextCoder never crashes.
            ctx_tensor, ctx = self.null_ctx_tensor, self.null_ctx
            sorted_entities = []
            dict_desc = "0 entries (null-context E={empty})"

        ctc_parts, nodict_parts, attn_parts, copy_parts = [], [], [], []
        for chunk in chunks:
            feat = chunk.unsqueeze(0).to(self.device)
            feat_len = torch.tensor([chunk.size(0)], dtype=torch.long, device=self.device)

            h_ctc, _ = self.model.ctc_greedy_search(
                feat, feat_len, decoding_chunk_size=-1, num_decoding_left_chunks=-1, simulate_streaming=False
            )
            h_nodict, _ = self.model.recognize(
                feat, feat_len, beam_size=self.beam_size, context=self.null_ctx, context_tensor=self.null_ctx_tensor
            )
            h_attn, _ = self.model.recognize(
                feat, feat_len, beam_size=self.beam_size, context=ctx, context_tensor=ctx_tensor
            )
            h_copy, _ = self.model.copy_recognize(
                feat,
                feat_len,
                beam_size=self.beam_size,
                context=ctx,
                context_tensor=ctx_tensor,
                copy_threshold=float(copy_threshold),
            )

            ctc_parts.append(decode_token_ids(h_ctc[0], self.id_to_char, self.eos_id))
            nodict_parts.append(decode_token_ids(h_nodict[0], self.id_to_char, self.eos_id))
            attn_parts.append(decode_token_ids(h_attn[0], self.id_to_char, self.eos_id))
            copy_parts.append(decode_token_ids(h_copy[0], self.id_to_char, self.eos_id))

        ctc_txt = "".join(ctc_parts)
        nodict_txt = "".join(nodict_parts)
        attn_txt = "".join(attn_parts)
        copy_txt = "".join(copy_parts)
        latency_ms = (time.monotonic() - t0) * 1000.0
        summary_html = render_highlight_html(copy_txt, sorted_entities, latency_ms, dict_desc)
        return copy_txt, attn_txt, nodict_txt, ctc_txt, summary_html


def preset_markdown(preset):
    return (
        f"**Selected Utterance:** `{preset['key']}`  \n"
        f"**Gold Transcript:** `{preset['gold']}`  \n"
        f"{preset['gloss']}"
    )


def build_ui(engine):
    """Build a clean, English-language Gradio 3.50.2 UI for live video and grading."""
    preset_by_label = {p["label"]: p for p in PRESETS}
    default_preset = PRESETS[2]  # W0284 Microchip Tech is the flagship interactive live demo case

    def on_select_preset(label):
        p = preset_by_label[label]
        wav = engine.preset_audio_path(p["wav_rel"])
        return wav, p["dict_text"], p["use_full_vocab"], p["gamma"], preset_markdown(p)

    with gr.Blocks(title="CopyNE Interactive Demo (ACL 2024)") as demo:
        gr.Markdown(
            "## CopyNE: Better Contextual ASR by Copying Named Entities (ACL 2024)\n"
            f"Checkpoint `{engine.ckpt_name}` (12-layer Conformer `CopyNE†`, CUDA GPU, `beam={engine.beam_size}`, `seed={engine.seed}`). "
            "Compares **CTC Greedy**, **Attention (no dict)**, **Attention (+dict, r_u only)**, and **CopyNE (copy_attention)** side by side."
        )
        with gr.Row():
            with gr.Column(scale=1):
                preset_radio = gr.Radio(
                    choices=[p["label"] for p in PRESETS],
                    value=default_preset["label"],
                    label="Curated AISHELL-1 Demo Presets",
                )
                audio_input = gr.Audio(
                    type="filepath",
                    value=engine.preset_audio_path(default_preset["wav_rel"]),
                    label="Input Audio (Upload, Microphone, or Preset)",
                )
                dict_input = gr.Textbox(
                    lines=3,
                    value=default_preset["dict_text"],
                    label="Contextual NE Dictionary (comma or newline separated)",
                    placeholder="Enter named entities, e.g. 微芯片科技公司, 邓郁松",
                )
                use_full_vocab = gr.Checkbox(
                    value=default_preset["use_full_vocab"],
                    label=f"Include full AISHELL-1 test_ne.vocab ({len(engine.full_vocab_entries)} NEs)",
                )
                gamma_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    step=0.01,
                    value=default_preset["gamma"],
                    label="Copy Confidence Threshold (γ) — paper default 0.90",
                )
                run_btn = gr.Button("Transcribe (All 4 Modes)", variant="primary")

            with gr.Column(scale=1):
                preset_info = gr.Markdown(preset_markdown(default_preset))
                highlight_html = gr.HTML(
                    "<div style='border:1px dashed #cbd5e1;border-radius:8px;padding:12px;background:#f8fafc;color:#334155;'>"
                    "Click <span style='font-weight:700;color:#0f172a;'>Transcribe (All 4 Modes)</span> to run inference on GPU.</div>"
                )
                copy_out = gr.Textbox(label="CopyNE (copy_attention — Proposed)", interactive=False)
                attn_out = gr.Textbox(label="Attention (+dict, soft r_u only)", interactive=False)
                nodict_out = gr.Textbox(label="Attention (no dict, E={empty})", interactive=False)
                ctc_out = gr.Textbox(label="CTC Greedy (acoustic baseline)", interactive=False)

        preset_radio.change(
            on_select_preset,
            inputs=[preset_radio],
            outputs=[audio_input, dict_input, use_full_vocab, gamma_slider, preset_info],
        )
        run_btn.click(
            engine.transcribe_all,
            inputs=[audio_input, dict_input, use_full_vocab, gamma_slider],
            outputs=[copy_out, attn_out, nodict_out, ctc_out, highlight_html],
        )
    return demo


def run_self_test(engine):
    """Run automated GPU checks over all 4 presets, empty dict, live dict edit, and gamma tuning."""
    print(f"Loaded {engine.ckpt_name} on {torch.cuda.get_device_name(0)}; vocab={len(engine.symbol_vocab)}, full_ne={len(engine.full_vocab_entries)}")

    # 1. Check all 4 presets
    results = {}
    for p in PRESETS:
        wav = engine.preset_audio_path(p["wav_rel"])
        assert wav, f"Missing preset audio: {p['wav_rel']}"
        copy_txt, attn_txt, nodict_txt, ctc_txt, _ = engine.transcribe_all(
            wav, p["dict_text"], p["use_full_vocab"], p["gamma"]
        )
        results[p["key"]] = (copy_txt, attn_txt, nodict_txt, ctc_txt)
        print(f"[{p['key']}] copy={copy_txt} | attn={attn_txt} | nodict={nodict_txt} | ctc={ctc_txt}")

    assert "邓郁松" in results["BAC009S0764W0179"][0], "W0179 CopyNE should copy 邓郁松"
    assert "邓玉松" in results["BAC009S0764W0179"][1], "W0179 Attn(+dict) expected homophone 邓玉松"
    assert "拓朗" in results["BAC009S0764W0281"][0], "W0281 CopyNE should copy 拓朗"
    assert "拓览" in results["BAC009S0764W0281"][1], "W0281 Attn(+dict) expected partial 拓览"
    assert "微芯片科技公司" in results["BAC009S0764W0284"][0], "W0284 CopyNE should copy 微芯片科技公司"

    # 2. Live dictionary edit: removing entity from W0284 reverts to WeChat prior
    w284 = engine.preset_audio_path(PRESETS[2]["wav_rel"])
    copy_removed, *_ = engine.transcribe_all(w284, "", False, 0.90)
    print(f"[W0284 empty dict] copy={copy_removed}")
    assert "微信片科技公司" in copy_removed, f"Expected fallback to 微信片科技公司, got: {copy_removed}"

    # 3. False-alarm preset W0220: triggers 建设银行 at 0.90 and suppresses cleanly at 0.99
    w220 = engine.preset_audio_path(PRESETS[3]["wav_rel"])
    txt_99, *_ = engine.transcribe_all(w220, "建设银行", False, 0.99)
    print(f"[BAC009S0765W0220 @gamma=0.99] copy={txt_99}")
    assert "建设银行" in results["BAC009S0765W0220"][0], "W0220 @0.90 expected false-alarm 建设银行"
    assert "建设行为" in txt_99 and "建设银行" not in txt_99, f"W0220 @0.99 expected exact 建设行为, got: {txt_99}"
    print("SELF-TEST PASSED: all 4 presets, empty-dict guard, live removal, and gamma suppression verified.")


def main():
    ap = argparse.ArgumentParser(description="Interactive 4-mode Gradio demo for CopyNE.")
    ap.add_argument("--repo", required=True, help="Path to cloned upstream CopyNE repository")
    ap.add_argument("--model-dir", required=True, help="Directory containing avg.model or best.model")
    ap.add_argument("--config", default="conf/copyne-conformer.yaml")
    ap.add_argument("--char-dict", default="data_to_upload/multi_char.vocab")
    ap.add_argument("--cmvn", default="data_to_upload/aishell1_global_cmvn_mel80")
    ap.add_argument("--default-ne-dict", default="data_to_upload/aishell_vocab/test_ne.vocab")
    ap.add_argument("--beam-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="Create a public Gradio share link (useful on Colab)")
    ap.add_argument("--self-test", action="store_true", help="Verify all 4 presets and interactive behaviors, then exit")
    args = ap.parse_args()

    engine = CopyNEDemoEngine(
        repo=args.repo,
        model_dir=args.model_dir,
        config_rel=args.config,
        char_dict_rel=args.char_dict,
        cmvn_rel=args.cmvn,
        ne_dict_rel=args.default_ne_dict,
        beam_size=args.beam_size,
        seed=args.seed,
    )
    if args.self_test:
        run_self_test(engine)
        return

    demo = build_ui(engine)
    demo.queue(concurrency_count=1).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
