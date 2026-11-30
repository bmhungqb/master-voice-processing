#!/usr/bin/env python3
"""Record a demo video of demo_all.py with Playwright (headless Chromium), then mux the played audio clips into it.

Headless Chromium records video without sound, so every time the script presses "play" it logs (time, audio file); ffmpeg
then places each clip at that time (adelay + amix) and encodes demo.mp4 (H.264 + AAC).

  python record_demo.py --url http://127.0.0.1:7860 --demo /work/demo --out /work/demo/video
"""
import argparse, json, subprocess, time
from pathlib import Path

CAPTIONS = {
    "intro": "Contextual biasing for ASR: CopyNE vs CTC-WS vs CTC-WS+VR (ours). Same page, three methods, real inference on GPU.",
    "listen_en": "English input (LibriSpeech test-clean). CTC-WS and CTC-WS+VR receive exactly this audio and the same 5,250-word context list.",
    "listen_zh": "Mandarin input (AISHELL-1 test) for CopyNE, with its entity dictionary.",
    "run": "Run all three methods…",
    "res_en": "English: greedy CTC → CTC-WS (NeMo) → CTC-WS+VR (ours). Green = correct rare word, red = error.",
    "table": "Inside CTC-WS+VR: every spotter candidate gets a verifier probability; overlaps are resolved by that probability.",
    "res_zh": "Mandarin: CTC greedy → attention (+dict) → CopyNE (copies whole entities from the dictionary).",
    "outro": "CTC-WS+VR keeps the rare-word gains of CTC-WS while rejecting its false alarms (test-clean WER 4.22% → 1.94%).",
}


class Rec:
    def __init__(self, page, t0):
        self.page, self.t0, self.audio = page, t0, []

    def now(self): return time.monotonic() - self.t0

    def caption(self, text, hold=0.0):
        self.page.evaluate("""t => {let c=document.getElementById('caption');
            if(!c){c=document.createElement('div');c.id='caption';document.body.appendChild(c);} c.textContent=t; c.style.display=t?'block':'none';}""", text)
        if hold: time.sleep(hold)

    def scroll_to(self, sel, hold=0.0, block="start"):
        self.page.evaluate("([s,b]) => document.querySelector(s).scrollIntoView({behavior:'smooth', block:b})", [sel, block])
        time.sleep(0.9 + hold)

    def play(self, elem_id, path, dur):
        """press the play button of a gr.Audio and log the clip for the audio track."""
        box = self.page.locator(f"#{elem_id}")
        btn = box.locator("button[aria-label='Play'], button.play-pause-button, button[title='Play']").first
        try:
            btn.click(timeout=5000)
        except Exception as e:
            print("[warn] play button not found:", e)
        self.audio.append(dict(t=round(self.now(), 3), path=path, dur=dur)); time.sleep(dur + 0.8)


def duration(p):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p], capture_output=True, text=True).stdout)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--url", default="http://127.0.0.1:7860"); ap.add_argument("--demo", default="/work/demo")
    ap.add_argument("--out", default="/work/demo/video"); ap.add_argument("--cases", type=int, nargs="*", default=None)
    ap.add_argument("--width", type=int, default=1600); ap.add_argument("--height", type=int, default=1000)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    presets = json.load(open(Path(a.demo) / "presets.json", encoding="utf8")); cases = a.cases or list(range(len(presets)))
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        br = pw.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        # warm-up (not recorded): first inference pays CUDA / kernel initialisation
        pg = br.new_page(); pg.goto(a.url); pg.wait_for_selector("#runbtn"); pg.click("#runbtn")
        pg.wait_for_function("document.querySelectorAll('.card .met').length >= 6", timeout=300000); pg.close()
        size = dict(width=a.width, height=a.height)
        ctx = br.new_context(viewport=size, record_video_dir=str(out), record_video_size=size)
        page = ctx.new_page(); r = Rec(page, time.monotonic())
        page.goto(a.url); page.wait_for_selector("#runbtn"); time.sleep(1.0)
        r.caption(CAPTIONS["intro"], 4.0)
        for k in cases:
            p = presets[k]
            r.scroll_to("body", 0.2); r.caption(f"Case {k + 1}: {p['label']}", 0.5)
            page.get_by_label(p["label"]).check(); time.sleep(2.5)  # loads both audios, references, list, dictionary
            r.caption(f"Case {k + 1}: {p['label']} — {p['note_plain']}", 4.5)
            r.scroll_to("#en_audio", 0.3, "center"); r.caption(CAPTIONS["listen_en"] + f"  REF: “{p['en']['ref']}”")
            r.play("en_audio", p["en"]["audio"], duration(p["en"]["audio"]))
            r.scroll_to("#zh_audio", 0.3, "center"); r.caption(CAPTIONS["listen_zh"] + f"  REF: {p['zh']['gold']}")
            r.play("zh_audio", p["zh"]["audio"], duration(p["zh"]["audio"]))
            prev = page.inner_text("#zh_results") + page.inner_text("#en_results")   # results carry run times, so they always change
            r.scroll_to("#runbtn", 0.2, "center"); r.caption(CAPTIONS["run"]); page.click("#runbtn")
            page.wait_for_function("""s => document.querySelectorAll('.card .met').length >= 6 &&
                (document.querySelector('#zh_results').innerText + document.querySelector('#en_results').innerText) !== s""",
                                   arg=prev, timeout=300000); time.sleep(0.6)
            r.scroll_to("#en_results", 0.2); r.caption(p.get("say_en", CAPTIONS["res_en"]), 7.0)
            r.scroll_to("#vr_table", 0.2, "center"); r.caption(CAPTIONS["table"], 6.0)
            r.scroll_to("#zh_results", 0.2); r.caption(p.get("say_zh", CAPTIONS["res_zh"]), 7.0)
        r.scroll_to("body", 0.2); r.caption(CAPTIONS["outro"], 5.0); r.caption("")
        time.sleep(0.5); vid = page.video.path(); ctx.close(); br.close()
    json.dump(r.audio, open(out / "audio_events.json", "w"), indent=1)
    # mux: each clip delayed to its play time, mixed, encoded with the video
    cmd = ["ffmpeg", "-y", "-i", str(vid)]; f = []
    for i, ev in enumerate(r.audio):
        cmd += ["-i", ev["path"]]; ms = int(ev["t"] * 1000)
        f.append(f"[{i + 1}:a]aresample=48000,aformat=channel_layouts=mono,adelay={ms}:all=1[a{i}]")
    f.append("".join(f"[a{i}]" for i in range(len(r.audio))) + f"amix=inputs={len(r.audio)}:normalize=0:duration=longest,apad[aout]")
    cmd += ["-filter_complex", ";".join(f), "-map", "0:v", "-map", "[aout]", "-shortest", "-c:v", "libx264", "-preset", "medium",
            "-crf", "20", "-pix_fmt", "yuv420p", "-r", "25", "-c:a", "aac", "-b:a", "160k", str(out / "demo.mp4")]
    subprocess.run(cmd, check=True, capture_output=True); print("wrote", out / "demo.mp4", "from", vid)


if __name__ == "__main__":
    main()
