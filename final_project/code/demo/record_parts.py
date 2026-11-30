#!/usr/bin/env python3
"""Record two demo videos of demo_all.py with Vietnamese captions: one for CopyNE, one for CTC-WS / CTC-WS+VR.

Each video shows only its own half of the page (the other half is hidden with CSS), replaces the page title with a
Vietnamese one, and includes live interactions (CopyNE: delete an entity, raise gamma). Captions are an overlay div in the
page; audio of every played clip is muxed in afterwards (headless Chromium records no sound), as in record_demo.py.

  python record_parts.py --part copyne --out /work/demo/video_vi
  python record_parts.py --part ctcws  --out /work/demo/video_vi
"""
import argparse, json, subprocess, time
from pathlib import Path

from record_demo import Rec, duration

LEGEND = ("<span class='legend'>Chú thích: <span class='ok'>từ hiếm / thực thể đúng</span> · <span class='bad'>đầu ra sai</span> · "
          "<span class='del'>phần bị thiếu so với câu đúng</span></span>")

PARTS = {
    "copyne": dict(
        hide="#en_col, #en_head, #en_results, #vr_table",
        title="CopyNE (ACL 2024): ASR có ngữ cảnh bằng cách chép nguyên thực thể",
        sub="Mô hình CopyNE đã phát hành (Conformer, AISHELL-1 tiếng Trung), chạy suy luận thật trên GPU.",
        button="▶  Chạy CopyNE (3 cách giải mã)",
        intro=["CopyNE (ACL 2024): nhận dạng tiếng nói có ngữ cảnh bằng cách chép nguyên cả thực thể (tên riêng) từ từ điển.",
               "So sánh 3 cách giải mã của cùng một mô hình: CTC greedy (không ngữ cảnh) → attention + từ điển (ngữ cảnh mềm) → CopyNE (chép cả thực thể)."],
        cases=[
            dict(case=0, head="Ca 1 · Tên riêng đồng âm (邓郁松)",
                 listen="Nghe đầu vào. Câu đúng: 国务院发展研究中心市场经济研究所副所长邓郁松认为 · Từ điển: 邓郁松, 国务院发展研究中心市场经济研究所",
                 result="CTC và attention viết thành từ đồng âm 邓玉松 (chữ 郁 thành 玉); CopyNE chép đúng 邓郁松 từ từ điển.",
                 edits=[dict(say="Thử xoá 邓郁松 khỏi từ điển rồi chạy lại…", dict="国务院发展研究中心市场经济研究所",
                             result="Không còn 邓郁松 trong từ điển: CopyNE nghe sai thành 等育松. Chỉ cần sửa từ điển là đổi được kết quả, không phải huấn luyện lại.")]),
            dict(case=1, head="Ca 2 · Nhận nhầm: câu không có thực thể nào",
                 listen="Nghe đầu vào. Câu đúng: 是一种合理的基础设施投融资建设行为 (không có thực thể) · Từ điển: 建设银行",
                 result="Ở γ = 0,90 (mặc định của bài báo), CopyNE chép nhầm 建设银行 vào cụm 建设行为: một lần nhận nhầm (false alarm).",
                 edits=[dict(say="Tăng ngưỡng chép γ lên 0,99 rồi chạy lại…", gamma="0.99",
                             result="Với γ = 0,99, CopyNE không chép nữa và ra đúng 建设行为. Đổi lại, ngưỡng cao hơn dễ bỏ sót thực thể thật.")]),
            dict(case=2, head="Ca 3 · Từ điển lớn: 1.186 thực thể (拓朗)",
                 listen="Nghe đầu vào. Câu đúng: 合并拓朗之后将推出新的产品 · Từ điển: 拓朗 + toàn bộ 1.186 thực thể của test_ne.vocab",
                 result="Dù có 1.186 thực thể gây nhiễu, CTC viết 特朗, attention viết 拓览; CopyNE vẫn chép đúng 拓朗."),
        ],
        outro="Trên test-ne (2.244 câu): NE-CER giảm từ 6,47% (attention + từ điển) xuống 2,50% với CopyNE, nhưng số lần nhận nhầm tăng "
              "(48 → 131). Ngưỡng γ điều chỉnh sự đánh đổi này.",
    ),
    "ctcws": dict(
        hide="#zh_col, #zh_head, #zh_results",
        title="CTC-WS (NeMo, Interspeech 2024) và cải tiến CTC-WS+VR của nhóm",
        sub="NeMo FastConformer-CTC, LibriSpeech test-clean, danh sách ngữ cảnh 5.250 từ; chạy suy luận thật trên GPU.",
        button="▶  Chạy greedy CTC · CTC-WS · CTC-WS+VR",
        intro=["CTC-WS (NeMo, Interspeech 2024) dò các từ hiếm trong danh sách ngữ cảnh trên đầu ra CTC; CTC-WS+VR là cải tiến của nhóm.",
               "Danh sách: 5.250 từ (mọi từ hiếm của test-clean + 1.000 từ gây nhiễu). CTC-WS và CTC-WS+VR nhận cùng audio, cùng danh sách; "
               "chỉ khác bước quyết định."],
        cases=[
            dict(case=0, head="Ca 1 · Cứu tên hiếm: bergson",
                 listen="Nghe đầu vào. Câu đúng: “it is sixteen years since john bergson died”",
                 result="Greedy CTC viết “burkson”. CTC-WS và CTC-WS+VR đều khôi phục được tên hiếm “bergson” từ danh sách.",
                 table="Bên trong CTC-WS+VR: verifier chấm xác suất cho từng ứng viên; chỉ “bergson” (0,868) vượt ngưỡng τ = 0,03, các ứng viên sai bị loại."),
            dict(case=1, head="Ca 2 · Nhận nhầm: proof → proofs",
                 listen="Nghe đầu vào. Câu đúng: “the proof was in three long slips i had left them all together”",
                 result="Greedy đã đúng. CTC-WS mặc định đổi “proof” thành “proofs” (có trong danh sách): một lần nhận nhầm. CTC-WS+VR giữ đúng “proof”.",
                 table="Verifier chỉ cho “proofs” xác suất 0,008: bằng chứng CTC toàn phần (full-sum) và mô hình ngôn ngữ 4-gram đều không ủng hộ, nên bị loại."),
            dict(case=2, head="Ca 3 · Vừa sửa đúng vừa nhận nhầm trong một câu",
                 listen="Nghe đầu vào. Câu đúng: “socrates begins the timaeus with a summary of the republic”",
                 result="CTC-WS sửa đúng “timaeus” nhưng lại biến “republic” thành “republican”. CTC-WS+VR giữ phần sửa đúng và loại lần nhận nhầm.",
                 table="Ứng viên chồng lấn được chọn theo xác suất của verifier (NeMo chọn theo điểm spotter), nên “timaeus” được giữ, “republican” bị loại."),
        ],
        outro="Trên toàn bộ test-clean, từ CTC-WS sang CTC-WS+VR: WER 4,22% → 1,94%, B-WER 3,11% → 2,79%, số lần nhận nhầm 1.482 → 316.",
    ),
}


def set_title(page, P, head):
    page.evaluate("""([t, s, h, l]) => { const e = document.querySelector('#title');
        e.innerHTML = `<h2 style="margin:0 0 4px 0">${t}</h2><p style="margin:2px 0">${s}</p>
                       <h3 style="margin:10px 0 4px 0;color:#0969da">${h}</h3><p style="margin:2px 0">${l}</p>`; }""",
                  [P["title"], P["sub"], head, LEGEND])


def run_and_wait(page):
    prev = page.evaluate("() => document.querySelector('#zh_results').textContent + document.querySelector('#en_results').textContent")
    page.click("#runbtn")
    page.wait_for_function("""s => document.querySelectorAll('.card .met').length >= 6 &&
        (document.querySelector('#zh_results').textContent + document.querySelector('#en_results').textContent) !== s""",
                           arg=prev, timeout=300000)
    time.sleep(0.6)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", choices=list(PARTS), required=True)
    ap.add_argument("--url", default="http://127.0.0.1:7860"); ap.add_argument("--demo", default="/work/demo")
    ap.add_argument("--out", default="/work/demo/video_vi"); ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1000)
    a = ap.parse_args(); P = PARTS[a.part]; out = Path(a.out) / a.part; out.mkdir(parents=True, exist_ok=True)
    presets = json.load(open(Path(a.demo) / "presets.json", encoding="utf8"))
    side, audio_id, res_id = ("zh", "zh_audio", "#zh_results") if a.part == "copyne" else ("en", "en_audio", "#en_results")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        br = pw.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        pg = br.new_page(); pg.goto(a.url); pg.wait_for_selector("#runbtn"); run_and_wait(pg); pg.close()   # warm-up, not recorded
        size = dict(width=a.width, height=a.height)
        ctx = br.new_context(viewport=size, record_video_dir=str(out), record_video_size=size)
        page = ctx.new_page(); t0 = time.monotonic()   # the video starts with the page: audio offsets are measured from here
        page.goto(a.url); page.wait_for_selector("#runbtn")
        page.add_style_tag(content=P["hide"] + ", #case_radio, #case_note {display:none !important}")
        page.evaluate("t => { document.querySelector('#runbtn').textContent = t; }", P["button"])
        set_title(page, P, P["cases"][0]["head"]); time.sleep(1.0)
        r = Rec(page, t0)
        for line in P["intro"]: r.caption(line, 5.5)
        for c in P["cases"]:
            p = presets[c["case"]]
            r.scroll_to("body", 0.2)
            page.evaluate("v => { const i = [...document.querySelectorAll('#case_radio input')].find(x => x.value === v); i.click(); }", p["label"])
            time.sleep(2.5); set_title(page, P, c["head"]); r.caption(c["head"], 3.0)
            r.scroll_to(f"#{audio_id}", 0.3, "center"); r.caption(c["listen"])
            r.play(audio_id, p[side]["audio"], duration(p[side]["audio"]))
            r.scroll_to("#runbtn", 0.2, "center"); r.caption("Chạy suy luận…"); run_and_wait(page)
            r.scroll_to(res_id, 0.2, "center"); r.caption(c["result"], 7.0)
            if "table" in c: r.scroll_to("#vr_table", 0.2, "center"); r.caption(c["table"], 7.0)
            for e in c.get("edits", []):
                r.scroll_to("#zh_dict" if "dict" in e else "#zh_gamma", 0.2, "center"); r.caption(e["say"], 1.0)
                if "dict" in e: page.locator("#zh_dict textarea").fill(e["dict"])
                if "gamma" in e:
                    num = page.locator("#zh_gamma input[type=number]"); num.fill(e["gamma"]); num.press("Enter")
                time.sleep(2.0)
                r.scroll_to("#runbtn", 0.2, "center"); run_and_wait(page)
                r.scroll_to(res_id, 0.2, "center"); r.caption(e["result"], 7.5)
        r.scroll_to("body", 0.2); r.caption(P["outro"], 7.0); r.caption("")
        time.sleep(0.5); vid = page.video.path(); ctx.close(); br.close()
    json.dump(r.audio, open(out / "audio_events.json", "w"), indent=1)
    cmd = ["ffmpeg", "-y", "-i", str(vid)]; f = []
    for i, ev in enumerate(r.audio):
        cmd += ["-i", ev["path"]]
        f.append(f"[{i + 1}:a]aresample=48000,aformat=channel_layouts=mono,adelay={int(ev['t'] * 1000)}:all=1[a{i}]")
    f.append("".join(f"[a{i}]" for i in range(len(r.audio))) + f"amix=inputs={len(r.audio)}:normalize=0:duration=longest,apad[aout]")
    name = out / f"{a.part}_vi.mp4"
    cmd += ["-filter_complex", ";".join(f), "-map", "0:v", "-map", "[aout]", "-shortest", "-c:v", "libx264", "-preset", "medium",
            "-crf", "20", "-pix_fmt", "yuv420p", "-r", "25", "-c:a", "aac", "-b:a", "160k", str(name)]
    subprocess.run(cmd, check=True, capture_output=True); print("wrote", name)


if __name__ == "__main__":
    main()
