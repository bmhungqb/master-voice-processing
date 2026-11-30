#!/usr/bin/env python3
"""Replace the burned-in English captions of demo.mp4 with Vietnamese ones, without re-recording.

1. caption_segments.py finds when each caption box is on screen (segments.json).
2. Segments whose boxes differ by only 1-2 px are the same caption (rendering jitter) and are merged; the result must match
   the caption order of record_demo.py: intro, 4 cases x 8 captions, outro (34 captions).
3. Each Vietnamese caption is drawn as a PNG in the same style (navy rounded box, white text), at least as large as the
   English box it covers, and overlaid during that segment. Audio is copied unchanged.

  python caption_segments.py demo.mp4 segments.json
  python vi_captions.py demo.mp4 segments.json presets.json demo_vi.mp4
"""
import json, subprocess, sys, tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

LATIN = "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Regular.ttf"
CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
SIZE, MAXW, BG = 23, 1040, (30, 37, 55, 255)   # opaque, close to rgba(15,23,42,.88) seen on the white page

LABEL = ["1 · Cứu tên hiếm (bergson / 邓郁松)",
         "2 · Nhận nhầm (proof → proofs / 建设行为 → 建设银行)",
         "3 · Vừa sửa đúng vừa nhận nhầm trong một câu (timaeus / 拓朗, danh sách lớn)",
         "4 · Một file audio cho cả ba phương pháp (đoạn bergson)"]
NOTE = ["danh sách ngữ cảnh cứu một tên hiếm mà ASR thường nghe nhầm.",
        "biasing chèn vào một từ trong danh sách mà người nói không hề nói.",
        "một câu vừa được sửa đúng từ hiếm vừa bị nhận nhầm; danh sách lớn ở cả hai phía.",
        "đúng cùng một file audio được đưa vào CopyNE, CTC-WS và CTC-WS+VR."]
SAY_EN = ["Greedy CTC viết “burkson”. Cả CTC-WS và CTC-WS+VR đều khôi phục tên hiếm “bergson” từ danh sách.",
          "Greedy đã đúng. CTC-WS đổi “proof” thành từ trong danh sách “proofs” (nhận nhầm); CTC-WS+VR loại bỏ nó.",
          "CTC-WS sửa đúng “timaeus” nhưng biến “republic” thành “republican”. CTC-WS+VR giữ phần sửa đúng và loại lần nhận nhầm.",
          "Cùng file, mô hình tiếng Anh: greedy CTC viết “burkson”; CTC-WS và CTC-WS+VR đều ra “bergson”."]
SAY_ZH = ["CTC và attention viết thành từ đồng âm 邓玉松; CopyNE chép đúng thực thể 邓郁松 từ từ điển.",
          "Câu này không có thực thể nào, nhưng CopyNE (γ=0,90) vẫn chép 建设银行: cùng kiểu lỗi nhận nhầm, và không có verifier.",
          "Với đủ 1.186 thực thể trong từ điển, CTC viết 特朗, attention viết 拓览; CopyNE chép đúng 拓朗.",
          "Cùng file đó vào CopyNE (mô hình chỉ cho tiếng Trung): tiếng Anh thành chuỗi chữ vô nghĩa, không chép gì ở γ=0,90."]
INTRO = "Contextual biasing cho ASR: CopyNE, CTC-WS và CTC-WS+VR (của nhóm). Một trang, ba phương pháp, suy luận thật trên GPU."
RUN = "Chạy cả ba phương pháp…"
TABLE = "Bên trong CTC-WS+VR: verifier chấm xác suất cho từng ứng viên của spotter; các ứng viên chồng lấn được chọn theo xác suất đó."
OUTRO = "CTC-WS+VR giữ được lợi ích từ hiếm của CTC-WS nhưng loại bỏ các lần nhận nhầm (WER test-clean 4,22% → 1,94%)."


def captions(presets):
    out = [INTRO]
    for k, p in enumerate(presets):
        en, zh = p["en"], p["zh"]
        listen_zh = (f"Đầu vào tiếng Trung (AISHELL-1 test) cho CopyNE, kèm từ điển thực thể.  Câu đúng: {zh['gold']}" if zh["gold"] else
                     f"Cùng file audio đó đưa vào CopyNE (mô hình chỉ cho tiếng Trung), từ điển: {zh['dict'].replace(chr(10), ' / ')}.")
        out += [f"Ca {k + 1}: {LABEL[k]}", f"Ca {k + 1}: {LABEL[k]} — {NOTE[k]}",
                f"Đầu vào tiếng Anh (LibriSpeech test-clean). CTC-WS và CTC-WS+VR nhận đúng audio này và cùng danh sách ngữ cảnh "
                f"5.250 từ.  Câu đúng: “{en['ref']}”", listen_zh, RUN, SAY_EN[k], TABLE, SAY_ZH[k]]
    return out + [OUTRO]


def merge_jitter(segs):
    out = []
    for s in segs:
        if out:
            d = max(abs(a - b) for a, b in zip(s["box"], out[-1]["box"]))
            if 0 < d <= 2 and s["start"] - out[-1]["end"] <= 0.5:
                out[-1]["end"] = s["end"]; out[-1]["box"] = [min(out[-1]["box"][0], s["box"][0]), min(out[-1]["box"][1], s["box"][1]),
                                                             max(out[-1]["box"][2], s["box"][2]), max(out[-1]["box"][3], s["box"][3])]
                continue
        out.append(dict(s))
    return out


class Font:
    """Roboto for Latin/Vietnamese, Noto Sans CJK for Chinese characters."""
    def __init__(self, size):
        self.lat, self.cjk = ImageFont.truetype(LATIN, size), ImageFont.truetype(CJK, size)

    def pick(self, ch):
        o = ord(ch)
        return self.cjk if (0x2E80 <= o <= 0x9FFF or 0x3000 <= o <= 0x303F or 0xFF00 <= o <= 0xFFEF) else self.lat

    def runs(self, text):
        r = []
        for ch in text:
            f = self.pick(ch)
            if r and r[-1][0] is f: r[-1][1] += ch
            else: r.append([f, ch])
        return r

    def width(self, text):
        return sum(f.getlength(t) for f, t in self.runs(text))

    def draw(self, d, x, y, text, fill):
        for f, t in self.runs(text):
            d.text((x, y), t, font=f, fill=fill); x += f.getlength(t)


def wrap(font, text, maxw):
    lines, cur = [], ""
    for tok in text.split(" "):
        cand = (cur + " " + tok) if cur else tok
        if font.width(cand) <= maxw or not cur: cur = cand
        else: lines.append(cur); cur = tok
    return lines + [cur]


def render(text, old_box, path, font):
    lines = wrap(font, text, MAXW - 40); lh = int(SIZE * 1.38)
    tw = max(font.width(l) for l in lines)
    ow, oh = old_box[2] - old_box[0] + 1, old_box[3] - old_box[1] + 1
    w, h = int(max(tw + 44, ow + 8)), int(max(len(lines) * lh + 22, oh + 8))
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=11, fill=BG)
    y = (h - len(lines) * lh) // 2 + 2
    for l in lines:
        font.draw(d, (w - font.width(l)) / 2, y, l, (255, 255, 255, 255)); y += lh
    img.save(path)
    cx, bottom = (old_box[0] + old_box[2]) / 2, old_box[3] + 4   # same centre, covers the old box's bottom edge
    return int(round(cx - w / 2)), int(bottom - h + 1)


def main(video, seg_json, presets_json, out):
    segs = merge_jitter(json.load(open(seg_json)))
    caps = captions(json.load(open(presets_json, encoding="utf8")))
    assert len(segs) == len(caps), f"{len(segs)} caption segments in the video, {len(caps)} expected"
    tmp = Path(tempfile.mkdtemp()); font = Font(SIZE); cmd = ["ffmpeg", "-y", "-i", video]; filt = []; last = "0:v"
    for i, (s, c) in enumerate(zip(segs, caps)):
        png = tmp / f"cap{i:02d}.png"; x, y = render(c, s["box"], png, font); cmd += ["-i", str(png)]
        t0, t1 = max(0.0, s["start"] - 0.1), s["end"] + 0.1   # 10 fps detection: pad so no English frame slips through
        filt.append(f"[{last}][{i + 1}:v]overlay={x}:{y}:enable='between(t,{t0:.2f},{t1:.2f})'[v{i}]"); last = f"v{i}"
        print(f"{s['start']:6.1f}-{s['end']:6.1f}s  {c}")
    cmd += ["-filter_complex", ";".join(filt), "-map", f"[{last}]", "-map", "0:a", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-pix_fmt", "yuv420p", "-c:a", "copy", out]
    subprocess.run(cmd, check=True, capture_output=True); print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:5])
