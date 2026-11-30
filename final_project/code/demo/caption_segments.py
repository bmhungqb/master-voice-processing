#!/usr/bin/env python3
"""Find the time span and box of every burned-in caption in demo.mp4 (the dark #caption box at the bottom of the page).

A pixel belongs to the caption box when it is dark and bluish (box colour rgba(15,23,42,.88)). Per frame we take the box
bounding box and a coarse mask of the white text inside it; a new segment starts when the box appears/disappears or the text
mask changes. Output: JSON list of {start, end, box: [x0, y0, x1, y1]} (seconds, pixels in the 1600x1000 frame).

  python caption_segments.py demo.mp4 segments.json
"""
import json, subprocess, sys
import numpy as np

W, H, FPS = 1600, 1000, 10
Y0 = 780  # captions sit at the bottom: only look below this row


def frames(path):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-vf", f"fps={FPS},crop={W}:{H - Y0}:0:{Y0}", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = W * (H - Y0) * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n: break
        yield np.frombuffer(b, np.uint8).reshape(H - Y0, W, 3).astype(np.int16)


def sig(f):
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    box = (r < 70) & (g < 75) & (b < 105) & (b - r >= 12)   # navy box only (excludes blue badges #0969da)
    rows = np.where(box.sum(1) > 150)[0]; cols = np.where(box.sum(0) > 20)[0]
    if len(rows) < 20 or len(cols) < 100: return None
    y0, y1, x0, x1 = rows[0], rows[-1], cols[0], cols[-1]
    txt = (f[y0:y1 + 1, x0:x1 + 1].min(-1) > 170)
    return (int(x0), int(y0 + Y0), int(x1), int(y1 + Y0)), txt


def same(a, b):
    if a is None or b is None: return a is b
    (ba, ta), (bb, tb) = a, b
    if max(abs(i - j) for i, j in zip(ba, bb)) > 4: return False
    h, w = min(ta.shape[0], tb.shape[0]), min(ta.shape[1], tb.shape[1])
    return np.logical_xor(ta[:h, :w], tb[:h, :w]).sum() < 0.02 * max(ta.sum(), tb.sum(), 1)


def strict(f, box):
    """white text pixels inside the box (stricter than sig: ignores what shows through the 88%-opaque box while scrolling)."""
    x0, y0, x1, y1 = box
    return f[y0 - Y0 + 6:y1 - Y0 - 5, x0 + 10:x1 - 9].min(-1) > 225


def main(path, out):
    segs, cur, start, masks = [], None, 0.0, []
    for i, f in enumerate(frames(path)):
        s = sig(f); t = i / FPS
        if not same(s, cur):
            if cur is not None: segs.append(dict(start=round(start, 2), end=round(t, 2), box=list(cur[0]))); masks.append(m)
            cur, start = s, t
            m = strict(f, cur[0]) if cur is not None else None
    if cur is not None: segs.append(dict(start=round(start, 2), end=round(i / FPS, 2), box=list(cur[0]))); masks.append(m)
    keep = [k for k, s in enumerate(segs) if s["end"] - s["start"] >= 0.25]   # drop transition flickers
    segs, masks = [segs[k] for k in keep], [masks[k] for k in keep]
    merged, mm = [], []
    for s, m in zip(segs, masks):   # same caption split by a scroll behind it: same box size, (almost) the same text
        if merged and max(abs(i - j) for i, j in zip(s["box"], merged[-1]["box"])) <= 4 and s["start"] - merged[-1]["end"] <= 0.5:
            a, b = mm[-1], m; h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
            if np.logical_xor(a[:h, :w], b[:h, :w]).sum() < 0.15 * max(a.sum(), b.sum(), 1):
                merged[-1]["end"] = s["end"]; continue
        merged.append(dict(s)); mm.append(m)
    segs = merged
    json.dump(segs, open(out, "w"), indent=1); print(len(segs), "segments")
    for k, s in enumerate(segs): print(k, s)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
