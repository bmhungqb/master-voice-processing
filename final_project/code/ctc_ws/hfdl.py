"""Download LibriSpeech train-clean-100 from the HF parquet mirror and write it in the original LibriSpeech folder layout.

  python hfdl.py [WORK]        # writes WORK/LibriSpeech/train-clean-100 (default WORK = work)
"""
import os, sys, json, urllib.request, collections
import pyarrow.parquet as pq
WORK = sys.argv[1] if len(sys.argv) > 1 else "work"
base = "https://huggingface.co/datasets/openslr/librispeech_asr"
api = json.load(urllib.request.urlopen("https://huggingface.co/api/datasets/openslr/librispeech_asr/tree/main/all/train.clean.100"))
files = sorted(x["path"] for x in api if x["path"].endswith(".parquet")); print(len(files), "shards", flush=True)
root = f"{WORK}/LibriSpeech/train-clean-100"; trans = collections.defaultdict(list)
for f in files:
    p = f"{WORK}/_shard.parquet"; urllib.request.urlretrieve(f"{base}/resolve/main/{f}", p)
    t = pq.read_table(p).to_pylist()
    for r in t:
        spk, ch = str(r["speaker_id"]), str(r["chapter_id"]); d = f"{root}/{spk}/{ch}"; os.makedirs(d, exist_ok=True)
        open(f"{d}/{r['id']}.flac", "wb").write(r["audio"]["bytes"]); trans[(spk, ch)].append((r["id"], r["text"]))
    print("done", f, len(t), flush=True)
for (spk, ch), v in trans.items():
    with open(f"{root}/{spk}/{ch}/{spk}-{ch}.trans.txt", "w") as fh:
        for i, t in sorted(v): fh.write(f"{i} {t}\n")
print("HF_DONE", sum(len(v) for v in trans.values()))
