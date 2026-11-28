"""Run the OFFICIAL NeMo CTC-WS script (scripts/asr_context_biasing/eval_greedy_decoding_with_context_biasing.py)
on the NeMo tutorial data (10 NVIDIA GTC talks, 20 context-biasing words), with and without biasing,
then a one-factor-at-a-time sweep of the CTC-WS hyper-parameters. No model code is written here: this file only
downloads data, calls the official script and collects its log lines into summary.csv.

  python run_demo.py --work work --out results            # demo + sweep
  python run_demo.py --work work --out results --no-sweep # demo only
"""
import argparse, csv, json, re, subprocess, sys, tarfile, urllib.request
from pathlib import Path

DATA_URL = "https://asr-tutorial-data.s3.eu-north-1.amazonaws.com/context_biasing_data.gz"
MODEL = "stt_en_fastconformer_ctc_large"
CB_WORDS = ["gpu", "nvidia", "nvidia's", "nvlink", "omniverse", "cunumeric", "numpy", "dgx", "dgxs", "dlss",
            "cpu", "tsmc", "culitho", "xlabs", "tensorrt", "tensorflow", "pytorch", "aws", "chatgpt", "pcie"]
DEFAULT = dict(beam_threshold=7.0, context_score=3.0, ctc_ali_token_weight=0.5)  # defaults used in the NeMo tutorial
SWEEP = dict(context_score=[1.0, 2.0, 4.0, 5.0], beam_threshold=[4.0, 5.0, 6.0, 8.0], ctc_ali_token_weight=[0.1, 0.3, 0.7, 1.0])


def prepare(work: Path):
    data = work / "context_biasing_data"
    if not data.exists():
        tgz = work / "context_biasing_data.gz"
        print("[download]", DATA_URL, flush=True)
        urllib.request.urlretrieve(DATA_URL, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(work)
    cb = data / "context_biasing_list.txt"
    cb.write_text("".join(f"{w}_{w}\n" for w in CB_WORDS), encoding="utf8")  # WORD_SPELLING per line
    # manifest paths are relative to the tutorial's working dir; rewrite them as absolute paths
    man = work / "gtc_manifest_abs.json"
    with open(data / "gtc_data_subset_10f.json", encoding="utf8") as fi, open(man, "w", encoding="utf8") as fo:
        for line in fi:
            d = json.loads(line)
            if not Path(d["audio_filepath"]).is_absolute():
                d["audio_filepath"] = str((work / d["audio_filepath"]).resolve())
            assert Path(d["audio_filepath"]).exists(), d["audio_filepath"]
            fo.write(json.dumps(d) + "\n")
    return man, cb


def run_one(name, py, script, manifest, cb, out, apply_cb, p):
    folder = out / name; folder.mkdir(parents=True, exist_ok=True)
    cmd = [py, str(script), f"nemo_model_file={MODEL}", f"input_manifest={manifest}", f"preds_output_folder={folder}",
           "decoder_type=ctc", "acoustic_batch_size=64", f"apply_context_biasing={str(apply_cb).lower()}",
           f"context_file={cb}", f"beam_threshold=[{p['beam_threshold']}]", f"context_score=[{p['context_score']}]",
           f"ctc_ali_token_weight=[{p['ctc_ali_token_weight']}]"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    log = r.stdout + r.stderr
    (folder / "run.log").write_text(log, encoding="utf8")
    m1 = re.search(r"Greedy WER/CER = ([\d.]+)%/([\d.]+)%", log)
    m2 = re.search(r"Precision/Recall/Fscore = ([\d.]+)/([\d.]+)/([\d.]+)", log)
    if not (m1 and m2):
        raise RuntimeError(f"{name}: cannot find metrics, see {folder/'run.log'}\n{log[-1500:]}")
    row = dict(name=name, context_biasing=apply_cb, **p, WER=float(m1[1]), CER=float(m1[2]),
               precision=float(m2[1]), recall=float(m2[2]), f1=float(m2[3]))
    print(row, flush=True)
    preds = next(folder.glob("preds_out_manifest*.json"))
    return row, preds


def qualitative(base_preds, cb_preds, path, k=6):
    rd = lambda p: [json.loads(l) for l in open(p, encoding="utf8")]
    b, c = rd(base_preds), rd(cb_preds)
    lines = ["# Qualitative examples (utterances where biasing changes the output)\n"]
    shown = 0
    for i, (x, y) in enumerate(zip(b, c)):
        if x["pred_text"] != y["pred_text"] and shown < k:
            lines += [f"## utterance {i}", f"- REF : {x['text']}", f"- BASE: {x['pred_text']}", f"- CTC-WS: {y['pred_text']}", ""]
            shown += 1
    Path(path).write_text("\n".join(lines), encoding="utf8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work"); ap.add_argument("--out", default="results")
    ap.add_argument("--no-sweep", action="store_true")
    a = ap.parse_args()
    work, out = Path(a.work).resolve(), Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    py = str(work / "venv" / "bin" / "python")
    script = work / "NeMo" / "scripts" / "asr_context_biasing" / "eval_greedy_decoding_with_context_biasing.py"
    manifest, cb = prepare(work)
    rows = []
    r0, p0 = run_one("baseline_no_biasing", py, script, manifest, cb, out, False, DEFAULT); rows.append(r0)
    r1, p1 = run_one("ctcws_default", py, script, manifest, cb, out, True, DEFAULT); rows.append(r1)
    qualitative(p0, p1, out / "qualitative.md")
    if not a.no_sweep:
        for key, vals in SWEEP.items():
            for v in vals:
                rows.append(run_one(f"sweep_{key}_{v}", py, script, manifest, cb, out, True, {**DEFAULT, key: v})[0])
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    info = subprocess.run([py, "-c", "import nemo,torch;print('nemo',nemo.__version__,'torch',torch.__version__,torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"],
                          capture_output=True, text=True).stdout
    commit = (work / "NeMo.commit").read_text().strip() if (work / "NeMo.commit").exists() else "?"
    (out / "env.txt").write_text(f"{info}NeMo commit {commit}\nmodel {MODEL}\ndata {DATA_URL}\n")
    print("[done]", out / "summary.csv")


if __name__ == "__main__":
    main()
