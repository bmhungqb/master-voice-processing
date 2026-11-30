#!/usr/bin/env python3
"""Evaluate the released CopyNE checkpoint and compute CER, NE-CER, and false alarms.

Four decoding modes of the same model can be evaluated:
  ctc_greedy_search  acoustic-only CTC decoding; the NE dictionary is not used
  attention_nodict   beam-10 attention decoding with a 1-entry zero-occurrence placeholder {"上交所": 0} (avoids empty-dict crash & <unk> OOD truncation)
  attention          beam-10 attention decoding with the NE dictionary, token by token
  copy_attention     CopyNE: attention + span-level copying from the NE dictionary

    python run_demo.py --repo work/CopyNE --venv work/venv310 --model-dir ckpt --limit 50 --out results/smoke
    python run_demo.py --repo work/CopyNE --venv work/venv310 --model-dir ckpt --manifest test-ne --out results/test_ne
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ALL_MODES = ["ctc_greedy_search", "attention_nodict", "attention", "copy_attention"]
VOCABS = {
    "char.vocab": "data_to_upload/aishell_vocab/char.vocab",
    "multi_char.vocab": "data_to_upload/multi_char.vocab",
}
OVERALL = re.compile(r"Overall -> ([\d.]+) % N=(\d+) C=(\d+) S=(\d+) D=(\d+) I=(\d+)")
UTT_HDR = re.compile(r"^utt:\s+(\S+)\s*$")
UTT_STAT = re.compile(r"^WER:\s+[\d.]+\s+%\s+N=(\d+)\s+C=(\d+)\s+S=(\d+)\s+D=(\d+)\s+I=(\d+)")


def run(cmd, cwd, env=None, log=None):
    print("$", " ".join(map(str, cmd)), flush=True)
    f = open(log, "w", encoding="utf8") if log else None
    try:
        subprocess.run(
            list(map(str, cmd)),
            cwd=cwd,
            env=env,
            check=True,
            stdout=f,
            stderr=subprocess.STDOUT if f else None,
        )
    finally:
        if f:
            f.close()


def checkpoint_file(model_dir):
    for name in ("avg.model", "best.model"):
        if (Path(model_dir) / name).exists():
            return name
    sys.exit(f"No avg.model or best.model in {model_dir}. Contents: {sorted(os.listdir(model_dir))}")


def detect_vocab(repo, venv, ckpt):
    """Pick the vocabulary whose size matches the checkpoint's output layer."""
    sizes = {n: sum(1 for _ in open(Path(repo) / p, encoding="utf8")) for n, p in VOCABS.items()}
    code = (
        "import torch,sys,json\n"
        "ck=torch.load(sys.argv[1],map_location='cpu')\n"
        "sd=ck.get('model_state_dict',ck)\n"
        "want=set(json.loads(sys.argv[2]).values())\n"
        "print(json.dumps(sorted({int(v.shape[0]) for v in sd.values() "
        "if hasattr(v,'shape') and len(v.shape)>=1 and int(v.shape[0]) in want})))\n"
    )
    out = subprocess.run(
        [str(Path(venv) / "bin/python"), "-c", code, str(ckpt), json.dumps(sizes)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip().splitlines()[-1]
    hit = json.loads(out)
    names = [n for n, s in sizes.items() if s in hit]
    if len(names) != 1:
        sys.exit(f"Cannot pick the vocabulary automatically (vocab sizes {sizes}, matches {hit}). Pass --char-dict.")
    print(f"vocabulary: {names[0]} (size {sizes[names[0]]})")
    return VOCABS[names[0]]


def parse_overall(path):
    last = None
    with open(path, encoding="utf8", errors="ignore") as f:
        for line in f:
            m = OVERALL.search(line)
            if m:
                last = m
    if not last:
        return None
    return {
        "rate": float(last.group(1)),
        "N": int(last.group(2)),
        "C": int(last.group(3)),
        "S": int(last.group(4)),
        "D": int(last.group(5)),
        "I": int(last.group(6)),
    }


def parse_per_utt_cer(cer_path):
    stats = {}
    cur_utt = None
    with open(cer_path, encoding="utf8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            mh = UTT_HDR.match(line)
            if mh:
                cur_utt = mh.group(1)
                continue
            if cur_utt is not None:
                ms = UTT_STAT.match(line)
                if ms:
                    stats[cur_utt] = {
                        "N": int(ms.group(1)),
                        "C": int(ms.group(2)),
                        "S": int(ms.group(3)),
                        "D": int(ms.group(4)),
                        "I": int(ms.group(5)),
                    }
                    cur_utt = None
    return stats


def greedy_longest_entities(text, sorted_entities):
    """Left-to-right greedy longest-match over dictionary entities in text."""
    found = []
    i = 0
    n = len(text)
    while i < n:
        matched = None
        for ent in sorted_entities:
            el = len(ent)
            if el > 0 and i + el <= n and text.startswith(ent, i):
                matched = ent
                break
        if matched is not None:
            found.append(matched)
            i += len(matched)
        else:
            i += 1
    return found


def compute_detailed_metrics(manifest_rows, cer_path, ne_gold_path, ne_pred_path, pred_asr_path, ne_dict_path):
    overall = parse_overall(cer_path)
    per_utt = parse_per_utt_cer(cer_path)
    total_n = sum(v["N"] for v in per_utt.values())
    total_err = sum(v["S"] + v["D"] + v["I"] for v in per_utt.values())
    if overall and per_utt:
        assert total_n == overall["N"], f"per-utt N={total_n} != overall N={overall['N']}"
        assert total_err == overall["S"] + overall["D"] + overall["I"], "per-utt err != overall err"

    ne_utts_keys = {r["key"] for r in manifest_rows if r.get("ne_lst")}
    nonne_utts_keys = {r["key"] for r in manifest_rows if not r.get("ne_lst")}
    gold_by_key = {r["key"]: r["txt"] for r in manifest_rows}

    def subset_cer(keys):
        n = sum(per_utt[k]["N"] for k in keys if k in per_utt)
        err = sum(per_utt[k]["S"] + per_utt[k]["D"] + per_utt[k]["I"] for k in keys if k in per_utt)
        return round(err * 100.0 / n, 2) if n > 0 else None

    ne_utt_cer = subset_cer(ne_utts_keys)
    nonne_utt_cer = subset_cer(nonne_utts_keys)

    # Exact entity match from archived ne_gold.text / ne_pred.text
    gold_ents = {}
    with open(ne_gold_path, encoding="utf8") as f:
        for raw in f:
            parts = raw.rstrip("\n").split(" ", 1)
            if parts[0]:
                gold_ents[parts[0]] = parts[1] if len(parts) > 1 else ""
    pred_ents = {}
    with open(ne_pred_path, encoding="utf8") as f:
        for raw in f:
            parts = raw.rstrip("\n").split(" ", 1)
            if parts[0]:
                pred_ents[parts[0]] = parts[1] if len(parts) > 1 else ""
    if gold_ents:
        exact_hits = sum(1 for k, v in gold_ents.items() if pred_ents.get(k, "") == v)
        ne_exact = round(exact_hits * 100.0 / len(gold_ents), 2)
    else:
        ne_exact = None

    # Dictionary false alarms: longest-match dict entity appearing in hyp that does NOT appear in gold text
    with open(ne_dict_path, encoding="utf8") as f:
        dict_entities = sorted(json.load(f).keys(), key=len, reverse=True)
    # Keep only entities with length > 1 matching CopyNE's dictionary scope (footnote 2 in ACL 2024)
    dict_entities = [e for e in dict_entities if len(e) > 1]

    preds = {}
    with open(pred_asr_path, encoding="utf8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if " " in line:
                k, txt = line.split(" ", 1)
                preds[k] = txt
            elif line:
                preds[line] = ""

    fa_count = 0
    fa_utts = 0
    fa_nonne_count = 0
    fa_nonne_utts = 0
    for k, gold_txt in gold_by_key.items():
        pred_txt = preds.get(k, "")
        matches = greedy_longest_entities(pred_txt, dict_entities)
        fas = [e for e in matches if e not in gold_txt]
        if fas:
            fa_count += len(fas)
            fa_utts += 1
            if k in nonne_utts_keys:
                fa_nonne_count += len(fas)
                fa_nonne_utts += 1

    return {
        "NE_utt_CER": ne_utt_cer,
        "NonNE_utt_CER": nonne_utt_cer,
        "NE_exact_match": ne_exact,
        "NE_mentions": len(gold_ents),
        "FA_count": fa_count,
        "FA_utts": fa_utts,
        "FA_nonNE_count": fa_nonne_count if nonne_utts_keys else None,
        "FA_nonNE_utts": fa_nonne_utts if nonne_utts_keys else None,
    }


def resolve_manifest(ds_dir, manifest_arg, limit, out_dir):
    p = Path(manifest_arg)
    if p.suffix == ".json" and p.exists():
        src_json = p.resolve()
        base_name = src_json.stem
        work_dir = src_json.parent
    else:
        base_name = manifest_arg
        src_json = ds_dir / f"{manifest_arg}.json"
        work_dir = ds_dir

    if not src_json.exists():
        sys.exit(f"Manifest not found: {src_json}")

    if limit:
        name = f"{base_name}-first{limit}"
        rows = [json.loads(l) for l in open(src_json, encoding="utf8") if l.strip()][:limit]
        sub_json = work_dir / f"{name}.json"
        sub_text = work_dir / f"{name}.text"
        sub_json.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf8")
        with open(sub_text, "w", encoding="utf8") as f:
            for d in rows:
                f.write(f"{d['key']} {d['txt']}\n")
        return name, sub_json, sub_text, rows

    gold_text = src_json.with_suffix(".text")
    rows = [json.loads(l) for l in open(src_json, encoding="utf8") if l.strip()]
    if not gold_text.exists():
        with open(gold_text, "w", encoding="utf8") as f:
            for d in rows:
                f.write(f"{d['key']} {d['txt']}\n")
    return base_name, src_json, gold_text, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--venv", required=True)
    ap.add_argument("--model-dir", required=True, help="writable dir containing avg.model or best.model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default="test-ne", help="'test-ne', 'test_addne', or path to custom .json manifest")
    ap.add_argument("--ne-dict", default="data_to_upload/aishell_vocab/test_ne.vocab")
    ap.add_argument("--char-dict", default="auto")
    ap.add_argument("--config", default="conf/copyne-conformer.yaml")
    ap.add_argument("--modes", nargs="+", default=ALL_MODES, choices=ALL_MODES)
    ap.add_argument("--copy-threshold", type=float, default=0.9)
    ap.add_argument("--beam-size", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="only the first N utterances (smoke test)")
    ap.add_argument("--tag", default="", help="optional prefix for output filenames and CSV summary")
    ap.add_argument("--port", type=int, default=29501)
    a = ap.parse_args()

    repo, venv, out = Path(a.repo).resolve(), Path(a.venv).resolve(), Path(a.out).resolve()
    model_dir = Path(a.model_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ds = repo / "data_to_upload" / "aishell_dataset"

    name, input_json, gold, manifest_rows = resolve_manifest(ds, a.manifest, a.limit, out)

    ne_dict_path = Path(a.ne_dict)
    if not ne_dict_path.exists():
        ne_dict_path = repo / a.ne_dict
    ne_dict_path = ne_dict_path.resolve()
    if not ne_dict_path.exists():
        sys.exit(f"NE dict not found: {a.ne_dict}")

    dummy_dict_path = out / "dummy_nodict.json"
    # Real in-vocab Chinese NE absent from test sets (0 matches in test-ne/test_addne); avoids empty-dict crash & <unk> truncation.
    if "attention_nodict" in a.modes:
        dummy_dict_path.write_text('{"上交所": 0}\n', encoding="utf8")

    ckpt_name = checkpoint_file(model_dir)
    char_dict = detect_vocab(repo, venv, model_dir / ckpt_name) if a.char_dict == "auto" else a.char_dict

    ld_dirs = [str(p) for p in venv.glob("lib/python*/site-packages/nvidia/*/lib") if p.is_dir()]
    if Path("/usr/lib/wsl/lib").is_dir():
        ld_dirs.insert(0, "/usr/lib/wsl/lib")
    if os.environ.get("LD_LIBRARY_PATH"):
        ld_dirs.append(os.environ["LD_LIBRARY_PATH"])
    env = dict(
        os.environ,
        PATH=f"{venv / 'bin'}{os.pathsep}{os.environ['PATH']}",
        LD_LIBRARY_PATH=os.pathsep.join(ld_dirs),
    )
    rows = []
    prefix = f"{a.tag}." if a.tag else ""

    for mode in a.modes:
        upstream_mode = "attention" if mode == "attention_nodict" else mode
        active_dict = dummy_dict_path if mode == "attention_nodict" else ne_dict_path
        tag = f"{prefix}{name}.{mode}"
        t0 = time.monotonic()

        cmd = [
            venv / "bin/torchrun", "--nnodes=1", "--nproc_per_node=1", f"--master_port={a.port}",
            "main.py", "evaluate",
            "--char_dict", char_dict,
            "--add_context", "--att_type", "simpleatt", "--add_copy_loss",
            "--config", a.config,
            "--input", input_json,
            "--test_ne_dict", active_dict,
            "--path", model_dir,
            "--res", out / tag,
            "--decode_mode", upstream_mode,
            "--copy_threshold", a.copy_threshold,
            "--batch_size", a.batch_size,
            "--beam_size", a.beam_size,
            "--num_workers", a.num_workers,
            "--seed", a.seed,
        ]
        if ckpt_name == "avg.model":
            cmd.append("--use_avg")
        run(cmd, repo, env, log=out / f"{tag}.stdout")

        pred = out / f"{tag}.asr"
        run(["bash", "compute-necer.sh", gold, pred], repo, env, log=out / f"{tag}.metrics.log")

        ne_gold_arch = out / f"{tag}.ne_gold.text"
        ne_pred_arch = out / f"{tag}.ne_pred.text"
        shutil.copy2(repo / "ne_gold.text", ne_gold_arch)
        shutil.copy2(repo / "ne_pred.text", ne_pred_arch)

        wall_sec = round(time.monotonic() - t0, 2)
        cer = parse_overall(f"{pred}.cer")
        ner = parse_overall(f"{pred}.ne-cer")
        speed = re.search(r"elapsed, ([\d.]+) Sents/s", open(out / f"{tag}.stdout", errors="ignore").read())
        extra = compute_detailed_metrics(
            manifest_rows, f"{pred}.cer", ne_gold_arch, ne_pred_arch, pred, ne_dict_path
        )

        row = {
            "tag": a.tag or name,
            "manifest": name,
            "mode": mode,
            "seed": a.seed,
            "copy_threshold": a.copy_threshold if mode == "copy_attention" else None,
            "dict_size": 1 if mode == "attention_nodict" else len(json.loads(ne_dict_path.read_text(encoding="utf8"))),
            "CER": cer and cer["rate"],
            "NE-CER": ner and ner["rate"],
            "NE_exact_match": extra["NE_exact_match"],
            "NE_utt_CER": extra["NE_utt_CER"],
            "NonNE_utt_CER": extra["NonNE_utt_CER"],
            "FA_count": extra["FA_count"],
            "FA_utts": extra["FA_utts"],
            "FA_nonNE_count": extra["FA_nonNE_count"],
            "FA_nonNE_utts": extra["FA_nonNE_utts"],
            "chars": cer and cer["N"],
            "entity_chars": ner and ner["N"],
            "NE_mentions": extra["NE_mentions"],
            "sents_per_s": float(speed.group(1)) if speed else None,
            "wall_sec": wall_sec,
        }
        rows.append(row)
        print(row, flush=True)

    summary_name = f"{prefix}summary.csv" if a.tag else "summary.csv"
    with open(out / summary_name, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    freeze_code = (
        "import importlib.metadata as m, platform, torch\n"
        "print(f'python {platform.python_version()}')\n"
        "print(f'torch {torch.__version__} cuda {torch.version.cuda} gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')\n"
        "for d in sorted(m.distributions(), key=lambda x: x.metadata['Name'].lower()):\n"
        "    print(f\"{d.metadata['Name']}=={d.version}\")\n"
    )
    freeze = subprocess.run(
        [str(venv / "bin/python"), "-c", freeze_code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    (out / "env.txt").write_text(
        f"copyne_commit {commit}\nargs {vars(a)}\ncheckpoint {ckpt_name}\nchar_dict {char_dict}\n\n{freeze}",
        encoding="utf8",
    )
    print("\nmode                CER    NE-CER  NE-EM%  FA_cnt  FA_utts")
    for r in rows:
        print(f"{r['mode']:<18} {str(r['CER']):<6} {str(r['NE-CER']):<7} {str(r['NE_exact_match']):<7} {str(r['FA_count']):<7} {r['FA_utts']}")


if __name__ == "__main__":
    main()
