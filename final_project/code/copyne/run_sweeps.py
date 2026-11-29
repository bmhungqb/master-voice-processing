#!/usr/bin/env python3
"""Run CopyNE Stage B verification sweeps on test-ne:
  1. Copy confidence threshold gamma in {0.0, 0.5, 0.7, 0.9, 0.99}
  2. NE dictionary scale / OOD ratio in {0.85, 1, 2, 4}

Reuses Stage A gamma=0.9 / x1 results from --stage-a-dir if present, so only missing runs execute.

    python run_sweeps.py --repo work/CopyNE --venv work/venv310 --model-dir ckpt \
      --stage-a-dir work/runs/test_ne --out work/runs/sweeps
"""
import argparse
import csv
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path


def read_summary(path):
    with open(path, encoding="utf8") as f:
        return list(csv.DictReader(f))


def build_dicts(repo, dicts_dir, seed):
    dicts_dir.mkdir(parents=True, exist_ok=True)
    ds = repo / "data_to_upload" / "aishell_dataset"
    vocab_dir = repo / "data_to_upload" / "aishell_vocab"

    test_ne = json.loads((vocab_dir / "test_ne.vocab").read_text(encoding="utf8"))
    train_ne = json.loads((vocab_dir / "train_ne.vocab").read_text(encoding="utf8"))
    test_entities = list(test_ne.keys())
    test_set = set(test_entities)
    n_base = len(test_entities)

    # x0.85 (15% OOD): drop round(0.15 * n_base) lowest-frequency test entities, matching ACL 2024 Sec 4.3
    freq = Counter()
    with open(ds / "test-ne.json", encoding="utf8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            for _, st, ed in d.get("ne_lst", []):
                ent = d["txt"][st : ed + 1]
                if ent in test_set:
                    freq[ent] += 1
    drop_n = round(0.15 * n_base)
    by_freq = sorted(test_entities, key=lambda e: (freq[e], e))
    ood_set = set(by_freq[:drop_n])
    kept_x085 = [e for e in test_entities if e not in ood_set]
    p_x085 = dicts_dir / "test_ne_x0.85.vocab"
    p_x085.write_text(json.dumps({e: i for i, e in enumerate(kept_x085)}, ensure_ascii=False), encoding="utf8")

    # Nested distractor pool from train_ne.vocab (disjoint from test_ne.vocab, len > 1)
    pool = sorted(e for e in train_ne.keys() if e not in test_set and len(e) > 1)
    need_x4 = 3 * n_base
    if len(pool) < need_x4:
        sys.exit(f"Not enough distractors in train_ne.vocab: {len(pool)} < {need_x4}")
    sampled = random.Random(seed).sample(pool, need_x4)

    ents_x2 = test_entities + sampled[:n_base]
    p_x2 = dicts_dir / "test_ne_x2.vocab"
    p_x2.write_text(json.dumps({e: i for i, e in enumerate(ents_x2)}, ensure_ascii=False), encoding="utf8")

    ents_x4 = test_entities + sampled[:need_x4]
    p_x4 = dicts_dir / "test_ne_x4.vocab"
    p_x4.write_text(json.dumps({e: i for i, e in enumerate(ents_x4)}, ensure_ascii=False), encoding="utf8")

    return {
        "x0.85": {"path": p_x085, "scale": 0.85, "dict_size": len(kept_x085), "ood_pct": round(drop_n * 100.0 / n_base, 2), "distractors": 0},
        "x2": {"path": p_x2, "scale": 2.0, "dict_size": len(ents_x2), "ood_pct": 0.0, "distractors": n_base},
        "x4": {"path": p_x4, "scale": 4.0, "dict_size": len(ents_x4), "ood_pct": 0.0, "distractors": need_x4},
    }


def run_single(run_demo, args_list):
    cmd = [sys.executable, str(run_demo)] + args_list
    print(">>>", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--venv", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage-a-dir", default=None, help="dir with Stage A summary.csv to reuse gamma=0.9 / x1")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--x4-batch-size", type=int, default=8)
    ap.add_argument("--beam-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--port", type=int, default=29501)
    a = ap.parse_args()

    here = Path(__file__).resolve().parent
    run_demo = here / "run_demo.py"
    repo, out = Path(a.repo).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    base_copy_row = None
    if a.stage_a_dir:
        s_csv = Path(a.stage_a_dir) / "summary.csv"
        if s_csv.exists():
            for r in read_summary(s_csv):
                if r["mode"] == "copy_attention":
                    base_copy_row = r
                    break

    # 1. Copy threshold gamma sweep
    gamma_rows = []
    for g in (0.0, 0.5, 0.7, 0.9, 0.99):
        if g == 0.9 and base_copy_row is not None:
            r = dict(base_copy_row)
        else:
            tag = f"gamma_{g}"
            sub_out = out / tag
            run_single(run_demo, [
                "--repo", repo, "--venv", a.venv, "--model-dir", a.model_dir,
                "--manifest", "test-ne", "--modes", "copy_attention",
                "--copy-threshold", str(g), "--beam-size", str(a.beam_size),
                "--batch-size", str(a.batch_size), "--seed", str(a.seed),
                "--port", str(a.port), "--tag", tag, "--out", sub_out,
            ])
            r = read_summary(sub_out / f"{tag}.summary.csv")[0]
        gamma_rows.append({
            "gamma": g,
            "CER": r["CER"],
            "NE-CER": r["NE-CER"],
            "NE_exact_match": r["NE_exact_match"],
            "FA_count": r["FA_count"],
            "FA_utts": r["FA_utts"],
            "chars": r["chars"],
            "entity_chars": r["entity_chars"],
            "sents_per_s": r["sents_per_s"],
            "wall_sec": r["wall_sec"],
            "seed": a.seed,
        })
    write_csv(out / "sweep_gamma.csv", gamma_rows)

    # 2. Dictionary size / OOD sweep
    dict_meta = build_dicts(repo, out / "dicts", a.seed)
    dict_rows = []
    for label in ("x0.85", "x1", "x2", "x4"):
        if label == "x1" and base_copy_row is not None:
            r = dict(base_copy_row)
            meta = {"scale": 1.0, "dict_size": int(r["dict_size"]), "ood_pct": 0.0, "distractors": 0}
        else:
            if label == "x1":
                ne_dict = repo / "data_to_upload/aishell_vocab/test_ne.vocab"
                meta = {"scale": 1.0, "dict_size": len(json.loads(ne_dict.read_text(encoding="utf8"))), "ood_pct": 0.0, "distractors": 0}
            else:
                meta = dict_meta[label]
                ne_dict = meta["path"]
            tag = f"dict_{label}"
            sub_out = out / tag
            bs = a.x4_batch_size if label == "x4" else a.batch_size
            run_single(run_demo, [
                "--repo", repo, "--venv", a.venv, "--model-dir", a.model_dir,
                "--manifest", "test-ne", "--ne-dict", ne_dict, "--modes", "copy_attention",
                "--copy-threshold", "0.9", "--beam-size", str(a.beam_size),
                "--batch-size", str(bs), "--seed", str(a.seed),
                "--port", str(a.port), "--tag", tag, "--out", sub_out,
            ])
            r = read_summary(sub_out / f"{tag}.summary.csv")[0]
        dict_rows.append({
            "label": label,
            "scale": meta["scale"],
            "dict_size": meta["dict_size"],
            "ood_pct": meta["ood_pct"],
            "distractors": meta["distractors"],
            "CER": r["CER"],
            "NE-CER": r["NE-CER"],
            "NE_exact_match": r["NE_exact_match"],
            "FA_count": r["FA_count"],
            "FA_utts": r["FA_utts"],
            "chars": r["chars"],
            "entity_chars": r["entity_chars"],
            "sents_per_s": r["sents_per_s"],
            "wall_sec": r["wall_sec"],
            "seed": a.seed,
        })
    write_csv(out / "sweep_dict_size.csv", dict_rows)
    print("Sweeps complete:", out / "sweep_gamma.csv", out / "sweep_dict_size.csv")


if __name__ == "__main__":
    main()
