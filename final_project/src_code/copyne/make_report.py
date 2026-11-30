#!/usr/bin/env python3
"""Aggregate CopyNE evaluation runs into compact results/, tables.md, qualitative.md, and figures/.

    python make_report.py --repo work/CopyNE --runs work/runs --out results
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path):
    with open(path, encoding="utf8") as f:
        return list(csv.DictReader(f))


def read_asr(path):
    res = {}
    with open(path, encoding="utf8") as f:
        for line in f:
            s = line.rstrip("\n")
            if " " in s:
                k, txt = s.split(" ", 1)
                res[k] = txt
            elif s:
                res[s] = ""
    return res


def md_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def copy_compact_outputs(runs_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    mappings = [
        (runs_dir / "test_ne" / "summary.csv", out_dir / "summary_test_ne.csv"),
        (runs_dir / "test_addne" / "summary.csv", out_dir / "summary_test_addne.csv"),
        (runs_dir / "sweeps" / "sweep_gamma.csv", out_dir / "sweep_gamma.csv"),
        (runs_dir / "sweeps" / "sweep_dict_size.csv", out_dir / "sweep_dict_size.csv"),
        (runs_dir / "test_ne" / "env.txt", out_dir / "env.txt"),
    ]
    for src, dst in mappings:
        if src.exists():
            shutil.copy2(src, dst)


def build_tables_md(out_dir):
    parts = ["# CopyNE Evaluation Results (ours)\n"]
    parts.append("Checkpoint: released `avg.model` (`conf/copyne-conformer.yaml`, `multi_char.vocab`, `CopyNE†` 12-layer Conformer, beam 10, seed 1).\n")

    p_ne = out_dir / "summary_test_ne.csv"
    if p_ne.exists():
        rows = read_csv(p_ne)
        parts.append("## 1. Core Demo — AISHELL-1 `test-ne` (2,244 utts, 3,082 entity mentions, 1,186 NEs)\n")
        parts.append(md_table(
            ["Mode", "Dict size", "CER (%)", "NE-CER (%)", "NE Exact (%)", "FA count", "FA utts", "Speed (sents/s)"],
            [
                [r["mode"], r["dict_size"], r["CER"], r["NE-CER"], r["NE_exact_match"], r["FA_count"], r["FA_utts"], r["sents_per_s"]]
                for r in rows
            ],
        ))
        parts.append("\nAuthor-reported ACL 2024 `CopyNE†` CER on AISHELL-NE Test: `5.05%` (6-layer CopyNE CER: `6.92%`, NE-CER: `4.21%`).\n")

    p_add = out_dir / "summary_test_addne.csv"
    if p_add.exists():
        rows = read_csv(p_add)
        parts.append("## 2. Core Demo — Full AISHELL-1 `test_addne` (7,176 utts: 2,376 with `ne_lst` [3,393 mentions incl. 311 1-char NEs] + 4,800 without NEs)\n")
        parts.append(md_table(
            ["Mode", "CER (%)", "NE-utt CER (%)", "NonNE-utt CER (%)", "NE-CER (%)", "NE Exact (%)", "FA count", "FA non-NE utts"],
            [
                [r["mode"], r["CER"], r["NE_utt_CER"], r["NonNE_utt_CER"], r["NE-CER"], r["NE_exact_match"], r["FA_count"], r["FA_nonNE_utts"]]
                for r in rows
            ],
        ))
        parts.append("\nAuthor-reported ACL 2024 `CopyNE†` CER on AISHELL Test: `5.03%` (6-layer CopyNE CER: `6.35%`).\n")

    p_g = out_dir / "sweep_gamma.csv"
    if p_g.exists():
        rows = read_csv(p_g)
        parts.append("## 3. Copy Confidence Threshold `gamma` Sweep (`test-ne`, `copy_attention`)\n")
        parts.append(md_table(
            ["gamma", "CER (%)", "NE-CER (%)", "NE Exact (%)", "FA count", "FA utts"],
            [[r["gamma"], r["CER"], r["NE-CER"], r["NE_exact_match"], r["FA_count"], r["FA_utts"]] for r in rows],
        ))
        parts.append("")

    p_d = out_dir / "sweep_dict_size.csv"
    if p_d.exists():
        rows = read_csv(p_d)
        parts.append("## 4. Dictionary Size & OOD Sweep (`test-ne`, `copy_attention`, `gamma=0.9`)\n")
        parts.append(md_table(
            ["Scale", "Dict size", "OOD (%)", "Distractors", "CER (%)", "NE-CER (%)", "NE Exact (%)", "FA count", "FA utts"],
            [
                [r["label"], r["dict_size"], r["ood_pct"], r["distractors"], r["CER"], r["NE-CER"], r["NE_exact_match"], r["FA_count"], r["FA_utts"]]
                for r in rows
            ],
        ))
        parts.append("")

    (out_dir / "tables.md").write_text("\n".join(parts) + "\n", encoding="utf8")


def build_qualitative_md(repo, runs_dir, out_dir):
    ds = repo / "data_to_upload" / "aishell_dataset"
    tne_dir = runs_dir / "test_ne"
    tadd_dir = runs_dir / "test_addne"
    if not (tne_dir / "test-ne.copy_attention.asr").exists():
        return

    rows_ne = [json.loads(l) for l in open(ds / "test-ne.json", encoding="utf8") if l.strip()]
    ctc = read_asr(tne_dir / "test-ne.ctc_greedy_search.asr")
    nod = read_asr(tne_dir / "test-ne.attention_nodict.asr")
    att = read_asr(tne_dir / "test-ne.attention.asr")
    cpy = read_asr(tne_dir / "test-ne.copy_attention.asr")

    dict_ents = sorted(
        (e for e in json.loads((repo / "data_to_upload/aishell_vocab/test_ne.vocab").read_text(encoding="utf8")).keys() if len(e) > 1),
        key=len, reverse=True,
    )

    wins_vs_att = []
    wins_vs_nodict = []
    losses = []
    for d in rows_ne:
        k, g = d["key"], d["txt"]
        nes = [g[st : ed + 1] for _, st, ed in d["ne_lst"]]
        p_ctc, p_nod, p_att, p_cpy = ctc.get(k, ""), nod.get(k, ""), att.get(k, ""), cpy.get(k, "")
        if p_cpy == g and p_att != g and p_nod != g:
            # Prioritize cases where an entity was wrong in attention/nodict and fixed by copy_attention
            att_missed_ne = any(e not in p_att for e in nes)
            nod_missed_ne = any(e not in p_nod for e in nes)
            if att_missed_ne and nod_missed_ne:
                wins_vs_att.append((d, nes, p_ctc, p_nod, p_att, p_cpy))
            elif nod_missed_ne:
                wins_vs_nodict.append((d, nes, p_ctc, p_nod, p_att, p_cpy))
        elif p_cpy != g and (p_att == g or p_nod == g):
            losses.append((d, nes, p_ctc, p_nod, p_att, p_cpy))

    lines = ["# CopyNE Qualitative Examples (AISHELL-1)\n"]
    lines.append("## A. Wins: CopyNE fixes named entities missed by baseline / attention-only decoding\n")
    chosen_wins = (wins_vs_att + wins_vs_nodict)[:6]
    for idx, (d, nes, p_ctc, p_nod, p_att, p_cpy) in enumerate(chosen_wins, 1):
        lines.extend([
            f"### Win {idx}: `{d['key']}` (NEs: `{', '.join(nes)}`)",
            f"- **Gold:** `{d['txt']}`",
            f"- **CTC greedy:** `{p_ctc}`",
            f"- **Attention (no dict):** `{p_nod}`",
            f"- **Attention (+dict):** `{p_att}`",
            f"- **CopyNE (`copy_attention`):** `{p_cpy}`\n",
        ])

    lines.append("## B. Honest Failures / False Copies\n")
    if losses:
        d, nes, p_ctc, p_nod, p_att, p_cpy = losses[0]
        lines.extend([
            f"### Failure 1 (`test-ne` regression): `{d['key']}` (NEs: `{', '.join(nes)}`)",
            f"- **Gold:** `{d['txt']}`",
            f"- **CTC greedy:** `{p_ctc}`",
            f"- **Attention (no dict):** `{p_nod}`",
            f"- **Attention (+dict):** `{p_att}`",
            f"- **CopyNE (`copy_attention`):** `{p_cpy}`\n",
        ])

    if (tadd_dir / "test_addne.copy_attention.asr").exists():
        rows_add = [json.loads(l) for l in open(ds / "test_addne.json", encoding="utf8") if l.strip()]
        add_nod = read_asr(tadd_dir / "test_addne.attention_nodict.asr")
        add_cpy = read_asr(tadd_dir / "test_addne.copy_attention.asr")
        fa_case = None
        for d in rows_add:
            if d.get("ne_lst"):
                continue
            k, g = d["key"], d["txt"]
            p_c = add_cpy.get(k, "")
            p_n = add_nod.get(k, "")
            fa_ents = [e for e in dict_ents if e in p_c and e not in g]
            if fa_ents and p_n == g:
                fa_case = (d, fa_ents, p_n, p_c)
                break
        if fa_case is None:
            for d in rows_add:
                if d.get("ne_lst"):
                    continue
                k, g = d["key"], d["txt"]
                p_c = add_cpy.get(k, "")
                fa_ents = [e for e in dict_ents if e in p_c and e not in g]
                if fa_ents:
                    fa_case = (d, fa_ents, add_nod.get(k, ""), p_c)
                    break
        if fa_case is not None:
            d, fa_ents, p_n, p_c = fa_case
            lines.extend([
                f"### Failure 2 (`test_addne` non-NE false alarm): `{d['key']}` (spurious dict match: `{fa_ents[0]}`)",
                f"- **Gold (no NEs):** `{d['txt']}`",
                f"- **Attention (no dict):** `{p_n}`",
                f"- **CopyNE (`copy_attention`):** `{p_c}`\n",
            ])

    (out_dir / "qualitative.md").write_text("\n".join(lines), encoding="utf8")


def plot_figures(out_dir):
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
    })

    BLUE = "#0072B2"
    ORANGE = "#E69F00"
    TEAL = "#009E73"
    VERM = "#D55E00"
    GRAY = "#666666"

    mode_labels = {
        "ctc_greedy_search": "CTC\ngreedy",
        "attention_nodict": "Attn\n(no dict)",
        "attention": "Attn\n(+dict)",
        "copy_attention": "CopyNE\n(copy)",
    }

    p_ne = out_dir / "summary_test_ne.csv"
    p_add = out_dir / "summary_test_addne.csv"
    if p_ne.exists() and p_add.exists():
        r_ne = read_csv(p_ne)
        r_add = read_csv(p_add)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 4.8))

        x = list(range(len(r_ne)))
        w = 0.36
        labs = [mode_labels.get(r["mode"], r["mode"]) for r in r_ne]
        cer_vals = [float(r["CER"]) for r in r_ne]
        ne_vals = [float(r["NE-CER"]) for r in r_ne]
        b1 = ax1.bar([i - w / 2 for i in x], cer_vals, width=w, color=BLUE, label="Overall CER (%)")
        b2 = ax1.bar([i + w / 2 for i in x], ne_vals, width=w, color=TEAL, label="NE-CER (%)")
        ax1.axhline(5.05, color=VERM, ls="--", lw=1.8, zorder=2, label="Paper CopyNE† CER (5.05%)")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + 0.18, f"{h:.2f}",
                ha="center", va="bottom", fontsize=10, zorder=4,
                bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.85),
            )
        ax1.set_xticks(x, labs)
        ax1.set_ylabel("Error rate (%)")
        ax1.set_title("AISHELL-1 test-ne (2,244 entity utts)")
        ax1.set_ylim(0, max(cer_vals + ne_vals) * 1.22)
        ax1.grid(axis="y", alpha=0.3)
        ax1.legend(loc="upper right")

        x2 = [i * 1.18 for i in range(len(r_add))]
        w3 = 0.30
        labs2 = [mode_labels.get(r["mode"], r["mode"]) for r in r_add]
        ov = [float(r["CER"]) for r in r_add]
        ne_u = [float(r["NE_utt_CER"]) for r in r_add]
        non_u = [float(r["NonNE_utt_CER"]) for r in r_add]
        c1 = ax2.bar([i - w3 for i in x2], ov, width=w3, color=BLUE, label="Overall CER (%)")
        c2 = ax2.bar(x2, ne_u, width=w3, color=ORANGE, label="NE utts CER (%)")
        c3 = ax2.bar([i + w3 for i in x2], non_u, width=w3, color=GRAY, label="Non-NE utts CER (%)")
        ax2.axhline(5.03, color=VERM, ls="--", lw=1.8, zorder=2, label="Paper CopyNE† CER (5.03%)")
        for bar in list(c1) + list(c2) + list(c3):
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2, h + 0.14, f"{h:.2f}",
                ha="center", va="bottom", fontsize=9, zorder=4,
                bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.85),
            )
        ax2.set_xticks(x2, labs2)
        ax2.set_ylabel("Error rate (%)")
        ax2.set_title("AISHELL-1 test_addne (7,176 total utts)")
        ax2.set_ylim(0, max(ov + ne_u + non_u) * 1.25)
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend(loc="upper right")

        fig.tight_layout()
        fig.savefig(fig_dir / "copyne_modes.png", dpi=180)
        plt.close(fig)

    p_g = out_dir / "sweep_gamma.csv"
    if p_g.exists():
        rg = sorted(read_csv(p_g), key=lambda r: float(r["gamma"]))
        gs = [float(r["gamma"]) for r in rg]
        cers = [float(r["CER"]) for r in rg]
        ners = [float(r["NE-CER"]) for r in rg]
        fas = [int(r["FA_count"]) for r in rg]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3))
        ax1.plot(gs, cers, "o-", color=BLUE, lw=2.2, ms=7, label="CER (%)")
        ax1.plot(gs, ners, "s-", color=TEAL, lw=2.2, ms=7, label="NE-CER (%)")
        ax1.axvline(0.9, color=GRAY, ls=":", lw=1.8, label="Paper default γ = 0.9")
        for gx, cy, ny in zip(gs, cers, ners):
            ax1.annotate(f"{cy:.2f}", (gx, cy), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=10, color=BLUE)
            ax1.annotate(f"{ny:.2f}", (gx, ny), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=10, color=TEAL)
        ax1.set_xlabel("Copy confidence threshold γ")
        ax1.set_ylabel("Error rate (%)")
        ax1.set_title("Effect of threshold γ on CER & NE-CER")
        ax1.set_ylim(min(ners) - 0.8, max(cers) + 1.0)
        ax1.grid(alpha=0.3)
        ax1.legend()

        ax2.plot(gs, fas, "D-", color=VERM, lw=2.2, ms=7, label="False alarms (count)")
        ax2.axvline(0.9, color=GRAY, ls=":", lw=1.8, label="Paper default γ = 0.9")
        for gx, fy in zip(gs, fas):
            ax2.annotate(str(fy), (gx, fy), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=10, color=VERM)
        ax2.set_xlabel("Copy confidence threshold γ")
        ax2.set_ylabel("Dictionary false alarms (count)")
        ax2.set_title("False alarms vs. copy threshold γ")
        ax2.set_ylim(0, max(fas) * 1.22 if max(fas) > 0 else 10)
        ax2.grid(alpha=0.3)
        ax2.legend()

        fig.tight_layout()
        fig.savefig(fig_dir / "copyne_gamma.png", dpi=180)
        plt.close(fig)

    p_d = out_dir / "sweep_dict_size.csv"
    if p_d.exists():
        rd = sorted(read_csv(p_d), key=lambda r: float(r["scale"]))
        xlabs = [f"{r['label']}\n({r['dict_size']})" for r in rd]
        xs = list(range(len(rd)))
        cers = [float(r["CER"]) for r in rd]
        ners = [float(r["NE-CER"]) for r in rd]
        fas = [int(r["FA_count"]) for r in rd]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3))
        ax1.plot(xs, cers, "o-", color=BLUE, lw=2.2, ms=7, label="CER (%)")
        ax1.plot(xs, ners, "s-", color=TEAL, lw=2.2, ms=7, label="NE-CER (%)")
        for xi, cy, ny in zip(xs, cers, ners):
            ax1.annotate(f"{cy:.2f}", (xi, cy), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=10, color=BLUE)
            ax1.annotate(f"{ny:.2f}", (xi, ny), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=10, color=TEAL)
        ax1.set_xticks(xs, xlabs)
        ax1.set_xlabel("Dictionary scale (entries)")
        ax1.set_ylabel("Error rate (%)")
        ax1.set_title("Robustness to OOD (×0.85) & distractors (×2, ×4)")
        ax1.set_ylim(min(ners) - 0.8, max(cers) + 1.0)
        ax1.grid(alpha=0.3)
        ax1.legend()

        ax2.bar(xs, fas, width=0.5, color=VERM, label="False alarms (count)")
        for xi, fy in zip(xs, fas):
            ax2.text(xi, fy + max(fas) * 0.03, str(fy), ha="center", va="bottom", fontsize=10)
        ax2.set_xticks(xs, xlabs)
        ax2.set_xlabel("Dictionary scale (entries)")
        ax2.set_ylabel("Dictionary false alarms (count)")
        ax2.set_title("False alarms vs. dictionary size")
        ax2.set_ylim(0, max(fas) * 1.22 if max(fas) > 0 else 10)
        ax2.grid(axis="y", alpha=0.3)

        fig.tight_layout()
        fig.savefig(fig_dir / "copyne_dict_size.png", dpi=180)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    repo, runs_dir, out_dir = Path(a.repo).resolve(), Path(a.runs).resolve(), Path(a.out).resolve()
    copy_compact_outputs(runs_dir, out_dir)
    build_tables_md(out_dir)
    build_qualitative_md(repo, runs_dir, out_dir)
    plot_figures(out_dir)
    print("Report generated in", out_dir)


if __name__ == "__main__":
    main()
