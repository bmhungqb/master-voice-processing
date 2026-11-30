"""Figures for the in-depth analysis section (CTC-WS+VR), from results_vr/tables.md, the bootstrap files and
results_plus/fa_taxonomy.txt. Numbers are copied from those files (single source: results_vr/tables.md).

Usage: uv run --no-project --with matplotlib python make_analysis_figs.py results_vr
Writes results_vr/figures/{fa_taxonomy,main_bars,oracle,tau_dev,bootstrap,robustness,components,hybrid}.png
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results_vr")
F = R / "figures"
F.mkdir(exist_ok=True)
GRAY, RED, PURPLE, BLUE, ORANGE, GREEN = "#8c8c8c", "#d62728", "#9467bd", "#1f77b4", "#ff7f0e", "#2ca02c"
plt.rcParams.update({"font.size": 11, "lines.linewidth": 2, "lines.markersize": 6, "axes.grid": True, "grid.alpha": .3})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(F / name, dpi=200)
    plt.close(fig)
    print("wrote", F / name)


def bars(ax, labels, series, colors, names, fmt="%.2f", fs=8):
    n = len(series)
    w = .8 / n
    for k, (vals, c, nm) in enumerate(zip(series, colors, names)):
        b = ax.bar([i + (k - (n - 1) / 2) * w for i in range(len(labels))], vals, w, color=c, label=nm)
        ax.bar_label(b, fmt=fmt, fontsize=fs)
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.grid(axis="x", visible=False)


# 1. false-alarm taxonomy of default CTC-WS (results_plus/fa_taxonomy.txt)
cats = ["prefix / inflection\nvariant", "insertion in a gap", "other substitution", "apostrophe /\nspacing only"]
fa = {"test-clean": [508, 324, 309, 14], "test-other": [266, 235, 159, 16]}
fig, ax = plt.subplots(figsize=(9, 2.8))
cols = [ORANGE, RED, BLUE, GRAY]
for y, (k, v) in enumerate(fa.items()):
    tot, left = sum(v), 0
    for c, val, col in zip(cats, v, cols):
        ax.barh(y, val / tot * 100, left=left, color=col, label=c if y == 0 else None)
        if val / tot > .04:
            ax.text(left + val / tot * 50, y, f"{val / tot * 100:.0f}%", ha="center", va="center", color="white", fontsize=10)
        left += val / tot * 100
ax.set_yticks([0, 1], [f"{k}\n({sum(v)} wrong edits)" for k, v in fa.items()])
ax.set_xlabel("share of words changed wrongly by CTC-WS (%)")
ax.set_xlim(0, 100)
ax.invert_yaxis()
ax.legend(ncol=4, fontsize=8.5, loc="upper center", bbox_to_anchor=(.5, 1.32), frameon=False)
ax.grid(axis="y", visible=False)
save(fig, "fa_taxonomy.png")

# 2. main results (tables.md, main result tables)
systems = ["greedy", "CTC-WS\ndefault", "rule\nguard", "verifier\nv1", "VR\n$\\tau$=0.03", "VR\n$\\tau$=0.2", "oracle\nVR"]
main = {"test-clean": ([2.07, 4.22, 1.78, 1.69, 1.94, 1.64, 1.49], [9.43, 3.11, 5.29, 4.25, 2.79, 3.47, 2.27]),
        "test-other": ([4.24, 6.46, 3.62, 3.38, 3.67, 3.30, 2.91], [19.59, 7.48, 11.61, 9.72, 6.77, 8.43, 5.31])}
fig, axs = plt.subplots(1, 2, figsize=(13, 3.6))
for ax, (k, (w, b)) in zip(axs, main.items()):
    bars(ax, systems, [w, b], [BLUE, ORANGE], ["WER", "B-WER"], fs=7.5)
    ax.set_title(k)
    ax.set_ylim(0, max(b) * 1.15)
    for i in (4, 5):
        ax.get_xticklabels()[i].set_fontweight("bold")
axs[0].set_ylabel("error rate (%)")
axs[0].legend()
save(fig, "main_bars.png")

# 3. oracle: standard resolution vs verify-then-resolve
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
orc = {"test-clean": ([3.11, 3.04, 2.27], [4.22, 1.51, 1.49]), "test-other": ([7.48, 7.36, 5.31], [6.46, 3.09, 2.91])}
lab = ["CTC-WS\ndefault", "oracle,\nstandard", "oracle,\nverify-then-resolve"]
for ax, (k, (b, w)) in zip(axs, orc.items()):
    bars(ax, lab, [w, b], [BLUE, ORANGE], ["WER", "B-WER"])
    ax.set_title(k)
    ax.set_ylim(0, max(b + w) * 1.2)
axs[0].set_ylabel("error rate (%)")
axs[0].legend()
save(fig, "oracle.png")

# 4. tau sweep on dev (cross-fitted)
tau = [0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3]
dev = {"dev-clean": ([1.98, 1.7, 1.61, 1.55, 1.53, 1.52, 1.52, 1.54], [1.61, 1.66, 1.75, 1.82, 1.94, 2.08, 2.22, 2.58], 3.46, 2.00),
       "dev-other": ([4.41, 4.14, 3.91, 3.82, 3.78, 3.75, 3.72, 3.74], [5.02, 5.27, 5.57, 5.76, 6.04, 6.4, 6.65, 7.33], 5.84, 5.51)}
fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
for ax, (k, (w, b, dw, db)) in zip(axs, dev.items()):
    ax.plot(tau, w, "o-", color=BLUE, label="VR: WER")
    ax.plot(tau, b, "s-", color=ORANGE, label="VR: B-WER")
    ax.axhline(db, ls="--", color=ORANGE, alpha=.7, label=f"default B-WER ({db:.2f})")
    ax.axvline(0.03, color=GREEN, ls=":", lw=2)
    ax.axvline(0.2, color=PURPLE, ls=":", lw=2)
    ax.text(0.031, ax.get_ylim()[1] * .97, "chosen\n$\\tau$=0.03", color=GREEN, fontsize=8.5, va="top")
    ax.text(0.205, ax.get_ylim()[1] * .97, "lowest\nWER", color=PURPLE, fontsize=8.5, va="top")
    ax.set_xscale("log")
    ax.set_xticks(tau, [str(t) for t in tau], fontsize=8)
    ax.minorticks_off()
    ax.set(xlabel="threshold $\\tau$", title=f"{k} (default WER {dw:.2f})")
axs[0].set_ylabel("error rate (%)")
axs[0].legend(fontsize=8, loc="center right")
save(fig, "tau_dev.png")

# 5. paired bootstrap (95% CI), positive = CTC-WS+VR (tau=0.03) better
rows = []
for line in (R / "bootstrap_vr_t0.03.txt").read_text().splitlines():
    m = re.match(r"(\S+) (\S+)\s+minus \S+: WER ([+-][\d.]+) \[95% CI ([+-][\d.]+), ([+-][\d.]+)\] \| rare-word err ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", line)
    if m:
        rows.append([m.group(1), m.group(2)] + [float(x) for x in m.groups()[2:]])
name = {"greedy": "greedy", "default": "CTC-WS default", "v1_cs4_ali1.0_t0.5": "verifier v1"}
rows = [r for r in rows if r[1] in name]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
for ax, (i, t) in zip(axs, [(2, "WER difference (points)"), (5, "rare-word error difference (points)")]):
    for y, r in enumerate(rows):
        c = BLUE if r[0] == "test-clean" else ORANGE
        ax.errorbar(r[i], y, xerr=[[r[i] - r[i + 1]], [r[i + 2] - r[i]]], fmt="o", color=c, capsize=4)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel(t)
axs[0].set_yticks(range(len(rows)), [f"{r[0]}: {name[r[1]]}" for r in rows], fontsize=9)
axs[0].invert_yaxis()
fig.suptitle("other system minus CTC-WS+VR ($\\tau$=0.03); right of 0 = CTC-WS+VR better", fontsize=10)
save(fig, "bootstrap.png")

# 6. robustness: list size / seed (tables.md robustness tables)
conds = ["N=0", "N=1k\ns0", "N=1k\ns1", "N=1k\ns2", "N=5k", "N=10k"]
rob = {"test-clean": {"default": ([4.1, 4.22, 4.15, 4.17, 4.34, 4.52], [3.07, 3.11, 3.11, 3.11, 3.44, 3.58]),
                      "VR $\\tau$=0.03": ([1.91, 1.94, 1.97, 1.98, 2.08, 2.2], [2.76, 2.79, 2.85, 2.81, 3.12, 3.37]),
                      "VR $\\tau$=0.2": ([1.63, 1.64, 1.67, 1.66, 1.73, 1.8], [3.44, 3.47, 3.47, 3.49, 3.71, 3.89])},
       "test-other": {"default": ([6.36, 6.46, 6.42, 6.4, 6.69, 6.92], [7.2, 7.48, 7.36, 7.44, 7.81, 8.17]),
                      "VR $\\tau$=0.03": ([3.59, 3.67, 3.64, 3.61, 3.88, 4.16], [6.45, 6.77, 6.62, 6.58, 7.14, 7.63]),
                      "VR $\\tau$=0.2": ([3.25, 3.3, 3.27, 3.27, 3.44, 3.55], [8.13, 8.43, 8.32, 8.24, 8.71, 9.03])}}
fig, axs = plt.subplots(1, 4, figsize=(15, 3.3))
for j, (k, d) in enumerate(rob.items()):
    for m, (nm, (w, b)) in enumerate(d.items()):
        c = [RED, GREEN, PURPLE][m]
        axs[2 * j].plot(range(6), w, "o-", color=c, label=nm)
        axs[2 * j + 1].plot(range(6), b, "o-", color=c, label=nm)
    axs[2 * j].set(title=f"{k}: WER", ylabel="%")
    axs[2 * j + 1].set(title=f"{k}: B-WER")
for a in axs:
    a.set_xticks(range(6), conds, fontsize=8)
axs[0].legend(fontsize=8)
save(fig, "robustness.png")

# 7. component ablation at tau = 0.03
comp = ["v1 features", "+ CTC full-sum", "+ 4-gram LM\n(dev only)", "+ train-clean-100\n(full VR)"]
cd = {"test-clean": ([2.03, 1.94, 2.11, 1.94], [2.83, 2.9, 2.85, 2.79]),
      "test-other": ([3.93, 3.88, 3.73, 3.67], [6.86, 6.88, 6.84, 6.77])}
fig, axs = plt.subplots(1, 2, figsize=(11, 3.2))
for ax, (k, (w, b)) in zip(axs, cd.items()):
    bars(ax, comp, [w, b], [BLUE, ORANGE], ["WER", "B-WER"])
    ax.axhline({"test-clean": 3.11, "test-other": 7.48}[k], ls="--", color=ORANGE, alpha=.7, label="default B-WER")
    ax.set_title(f"{k} (verify-then-resolve, $\\tau$=0.03)")
    ax.set_ylim(0, max(b) * 1.25)
axs[0].set_ylabel("error rate (%)")
axs[0].legend(fontsize=8)
save(fig, "components.png")

# 8. zero-shot transfer to the hybrid FastConformer CTC head
hy = {"test-clean": ([2.77, 5.05, 2.45, 2.21], [11.89, 4.18, 3.59, 4.51]),
      "test-other": ([6.26, 8.6, 5.61, 5.13], [24.67, 10.86, 9.64, 11.53])}
lab = ["greedy", "CTC-WS\ndefault", "VR\n$\\tau$=0.03", "VR\n$\\tau$=0.2"]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
for ax, (k, (w, b)) in zip(axs, hy.items()):
    bars(ax, lab, [w, b], [BLUE, ORANGE], ["WER", "B-WER"])
    ax.set_title(f"hybrid model, {k}")
    ax.set_ylim(0, max(b) * 1.15)
axs[0].set_ylabel("error rate (%)")
axs[0].legend()
save(fig, "hybrid.png")
