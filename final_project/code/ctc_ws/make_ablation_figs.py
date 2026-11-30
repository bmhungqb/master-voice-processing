"""Extra ablation figures for the report (E2b, E3, E9, E4-E7) from results_ablation/*.csv.

Usage: uv run --no-project --with matplotlib --with pandas python make_ablation_figs.py results_ablation
Writes results_ablation/figures/{e2b_beam,e3_grid_size,e9_cs_scope,e4_e7_bars}.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results_ablation")
F = R / "figures"
F.mkdir(exist_ok=True)
GRAY, BLUE, ORANGE, GREEN = "#8c8c8c", "#1f77b4", "#ff7f0e", "#2ca02c"
plt.rcParams.update({"font.size": 11, "lines.linewidth": 2, "lines.markersize": 6, "axes.grid": True, "grid.alpha": .3})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(F / name, dpi=200)
    plt.close(fig)
    print("wrote", F / name)


size = pd.read_csv(R / "size.csv")
greedy = size[size.name == "no_biasing"].iloc[0]

# E2b: beam threshold
grid = pd.read_csv(R / "grid.csv")
beam = grid[grid.name.str.contains("beam")].sort_values("beam_threshold")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].plot(beam.beam_threshold, beam.WER_is21, "o-", color=BLUE)
ax[0].set(xlabel="beam threshold", ylabel="WER (%)", title="Overall WER")
ax[1].plot(beam.beam_threshold, beam.B_WER_is21, "o-", color=ORANGE)
ax[1].set(xlabel="beam threshold", ylabel="B-WER (%)", title="Rare-word error")
save(fig, "e2b_beam.png")

# E3: context score at different list sizes (ali = 0.6)
gs = pd.read_csv(R / "grid_size.csv")
gs = gs[gs.ctc_ali_token_weight == 0.6]
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
for (n, d), c in zip(gs.groupby("distractors"), [GREEN, BLUE, ORANGE]):
    d = d.sort_values("context_score")
    for a, col in zip(ax, ["WER_is21", "B_WER_is21", "false_alarms"]):
        a.plot(d.context_score, d[col], "o-", color=c, label=f"N={n}")
for a, t, y in zip(ax, ["Overall WER", "Rare-word error", "False alarms"], ["WER (%)", "B-WER (%)", "count"]):
    a.set(xlabel="context score $w_{cs}$", ylabel=y, title=t)
ax[0].legend()
save(fig, "e3_grid_size.png")

# E9 vs E2: context score, global vs per-speaker list (N=1000, ali 0.6)
sg = pd.read_csv(R / "scope_grid.csv")
sc = pd.read_csv(R / "scope.csv")
sp = pd.concat([sg, sc[sc.name == "speaker_N1000"].assign(context_score=3.0)]).sort_values("context_score")
gl = grid[(grid.ctc_ali_token_weight == 0.6) & ~grid.name.str.contains("beam")].sort_values("context_score")
gl = gl[gl.context_score <= 5]
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
for a, col, t, y in zip(ax, ["WER_is21", "B_WER_is21", "false_alarms"], ["Overall WER", "Rare-word error", "False alarms"],
                        ["WER (%)", "B-WER (%)", "count"]):
    a.plot(gl.context_score, gl[col], "o-", color=BLUE, label="global list")
    a.plot(sp.context_score, sp[col], "o-", color=ORANGE, label="list per speaker")
    if col != "false_alarms":
        a.axhline(greedy[col], ls="--", color=GRAY, label="no biasing")
    a.set(xlabel="context score $w_{cs}$", ylabel=y, title=t)
ax[0].legend()
save(fig, "e9_cs_scope.png")

# E4-E7: grouped bars WER / B-WER
ml = pd.read_csv(R / "minlen.csv").sort_values("min_len_param")
tg = pd.read_csv(R / "targets.csv")
md = pd.read_csv(R / "model.csv")
ot = pd.read_csv(R / "other.csv")
n1000 = size[size.name == "N1000"].iloc[0]


def row(label, r):
    return label, r.WER_is21, r.B_WER_is21


panels = [
    ("E4: minimum word length", [row(f"{int(r.min_len_param)}", r) for r in ml.itertuples()]),
    ("E5: list content", [row("no biasing", greedy), row("distractors\nonly", tg[tg.name == "distractors_only"].iloc[0]),
                          row("targets +\ndistractors", tg[tg.name == "targets_plus_distractors"].iloc[0])]),
    ("E6: acoustic model", [row("CTC large\nno bias", greedy), row("CTC large\nbiased", md[md.name == "ctc_large_N1000"].iloc[0]),
                            row("hybrid\nno bias", md[md.name == "hybrid_ctc_head_N1000_nobias"].iloc[0]),
                            row("hybrid\nbiased", md[md.name == "hybrid_ctc_head_N1000"].iloc[0])]),
    ("E7: test set", [row("clean\nno bias", greedy), row("clean\nbiased", n1000),
                      row("other\nno bias", ot[ot.name == "no_biasing"].iloc[0]), row("other\nbiased", ot[ot.name == "N1000"].iloc[0])]),
]
fig, axs = plt.subplots(1, 4, figsize=(14, 3.6), gridspec_kw={"width_ratios": [4, 3, 4, 4]})
for a, (title, rows) in zip(axs, panels):
    x = range(len(rows))
    w = .38
    b1 = a.bar([i - w / 2 for i in x], [r[1] for r in rows], w, color=BLUE, label="WER")
    b2 = a.bar([i + w / 2 for i in x], [r[2] for r in rows], w, color=ORANGE, label="B-WER")
    a.bar_label(b1, fmt="%.2f", fontsize=8)
    a.bar_label(b2, fmt="%.2f", fontsize=8)
    a.set_xticks(list(x), [r[0] for r in rows], fontsize=9)
    a.set_title(title)
    a.grid(axis="x", visible=False)
    a.set_ylim(0, max(max(r[1], r[2]) for r in rows) * 1.18)
axs[0].set_xlabel("characters")
axs[0].set_ylabel("error rate (%)")
axs[0].legend()
save(fig, "e4_e7_bars.png")
