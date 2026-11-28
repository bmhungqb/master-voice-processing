"""Build figures (PNG) and markdown tables from the ablation CSVs.  python make_report.py results_ablation"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(sys.argv[1]); fig = out / "figures"; fig.mkdir(exist_ok=True)
rd = lambda n: pd.read_csv(out / f"{n}.csv") if (out / f"{n}.csv").exists() else None
md = []
def table(title, df, cols, fmt=2):
    md.append(f"### {title}\n"); d = df[cols].copy()
    for c in d.columns:
        if d[c].dtype.kind == "f": d[c] = d[c].round(fmt)
    md.append(d.to_markdown(index=False) + "\n")

size, scope, grid, gs, ml, tg, mo, ot, sg = [rd(n) for n in ("size", "scope", "grid", "grid_size", "minlen", "targets", "model", "other", "scope_grid")]
M = ["name", "list_size", "WER_is21", "B_WER_is21", "U_WER_is21", "rare_hit_rate", "false_alarms", "FA_per_1k_words", "sec_script"]

def size_plot(df, base_name, title, path):
    base = df[df.name == base_name].iloc[0]; d = df[df.biasing == True].sort_values("distractors")
    fig_, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, (c, t) in zip(ax, [("WER_is21", "WER %"), ("B_WER_is21", "B-WER % (rare words)"), ("U_WER_is21", "U-WER % (other words)")]):
        a.plot(d.distractors.astype(str), d[c], "o-", label="CTC-WS"); a.axhline(base[c], color="r", ls="--", label="no biasing")
        a.set_xlabel("distractors added to the list"); a.set_ylabel(t); a.grid(alpha=.3)
    ax[0].legend(); fig_.suptitle(title); fig_.tight_layout(); fig_.savefig(path, dpi=150); plt.close(fig_)

if size is not None:
    table("E1 list size, one global list (test-clean)", size, M); size_plot(size, "no_biasing", "E1: global list, test-clean", fig / "e1_size_global.png")
if scope is not None:
    table("E8 list size, one list per speaker (test-clean)", scope, M + ["groups"]); size_plot(scope, "speaker_no_biasing", "E8: list per speaker, test-clean", fig / "e8_size_speaker.png")
if size is not None and scope is not None:
    fig_, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, c, t in zip(ax, ["WER_is21", "false_alarms"], ["WER %", "false alarms (count)"]):
        for df, lab in ((size, "global list"), (scope, "list per speaker")):
            d = df[df.biasing == True].sort_values("distractors"); a.plot(d.distractors.astype(str), d[c], "o-", label=lab)
        a.set_xlabel("distractors"); a.set_ylabel(t); a.grid(alpha=.3)
    ax[0].axhline(size[size.name == "no_biasing"].WER_is21.iloc[0], color="r", ls="--", label="no biasing"); ax[0].legend()
    fig_.tight_layout(); fig_.savefig(fig / "e8_scope_compare.png", dpi=150); plt.close(fig_)
if grid is not None:
    g = grid[grid.name == "N1000_cs_x_ali"]
    for c, t in (("WER_is21", "WER %"), ("false_alarms", "false alarms")):
        p = g.pivot(index="context_score", columns="ctc_ali_token_weight", values=c)
        fig_, a = plt.subplots(figsize=(5, 3.6)); im = a.imshow(p.values, aspect="auto", cmap="viridis_r")
        a.set_xticks(range(len(p.columns)), p.columns); a.set_yticks(range(len(p.index)), p.index)
        a.set_xlabel("ctc_ali_token_weight"); a.set_ylabel("context_score"); a.set_title(f"E2 {t}, N=1000, global list")
        for i in range(p.shape[0]):
            for j in range(p.shape[1]): a.text(j, i, f"{p.values[i, j]:.2f}" if c == "WER_is21" else int(p.values[i, j]), ha="center", va="center", color="w", fontsize=7)
        fig_.colorbar(im); fig_.tight_layout(); fig_.savefig(fig / f"e2_heatmap_{c}.png", dpi=150); plt.close(fig_)
    table("E2a context_score x ctc_ali_token_weight (N=1000, global)", g.sort_values(["context_score", "ctc_ali_token_weight"]),
          ["context_score", "ctc_ali_token_weight", "WER_is21", "B_WER_is21", "U_WER_is21", "rare_hit_rate", "false_alarms"])
    b = grid[grid.name == "N1000_beam"].sort_values("beam_threshold")
    table("E2b beam_threshold (N=1000, global)", b, ["beam_threshold", "WER_is21", "B_WER_is21", "U_WER_is21", "false_alarms", "sec_script"])
for df, ttl, cols in ((gs, "E3 context_score x ali weight at different list sizes (global)", ["name", "context_score", "ctc_ali_token_weight", "WER_is21", "B_WER_is21", "U_WER_is21", "false_alarms"]),
                      (ml, "E4 minimum word length in the list (N=1000, global)", ["name", "list_size"] + M[2:8]),
                      (tg, "E5 list composition (N=1000, global)", ["name", "list_size"] + M[2:8]),
                      (mo, "E6 acoustic model", ["name", "model", "biasing", "list_size"] + M[2:8]),
                      (ot, "E7 test-other, global list", M),
                      (sg, "E9 context_score with per-speaker lists (N=1000)", ["name", "context_score"] + M[2:8])):
    if df is not None: table(ttl, df, cols)
(out / "tables.md").write_text("\n".join(md), encoding="utf8"); print("wrote", out / "tables.md", "and", list(fig.glob("*.png")))
