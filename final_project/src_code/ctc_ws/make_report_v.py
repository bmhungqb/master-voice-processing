"""Tables + figures for CTC-WS+V from results_v/*.csv.   python make_report_v.py results_v"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(sys.argv[1]); fig = out / "figures"; fig.mkdir(exist_ok=True)
v = pd.read_csv(out / "v.csv"); v["sys"] = v.name.str.split("_", n=3).str[3]
fr = pd.read_csv(out / "vfront.csv"); fr["sys"] = fr.name.str.rsplit("_", n=1).str[1]
hy = pd.read_csv(out / "vhyb.csv"); hy["sys"] = hy.name.str.split("_", n=3).str[3]
v2 = pd.read_csv(out / "v2.csv"); v2["sys"] = v2.name.str.split("_", n=3).str[3]
NAME = {"greedy": "greedy CTC (no biasing)", "default": "CTC-WS default (cs=3, ali=0.6)", "tuned": "CTC-WS tuned (cs=1, ali=1.0)",
        "guard": "CTC-WS+ rule guard (cs=2, ali=1.0)", "ver_t0.5": "CTC-WS+V learned verifier (cs=4, ali=1.0, tau=0.5)"}
C = ["WER_is21", "B_WER_is21", "U_WER_is21", "false_alarms", "rare_hit_rate"]
md = ["## Main result: full test sets, list = all rare words of the set + 1000 distractors (seed 0)\n"]
for sub in ("test-clean", "test-other"):
    x = v[(v.subset == sub) & (v.n == 1000) & (v.seed == 0)].set_index("sys").loc[list(NAME)][C].round(2); x.index = [NAME[i] for i in x.index]
    md.append(f"### {sub}\n\n" + x.rename(columns=dict(WER_is21="WER", B_WER_is21="B-WER", U_WER_is21="U-WER")).to_markdown() + "\n")
md.append("## Operating points of the verifier (threshold tau)\n")
for sub in ("test-clean", "test-other"):
    x = v[(v.subset == sub) & (v.n == 1000) & (v.seed == 0) & v.sys.str.startswith("ver_t")].copy(); x["tau"] = x.sys.str[5:].astype(float)
    md.append(f"### {sub}\n\n" + x.sort_values("tau")[["tau"] + C].round(2).to_markdown(index=False) + "\n")
md.append("## Robustness to list size and to the random distractors (3 seeds)\n")
for sub in ("test-clean", "test-other"):
    x = v[(v.subset == sub) & v.sys.isin(["default", "guard", "ver_t0.5"])]
    p = x.pivot_table(index=["n", "seed"], columns="sys", values=["WER_is21", "B_WER_is21"]).round(2)
    md.append(f"### {sub}\n\n" + p.to_markdown() + "\n")
md.append("## Zero-shot transfer to another acoustic model (hybrid FastConformer CTC head; verifier trained on CTC-large only)\n")
for sub in ("test-clean", "test-other"):
    x = hy[hy.subset == sub].set_index("sys")[C].round(2)
    md.append(f"### {sub}\n\n" + x.to_markdown() + "\n")
md.append("## Very large lists (verifier retrained with N up to 10000)\n")
md.append(v2[["subset", "n", "sys"] + C].round(2).sort_values(["subset", "n", "sys"]).to_markdown(index=False) + "\n")
(out / "tables.md").write_text("\n".join(md), encoding="utf8")

fig_, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
for a, sub in zip(ax, ("test-clean", "test-other")):
    f = fr[fr.subset == sub]
    for s, col, lab in (("base", "tab:red", "official CTC-WS, sweep of cs"), ("guard", "tab:green", "rule guard, sweep of cs")):
        for ali, mk in ((0.6, "o"), (1.0, "s")):
            q = f[(f.sys == s) & (f.ali == ali)].sort_values("cs"); a.plot(q.B_WER_is21, q.WER_is21, mk + "-", color=col, alpha=.75, ms=4, label=f"{lab}, ali={ali}")
    q = v[(v.subset == sub) & (v.n == 1000) & (v.seed == 0) & v.sys.str.startswith("ver_t")].copy(); q["tau"] = q.sys.str[5:].astype(float); q = q.sort_values("tau")
    a.plot(q.B_WER_is21, q.WER_is21, "D-", color="tab:blue", lw=2, ms=5, label="learned verifier, sweep of tau (cs=4, ali=1.0)")
    p = q[q.tau == 0.5].iloc[0]; a.plot(p.B_WER_is21, p.WER_is21, "o", mfc="none", mec="k", ms=13, label="verifier, tau=0.5 (fixed in advance)")
    g = v[(v.subset == sub) & (v.n == 1000) & (v.seed == 0) & (v.sys == "greedy")].iloc[0]; a.plot(g.B_WER_is21, g.WER_is21, "k*", ms=12, label="greedy (no biasing)")
    a.set_xlabel("B-WER % (rare words)  ->  lower is better"); a.set_ylabel("WER %"); a.set_title(f"{sub}, 1000 distractors, full set"); a.grid(alpha=.3)
    a.set_ylim(top=min(a.get_ylim()[1], 8))
ax[0].legend(fontsize=6.2); fig_.tight_layout(); fig_.savefig(fig / "frontier_verifier.png", dpi=150); plt.close(fig_)
print("ok")
