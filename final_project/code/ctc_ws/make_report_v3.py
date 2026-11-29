"""Tables + WER/B-WER frontier for CTC-WS+V2 (results_v3/v.csv). Usage: python make_report_v3.py results_v3"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results_v3")
d = pd.read_csv(R / "v.csv").drop_duplicates("name", keep="last")
d["sys"] = d.name.str.split("_", n=1).str[1]
cols = ["WER_is21", "B_WER_is21", "U_WER_is21", "false_alarms", "rare_hit_rate"]
out = []
for sub in ("test-clean", "test-other"):
    t = d[d.subset == sub].set_index("sys")[cols].round(2)
    out += [f"### {sub}\n", t.to_markdown(), "\n"]
(R / "tables.md").write_text("\n".join(out)); print("\n".join(out))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, sub in zip(ax, ("test-clean", "test-other")):
    t = d[d.subset == sub]
    for nm, mk, lab in (("greedy", "s", "greedy"), ("default", "^", "CTC-WS default"), ("guard", "D", "CTC-WS+ rule guard"),
                        ("v1_cs4_ali1.0_t0.5", "o", "CTC-WS+V (v1)")):
        r = t[t.sys == nm]
        if len(r): a.scatter(r.B_WER_is21, r.WER_is21, marker=mk, s=60, label=lab, zorder=3)
    for (cs, ali), g in t[t.sys.str.startswith("v2_")].groupby(["cs", "ali"]):
        g = g.sort_values("tau"); a.plot(g.B_WER_is21, g.WER_is21, "-o", ms=3, label=f"CTC-WS+V2 cs={cs:g} ali={ali:g} (tau 0.3-0.7)")
    o = t[t.sys.str.startswith("oracle_")]
    a.scatter(o.B_WER_is21, o.WER_is21, marker="*", s=90, c="k", label="oracle verifier (upper bound)", zorder=3)
    a.set_title(sub); a.set_xlabel("B-WER (%)"); a.set_ylabel("WER (%)"); a.grid(alpha=.3)
ax[0].legend(fontsize=7)
fig.tight_layout(); (R / "figures").mkdir(exist_ok=True); fig.savefig(R / "figures" / "frontier_v3.png", dpi=150)
