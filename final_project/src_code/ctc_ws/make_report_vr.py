"""Tables and figures for CTC-WS+VR (verify-then-resolve). Reads results_vr/v.csv (+ results_v4/v.csv, results_v4/oracle_sweep.csv).
  python make_report_vr.py            -> results_vr/tables.md, results_vr/figures/*.png"""
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results_vr"); V4 = Path("results_v4")
d = pd.read_csv(R / "v.csv").drop_duplicates("name", keep="last")
v4 = pd.read_csv(V4 / "v.csv").drop_duplicates("name", keep="last")
COLS = ["WER_is21", "B_WER_is21", "U_WER_is21", "false_alarms", "rare_hit_rate"]
REN = dict(WER_is21="WER", B_WER_is21="B-WER", U_WER_is21="U-WER", false_alarms="FA", rare_hit_rate="rare hit")
TAU_BAL, TAU_WER = 0.03, 0.2          # chosen on dev (cross-fitting), see scripts/run_vr3.sh / ctcws_plus.md
out = []


def row(df, name):
    r = df[df.name == name]
    return r.iloc[0] if len(r) else None


def table(rows, title):
    t = pd.DataFrame([{**{"system": lab}, **{REN[c]: round(float(r[c]), 2) for c in COLS}} for lab, r in rows if r is not None])
    out.extend([f"### {title}\n", t.to_markdown(index=False), "\n"])


for sub in ("test-clean", "test-other"):
    rows = [("greedy CTC (no biasing)", row(d, f"{sub}_greedy")), ("CTC-WS default (NeMo, cs=3, ali=0.6)", row(d, f"{sub}_default")),
            ("CTC-WS+ rule guard (cs=2, ali=1.0)", row(v4, f"{sub}_guard")),
            ("CTC-WS+V v1 verifier (cs=4, ali=1.0, tau=0.5)", row(v4, f"{sub}_v1_cs4_ali1.0_t0.5")),
            ("v4: + CTC full-sum + 4-gram LM + train-clean-100 (tau=0.3)", row(v4, f"{sub}_v4_4gram+tr_cs3_ali0.6_t0.3")),
            (f"**CTC-WS+VR** verify-then-resolve, tau={TAU_BAL} (dev: B-WER <= default)", row(d, f"{sub}_vr_4gram+tr_cs3_ali0.6_t{TAU_BAL}")),
            (f"**CTC-WS+VR** verify-then-resolve, tau={TAU_WER} (dev: lowest WER)", row(d, f"{sub}_vr_4gram+tr_cs3_ali0.6_t{TAU_WER}")),
            ("oracle verifier, standard resolution (upper bound)", row(v4, f"{sub}_oracle_cs3_ali0.6")),
            ("oracle verifier, verify-then-resolve (upper bound)", row(d, f"{sub}_oracle_vr_cs3_ali0.6"))]
    table(rows, f"Main result, {sub} (list = all rare words + 1000 distractors, seed 0)")

out.append("## Choice of tau on dev (cross-fitted verifiers: dev-X scored by a model trained without dev-X)\n")
for sub in ("dev-clean", "dev-other"):
    t = d[d.name.str.startswith(f"{sub}_vr_cf_")].copy(); t["tau"] = t.name.str.extract(r"_t([\d.]+)$")[0].astype(float)
    base = d[d.name == f"{sub}_default"].iloc[0]
    t = t.sort_values("tau")[["tau"] + COLS].rename(columns=REN).round(2)
    out.extend([f"### {sub} (CTC-WS default: WER {base.WER_is21:.2f}, B-WER {base.B_WER_is21:.2f})\n", t.to_markdown(index=False), "\n"])

out.append("## Robustness: other distractor seeds and list sizes (no re-tuning)\n")
for sub in ("test-clean", "test-other"):
    rr = []
    for n, s in ((0, 0), (1000, 0), (1000, 1), (1000, 2), (5000, 0), (10000, 0)):
        for sysn, lab in (("default", "default"), (f"vr_t{TAU_BAL}", f"VR tau={TAU_BAL}"), (f"vr_t{TAU_WER}", f"VR tau={TAU_WER}")):
            nm = f"{sub}_N{n}_s{s}_{sysn}"
            if (n, s) == (1000, 0): nm = f"{sub}_default" if sysn == "default" else f"{sub}_vr_4gram+tr_cs3_ali0.6_t{sysn.split('_t')[1]}"
            r = row(d, nm)
            if r is not None: rr.append(dict(N=n, seed=s, system=lab, WER=round(r.WER_is21, 2), **{"B-WER": round(r.B_WER_is21, 2)}))
    if rr:
        t = pd.DataFrame(rr).pivot_table(index=["N", "seed"], columns="system", values=["WER", "B-WER"])
        out.extend([f"### {sub}\n", t.round(2).to_markdown(), "\n"])

out.append("## Component ablation (all on verify-then-resolve candidates, cs=3, ali=0.6)\n")
for sub in ("test-clean", "test-other"):
    rr = []
    for lab, pre in (("v1 features (spotter/greedy scores)", "abl_v1"), ("+ CTC full-sum (v2)", "abl_v2"),
                     ("+ 4-gram LM (v3), dev only", "abl_v3_nodata"), ("+ train-clean-100 (full VR)", "vr_4gram+tr_cs3_ali0.6")):
        for t in (0.03, 0.05, 0.1, 0.2):
            r = row(d, f"{sub}_{pre}_t{t}")
            if r is not None: rr.append({"features": lab, "tau": t, "WER": round(r.WER_is21, 2), "B-WER": round(r.B_WER_is21, 2)})
    if rr:
        t = pd.DataFrame(rr).pivot_table(index="features", columns="tau", values=["WER", "B-WER"], sort=False)
        out.extend([f"### {sub}\n", t.round(2).to_markdown(), "\n"])

out.append("## Zero-shot transfer: hybrid FastConformer (CTC head), verifier trained on CTC-large features only\n")
for sub in ("test-clean", "test-other"):
    rows = [(lab, row(d, f"{sub}_hyb_{k}")) for lab, k in (("greedy", "greedy"), ("CTC-WS default", "default"),
                                                          (f"VR tau={TAU_BAL}", f"vr_t{TAU_BAL}"), (f"VR tau={TAU_WER}", f"vr_t{TAU_WER}"))]
    if any(r is not None for _, r in rows): table(rows, sub)

for f in sorted(R.glob("bootstrap_vr_*.txt")):
    out.extend([f"## Paired bootstrap ({f.name}; positive = VR better)\n", "```", f.read_text().strip(), "```", ""])
(R / "tables.md").write_text("\n".join(out)); print("\n".join(out))

# figure: WER vs B-WER frontier
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for a, sub in zip(ax, ("test-clean", "test-other")):
    for nm, mk, lab, df in ((f"{sub}_greedy", "s", "greedy", d), (f"{sub}_default", "^", "CTC-WS default", d),
                            (f"{sub}_guard", "D", "CTC-WS+ rule guard", v4), (f"{sub}_v1_cs4_ali1.0_t0.5", "o", "CTC-WS+V (v1)", v4),
                            (f"{sub}_oracle_cs3_ali0.6", "x", "oracle, standard", v4), (f"{sub}_oracle_vr_cs3_ali0.6", "*", "oracle, verify-then-resolve", d)):
        r = row(df, nm)
        if r is not None: a.scatter(r.B_WER_is21, r.WER_is21, marker=mk, s=70, label=lab, zorder=3)
    for pre, lab, df in ((f"{sub}_v4_4gram+tr_cs3_ali0.6_t", "v4 verifier (standard resolution)", v4),
                         (f"{sub}_vr_4gram+tr_cs3_ali0.6_t", "CTC-WS+VR (tau sweep)", d)):
        t = df[df.name.str.startswith(pre)].copy(); t["tau"] = t.name.str.split("_t").str[-1].astype(float); t = t.sort_values("tau")
        a.plot(t.B_WER_is21, t.WER_is21, "-o", ms=3, label=lab)
    for tau in (TAU_BAL, TAU_WER):
        r = row(d, f"{sub}_vr_4gram+tr_cs3_ali0.6_t{tau}")
        if r is not None: a.annotate(f"tau={tau}", (r.B_WER_is21, r.WER_is21), textcoords="offset points", xytext=(5, 6), fontsize=8)
    a.set_title(sub); a.set_xlabel("B-WER (%)"); a.set_ylabel("WER (%)"); a.grid(alpha=.3)
ax[0].legend(fontsize=7); fig.tight_layout(); (R / "figures").mkdir(exist_ok=True)
fig.savefig(R / "figures" / "frontier_vr.png", dpi=150); print("saved", R / "figures" / "frontier_vr.png")
