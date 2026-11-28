"""Tables + figures for CTC-WS+ from results_plus/{eval,frontier}.csv.  python make_report_plus.py results_plus"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(sys.argv[1]); fig = out / "figures"; fig.mkdir(exist_ok=True)
ev = pd.read_csv(out / "eval.csv"); fr = pd.read_csv(out / "frontier.csv")
ev["system"] = ev.name.str.split("_", n=2).str[2]; fr["system"] = fr.name.str.rsplit("_", n=1).str[1]
ORDER = ["greedy", "base_default", "base_tuned", "hgf_only", "guard_only", "ours"]
LABEL = {"greedy": "greedy CTC (no biasing)", "base_default": "CTC-WS default (cs=3, ali=0.6)", "base_tuned": "CTC-WS tuned (cs=1, ali=1.0)",
         "hgf_only": "+ candidate retrieval only", "guard_only": "+ stem/insertion guard (CTC-WS+)", "ours": "+ both"}
md = []
for sub in ("test-clean", "test-other"):
    d = ev[ev.subset == sub]
    md.append(f"### {sub} ({'32 held-out speakers' if sub == 'test-clean' else 'all utterances'}), list = targets + N distractors\n")
    for m, t in (("WER_is21", "WER %"), ("B_WER_is21", "B-WER %"), ("U_WER_is21", "U-WER %"), ("false_alarms", "false alarms")):
        p = d.pivot(index="system", columns="n", values=m).loc[ORDER]; p.index = [LABEL[i] for i in p.index]
        md.append(f"**{t}**\n\n" + p.round(2).to_markdown() + "\n")
    c = d[d.system.isin(["hgf_only", "ours"])][["system", "n", "cands_per_utt", "cand_recall"]]
    md.append("**Candidate retrieval: words per utterance and share of reference rare words kept**\n\n" + c.round(3).to_markdown(index=False) + "\n")
fig_, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, sub in zip(ax, ("test-clean", "test-other")):
    f = fr[fr.subset == sub]
    for s, col, lab in (("base", "tab:red", "CTC-WS (official)"), ("guard", "tab:green", "CTC-WS+ (stem/insertion guard)"), ("ours", "tab:blue", "+ candidate retrieval")):
        d = f[f.system == s]
        for ali, mk in ((0.6, "o"), (1.0, "s")):
            q = d[d.ali == ali].sort_values("cs"); a.plot(q.B_WER_is21, q.WER_is21, mk + "-", color=col, alpha=.8, ms=4, label=f"{lab}, ali={ali}")
    g = ev[(ev.subset == sub) & (ev.n == 1000) & (ev.system == "greedy")].iloc[0]
    a.plot(g.B_WER_is21, g.WER_is21, "k*", ms=11, label="greedy (no biasing)")
    a.set_xlabel("B-WER % (rare words)  ->  lower is better"); a.set_ylabel("WER %"); a.set_title(f"{sub}, N=1000 distractors"); a.grid(alpha=.3)
    a.set_ylim(top=min(a.get_ylim()[1], 9))
ax[0].legend(fontsize=6.5); fig_.tight_layout(); fig_.savefig(fig / "frontier_wer_vs_bwer.png", dpi=150); plt.close(fig_)
fig_, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for a, sub in zip(ax, ("test-clean", "test-other")):
    d = ev[ev.subset == sub]
    for s in ORDER:
        q = d[d.system == s].sort_values("n"); a.plot(q.n.astype(str), q.WER_is21, "o-", label=LABEL[s])
    a.set_xlabel("distractors added to the list"); a.set_ylabel("WER %"); a.set_title(sub); a.grid(alpha=.3)
ax[0].legend(fontsize=6.5); fig_.tight_layout(); fig_.savefig(fig / "wer_vs_listsize.png", dpi=150); plt.close(fig_)
(out / "tables.md").write_text("\n".join(md), encoding="utf8"); print("ok")
