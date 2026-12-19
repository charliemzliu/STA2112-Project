"""Rebuild Appendix B/C tables and figures from full saved C-study summaries."""
import argparse
import json
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parent
D = ROOT / "data"
F = ROOT / "figures"
T = ROOT / "tables"
for folder in (D, F, T):
    folder.mkdir(exist_ok=True)

# Use the full, freshly regenerated C-study outputs (no rounded table extraction).
formal = ROOT / "ICP_6x3_local_results" / "formal"
supp = formal.parent / "formal_supplement_v2"
a = pd.read_csv(formal / "summary.csv")
c = pd.read_csv(formal / "paired_contrasts.csv").query("metric == 'Power_X2' and (contrast == 'E-D' or contrast.str.contains('interaction'))", engine='python').copy()
e = pd.read_csv(supp / "environment_summary.csv")
ec = pd.read_csv(supp / "paired_contrasts.csv").query("metric in ['Power_X2', 'TPR', 'Coverage']").copy()
assert len(a) == 46 and (a.R_success == 300).all()
assert not a.duplicated(["model", "strategy", "n"]).any()
assert (a.FailureRate == 0).all()
assert len(e) == 4 and (e.R_success == 300).all()
assert len(c) == 10 and (c.R_paired == 300).all()
assert len(ec) == 9 and (ec.R_paired == 300).all()
m = a[a.n.isin([200, 500])].copy()
assert len(m) == 36

# A compact table of all factorial configurations (percentages).
def pct(x):
    return f"{100*x:.1f}"

lines = []
for model in ["M0", "M1", "M2"]:
    for strategy in "ABCDEF":
        row = [model if strategy == "A" else "", strategy]
        for n in [200, 500]:
            q = m[(m.model == model) & (m.strategy == strategy) & (m.n == n)].iloc[0]
            row += [pct(q.Power_X2), pct(q.Power_X3), pct(q.ExactRecovery), pct(1-q.Coverage)]
        lines.append(" & ".join(row) + r" \\")
    if model != "M2":
        lines.append(r"\midrule")
(T / "c_factorial_rows.tex").write_text("\n".join(lines) + "\n")

lines = []
for q in e.sort_values(["strategy", "K"]).itertuples():
    lines.append(" & ".join([q.strategy, str(q.K), str(q.n), pct(q.Power_X2),
                             pct(q.TPR), pct(q.Coverage)]) + r" \\")
(T / "c_environment_rows.tex").write_text("\n".join(lines) + "\n")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "pdf.fonttype": 42, "axes.spines.top": False,
    "axes.spines.right": False, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
})
navy, teal = "#163A56", "#007F86"

# Pointwise paired E-D estimates, including the prespecified primary contrast.
q = c[c.contrast.eq("E-D")].sort_values(["model", "n"]).reset_index(drop=True)
assert len(q) == 6
fig, ax = plt.subplots(figsize=(6.4, 2.85))
fig.subplots_adjust(left=.19, right=.68, bottom=.22, top=.96)
ys = np.arange(len(q))
for y, r in zip(ys, q.itertuples()):
    x, lo, hi = 100*np.array([r.difference, r.Low, r.High])
    color = navy if r.Primary else teal
    ax.errorbar(x, y, xerr=[[x-lo], [hi-x]], marker="D" if r.Primary else "o",
                color=color, ecolor=color, capsize=3, markersize=5, linewidth=1.5)
    ax.text(1.04, y, f"{x:.1f} [{lo:.1f}, {hi:.1f}]",
            transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9,
            color=color, weight="bold" if r.Primary else "normal", clip_on=False)
ax.axvline(0, linestyle="--", color="#777777", linewidth=.9)
ax.set_xlim(-3, 80)
ax.set_ylim(-.6, len(q)-.4)
ax.invert_yaxis()
ax.set_yticks(ys, [f"{r.model}, n={r.n}" for r in q.itertuples()])
ax.set_xlabel(r"E minus D: $X_2$ selection (pp)")
ax.grid(axis="x", color="#E4E9EC", linewidth=.6)
fig.savefig(F / "c_paired_de_forest.pdf", bbox_inches="tight", pad_inches=.07)
plt.close(fig)

# Two diagnostic heatmaps: paired design rows, A-F columns; same 0-100 scale.
labels = [(model, n) for model in ["M0","M1","M2"] for n in [200,500]]
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.85), gridspec_kw={"wspace": .18})
fig.subplots_adjust(left=.17, right=.91, bottom=.16, top=.88)
for ax, metric, title in zip(axes, ["RejectTrue", "NoAccept"],
                            ["True-set rejection (%)", "Empty accepted family (%)"]):
    vals = np.array([[100*m[(m.model == model) & (m.n == n) & (m.strategy == s)][metric].iloc[0]
                      for s in "ABCDEF"] for model,n in labels])
    im = ax.imshow(vals, cmap="Blues", norm=Normalize(0,100), aspect="auto")
    ax.set_title(title, fontsize=10, weight="bold", pad=7)
    ax.set_xticks(range(6), list("ABCDEF"))
    ax.set_yticks(range(6), [f"{model}, n={n}" for model,n in labels])
    if ax is axes[1]:
        ax.set_yticklabels([])
    ax.tick_params(length=0)
    ax.set_xlabel("Strategy", labelpad=3)
    for i in range(6):
        for j in range(6):
            v = vals[i,j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    fontsize=7.8, color="white" if v >= 55 else "#17242B")
    for y in [1.5, 3.5]:
        ax.axhline(y, linewidth=1.25, color="white")
    for sp in ax.spines.values():
        sp.set_visible(False)
cax = fig.add_axes([.94,.185,.018,.67])
fig.colorbar(im, cax=cax, ticks=[0,25,50,75,100])
fig.savefig(F / "c_invariance_diagnostics.pdf", bbox_inches="tight", pad_inches=.06)
plt.close(fig)

print("Generated two figures and two LaTeX table fragments.")
