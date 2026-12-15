"""Grant / headline figure: coverage-matched 68% kl interval length vs true kl, PAIRS vs the nominal-only classifier.

Two panels: nuisances nominal, Drell-Yan +30% (ttbar +30% is nearly identical to nominal, so omitted). Both methods are toy-based Neyman-belt intervals (belt
calibrated at the panel's rate setting; belt level chosen so that mean VAL-pool coverage over true kl is exactly 0.68
for each method). Baseline = SM-trained S-vs-B classifier template fit with the rate nuisances profiled
(line = mean over 5 classifier seeds, band = min-max); PAIRS = mean over the flow heads on the same embedder (band = min-max).

Input : outputs/mu15_lr3/kl_matched/kl_matched_shifts_klwide_bb10[_s<seed>].json   (run_kl_matched.py --modes "nominal,DY+30%" --kl-true -1,0,1,2,3,4,5,6 --clf-seed N --tag _bb10)
        and outputs/head_s*/kl_matched/kl_matched_shifts_klwide_bb10.json for the extra PAIRS heads (same command, --output-dir that head)
Output: outputs/mu15_lr3/kl_summary/kl_grant_matched.{png,pdf}
"""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

O = Path("outputs/mu15_lr3")
files = [O / "kl_matched" / ("kl_matched_shifts_klwide_bb10.json" if s == 1 else f"kl_matched_shifts_klwide_bb10_s{s}.json") for s in range(1, 6)]
files = [f for f in files if f.exists()]
runs = [json.loads(f.read_text()) for f in files]
head_files = sorted(Path("outputs").glob("head_s*/kl_matched/kl_matched_shifts_klwide_bb10.json"))
head_runs = [runs[0]] + [json.loads(f.read_text()) for f in head_files]   # original PAIRS + extra flow heads (same embedder)
K = np.array(runs[0]["kl_true"])
L = lambda r, mode, meth: np.array(r["results"][f"{mode}/{meth}"]["matched"]["0.68"]["length_by_kl"])  # noqa: E731
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 2, figsize=(8.5, 4), sharex=True, sharey=True, constrained_layout=True)
top = 0.0
for ax, (mode, title) in zip(axs, (("nominal", "Nominal nuisances"), ("DY+30%", "Drell-Yan +30%"))):
    b = np.array([L(r, mode, "prof") for r in runs])
    ax.fill_between(K, b.min(0), b.max(0), color="#D55E00", alpha=.2)
    ax.plot(K, b.mean(0), "s-", color="#D55E00", lw=2, label="Nominal-only classifier")
    p = np.array([L(r, mode, "pairs") for r in head_runs])
    ax.fill_between(K, p.min(0), p.max(0), color="#0072B2", alpha=.25)
    ax.plot(K, p.mean(0), "o-", color="#0072B2", lw=2, label="PAIRS")
    ax.set_title(title, fontsize=12)
    top = max(top, b.max(), p.max())
axs[1].text(0.96, 0.05, "Preliminary", transform=axs[1].transAxes, ha="right", va="bottom", fontsize=14, fontweight="bold", fontstyle="italic", color="gray")
axs[0].set_ylim(0, top * 1.22); axs[0].set_xlim(-1.2, 6.2)
axs[0].set_ylabel(r"68% interval length"); h, l = axs[0].get_legend_handles_labels()
axs[0].legend(h + [Patch(facecolor="gray", alpha=.3, edgecolor="none")], l + ["Network variations"], frameon=False, loc="upper left", fontsize=10, ncol=2, columnspacing=1.0, handlelength=1.6)
fig.suptitle(r"Calibrated 68% $\kappa_\lambda$ intervals (lower is better)", fontsize=13)
fig.supxlabel(r"True Higgs self-interaction multiplier $\kappa_\lambda$", fontsize=12)
for e, kw in (("png", {"dpi": 200}), ("pdf", {})):
    fig.savefig(O / "kl_summary" / f"kl_grant_matched.{e}", bbox_inches="tight", **kw)
print(f"{len(runs)} classifier seeds, {len(head_runs)} PAIRS heads; wrote", O / "kl_summary")
for mode in ("nominal", "DY+30%"):
    pr = np.mean([L(r, mode, "pairs").mean() for r in head_runs]); bm = np.mean([L(r, mode, "prof").mean() for r in runs])
    print(mode, f"PAIRS {pr:.2f} baseline {bm:.2f} ratio {bm/pr:.2f}")
