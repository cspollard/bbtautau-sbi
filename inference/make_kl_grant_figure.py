"""Grant figure: calibrated 1-sigma (68%) kl interval length, PAIRS vs the nominal-only classifier fit.

Two panels (ttbar +30%, Drell-Yan +30%), true kl on the x-axis (|kl| <= 3, mu = 1). Reads the validation lengths of
run_kl_belt_shifts.py (each shifted mode with its own belt). The kl = 2.4 point is not in that run.
Caveat to quote with the figure: the baseline is a nuisance-MARGINALISED binned fit on an SM-trained classifier;
a profiled binned fit (run_kl_profiled_forecast.py) does not get worse under the shifts, so the length ratio
under shifts is about 2.2x, not the 2.4-3.3x the marginalised baseline suggests (see the finding).

Input:  <output-dir>/kl_belt_shifts/kl_belt_shifts.json  (from run_kl_belt_shifts.py)
Output: <output-dir>/kl_belt_shifts/kl_sensitivity_grant.{png,pdf}
        with --lambda-axis: lambda_sensitivity_grant.{png,pdf}, x and y converted with lambda_SM = m_H^2 / (2 v^2) = 0.129.

Example: cd inference && uv run python make_kl_grant_figure.py --output-dir outputs/mu15_lr3
Finding: findings/2026-12-09-kl-belt-intervals.md
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAMBDA_SM = 125.1**2 / (2 * 246.22**2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/mu15_lr3"))
    ap.add_argument("--lambda-axis", action="store_true", help="Plot in lambda = kl * lambda_SM instead of kl.")
    a = ap.parse_args()
    folder = a.output_dir / "kl_belt_shifts"
    d = json.loads((folder / "kl_belt_shifts.json").read_text())
    v, K = d["validation"], d["kl_true"]
    scale = LAMBDA_SM if a.lambda_axis else 1.0
    x = np.array(K) * scale

    def get(mode: str, method: str) -> np.ndarray:
        return np.array([v[f"{mode}/{k:g}/{method}/0.68"]["width"] for k in K]) * scale

    ymax = max(get(m, "binned_marg").max() for m in ("ttbar+30%", "DY+30%")) * 1.1
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True, constrained_layout=True)
    for ax, (title, mode) in zip(axs, ((r"$t\bar t$ +30%", "ttbar+30%"), ("Drell-Yan +30%", "DY+30%"))):
        ax.plot(x, get(mode, "binned_marg"), "s-", color="#D55E00", lw=2, label="Nominal-only classifier")
        ax.plot(x, get(mode, "pairs"), "o-", color="#0072B2", lw=2, label="PAIRS")
        ax.set_title(title, fontsize=12)
        ax.set_ylim(0, ymax)
    sym = r"\lambda" if a.lambda_axis else r"\kappa_\lambda"
    axs[0].set_ylabel(r"$1\sigma$ interval length" + (r" in $\lambda$" if a.lambda_axis else ""))
    axs[0].legend(frameon=False, loc="upper left", fontsize=11)
    fig.suptitle(rf"Calibrated ${sym}$ intervals (lower is better)", fontsize=13)
    fig.supxlabel(rf"Higgs self-interaction {'strength' if a.lambda_axis else 'multiplier'} ${sym}$", fontsize=12)
    stem = "lambda_sensitivity_grant" if a.lambda_axis else "kl_sensitivity_grant"
    for ext, kw in (("png", {"dpi": 200}), ("pdf", {})):
        fig.savefig(folder / f"{stem}.{ext}", bbox_inches="tight", **kw)
    print(f"wrote {folder / stem}.png / .pdf")


if __name__ == "__main__":
    main()
