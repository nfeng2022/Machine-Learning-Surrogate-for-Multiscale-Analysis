"""Generate publication-grade validation parity figure for README.md."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
from dnn_surrogate import MultiscaleDNNSurrogate


def main() -> None:
    model = MultiscaleDNNSurrogate()
    res = model.evaluate_dataset()

    S_true = res["S_true"]
    S_pred = res["S_pred"]
    CM_true = res["CM_true"]
    CM_pred = res["CM_pred"]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9), dpi=220, facecolor="white")
    fig.suptitle(
        "ResNet-1D-CNN Surrogate Validation Across 100 Finite-Strain FE² Test States",
        fontsize=12.8, fontweight="bold", color="#0F172A", y=0.97,
    )

    # Panel A: Macroscopic 2nd Piola-Kirchhoff Stress S
    ax = axes[0]
    colors_s = ["#1D4ED8", "#0F766E", "#DC2626"]
    labels_s = [r"$\bar{S}_{11}$", r"$\bar{S}_{21}$", r"$\bar{S}_{22}$"]
    lo = min(S_true.min(), S_pred.min()) * 1.05
    hi = max(S_true.max(), S_pred.max()) * 1.05
    ax.plot([lo, hi], [lo, hi], "--", color="#64748B", lw=1.3, label="Ideal $y = x$", zorder=1)
    for k in range(3):
        ax.scatter(S_true[:, k], S_pred[:, k], s=26, alpha=0.82, color=colors_s[k], edgecolors="white", lw=0.4, label=labels_s[k], zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.grid(True, ls=":", alpha=0.55)
    ax.set_xlabel(r"FE$^2$ Homogenization Target $\bar{\mathbf{S}}$", fontsize=10.2, fontweight="bold")
    ax.set_ylabel(r"DNN Surrogate Prediction $\hat{\mathbf{S}}$", fontsize=10.2, fontweight="bold")
    ax.set_title(r"Macroscopic 2nd PK Stress $\bar{\mathbf{S}}$", fontsize=11.0, fontweight="bold", color="#1E3A5F", pad=8)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.0)
    ax.text(
        0.96, 0.06,
        f"$R^2 = {res['r2_S']:.6f}$\nRel. $L_2$ Error = {100*res['rel_S']:.3f}%",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9.2, fontweight="bold", color="#0F172A",
        bbox=dict(facecolor="#F8FAFC", edgecolor="#CBD5E1", boxstyle="round,pad=0.35"),
    )

    # Panel B: Macroscopic Material Tangent CM = dS/dC
    ax = axes[1]
    lo_c = min(CM_true.min(), CM_pred.min()) * 1.05
    hi_c = max(CM_true.max(), CM_pred.max()) * 1.05
    ax.plot([lo_c, hi_c], [lo_c, hi_c], "--", color="#64748B", lw=1.3, label="Ideal $y = x$", zorder=1)
    # Split diagonal vs off-diagonal tangent components
    diag_idx = [0, 4, 8]
    off_idx = [1, 2, 3, 5, 6, 7]
    ax.scatter(CM_true[:, off_idx].ravel(), CM_pred[:, off_idx].ravel(), s=18, alpha=0.65, color="#0284C7", edgecolors="none", label=r"Off-diagonal $\bar{\mathbb{C}}_{ij}$", zorder=2)
    ax.scatter(CM_true[:, diag_idx].ravel(), CM_pred[:, diag_idx].ravel(), s=24, alpha=0.82, color="#B91C1C", edgecolors="white", lw=0.3, label=r"Diagonal $\bar{\mathbb{C}}_{ii}$", zorder=3)
    ax.set_xlim(lo_c, hi_c)
    ax.set_ylim(lo_c, hi_c)
    ax.set_aspect("equal")
    ax.grid(True, ls=":", alpha=0.55)
    ax.set_xlabel(r"FE$^2$ Target Tangent $\bar{\mathbb{C}} = \partial\bar{\mathbf{S}}/\partial\bar{\mathbf{C}}$", fontsize=10.2, fontweight="bold")
    ax.set_ylabel(r"Analytical DNN Backprop $\hat{\mathbb{C}}$", fontsize=10.2, fontweight="bold")
    ax.set_title(r"Exact Analytical Material Tangent $\bar{\mathbb{C}}$", fontsize=11.0, fontweight="bold", color="#1E3A5F", pad=8)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.0)
    ax.text(
        0.96, 0.06,
        f"$R^2 = {res['r2_CM']:.6f}$\nRel. $L_2$ Error = {100*res['rel_CM']:.2f}%",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9.2, fontweight="bold", color="#0F172A",
        bbox=dict(facecolor="#F8FAFC", edgecolor="#CBD5E1", boxstyle="round,pad=0.35"),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_dir = REPO_ROOT / "docs"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / "dnn_surrogate_validation.png"
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
