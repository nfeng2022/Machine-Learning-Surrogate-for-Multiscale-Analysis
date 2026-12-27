"""Generate the surrogate validation parity plot for Unit Cell 1 & Unit Cell 2."""

from __future__ import annotations

from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fe2_surrogate.benchmarks import DATA_DIR, load_surrogate


def main() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.6), dpi=180)
    configs = [
        ("Unit Cell 1 (3-Phase Rectangular RVE)", "uc1", "unit_cell_1_3phase", "block4"),
        ("Unit Cell 2 (2-Phase Hexagonal Leaf RVE)", "uc2", "unit_cell_2_hex_flower", "block4"),
    ]
    colors_S = ["#1D4ED8", "#0F766E", "#D97706"]
    labels_S = [r"$\bar{S}_{11}$", r"$\bar{S}_{21}$", r"$\bar{S}_{22}$"]

    for row, (title, uc, mdir, btype) in enumerate(configs):
        surr = load_surrogate(uc, block_type=btype)
        ev = surr.evaluate_dataset(DATA_DIR / "models" / mdir / "testing_data.mat")

        axS = axes[row, 0]
        lo, hi = float(ev["S_true"].min()), float(ev["S_true"].max())
        pad = 0.05 * (hi - lo)
        axS.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1.2, alpha=0.6, label="Ideal $y=x$")
        for c in range(3):
            axS.scatter(ev["S_true"][:, c], ev["S_pred"][:, c], s=26, alpha=0.82, color=colors_S[c], label=labels_S[c])
        axS.set_title(
            f"{title}\nMacro 2nd PK Stress $\\bar{{\\mathbf{{S}}}}$ ($R^2={ev['r2_S']:.6f}$, Rel. $L_2={100*ev['rel_S']:.3f}\\%$)",
            fontsize=10.5,
            fontweight="bold",
        )
        axS.set_xlabel("Direct FE² Homogenization $\\bar{S}_{ij}$")
        axS.set_ylabel("DNN Surrogate Prediction $\\hat{S}_{ij}$")
        axS.grid(True, ls=":", alpha=0.5)
        axS.legend(loc="upper left", fontsize=8.5, ncol=2)

        axC = axes[row, 1]
        lo_c, hi_c = float(ev["CM_true"].min()), float(ev["CM_true"].max())
        pad_c = 0.05 * (hi_c - lo_c)
        axC.plot([lo_c - pad_c, hi_c + pad_c], [lo_c - pad_c, hi_c + pad_c], "k--", lw=1.2, alpha=0.6, label="Ideal $y=x$")
        axC.scatter(ev["CM_true"].ravel(), ev["CM_pred"].ravel(), s=16, alpha=0.55, color="#7C3AED", label="All 9 components")
        axC.set_title(
            f"{title}\nAnalytical Tangent $\\partial\\bar{{\\mathbf{{S}}}}/\\partial\\bar{{\\mathbf{{C}}}}$ ($R^2={ev['r2_CM']:.6f}$, Rel. $L_2={100*ev['rel_CM']:.2f}\\%$)",
            fontsize=10.5,
            fontweight="bold",
        )
        axC.set_xlabel("Direct FE² Homogenization $(\\partial\\bar{S}/\\partial\\bar{C})_{ijkl}$")
        axC.set_ylabel("Analytical Backprop $(\\partial\\hat{S}/\\partial\\bar{C})_{ijkl}$")
        axC.grid(True, ls=":", alpha=0.5)
        axC.legend(loc="upper left", fontsize=8.5)

    out = REPO_ROOT / "docs" / "dnn_surrogate_validation.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle("Sobolev-Trained ResNet-1D-CNN Surrogate Parity Validation (Unit Cell 1 & Unit Cell 2)", fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved validation parity plot -> {out}")


if __name__ == "__main__":
    main()
