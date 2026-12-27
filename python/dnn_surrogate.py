"""Convenience wrapper for ``fe2_surrogate.surrogate.numpy_model.MultiscaleDNNSurrogate``."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fe2_surrogate.surrogate.numpy_model import (  # noqa: E402
    MultiscaleDNNSurrogate as _BaseSurrogate,
    conv_1d,
    fc_layer,
)

DEFAULT_MODEL_DIR = REPO_ROOT / "data" / "models" / "unit_cell_2_hex_flower"


class MultiscaleDNNSurrogate(_BaseSurrogate):
    """Default pure-NumPy analytical surrogate targeting Unit Cell 2 (Hexagonal Leaf RVE)."""

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_MODEL_DIR / "weights.mat",
        norm_path: str | Path = DEFAULT_MODEL_DIR / "norm_stat.mat",
        block_type: str = "block4",
    ) -> None:
        super().__init__(weights_path=weights_path, norm_path=norm_path, block_type=block_type)

    def evaluate_dataset(
        self, test_path: str | Path = DEFAULT_MODEL_DIR / "testing_data.mat"
    ):
        return super().evaluate_dataset(test_path=test_path)


__all__ = ["MultiscaleDNNSurrogate", "conv_1d", "fc_layer"]


if __name__ == "__main__":
    model = MultiscaleDNNSurrogate()
    res = model.evaluate_dataset()
    print(f"Evaluated {len(res['C_test'])} finite-strain test states (pure-NumPy analytical surrogate):")
    print(f"  Macroscopic Stress S      : R^2 = {res['r2_S']:.6f} | Rel. L2 Error = {100.0 * res['rel_S']:.4f}%")
    print(f"  Material Tangent CM=dS/dC : R^2 = {res['r2_CM']:.6f} | Rel. L2 Error = {100.0 * res['rel_CM']:.4f}%")
