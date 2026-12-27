"""Machine Learning Surrogates for Finite-Strain Multiscale (FE2) Analysis.

Python + PyTorch computational mechanics and SciML framework accompanying:
    N. Feng, G. Zhang, and K. Khandelwal,
    "Finite strain FE2 analysis with data-driven homogenization using deep
    neural networks", Computers & Structures, 263 (2022) 106742.
"""

from fe2_surrogate.surrogate.numpy_model import (
    MultiscaleDNNSurrogate,
    conv_1d,
    fc_layer,
    push_forward_stress_tangent,
)

__version__ = "2.0.0"

__all__ = [
    "MultiscaleDNNSurrogate",
    "conv_1d",
    "fc_layer",
    "push_forward_stress_tangent",
]
