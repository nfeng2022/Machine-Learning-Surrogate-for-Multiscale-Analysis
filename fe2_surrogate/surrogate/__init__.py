"""Deep neural network constitutive surrogates (NumPy analytical + PyTorch Sobolev training)."""

from fe2_surrogate.surrogate.numpy_model import (
    MultiscaleDNNSurrogate,
    conv_1d,
    fc_layer,
    push_forward_stress_tangent,
    rotate_deformation_gradient,
    rotate_stress_and_tangent,
)

__all__ = [
    "MultiscaleDNNSurrogate",
    "conv_1d",
    "fc_layer",
    "push_forward_stress_tangent",
    "rotate_deformation_gradient",
    "rotate_stress_and_tangent",
]
