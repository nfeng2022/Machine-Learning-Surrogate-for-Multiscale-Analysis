"""PyTorch implementations of all five DNN block architectures from Paper Fig. 10.

Architectures (Feng, Zhang & Khandelwal, Computers & Structures 263, 2022):
    - Block Type 1 (``block1``): Feedforward fully-connected (FC) layers
    - Block Type 2 (``block2``): FC + ResNet skip connection (after initial FC projection)
    - Block Type 3 (``block3``): FC + 2x Conv1D (no ResNet skip)
    - Block Type 4 (``block4``): FC -> Conv1D(ReLU) -> Conv1D(linear) + ResNet skip
    - Block Type 5 (``block5``): Conv1D(ReLU) -> Conv1D(linear) + ResNet skip -> FC

Includes exact weight export to the NumPy/MATLAB dictionary layout used by
``MultiscaleDNNSurrogate`` so trained models plug directly into the FE2 solver.
"""

from __future__ import annotations

from typing import Any, Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _SamePadConv1d(nn.Module):
    """1D convolution with TensorFlow/MATLAB-compatible asymmetric right-biased equal padding.

    For kernel_size=2 (npad=1), pads (0, 1) matching ``conv_1d.m`` and Keras ``padding='same'``.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 2) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        npad = kernel_size - 1
        self.pad_left = npad // 2 if (npad % 2 == 0) else (npad - 1) // 2
        self.pad_right = npad - self.pad_left
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=1, padding=0)
        nn.init.xavier_normal_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_left > 0 or self.pad_right > 0:
            x = F.pad(x, (self.pad_left, self.pad_right))
        return self.conv(x)


def _make_linear(in_dim: int, out_dim: int) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.xavier_normal_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class ConstitutiveDNN(nn.Module):
    """Unified constitutive DNN supporting all five architectures from Paper Section 4.2."""

    def __init__(
        self,
        block_type: str = "block5",
        num_blocks: int = 3,
        hidden_dim: int = 80,
        num_filters: int = 32,
        kernel_size: int = 2,
        in_dim: int = 3,
        out_dim: int = 3,
    ) -> None:
        super().__init__()
        if block_type not in ("block1", "block2", "block3", "block4", "block5"):
            raise ValueError(f"Unknown block_type '{block_type}'")
        self.block_type = block_type
        self.num_blocks = num_blocks
        self.hidden_dim = hidden_dim
        self.num_filters = num_filters
        self.kernel_size = kernel_size

        self.denses = nn.ModuleList()
        self.conv1s = nn.ModuleList()
        self.conv2s = nn.ModuleList()

        for i in range(num_blocks):
            d_in = in_dim if i == 0 else hidden_dim
            self.denses.append(_make_linear(d_in, hidden_dim))
            if block_type in ("block3", "block4", "block5"):
                self.conv1s.append(_SamePadConv1d(1, num_filters, kernel_size=kernel_size))
                self.conv2s.append(_SamePadConv1d(num_filters, 1, kernel_size=kernel_size))

        self.out_layer = _make_linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        if self.block_type == "block1":
            for dense in self.denses:
                h = F.relu(dense(h))
        elif self.block_type == "block2":
            h = F.relu(self.denses[0](h))
            for dense in self.denses[1:]:
                h = F.relu(dense(h)) + h
        elif self.block_type == "block3":
            for dense, c1, c2 in zip(self.denses, self.conv1s, self.conv2s):
                y = F.relu(dense(h))
                z = F.relu(c1(y.unsqueeze(1)))
                h = c2(z).squeeze(1)
        elif self.block_type == "block4":
            for dense, c1, c2 in zip(self.denses, self.conv1s, self.conv2s):
                y = F.relu(dense(h))
                z = F.relu(c1(y.unsqueeze(1)))
                h = c2(z).squeeze(1) + y
        elif self.block_type == "block5":
            for dense, c1, c2 in zip(self.denses, self.conv1s, self.conv2s):
                z = F.relu(c1(h.unsqueeze(1)))
                y_res = c2(z).squeeze(1) + h
                h = F.relu(dense(y_res))
        return self.out_layer(h)

    def export_numpy_weights(self) -> Dict[str, Any]:
        """Export Block 4 or Block 5 weights to the exact MATLAB/NumPy dictionary structure.

        PyTorch Linear weights are (out, in) -> transposed to (in, out).
        PyTorch Conv1d weights are (out_ch, in_ch, fs) -> transposed to (fs, in_ch, out_ch).
        """
        if self.block_type not in ("block4", "block5") or self.num_blocks != 3:
            raise ValueError("export_numpy_weights supports 3-block 'block4' and 'block5' architectures.")

        key_map = (
            ("block0", "dense_trainable", "conv1d_trainable", "conv1d_1_trainable"),
            ("block1", "dense_1_trainable", "conv1d_2_trainable", "conv1d_3_trainable"),
            ("block2", "dense_2_trainable", "conv1d_4_trainable", "conv1d_5_trainable"),
        )
        out: Dict[str, Any] = {}
        with torch.no_grad():
            for i, (bname, dkey, c1key, c2key) in enumerate(key_map):
                dw = self.denses[i].weight.detach().cpu().numpy().astype(np.float64).T
                db = self.denses[i].bias.detach().cpu().numpy().astype(np.float64)
                c1w = np.transpose(self.conv1s[i].conv.weight.detach().cpu().numpy().astype(np.float64), (2, 1, 0))
                c1b = self.conv1s[i].conv.bias.detach().cpu().numpy().astype(np.float64)
                c2w = np.transpose(self.conv2s[i].conv.weight.detach().cpu().numpy().astype(np.float64), (2, 1, 0))
                c2b = self.conv2s[i].conv.bias.detach().cpu().numpy().astype(np.float64)
                out[bname] = {
                    dkey + "0": dw,
                    dkey + "1": db,
                    c1key + "0": c1w,
                    c1key + "1": c1b,
                    c2key + "0": c2w,
                    c2key + "1": c2b,
                }
            out["last_layer_w"] = self.out_layer.weight.detach().cpu().numpy().astype(np.float64).T
            out["last_layer_b"] = self.out_layer.bias.detach().cpu().numpy().astype(np.float64)
        return out
