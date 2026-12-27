"""Backward-compatible entry point for PyTorch Sobolev surrogate training.

Delegates to :mod:`scripts.train_surrogate`, which implements all 5 DNN block
architectures (Paper Fig. 10), Regular MSE & Sobolev H1 training (Scaling
Strategies 1 & 2), MATLAB v7.3 HDF5 / .npz dataset loading, checkpointing,
and direct weight export for ``MultiscaleDNNSurrogate`` and MATLAB ``model_reconstruct.m``.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_surrogate import main

if __name__ == "__main__":
    main()
