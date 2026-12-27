"""Unified loaders for MATLAB .mat (v5 and v7.3/HDF5) model weights and datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple
import numpy as np
import scipy.io as sio


def load_model_weights(weights_path: str | Path) -> Dict[str, Any]:
    """Load trained DNN weights dictionary from a MATLAB ``.mat`` or NumPy ``.npz`` file."""
    path = Path(weights_path)
    if path.suffix == ".npz":
        raw = np.load(str(path), allow_pickle=True)
        if "model_weights" in raw:
            return raw["model_weights"].item()
        return {k: raw[k] for k in raw.files}

    mat = sio.loadmat(str(path), simplify_cells=True)
    if "model_weights" in mat:
        return mat["model_weights"]
    raise KeyError(f"'model_weights' not found in {path}")


def load_norm_stat(norm_path: str | Path) -> Dict[str, np.ndarray]:
    """Load input/output Z-score normalization statistics."""
    path = Path(norm_path)
    if path.suffix == ".npz":
        raw = np.load(str(path))
        return {k: np.asarray(raw[k], dtype=np.float64).reshape(-1) for k in raw.files}

    mat = sio.loadmat(str(path), simplify_cells=True)
    ns = mat["norm_stat"]
    return {
        "Cmac_mu": np.asarray(ns["Cmac_mu"], dtype=np.float64).reshape(3),
        "Cmac_std": np.asarray(ns["Cmac_std"], dtype=np.float64).reshape(3),
        "Smac_mu": np.asarray(ns["Smac_mu"], dtype=np.float64).reshape(3),
        "Smac_std": np.asarray(ns["Smac_std"], dtype=np.float64).reshape(3),
    }


def load_testing_data(test_path: str | Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load ``(Cmac_test, Smac_test, CMmac_test)`` from MATLAB ``testing_data.mat``."""
    mat = sio.loadmat(str(test_path))
    C = np.asarray(mat["Cmac_test"], dtype=np.float64)
    S = np.asarray(mat["Smac_test"], dtype=np.float64)
    CM = np.asarray(mat["CMmac_test"], dtype=np.float64)
    return C, S, CM
