"""Unified loaders for MATLAB .mat (v5 and v7.3/HDF5) and NumPy .npz weights and datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import h5py
import numpy as np
import scipy.io as sio


@dataclass
class SurrogateDataset:
    """Container for train / validation / test constitutive homogenization datasets."""

    C_train: np.ndarray
    S_train: np.ndarray
    CM_train: Optional[np.ndarray] = None
    C_val: Optional[np.ndarray] = None
    S_val: Optional[np.ndarray] = None
    CM_val: Optional[np.ndarray] = None
    C_test: Optional[np.ndarray] = None
    S_test: Optional[np.ndarray] = None
    CM_test: Optional[np.ndarray] = None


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


def _orient_samples(arr: np.ndarray, expected_cols: int) -> np.ndarray:
    """Ensure 2D array has shape ``(N, expected_cols)`` (handles HDF5 MATLAB transpose)."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"Expected 2D array with {expected_cols} columns, got shape {a.shape}")
    if a.shape[1] == expected_cols:
        return a
    if a.shape[0] == expected_cols:
        return np.ascontiguousarray(a.T)
    raise ValueError(f"Cannot orient array of shape {a.shape} to (*, {expected_cols})")


def _read_h5_split(
    h5f: h5py.File, key: str, expected_cols: int, max_rows: Optional[int]
) -> Optional[np.ndarray]:
    if key not in h5f:
        return None
    ds = h5f[key]
    if ds.ndim != 2:
        return None
    # MATLAB v7.3 HDF5 stores (N, D) as (D, N)
    if ds.shape[0] == expected_cols and ds.shape[1] != expected_cols:
        arr = ds[:, :max_rows] if max_rows is not None else ds[:]
        return np.ascontiguousarray(np.asarray(arr, dtype=np.float64).T)
    arr = ds[:max_rows, :] if max_rows is not None else ds[:]
    return _orient_samples(arr, expected_cols)


def load_training_dataset(
    dataset_path: str | Path,
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
) -> SurrogateDataset:
    """Load training/validation/testing constitutive dataset from ``.npz`` or MATLAB ``.mat`` (v5 or v7.3 HDF5).

    Supported schemas:
      - MATLAB v7.3 / v5 training archives (e.g. ``rve_3phase_CSCM.mat``):
        ``Cmac_train``, ``Smac_train``, ``CMmac_train`` (+ optional ``*_val``, ``*_test``)
      - ``run_data_generation.py`` NumPy archives (``.npz``):
        ``train_Cmac``, ``train_Smac``, ``train_CMmac`` (+ optional ``val_*``, ``test_*``)
      - Single-split test archives (``testing_data.mat``):
        ``Cmac_test``, ``Smac_test``, ``CMmac_test`` (returned as train split so smoke runs work)
    """
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if path.suffix == ".npz":
        raw = np.load(str(path))
        keys = set(raw.files)

        def _pick(candidates: Tuple[str, ...], cols: int, limit: Optional[int]) -> Optional[np.ndarray]:
            for k in candidates:
                if k in keys:
                    arr = _orient_samples(raw[k], cols)
                    return arr[:limit] if limit is not None else arr
            return None

        C_tr = _pick(("Cmac_train", "train_Cmac", "C_train", "C"), 3, max_train_samples)
        S_tr = _pick(("Smac_train", "train_Smac", "S_train", "S"), 3, max_train_samples)
        CM_tr = _pick(("CMmac_train", "train_CMmac", "CM_train", "CM"), 9, max_train_samples)
        if C_tr is None or S_tr is None:
            raise KeyError(f"Could not find training C/S arrays in {path}; keys={sorted(keys)}")
        return SurrogateDataset(
            C_train=C_tr,
            S_train=S_tr,
            CM_train=CM_tr,
            C_val=_pick(("Cmac_val", "val_Cmac", "C_val"), 3, max_eval_samples),
            S_val=_pick(("Smac_val", "val_Smac", "S_val"), 3, max_eval_samples),
            CM_val=_pick(("CMmac_val", "val_CMmac", "CM_val"), 9, max_eval_samples),
            C_test=_pick(("Cmac_test", "test_Cmac", "C_test"), 3, max_eval_samples),
            S_test=_pick(("Smac_test", "test_Smac", "S_test"), 3, max_eval_samples),
            CM_test=_pick(("CMmac_test", "test_CMmac", "CM_test"), 9, max_eval_samples),
        )

    # Try MATLAB v7.3 HDF5 first (zero extra deps beyond h5py)
    if h5py.is_hdf5(str(path)):
        with h5py.File(str(path), "r") as f:
            C_tr = _read_h5_split(f, "Cmac_train", 3, max_train_samples)
            S_tr = _read_h5_split(f, "Smac_train", 3, max_train_samples)
            CM_tr = _read_h5_split(f, "CMmac_train", 9, max_train_samples)
            if C_tr is None or S_tr is None:
                C_tr = _read_h5_split(f, "Cmac_test", 3, max_train_samples)
                S_tr = _read_h5_split(f, "Smac_test", 3, max_train_samples)
                CM_tr = _read_h5_split(f, "CMmac_test", 9, max_train_samples)
                if C_tr is None or S_tr is None:
                    raise KeyError(f"Missing Cmac_train/Smac_train in HDF5 file {path}; keys={list(f.keys())}")
                return SurrogateDataset(C_train=C_tr, S_train=S_tr, CM_train=CM_tr)
            return SurrogateDataset(
                C_train=C_tr,
                S_train=S_tr,
                CM_train=CM_tr,
                C_val=_read_h5_split(f, "Cmac_val", 3, max_eval_samples),
                S_val=_read_h5_split(f, "Smac_val", 3, max_eval_samples),
                CM_val=_read_h5_split(f, "CMmac_val", 9, max_eval_samples),
                C_test=_read_h5_split(f, "Cmac_test", 3, max_eval_samples),
                S_test=_read_h5_split(f, "Smac_test", 3, max_eval_samples),
                CM_test=_read_h5_split(f, "CMmac_test", 9, max_eval_samples),
            )

    # Standard MATLAB v5 .mat
    mat = sio.loadmat(str(path))
    if "Cmac_train" in mat and "Smac_train" in mat:
        def _v5(key: str, cols: int, limit: Optional[int]) -> Optional[np.ndarray]:
            if key not in mat:
                return None
            arr = _orient_samples(mat[key], cols)
            return arr[:limit] if limit is not None else arr

        return SurrogateDataset(
            C_train=_v5("Cmac_train", 3, max_train_samples),
            S_train=_v5("Smac_train", 3, max_train_samples),
            CM_train=_v5("CMmac_train", 9, max_train_samples),
            C_val=_v5("Cmac_val", 3, max_eval_samples),
            S_val=_v5("Smac_val", 3, max_eval_samples),
            CM_val=_v5("CMmac_val", 9, max_eval_samples),
            C_test=_v5("Cmac_test", 3, max_eval_samples),
            S_test=_v5("Smac_test", 3, max_eval_samples),
            CM_test=_v5("CMmac_test", 9, max_eval_samples),
        )

    if "Cmac_test" in mat and "Smac_test" in mat:
        C = _orient_samples(mat["Cmac_test"], 3)
        S = _orient_samples(mat["Smac_test"], 3)
        CM = _orient_samples(mat["CMmac_test"], 9) if "CMmac_test" in mat else None
        if max_train_samples is not None:
            C, S = C[:max_train_samples], S[:max_train_samples]
            CM = CM[:max_train_samples] if CM is not None else None
        return SurrogateDataset(C_train=C, S_train=S, CM_train=CM)

    raise KeyError(f"Unrecognized .mat dataset schema in {path}; keys={sorted(mat.keys())}")
