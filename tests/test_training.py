"""Verification tests for PyTorch DNN architectures, Sobolev training, HDF5 loading, and NumPy export."""

from __future__ import annotations

from pathlib import Path
import h5py
import numpy as np
import pytest
import torch

from fe2_surrogate.benchmarks import DATA_DIR
from fe2_surrogate.io.mat_loader import load_testing_data, load_training_dataset
from fe2_surrogate.surrogate.architectures import ConstitutiveDNN
from fe2_surrogate.surrogate.numpy_model import MultiscaleDNNSurrogate
from fe2_surrogate.surrogate.training import (
    TrainingConfig,
    compute_batch_jacobian_colmajor,
    evaluate_trained_model,
    export_training_artifacts,
    train_constitutive_surrogate,
)


def test_all_five_architectures_parameter_counts_match_paper_table2() -> None:
    """Verify all 5 block types match Paper Table 2 trainable parameter counts."""
    # Paper Table 2: Block 1 & 2 = 13,523; Block 3, 4, 5 = 14,006
    expected = {
        "block1": 13_523,
        "block2": 13_523,
        "block3": 14_006,
        "block4": 14_006,
        "block5": 14_006,
    }
    x = torch.randn(5, 3, dtype=torch.float64)
    for btype, exp_params in expected.items():
        net = ConstitutiveDNN(block_type=btype, num_blocks=3, hidden_dim=80, num_filters=32, kernel_size=2).double()
        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        assert n_params == exp_params, f"{btype}: got {n_params}, expected {exp_params}"
        y = net(x)
        assert y.shape == (5, 3)


@pytest.mark.parametrize("block_type", ["block4", "block5"])
def test_pytorch_export_matches_numpy_forward_and_jacobian(block_type: str) -> None:
    """Verify exported PyTorch weights match pure-NumPy analytical forward & Jacobian to <1e-13."""
    torch.manual_seed(0)
    net = ConstitutiveDNN(block_type=block_type, num_blocks=3, hidden_dim=80, num_filters=32, kernel_size=2).double()
    net.eval()

    norm_stat = {
        "Cmac_mu": np.array([1.2, 0.05, 1.1], dtype=np.float64),
        "Cmac_std": np.array([0.4, 0.3, 0.45], dtype=np.float64),
        "Smac_mu": np.array([2.5, -0.4, 1.8], dtype=np.float64),
        "Smac_std": np.array([10.0, 5.0, 12.0], dtype=np.float64),
    }
    w_dict = net.export_numpy_weights()
    np_model = MultiscaleDNNSurrogate(weights_dict=w_dict, norm_dict=norm_stat, block_type=block_type)

    rng = np.random.default_rng(42)
    C_batch = rng.uniform(0.6, 1.8, size=(8, 3))
    S_np, CM_np = np_model.predict_batch(C_batch)

    C_norm = torch.tensor((C_batch - norm_stat["Cmac_mu"]) / norm_stat["Cmac_std"], dtype=torch.float64)
    S0_pt, J0_pt = compute_batch_jacobian_colmajor(net, C_norm)
    S_pt = S0_pt.detach().numpy() * norm_stat["Smac_std"] + norm_stat["Smac_mu"]
    scale = np.outer(norm_stat["Smac_std"], 1.0 / norm_stat["Cmac_std"]).reshape(-1, order="F")
    CM_pt = J0_pt.detach().numpy() * scale[None, :]

    assert np.allclose(S_np, S_pt, rtol=1e-13, atol=1e-13)
    assert np.allclose(CM_np, CM_pt, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("sobolev,strategy", [(False, 1), (True, 1), (True, 2)])
def test_sobolev_and_regular_training_smoke(sobolev: bool, strategy: int) -> None:
    """Verify training loop decreases loss smoothly for Regular, Sobolev-1, and Sobolev-2."""
    C, S, CM = load_testing_data(DATA_DIR / "models" / "unit_cell_1_3phase" / "testing_data.mat")
    cfg = TrainingConfig(
        block_type="block5",
        hidden_dim=16,
        num_filters=8,
        sobolev=sobolev,
        scaling_strategy=strategy,
        epochs=15,
        batch_size=32,
        lr=5e-3,
        seed=1,
    )
    res = train_constitutive_surrogate(C, S, CM, config=cfg)
    assert len(res.train_loss) == 15
    assert np.isfinite(res.train_loss[-1])
    assert res.train_loss[-1] < res.train_loss[0]


def test_hdf5_dataset_loader_and_checkpoint_export(tmp_path: Path) -> None:
    """Verify MATLAB v7.3 HDF5 loading (transposed layout), checkpoint/resume, and artifact export."""
    C, S, CM = load_testing_data(DATA_DIR / "models" / "unit_cell_1_3phase" / "testing_data.mat")
    h5_path = tmp_path / "synthetic_v73.mat"
    with h5py.File(h5_path, "w") as f:
        # Store in MATLAB v7.3 transposed column-major layout (D, N)
        f.create_dataset("Cmac_train", data=C[:70].T)
        f.create_dataset("Smac_train", data=S[:70].T)
        f.create_dataset("CMmac_train", data=CM[:70].T)
        f.create_dataset("Cmac_val", data=C[70:85].T)
        f.create_dataset("Smac_val", data=S[70:85].T)
        f.create_dataset("CMmac_val", data=CM[70:85].T)
        f.create_dataset("Cmac_test", data=C[85:].T)
        f.create_dataset("Smac_test", data=S[85:].T)
        f.create_dataset("CMmac_test", data=CM[85:].T)

    ds = load_training_dataset(h5_path)
    assert ds.C_train.shape == (70, 3)
    assert ds.CM_train is not None and ds.CM_train.shape == (70, 9)
    assert ds.C_val is not None and ds.C_val.shape == (15, 3)
    assert ds.C_test is not None and ds.C_test.shape == (15, 3)

    out_dir = tmp_path / "run_out"
    cfg = TrainingConfig(
        block_type="block5",
        hidden_dim=16,
        num_filters=8,
        sobolev=True,
        scaling_strategy=2,
        lambda_p=8e-4,
        lambda_zero=1e-4,
        epochs=8,
        batch_size=32,
        lr=5e-3,
        checkpoint_dir=str(out_dir),
        checkpoint_every=4,
        seed=7,
    )
    res = train_constitutive_surrogate(
        ds.C_train, ds.S_train, ds.CM_train, ds.C_val, ds.S_val, ds.CM_val, config=cfg
    )
    summary = export_training_artifacts(res, out_dir, ds.C_test, ds.S_test, ds.CM_test, save_plots=True)

    assert (out_dir / "best_model.pt").exists()
    assert (out_dir / "weights.mat").exists()
    assert (out_dir / "norm_stat.mat").exists()
    assert (out_dir / "training_history.csv").exists()
    assert (out_dir / "predictions_and_history.mat").exists()
    assert (out_dir / "training_curves.png").exists()
    assert (out_dir / "evaluation_parity.png").exists()
    assert summary["numpy_exported"] is True
    assert summary["fd_tangent_rel_err"] < 1e-7

    # Reload exported weights into pure-NumPy surrogate and check evaluation helper
    reloaded = MultiscaleDNNSurrogate(
        weights_path=out_dir / "weights.mat",
        norm_path=out_dir / "norm_stat.mat",
        block_type="block5",
    )
    S_np, _ = reloaded.predict_batch(ds.C_test)
    metrics = evaluate_trained_model(res.model, res.norm_stat, ds.C_test, ds.S_test, ds.CM_test)
    assert np.allclose(S_np, metrics["S_pred"], rtol=1e-12, atol=1e-12)

    # Verify resume from checkpoint runs remaining epochs cleanly
    cfg_resume = TrainingConfig(
        block_type="block5",
        hidden_dim=16,
        num_filters=8,
        sobolev=True,
        scaling_strategy=2,
        epochs=10,
        batch_size=32,
        lr=5e-3,
        resume_from=str(out_dir / "best_model.pt"),
        seed=7,
    )
    res2 = train_constitutive_surrogate(
        ds.C_train, ds.S_train, ds.CM_train, ds.C_val, ds.S_val, ds.CM_val, config=cfg_resume
    )
    assert len(res2.train_loss) >= 2
