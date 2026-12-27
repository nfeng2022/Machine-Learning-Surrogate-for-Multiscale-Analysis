"""Reproduce Paper Sections 4.4–4.5: DNN architecture & Regular vs. Sobolev comparison study.

Trains and benchmarks all 5 DNN block types from Paper Fig. 10 (``block1``–``block5``)
and compares Regular MSE against Sobolev H1 training (Scaling Strategies 1 & 2),
printing a formatted table matching Paper Tables 2–6.

Example
-------
    python scripts/run_architecture_study.py --dataset /path/to/rve_3phase_CSCM.mat --epochs 500
    python scripts/run_architecture_study.py --quick-demo --epochs 60
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

from fe2_surrogate.benchmarks import DATA_DIR, REPO_ROOT
from fe2_surrogate.io.mat_loader import load_training_dataset
from fe2_surrogate.surrogate.training import (
    TrainingConfig,
    evaluate_trained_model,
    export_training_artifacts,
    train_constitutive_surrogate,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare DNN architectures (Block 1–5) and Regular vs. Sobolev H1 training.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", type=Path, default=None, help="Path to .mat (v5/v7.3 HDF5) or .npz dataset.")
    parser.add_argument("--quick-demo", action="store_true", help="Run fast smoke comparison on UC1 test states.")
    parser.add_argument("--unit-cell", choices=["uc1", "uc2"], default="uc1")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lambda-p", type=float, default=8e-4)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "architecture_study")
    args = parser.parse_args()

    if args.dataset is None or args.quick_demo:
        uc_folder = "unit_cell_1_3phase" if args.unit_cell == "uc1" else "unit_cell_2_hex_flower"
        ds = load_training_dataset(DATA_DIR / "models" / uc_folder / "testing_data.mat")
        batch_size = min(args.batch_size, max(16, len(ds.C_train) // 4))
    else:
        ds = load_training_dataset(
            args.dataset,
            max_train_samples=args.max_train_samples,
            max_eval_samples=args.max_eval_samples,
        )
        batch_size = args.batch_size

    C_test = ds.C_test if ds.C_test is not None else ds.C_train
    S_test = ds.S_test if ds.S_test is not None else ds.S_train
    CM_test = ds.CM_test if ds.CM_test is not None else ds.CM_train

    # Paper Tables 2–5 benchmark matrix: Blocks 1–5 (Regular) + Blocks 4–5 (Sobolev S1 & S2)
    experiments: List[Tuple[str, str, bool, int]] = [
        ("block1_regular", "block1", False, 1),
        ("block2_regular", "block2", False, 1),
        ("block3_regular", "block3", False, 1),
        ("block4_regular", "block4", False, 1),
        ("block5_regular", "block5", False, 1),
        ("block4_sobolev_s1", "block4", True, 1),
        ("block4_sobolev_s2", "block4", True, 2),
        ("block5_sobolev_s1", "block5", True, 1),
        ("block5_sobolev_s2", "block5", True, 2),
    ]

    rows = []
    for name, btype, use_sobolev, strat in experiments:
        print(f"\n>>> Running [{name}] ...")
        cfg = TrainingConfig(
            block_type=btype,
            sobolev=use_sobolev,
            scaling_strategy=strat,
            lambda_p=args.lambda_p,
            batch_size=batch_size,
            epochs=args.epochs,
            device=args.device,
            dtype=args.dtype,
            checkpoint_dir=str(args.output_dir / name),
            checkpoint_every=0,
        )
        res = train_constitutive_surrogate(
            ds.C_train,
            ds.S_train,
            ds.CM_train,
            C_val=ds.C_val,
            S_val=ds.S_val,
            CM_val=ds.CM_val,
            config=cfg,
            verbose=False,
        )
        export_training_artifacts(
            res,
            output_dir=args.output_dir / name,
            C_test=C_test,
            S_test=S_test,
            CM_test=CM_test,
            save_plots=True,
        )
        m = evaluate_trained_model(res.model, res.norm_stat, C_test, S_test, CM_test)
        rows.append((name, m, res.elapsed_seconds))

    print("\n" + "=" * 108)
    print(
        f"{'Experiment':<20} | {'Params':>7} | {'S Rel L2':>9} | {'dS/dC L2':>9} | "
        f"{'<5%':>6} | {'<2%':>6} | {'<1%':>6} | {'<0.5%':>6} | {'Time(s)':>7}"
    )
    print("-" * 108)
    for name, m, dt in rows:
        cm_str = f"{m['rel_l2_CM_pct']:8.2f}%" if "rel_l2_CM_pct" in m else "      N/A"
        print(
            f"{name:<20} | {m['n_params']:>7,} | {m['rel_l2_S_pct']:8.3f}% | {cm_str} | "
            f"{m['pct_below_5']:5.2f}% | {m['pct_below_2']:5.2f}% | "
            f"{m['pct_below_1']:5.2f}% | {m['pct_below_05']:5.2f}% | {dt:7.1f}"
        )
    print("=" * 108)


if __name__ == "__main__":
    main()
