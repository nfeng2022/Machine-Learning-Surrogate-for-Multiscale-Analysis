"""CLI driver for generating RVE training/testing datasets via radial LHS homogenization.

Implements radial LHS sampling, uniform testing grid construction, and strain-driven
RVE homogenization dataset generation (Paper Section 4.1).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from fe2_surrogate.benchmarks import REPO_ROOT, load_rve_solver
from fe2_surrogate.data_generation import (
    generate_testing_dataset,
    generate_training_dataset,
    generate_uniform_test_grid,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate FE2 homogenization training/testing datasets.")
    parser.add_argument("--unit-cell", choices=["uc1", "uc2"], default="uc1")
    parser.add_argument("--n-paths", type=int, default=10, help="Number of radial LHS loading paths.")
    parser.add_argument("--nsteps-min", type=int, default=10, help="Steps on shortest loading path.")
    parser.add_argument("--lamb-min", type=float, default=0.5)
    parser.add_argument("--lamb-max", type=float, default=2.0)
    parser.add_argument("--test-grid", type=int, default=3, help="Points per axis for uniform test grid (0 to skip).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "rve_dataset.npz")
    args = parser.parse_args()

    solver = load_rve_solver(args.unit_cell)
    print(f"Generating radial LHS training dataset for {args.unit_cell} ({args.n_paths} paths)...")
    train_data = generate_training_dataset(
        solver,
        n_paths=args.n_paths,
        lamb_min=args.lamb_min,
        lamb_max=args.lamb_max,
        nsteps_min=args.nsteps_min,
        seed=args.seed,
    )
    print(
        f"  Generated {len(train_data['Cmac'])} training samples "
        f"(failed paths: {int(train_data['failed_paths'][0])})."
    )

    payload = {f"train_{k}": v for k, v in train_data.items()}
    if args.test_grid > 0:
        grid = generate_uniform_test_grid(
            n_lambda=args.test_grid,
            n_theta=args.test_grid,
            lamb_min=args.lamb_min,
            lamb_max=args.lamb_max,
        )
        print(f"Generating uniform testing dataset ({len(grid)} states)...")
        test_data = generate_testing_dataset(solver, grid)
        for k, v in test_data.items():
            payload[f"test_{k}"] = v

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)
    print(f"Saved dataset -> {args.output}")


if __name__ == "__main__":
    main()
