"""CPU efficiency benchmark: DNN surrogate vs direct computational homogenization (Paper Section 4.7).

Evaluates F = Q(theta) diag(1 + 2*lam, 1 - lam) Q(theta)^T for lam in [0.1, 0.2, 0.3, 0.4, 0.5]
and theta in {0 deg, 45 deg} on both Unit Cell 1 (2012 Q4) and Unit Cell 2 (14008 T3).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import numpy as np

from fe2_surrogate.benchmarks import REPO_ROOT, load_rve_solver, load_surrogate


def run_cpu_benchmark(n_dnn_repeats: int = 200) -> dict:
    lams = [0.1, 0.2, 0.3, 0.4, 0.5]
    thetas_deg = [0.0, 45.0]
    summary = {}

    for uc in ("uc1", "uc2"):
        surr = load_surrogate(uc)
        rve = load_rve_solver(uc, ini_incr=0.2, max_incr=0.5)
        # Warm up NumPy/SciPy
        _ = surr.evaluate_constitutive(np.eye(2))
        uc_data = {}

        print(f"\n=== CPU Benchmark: {uc.upper()} ({rve.mesh.nele} elements, {rve.mesh.nnodes} nodes) ===")
        for th_deg in thetas_deg:
            th = np.deg2rad(th_deg)
            c, s = np.cos(th), np.sin(th)
            Q = np.array([[c, -s], [s, c]])
            t_dnn_list, t_homo_list, speedup_list, err_P_list = [], [], [], []

            for lam in lams:
                Lam = np.diag([1.0 + 2.0 * lam, 1.0 - lam])
                F = Q @ Lam @ Q.T

                t0 = time.perf_counter()
                for _ in range(n_dnn_repeats):
                    P_dnn, A_dnn = surr.evaluate_constitutive(F)
                t_dnn = (time.perf_counter() - t0) / n_dnn_repeats

                t1 = time.perf_counter()
                hres = rve.solve(F)
                t_homo = time.perf_counter() - t1

                speedup = t_homo / max(t_dnn, 1e-12)
                rel_P = 100.0 * float(np.linalg.norm(P_dnn - hres.P_mac) / np.linalg.norm(hres.P_mac))
                t_dnn_list.append(t_dnn)
                t_homo_list.append(t_homo)
                speedup_list.append(speedup)
                err_P_list.append(rel_P)

                print(
                    f"  theta={th_deg:4.1f} deg | lam={lam:.1f} | "
                    f"DNN={t_dnn*1e3:6.3f} ms | Homo={t_homo*1e3:8.1f} ms | "
                    f"Speedup={speedup:7.0f}x | Rel err P={rel_P:.3f}%"
                )

            uc_data[f"theta_{int(th_deg)}"] = {
                "lams": np.array(lams),
                "t_dnn": np.array(t_dnn_list),
                "t_homo": np.array(t_homo_list),
                "speedup": np.array(speedup_list),
                "err_P_pct": np.array(err_P_list),
            }
        summary[uc] = uc_data
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark DNN surrogate speedup vs direct RVE homogenization.")
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--save-npz", type=Path, default=None)
    args = parser.parse_args()

    res = run_cpu_benchmark(n_dnn_repeats=args.repeats)
    if args.save_npz is not None:
        args.save_npz.parent.mkdir(parents=True, exist_ok=True)
        flat = {}
        for uc, d in res.items():
            for th, sub in d.items():
                for k, v in sub.items():
                    flat[f"{uc}_{th}_{k}"] = v
        np.savez(args.save_npz, **flat)
        print(f"\nSaved timing summary -> {args.save_npz}")


if __name__ == "__main__":
    main()
