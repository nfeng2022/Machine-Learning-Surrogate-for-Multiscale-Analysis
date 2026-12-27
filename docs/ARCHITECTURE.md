# Software Architecture & Mathematical Reference

This document describes the modular Python + PyTorch architecture of `fe2_surrogate` and the mathematical conventions implementing the finite-strain FE² surrogate modeling framework in:

> N. Feng, G. Zhang, and K. Khandelwal, *"Finite strain FE² analysis with data-driven homogenization using deep neural networks"*, *Computers & Structures*, Vol. 263, 106742, 2022.

---

## 1. Package Layout

```text
fe2_surrogate/
├── io/
│   ├── mesh_reader.py        # FEAP/Abaqus macro & multi-phase RVE mesh parser
│   └── mat_loader.py         # Unified HDF5 / .mat & .npz weight and dataset loader
├── fea/
│   ├── elements.py           # Vectorized 2D Q4 (2x2 Gauss) & T3 (1/3/4/6-pt) kinematics
│   ├── materials.py          # Vectorized regularized compressible Neo-Hookean law (IDs 1–4)
│   ├── rve_bc.py             # Periodic BC node pairing & Lagrange-multiplier matrices
│   ├── homogenization.py     # Microscale finite-strain computational homogenization solver
│   └── macro_solver.py       # Macroscale nonlinear FE² solver (DNN or direct homogenization)
├── surrogate/
│   ├── numpy_model.py        # Pure-NumPy analytical forward + matrix-free Jacobian engine
│   ├── architectures.py      # PyTorch Block Types 1–5 (Paper Fig. 10) + NumPy weight export
│   └── training.py           # Regular MSE & Sobolev (H¹) training, checkpointing, & evaluation
├── data_generation/
│   └── sampling.py           # Radial LHS path sampling, uniform test grid, RVE data driver
├── postprocess/
│   ├── metrics.py            # Error statistics, stretches, Cauchy/von Mises, nodal smoothing
│   └── vtk_exporter.py       # Zero-dependency VTK XML (.vtu) + ParaView (.pvd) exporter
└── benchmarks/
    └── configs.py            # Ready-to-run builders for all paper RVEs & structural BVPs
```

---

## 2. Module Overview

| Module | Primary Symbols | Responsibilities & Highlights |
| :--- | :--- | :--- |
| `fe2_surrogate/io/mesh_reader.py` | `MeshData`, `read_macro_mesh`, `read_unitcell_mesh` | Parses macro BVP and multi-phase RVE meshes with 0-indexed connectivity and merged boundary conditions |
| `fe2_surrogate/io/mat_loader.py` | `SurrogateDataset`, `load_training_dataset`, `load_model_weights`, `load_norm_stat` | Loads `.npz`, `.mat`, and HDF5 training/testing datasets and trained surrogate weights |
| `fe2_surrogate/fea/elements.py` | `ElementKinematics`, `build_element_kinematics` | Fully vectorized Q4 & T3 shape-function derivatives, quadrature weights, and `Bm` operators |
| `fe2_surrogate/fea/materials.py` | `neo_hookean_2d_batch`, `neo_hookean_3d` | Vectorized regularized compressible Neo-Hookean hyperelasticity with exact mixed tangent $`\mathbf{A} = \partial\mathbf{P}/\partial\mathbf{F}`$ |
| `fe2_surrogate/fea/rve_bc.py` | `PeriodicRVE`, `build_periodic_rve` | Periodic boundary pairing & Lagrange-multiplier matrices across 6 RVE topologies (`rectangular`, `rectangular_nocnode`, `hexagonal`, `hexagonal_vertical`, `parallelogram`, `parallelogram_nocnode`) |
| `fe2_surrogate/fea/homogenization.py` | `HomogenizationSolver`, `convert_fpa_to_cs_cm` | Vectorized NumPy microscale assembly + SciPy `splu` factorization, homogenized $`(\bar{\mathbf{P}}, \bar{\mathbf{A}})`$, and pull-back to $`(\bar{\mathbf{C}}, \bar{\mathbf{S}}, \partial\bar{\mathbf{S}}/\partial\bar{\mathbf{C}})`$ |
| `fe2_surrogate/data_generation/sampling.py` | `sample_radial_lhs_paths`, `generate_training_dataset`, `generate_testing_dataset` | Reproducible `np.random.Generator` radial LHS paths in stretch space and uniform testing grids |
| `fe2_surrogate/surrogate/numpy_model.py` | `MultiscaleDNNSurrogate`, `evaluate_constitutive_batch`, `rotate_*` | Pure-NumPy Block 4 & Block 5 inference with matrix-free batched BLAS Jacobian propagation and arbitrary rotation angle $`\alpha \in [0, 2\pi)`$ |
| `fe2_surrogate/surrogate/architectures.py` | `ConstitutiveDNN` | PyTorch implementations of all 5 block types from Paper Fig. 10 (exact Table 2 parameter counts) with exact NumPy weight export |
| `fe2_surrogate/surrogate/training.py` | `TrainingConfig`, `train_constitutive_surrogate`, `evaluate_trained_model`, `export_training_artifacts` | PyTorch 2.x Regular MSE & Sobolev H¹ training (Scaling Strategies 1 & 2), stress-free constraint, checkpointing/resume, Paper Table 3–6 metrics, and diagnostic plots |
| `fe2_surrogate/fea/macro_solver.py` | `MacroFE2Solver`, `MacroSolverConfig` | Nonlinear macroscale solver supporting fixed/adaptive load control and displacement control with tangent predictor in DNN or direct FE² mode |
| `fe2_surrogate/postprocess/` | `compute_field_relative_error`, `export_macro_series_vtu`, `export_rve_series_vtu` | Relative error statistics, bilinear GP-to-node smoothing, and zero-dependency ParaView `.vtu`/`.pvd` time-series export |

---

## 3. Tensor Ordering & Mathematical Conventions

- **Column-major 2D tensor flattening**:

```math
\mathrm{vec}(\mathbf{F}) = [F_{11},\; F_{21},\; F_{12},\; F_{22}]^\top, \qquad \mathrm{vec}(\mathbf{P}) = [P_{11},\; P_{21},\; P_{12},\; P_{22}]^\top
```

- **Symmetric 3-component material vectors**:

```math
\bar{\mathbf{C}}_{\mathrm{sym}} = [\bar{C}_{11},\; \bar{C}_{21},\; \bar{C}_{22}]^\top, \qquad \bar{\mathbf{S}}_{\mathrm{sym}} = [\bar{S}_{11},\; \bar{S}_{21},\; \bar{S}_{22}]^\top
```

- **Material tangent Jacobian** $`\bar{\mathbb{C}}_M = \partial \bar{\mathbf{S}}_{\mathrm{sym}} / \partial \bar{\mathbf{C}}_{\mathrm{sym}} \in \mathbb{R}^{3\times 3}`$ flattened column-major into $`\mathbb{R}^9`$.

- **Push-forward** (Paper Eq. 13):

```math
\bar{\mathbf{P}} = \bar{\mathbf{F}}\bar{\mathbf{S}}, \qquad \bar{\mathbf{A}} = (\bar{\mathbf{S}}^\top \otimes \mathbf{I}_2) + (\mathbf{I}_2 \otimes \bar{\mathbf{F}})\,\bar{\mathbb{C}}\,(\mathbf{I}_2 \otimes \bar{\mathbf{F}}^\top), \qquad \bar{\mathbb{C}} = 2\frac{\partial \bar{\mathbf{S}}}{\partial \bar{\mathbf{C}}}
```

- **Microstructure rotation** by angle $`\alpha`$ (Paper Eqs. 57–58):

```math
\bar{\mathbf{F}}' = \mathbf{Q}(\alpha)^\top \bar{\mathbf{F}} \mathbf{Q}(\alpha), \qquad \bar{\mathbf{P}} = \mathbf{Q}(\alpha)\bar{\mathbf{P}}'\mathbf{Q}(\alpha)^\top, \qquad \bar{\mathbf{A}} = \mathbf{Q}_m \bar{\mathbf{A}}' \mathbf{Q}_m^\top, \qquad \mathbf{Q}_m = \mathbf{Q}(\alpha)\otimes\mathbf{Q}(\alpha)
```

---

## 4. Matrix-Free Analytical Jacobian Propagation

Rather than explicitly materializing dense `(n * n_co, n * n_ci)` Toeplitz matrices (e.g., `2560 × 80`) for each 1D convolutional layer, `MultiscaleDNNSurrogate.predict_batch` in `fe2_surrogate/surrogate/numpy_model.py` pushes the `(B, n, 3, n_ci)` Jacobian tensor directly through the `kernel_size=2` filter taps via batched BLAS matrix products and elementwise ReLU masking. This produces the **exact analytical Jacobian** (verified to $`< 10^{-13}`$ vs. PyTorch autograd and $`< 10^{-8}`$ vs. central finite differences) while running **>50× faster** across all macroscopic Gauss points simultaneously.
