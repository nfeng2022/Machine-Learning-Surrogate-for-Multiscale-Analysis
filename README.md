# Machine Learning Surrogates for Finite-Strain Multiscale (FE²) Analysis

[![Paper DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.compstruc.2022.106742-1E3A5F)](https://doi.org/10.1016/j.compstruc.2022.106742)
[![Journal](https://img.shields.io/badge/Computers%20%26%20Structures-Vol.%20263%20(2022)-0F766E)](https://www.sciencedirect.com/science/article/pii/S0045794922000025)
[![Python](https://img.shields.io/badge/Python-3.10%2B%20(NumPy%20%7C%20SciPy%20%7C%20PyTorch)-2563EB)](#quick-start)
[![ParaView](https://img.shields.io/badge/Visualization-ParaView%20VTK%20(.vtu%20%2F%20.pvd)-7C3AED)](docs/PARAVIEW_GUIDE.md)
[![Tests](https://github.com/nfeng2022/Machine-Learning-Surrogate-for-Multiscale-Analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/nfeng2022/Machine-Learning-Surrogate-for-Multiscale-Analysis/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A complete, end-to-end **Python + PyTorch + ParaView** computational mechanics and scientific machine learning (SciML) framework for **finite-strain two-scale computational homogenization (FE²)** accelerated by **Sobolev-trained ResNet-1D-CNN constitutive surrogates** with **exact analytical material tangent backpropagation**.

This repository accompanies and reproduces the full research study in:

> **Nan Feng, Guodong Zhang, and Kapil Khandelwal**, *"Finite strain FE² analysis with data-driven homogenization using deep neural networks"*, *Computers & Structures*, Vol. 263, 106742, 2022. DOI: [10.1016/j.compstruc.2022.106742](https://doi.org/10.1016/j.compstruc.2022.106742) *(paper PDF archived in `paper/`)*.

---

## Visual Highlights (ParaView Multiscale Animations)

### 1. Shallow Arch Snap-Through Buckling (Unit Cell 1 — 3-Phase Periodic Composite)
Nonlinear finite-strain snap-through instability under crown displacement control (52 load steps), comparing the Python DNN surrogate against direct FE² homogenization across peak (State A), softening trough (State B), and inverted (State C) configurations:

![Shallow Arch Snap-Through Buckling Animation](docs/animations/shallow_arch_snapthrough.gif)

### 2. Anisotropic Cook's Membrane (0° vs. 90° Microstructure Rotation) & Zoomed Point-A RVE
Frame-indifferent constitutive evaluation with arbitrary microstructure orientation $`\alpha`$ via $`\bar{\mathbf{F}}' = \mathbf{Q}(\alpha)^\top \bar{\mathbf{F}} \mathbf{Q}(\alpha)`$, rendered side-by-side with **tracked Point A** (Paper Figs. 24, 29, 34) and the synchronized 2×2 periodic 3-phase RVE deforming at Point A:

![Cook's Membrane Rotation and Point-A RVE Animation](docs/animations/cooks_membrane_rotation.gif)

### 3. Multiscale Arch Bridge with Hexagonal Leaf-Inclusion RVE (Unit Cell 2)
Full symmetric arch structure (629×2 Q4 macro elements) with **tracked Point A** (Paper Figs. 35 & 40) powered by a 2-phase periodic hexagonal clover/leaf microstructure (14,008 T3 micro elements per RVE), achieving **9,439× – 23,389× speedup** per Gauss point over direct homogenization:

![Arch Bridge and Hexagonal Flower RVE Animation](docs/animations/arch_bridge_multiscale.gif)

### 4. Periodic Microscale Homogenization Modes (Unit Cell 1 & Unit Cell 2)
Direct vectorized Python finite-strain computational homogenization of 2×2 periodic lattices under uniaxial tension, simple shear, and pure shear / compression:

![Periodic RVE Homogenization Deformation Modes](docs/animations/rve_homogenization_modes.gif)

---

## Table of Contents

1. [What's Inside (Full MATLAB → Python Port)](#whats-inside-full-matlab--python-port)
2. [Methodology & Surrogate Architecture](#methodology--surrogate-architecture)
3. [Surrogate Model Training (PyTorch Sobolev)](#surrogate-model-training-pytorch-sobolev)
4. [Quantitative Verification & Benchmarks](#quantitative-verification--benchmarks)
5. [Dependencies](#dependencies)
6. [Quick Start](#quick-start)
7. [Repository Structure](#repository-structure)
8. [Verification & Tests](#verification--tests)
9. [Citation](#citation)
10. [License](#license)

---

## What's Inside (Full MATLAB → Python Port)

All MATLAB (`CPSSL-FEA`) and legacy TensorFlow 1.x scripts from the research study have been converted into a modular, fully vectorized, tested Python package (`fe2_surrogate`) with native ParaView `.vtu`/`.pvd` visualization:

- **Microscale Computational Homogenization (`fe2_surrogate/fea/homogenization.py`, `rve_bc.py`, `materials.py`, `elements.py`)**:
  - Vectorized 2D plane-strain finite-strain assembly for **Q4** (4-node bilinear quad) and **T3** (3-node linear triangle) meshes with regularized compressible Neo-Hookean hyperelastic phases: $`\psi = \frac{1}{2}\kappa(J-1)^2 + \frac{\mu}{2}(\hat{I}_1 - 3)`$.
  - Exact Lagrange-multiplier periodic boundary conditions supporting **6 periodic RVE topologies** (rectangular, hexagonal, vertical-hexagonal, and parallelogram, including corner-node-free variants), computing exact homogenized 1st PK stress $`\bar{\mathbf{P}} = \frac{1}{V}\mathbf{L}_{\mathrm{mat}}^\top \boldsymbol{\mu}`$ and mixed tangent $`\bar{\mathbf{A}} = -\frac{1}{V}\hat{\mathbf{L}}_{\mathrm{mat}}^\top \mathbf{J}_T^{-1} \hat{\mathbf{L}}_{\mathrm{mat}}`$.
- **Radial LHS & Uniform Grid Dataset Generation (`fe2_surrogate/data_generation/sampling.py`)**:
  - Latin Hypercube Sampling in $`(\alpha, \theta) \in [0, 2\pi) \times [0, \pi/2)`$ with proportional radial ray-to-box step allocation in principal stretch space $`[\bar{\lambda}_{\min}, \bar{\lambda}_{\max}]^2 = [0.5, 2.0]^2`$, plus uniform $`(\bar{\lambda}_1, \bar{\lambda}_2, \theta)`$ testing grids.
- **Pure-NumPy Analytical DNN Surrogate (`fe2_surrogate/surrogate/numpy_model.py`)**:
  - Supports both **Block Type 4** and **Block Type 5** ResNet-1D-CNN architectures with **matrix-free batched forward-mode analytical Jacobian propagation** (`< 1e-8` vs. central FD, `< 1e-13` vs. PyTorch autograd), automatic frame indifference via $`(\bar{\mathbf{C}}, \bar{\mathbf{S}})`$, and exact microstructure rotation $`\mathbf{Q}(\alpha)`$.
- **Modern PyTorch Sobolev (H¹) Training Suite (`fe2_surrogate/surrogate/architectures.py`, `training.py`, `scripts/train_surrogate.py`, `scripts/run_architecture_study.py`, `python/train_surrogate.py`)**:
  - Implements **all 5 DNN architectures** from Paper Fig. 10 (exact Table 2 parameter counts: `13,523` / `14,006`), Regular MSE loss, and **Sobolev H¹ derivative-constrained training** with both **Scaling Strategy 1** (full-dataset, Eq. 43) and **Scaling Strategy 2** (mini-batch, Eq. 45), optional stress-free reference regularization, MATLAB v7.3 HDF5 & `.npz` dataset loading, best-model checkpointing/resume, CSV logging, Paper Table 3–6 error statistics, plots, and direct weight export to `.mat`/NumPy format.
- **Macroscale Nonlinear FE² Solver (`fe2_surrogate/fea/macro_solver.py`)**:
  - Adaptive and fixed-step Newton-Raphson (load control and displacement control with tangent predictor) supporting both **DNN surrogate** and **direct nested homogenization** modes, preserving quadratic NR convergence (3–5 iterations to $`< 10^{-12}`$ energy norm).
- **ParaView Visualization Pipeline (`fe2_surrogate/postprocess/vtk_exporter.py`, `scripts/render_paraview.py`, `scripts/build_animations.py`)**:
  - Zero-dependency VTK XML (`.vtu`) and time-series `.pvd` exporter for macro meshes (with nodal displacements, $`\bar{\mathbf{F}}`$, $`\bar{\mathbf{P}}`$, von Mises stress, $`J`$, stretches, and pointwise error contours) and periodically tiled $`N_x \times N_y`$ RVEs, plus headless `pvpython` rendering with tracked integration-point markers.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete file-by-file MATLAB/TF1-to-Python mapping and [docs/PARAVIEW_GUIDE.md](docs/PARAVIEW_GUIDE.md) for ParaView usage.

---

## Methodology & Surrogate Architecture

To enforce **frame indifference (objectivity)** automatically without data augmentation, the surrogate operates on the symmetric material tensor pair $`(\bar{\mathbf{C}}, \bar{\mathbf{S}})`$ with $`\bar{\mathbf{C}} = \bar{\mathbf{F}}^\top \bar{\mathbf{F}}`$ and recovers macroscopic 1st PK stress and mixed tangent via exact push-forward:

```math
\bar{\mathbf{S}} = \mathcal{N}_\theta(\bar{\mathbf{C}}), \qquad
\bar{\mathbf{P}} = \bar{\mathbf{F}}\bar{\mathbf{S}}, \qquad
\bar{\mathbf{A}} = (\bar{\mathbf{S}}^\top \otimes \mathbf{I}_2) + (\mathbf{I}_2 \otimes \bar{\mathbf{F}})\left(2\frac{\partial \bar{\mathbf{S}}}{\partial \bar{\mathbf{C}}}\right)(\mathbf{I}_2 \otimes \bar{\mathbf{F}}^\top)
```

![Frame-Indifferent Constitutive Surrogate & Matrix-Free Analytical Tangent Pipeline](docs/surrogate_architecture.png)

---

## Surrogate Model Training (PyTorch Sobolev)

The legacy TensorFlow 1.x Sobolev training and post-processing scripts (`3denseconv_derivative_constraint_*.py`, `post_process_trained_model*.py`) have been completely modernized into a float64-accurate PyTorch 2.x training pipeline:

- **Primary CLI:** `scripts/train_surrogate.py` (also mirrored at `python/train_surrogate.py`)
- **Paper Tables 2–6 Architecture Study:** `scripts/run_architecture_study.py`
- **Core Modules:** `fe2_surrogate/surrogate/architectures.py`, `fe2_surrogate/surrogate/training.py`, `fe2_surrogate/io/mat_loader.py`

### Sobolev Loss & Derivative Scaling Strategies (Paper Eqs. 30 & 43–45)

Given training triples $`(\bar{\mathbf{C}}^{(r)}, \bar{\mathbf{S}}^{(r)}, \bar{\mathbb{C}}_M^{(r)})`$ with $`\bar{\mathbb{C}}_M = \partial\bar{\mathbf{S}} / \partial\bar{\mathbf{C}} \in \mathbb{R}^{3\times 3}`$, the Sobolev $`H^1`$ objective jointly supervises normalized stresses and chain-rule-recovered exact autograd Jacobians:

```math
\mathcal{L}_c(\theta) = \frac{1}{s_b}\sum_{r=1}^{s_b} \left\| \hat{\mathbf{S}}(\hat{\mathbf{C}}^{(r)}; \theta) - \hat{\mathbf{S}}^{(r)} \right\|_2^2 + \lambda_p \frac{1}{s_b}\sum_{r=1}^{s_b} \left\| \widetilde{\mathbf{J}}(\hat{\mathbf{C}}^{(r)}; \theta) - \widetilde{\mathbb{C}}_M^{(r)} \right\|_F^2
```

- **Scaling Strategy 1 (`--scaling-strategy 1`, Eq. 43):** Z-score normalizes predicted and target $`\partial\bar{\mathbf{S}}/\partial\bar{\mathbf{C}}`$ using full-dataset statistics.
- **Scaling Strategy 2 (`--scaling-strategy 2`, Eq. 45, paper default):** Z-score normalizes predicted and target $`\partial\bar{\mathbf{S}}/\partial\bar{\mathbf{C}}`$ per mini-batch, achieving the best generalization across all error thresholds.
- **Optional stress-free constraint (`--lambda-zero`):** Penalizes nonzero stress at the undeformed state $`\bar{\mathbf{C}}_0 = [1, 0, 1]^\top`$.

### Supported Architectures (Paper Fig. 10 & Table 2)

| CLI Flag (`--block-type`) | Block Composition (3 Repeated Blocks, 80 Neurons, 32 Filters, k=2) | Trainable Parameters | NumPy/MATLAB Export |
| :--- | :--- | :---: | :---: |
| `block1` | Feedforward FC (`Dense → ReLU`) | `13,523` | PyTorch `.pt` |
| `block2` | Residual FC (`Dense → ReLU + Skip`) | `13,523` | PyTorch `.pt` |
| `block3` | `FC → Conv1D(32, ReLU) → Conv1D(1)` (no skip) | `14,006` | PyTorch `.pt` |
| `block4` | `FC → Conv1D(32, ReLU) → Conv1D(1) + Skip` | `14,006` | `.pt` + `weights.mat` / `norm_stat.mat` |
| `block5` *(Paper Best)* | `Conv1D(32, ReLU) → Conv1D(1) + Skip → FC` | `14,006` | `.pt` + `weights.mat` / `norm_stat.mat` |

### Training Commands & Exported Artifacts

```bash
# 1. Quick end-to-end Sobolev H1 demo (runs in seconds on archived UC1 states)
python scripts/train_surrogate.py --quick-demo --unit-cell uc1 --block-type block5 --epochs 100

# 2. Full paper-scale Sobolev training on a MATLAB v7.3 HDF5 archive (e.g. rve_3phase_CSCM.mat)
python scripts/train_surrogate.py \
    --dataset /path/to/rve_3phase_CSCM.mat \
    --block-type block5 --scaling-strategy 2 --lambda-p 8e-4 \
    --epochs 3000 --batch-size 1024 --lr 1e-3 --device auto \
    --output-dir results/uc1_block5_sobolev

# 3. Generate a fresh RVE dataset via radial LHS and train directly on the .npz archive
python scripts/run_data_generation.py --unit-cell uc1 --n-paths 20 --nsteps-min 10 --output results/uc1_dataset.npz
python scripts/train_surrogate.py --dataset results/uc1_dataset.npz --block-type block5 --epochs 500

# 4. Reproduce the Paper Sections 4.4–4.5 architecture & Regular vs. Sobolev study (Blocks 1–5)
python scripts/run_architecture_study.py --quick-demo --epochs 60
```

Each training run automatically writes `best_model.pt` (resumable via `--resume`), `weights.mat` & `norm_stat.mat` (direct drop-in for `MultiscaleDNNSurrogate` and MATLAB `trained_model/model_reconstruct.m`), `training_history.csv`, `predictions_and_history.mat`, `training_curves.png`, `evaluation_parity.png`, and prints the full Paper Table 3–6 error-threshold report alongside an analytical-vs-FD tangent check.

---

## Quantitative Verification & Benchmarks

### Surrogate Accuracy on Archived FE² Testing States

Evaluated across the 100 finite-strain states in `data/models/*/testing_data.mat`:

| Unit Cell RVE | Architecture | Stress $`\bar{\mathbf{S}}`$ $`R^2`$ | Stress Rel. $`L_2`$ | Tangent $`\partial\bar{\mathbf{S}}/\partial\bar{\mathbf{C}}`$ $`R^2`$ | Tangent Rel. $`L_2`$ | Analytical vs. Central FD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unit Cell 1** (3-Phase Rectangular Q4) | Block 4 (Sobolev) | **`0.999999`** | **`0.0925%`** | **`0.999424`** | **`2.29%`** | **`< 1e-8`** |
| **Unit Cell 2** (2-Phase Hex Leaf T3) | Block 4 (Sobolev) | **`0.999999`** | **`0.1000%`** | **`0.999661`** | **`1.75%`** | **`< 1e-8`** |
| **Unit Cell 2** (2-Phase Hex Leaf T3) | Block 5 (Sobolev) | **`0.999999`** | **`0.0911%`** | **`0.999695`** | **`1.66%`** | **`< 1e-8`** |

![Surrogate Parity Validation Plot](docs/dnn_surrogate_validation.png)

### Macroscale Nonlinear FE² Benchmarks (Python vs. MATLAB & Direct Homogenization)

| Structural Benchmark | RVE / Mesh | Steps | Python DNN Final Metric | MATLAB DNN Reference | Max Abs Diff (Py vs. MATLAB) | Direct FE² Homogenization | Max Field Error ($`\bar{\mathbf{F}}`$ / $`\bar{\mathbf{P}}`$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cook's Membrane (0°)** | UC1 / 200 Q4 | 12 | Tip $`u_y = 18.398011`$ | `18.398011` | **`7.1e-15`** | `18.404800` | `0.11%` / `3.27%` |
| **Cook's Membrane (90°)** | UC1 / 200 Q4 | 12 | Tip $`u_y = 18.743339`$ | `18.743339` | **`4.4e-15`** | `18.753801` | `0.12%` / `3.53%` |
| **Half Arch Bridge** | UC2 / 629 Q4 | 12 | Crown $`u_y = -29.746577`$ | `-29.746577` | **`3.9e-14`** | `-29.718373` | `0.12%` / `11.39%` |
| **Shallow Arch Snap-Through** | UC1 / 640 Q4 | 52 | Final $`R = 0.201186`$ | `0.201186` | **`2.1e-14`** | `0.202157` | `0.06%` / `9.87%` |

![Multiscale Benchmarks Load-Displacement Summary](docs/benchmarks_summary.png)

### Computational Speedup (Single Integration Point)

Measured in pure Python/NumPy (`scripts/run_cpu_benchmark.py`, Apple Silicon CPU) for $`\bar{\lambda}_1 = 1 + 2\lambda,\; \bar{\lambda}_2 = 1 - \lambda`$ across $`\lambda \in [0.1, 0.5]`$ and $`\theta \in \{0^\circ, 45^\circ\}`$:

| Unit Cell RVE | Mesh Size | DNN Surrogate Time | Direct Homogenization Time | Measured Speedup | Relative Stress Error |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Unit Cell 1** (3-Phase Q4) | 2,012 elements / 2,093 nodes | **`0.25 ms`** | `665 – 1,021 ms` | **`2,631× – 4,002×`** | `0.11% – 0.57%` |
| **Unit Cell 2** (2-Phase Hex T3) | 14,008 elements / 7,125 nodes | **`0.26 ms`** | `2,438 – 6,029 ms` | **`9,439× – 23,389×`** | `0.14% – 0.43%` |

![CPU Speedup Comparison Plot](docs/cpu_speedup.png)

---

## Dependencies

### Core Python Dependencies (FE² Solver, Homogenization, Inference & VTK Export)

Tested continuously in GitHub Actions on **Python 3.10** and **Python 3.12** (`pyproject.toml`):

| Package | Version | Purpose |
| :--- | :---: | :--- |
| **Python** | `>= 3.10` | Runtime environment |
| **NumPy** | `>= 1.24` | Vectorized Q4/T3 kinematics, hyperelastic laws, pure-NumPy analytical DNN & Jacobian |
| **SciPy** | `>= 1.10` | Sparse CSC assembly & `splu` solvers, MATLAB v5 `.mat` I/O, LHS sampling |
| **Matplotlib** | `>= 3.7` | Validation parity plots, benchmark curves, CPU speedup plots, training diagnostics |
| **h5py** | `>= 3.9` | Native reading of MATLAB v7.3 HDF5 training datasets (e.g., `rve_3phase_CSCM.mat`) |
| **Pillow** | `>= 10.0` | Multi-panel animation compositing, tracked Point-A callout overlays, GIF export |

> **Zero-dependency VTK export:** Writing `.vtu` and `.pvd` files (`fe2_surrogate/postprocess/vtk_exporter.py`) uses only Python's standard library + NumPy—no `vtk` or ParaView Python bindings are required to run simulations or export ParaView files.

### Optional Dependencies

| Component | Requirement | Needed For |
| :--- | :---: | :--- |
| **PyTorch** (`pip install -e ".[training]"`) | `torch >= 2.1` | Regular MSE & Sobolev H¹ surrogate training (`scripts/train_surrogate.py`, `scripts/run_architecture_study.py`). Supports CPU & CUDA in `float64` (CPU-only wheel: `pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1"`). |
| **pytest** (`pip install -e ".[dev]"`) | `pytest >= 7.4` | Running the 32-test verification suite (`pytest -v tests/`). |
| **ParaView** *(external desktop/CLI tool)* | `ParaView >= 5.10` | Interactive GUI inspection of `.pvd`/`.vtu` files and headless `pvpython` rendering (`scripts/render_paraview.py`, `scripts/build_animations.py`). |
| **MATLAB** *(optional legacy archive)* | `R2020b+` | Running the archived pure-MATLAB reference test driver (`dnn_material_test.m`). |

---

## Quick Start

### 1. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate

# Full installation (core FE2 solver + PyTorch training + pytest)
pip install -r requirements.txt
pip install -e .

# Or lightweight core-only installation (FE2 solver, homogenization, NumPy inference & VTK export)
# pip install -e .
```

### 2. Run Macroscale FE² Benchmarks (with ParaView `.vtu`/`.pvd` Export)

```bash
# Single-element validation (uniaxial tension, compression, simple shear)
python scripts/run_single_element.py --unit-cell both

# Cook's membrane (0° and 90° rotated microstructure + 2x2 periodic Point-A RVE)
python scripts/run_cooks_membrane.py --rot 0 90

# Arch bridge with hexagonal leaf RVE (+ 2x2 periodic Point-A RVE)
python scripts/run_half_arch.py

# Shallow arch snap-through buckling (52 steps)
python scripts/run_shallow_arch.py

# CPU efficiency benchmark (DNN vs direct RVE homogenization)
python scripts/run_cpu_benchmark.py
```

### 3. Python API Example

```python
import numpy as np
from fe2_surrogate.benchmarks import load_surrogate, load_rve_solver

# Fast pure-NumPy constitutive evaluation with exact analytical tangent & optional rotation
surrogate = load_surrogate("uc1")
F = np.array([[1.15, 0.12], [-0.04, 0.92]])
P_vec, A_mat = surrogate.evaluate_constitutive(F, rot_angle=np.pi / 2)

# Direct microscale periodic RVE homogenization
rve = load_rve_solver("uc1")
hres = rve.solve(F)
print("Homogenized 1st PK stress P:", hres.P_mac)
```

### 4. ParaView Rendering & Animations

```bash
# Re-generate all 4 ParaView animations and publication figures
python scripts/build_animations.py --pvpython /Applications/ParaView-5.10.1.app/Contents/bin/pvpython
```

### 5. Original MATLAB Reference Usage

The original pure-MATLAB surrogate implementation remains archived in `trained_model/` and `dnn_material_test.m`:

```matlab
run('dnn_material_test.m')
```

---

## Repository Structure

```text
Machine-Learning-Surrogate-for-Multiscale-Analysis/
├── .github/workflows/tests.yml          # GitHub Actions CI (Python 3.10 & 3.12 pytest)
├── fe2_surrogate/                       # Installable Python FE2 + SciML package
│   ├── io/                              # FEAP/Abaqus mesh reader & .mat (v5/v7.3 HDF5)/.npz loader
│   ├── fea/                             # Q4/T3 elements, Neo-Hookean, periodic RVE BCs,
│   │                                    # microscale homogenization, macroscale FE2 solver
│   ├── surrogate/                       # Pure-NumPy analytical surrogate (Block 4 & 5)
│   │                                    # + PyTorch Block 1–5, Sobolev H1 training & evaluation
│   ├── data_generation/                 # Radial LHS & uniform grid RVE sampling
│   ├── postprocess/                     # Error metrics, smoothing, VTK (.vtu/.pvd) exporter
│   └── benchmarks/                      # Canonical builders for all paper RVEs & BVPs
├── scripts/                             # End-to-end runnable CLI & ParaView rendering scripts
│   ├── train_surrogate.py               # Full PyTorch Regular & Sobolev H1 training + export CLI
│   ├── run_architecture_study.py        # Paper Tables 2–6 architecture & Sobolev comparison study
│   ├── run_data_generation.py           # Radial-LHS & uniform-grid RVE dataset generator
│   ├── run_single_element.py
│   ├── run_cooks_membrane.py
│   ├── run_half_arch.py
│   ├── run_shallow_arch.py
│   ├── run_cpu_benchmark.py
│   ├── render_paraview.py               # pvpython offscreen ParaView renderer
│   └── build_animations.py              # Multiscale animation (with Point-A tracking) & figure pipeline
├── data/
│   ├── meshes/                          # Macro BVP & micro RVE meshes (UC1 Q4, UC2 T3)
│   ├── models/                          # Archived Sobolev-trained weights (UC1 & UC2)
│   └── reference/                       # Extracted MATLAB reference curves & fields
├── tests/                               # 32-test pytest verification suite
├── docs/
│   ├── ARCHITECTURE.md                  # Detailed MATLAB/TF1-to-Python architecture guide
│   ├── PARAVIEW_GUIDE.md                # ParaView GUI & headless rendering guide
│   ├── animations/                      # Generated ParaView multiscale GIF animations
│   ├── surrogate_architecture.png       # Frame-indifferent surrogate & analytical tangent schematic
│   ├── dnn_surrogate_validation.png     # Parity plots for UC1 & UC2 (S and dS/dC)
│   ├── benchmarks_summary.png           # Load-displacement & stretch-envelope summary
│   └── cpu_speedup.png                  # CPU speedup plots (UC1 & UC2)
├── python/                              # Convenience wrappers (dnn_surrogate.py, train_surrogate.py)
├── trained_model/                       # Original MATLAB reference surrogate (.m & .mat)
├── testing_data/                        # Original 100-state testing_data.mat
├── dnn_material_test.m                  # Original MATLAB test driver
├── arch_problem.png                     # Archived paper reference figure (arch setup)
├── arch_results.png                     # Archived paper reference figure (arch stress comparison)
├── paper/                               # Published Computers & Structures (2022) PDF
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Verification & Tests

Run the full 32-test verification suite covering analytical vs. finite-difference tangents, Neo-Hookean laws, Q4/T3 kinematics, periodic microscale homogenization against MATLAB `testing_data.mat`, LHS sampling, MATLAB v7.3 HDF5 dataset loading, PyTorch Sobolev training, checkpointing/resume & export parity, all four macroscopic nonlinear FE² benchmarks against MATLAB reference curves, and VTK/ParaView export:

```bash
pytest -v tests/
```

---

## Citation

If you use this codebase, trained surrogates, or methodology in your research, please cite:

```bibtex
@article{FENG2022106742,
  author  = {Feng, Nan and Zhang, Guodong and Khandelwal, Kapil},
  title   = {Finite strain FE2 analysis with data-driven homogenization using deep neural networks},
  journal = {Computers \& Structures},
  volume  = {263},
  pages   = {106742},
  year    = {2022},
  issn    = {0045-7949},
  doi     = {10.1016/j.compstruc.2022.106742},
  url     = {https://www.sciencedirect.com/science/article/pii/S0045794922000025}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
