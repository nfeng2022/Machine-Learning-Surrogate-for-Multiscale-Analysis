# Machine Learning Surrogates for Finite-Strain Multiscale (FE²) Analysis

[![Paper DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.compstruc.2022.106742-1E3A5F)](https://doi.org/10.1016/j.compstruc.2022.106742)
[![Journal](https://img.shields.io/badge/Computers%20%26%20Structures-Vol.%20263%20(2022)-0F766E)](https://www.sciencedirect.com/science/article/pii/S0045794922000025)
[![Python](https://img.shields.io/badge/Python-3.10%2B%20(NumPy%20%7C%20SciPy%20%7C%20PyTorch)-2563EB)](#quick-start)
[![ParaView](https://img.shields.io/badge/Visualization-ParaView%20VTK%20(.vtu%20%2F%20.pvd)-7C3AED)](docs/PARAVIEW_GUIDE.md)
[![Tests](https://github.com/nfeng2022/Machine-Learning-Surrogate-for-Multiscale-Analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/nfeng2022/Machine-Learning-Surrogate-for-Multiscale-Analysis/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A complete, end-to-end **Python + ParaView** computational mechanics and scientific machine learning (SciML) framework for **finite-strain two-scale computational homogenization ($\text{FE}^2$)** accelerated by **Sobolev-trained ResNet-1D-CNN constitutive surrogates** with **exact analytical material tangent backpropagation**.

This repository accompanies and reproduces the full research study in:

> **Nan Feng, Guodong Zhang, and Kapil Khandelwal**, *"Finite strain FE² analysis with data-driven homogenization using deep neural networks"*, *Computers & Structures*, Vol. 263, 106742, 2022. DOI: [10.1016/j.compstruc.2022.106742](https://doi.org/10.1016/j.compstruc.2022.106742) *(paper PDF archived in `paper/`)*.

---

## Visual Highlights (ParaView Multiscale Animations)

### 1. Shallow Arch Snap-Through Buckling (Unit Cell 1 — 3-Phase Periodic Composite)
Nonlinear finite-strain snap-through instability under crown displacement control ($52$ load steps), comparing the Python DNN surrogate against direct $\text{FE}^2$ homogenization across peak (State A), softening trough (State B), and inverted (State C) configurations:

![Shallow Arch Snap-Through Buckling Animation](docs/animations/shallow_arch_snapthrough.gif)

### 2. Anisotropic Cook's Membrane ($0^\circ$ vs. $90^\circ$ Microstructure Rotation) & Zoomed RVE
Frame-indifferent constitutive evaluation with arbitrary microstructure orientation $\alpha$ via $\bar{\mathbf{F}}' = \mathbf{Q}(\alpha)^\top \bar{\mathbf{F}} \mathbf{Q}(\alpha)$, rendered side-by-side alongside the synchronized $2\times 2$ periodic 3-phase RVE deforming at macro integration point A:

![Cook's Membrane Rotation and Point-A RVE Animation](docs/animations/cooks_membrane_rotation.gif)

### 3. Multiscale Arch Bridge with Hexagonal Leaf-Inclusion RVE (Unit Cell 2)
Full symmetric arch structure (629×2 Q4 macro elements) powered by a 2-phase periodic hexagonal clover/leaf microstructure (14,008 T3 micro elements per RVE), achieving **9,400× – 23,300× speedup** per Gauss point over direct homogenization:

![Arch Bridge and Hexagonal Flower RVE Animation](docs/animations/arch_bridge_multiscale.gif)

### 4. Periodic Microscale Homogenization Modes (Unit Cell 1 & Unit Cell 2)
Direct vectorized Python finite-strain computational homogenization of $2\times 2$ periodic lattices under uniaxial tension, simple shear, and pure shear / compression:

![Periodic RVE Homogenization Deformation Modes](docs/animations/rve_homogenization_modes.gif)

---

## Table of Contents

1. [What's Inside (Full MATLAB → Python Port)](#whats-inside-full-matlab--python-port)
2. [Methodology & Surrogate Architecture](#methodology--surrogate-architecture)
3. [Quantitative Verification & Benchmarks](#quantitative-verification--benchmarks)
4. [Quick Start](#quick-start)
5. [Repository Structure](#repository-structure)
6. [Verification & Tests](#verification--tests)
7. [Citation](#citation)
8. [License](#license)

---

## What's Inside (Full MATLAB → Python Port)

All MATLAB (`CPSSL-FEA`) and legacy TensorFlow 1.x scripts from the research study have been converted into a modular, fully vectorized, tested Python package (`fe2_surrogate`) with native ParaView `.vtu`/`.pvd` visualization:

- **Microscale Computational Homogenization (`fe2_surrogate/fea/homogenization.py`, `rve_bc.py`, `materials.py`, `elements.py`)**:
  - Vectorized 2D plane-strain finite-strain assembly for **Q4** (4-node bilinear quad) and **T3** (3-node linear triangle) meshes with regularized compressible Neo-Hookean hyperelastic phases ($\psi = \frac{1}{2}\kappa(J-1)^2 + \frac{\mu}{2}(\hat{I}_1 - 3)$).
  - Exact Lagrange-multiplier periodic boundary conditions supporting **rectangular, hexagonal, vertical-hexagonal, and parallelogram** RVEs, computing exact homogenized 1st PK stress $\bar{\mathbf{P}} = \frac{1}{V}\mathbf{L}_{\mathrm{mat}}^\top \boldsymbol{\mu}$ and mixed tangent $\bar{\mathbf{A}} = -\frac{1}{V}\hat{\mathbf{L}}_{\mathrm{mat}}^\top \mathbf{J}_T^{-1} \hat{\mathbf{L}}_{\mathrm{mat}}$.
- **Radial LHS & Uniform Grid Dataset Generation (`fe2_surrogate/data_generation/sampling.py`)**:
  - Latin Hypercube Sampling in $(\alpha, \theta) \in [0, 2\pi) \times [0, \pi/2)$ with proportional radial ray-to-box step allocation in principal stretch space $[\bar{\lambda}_{\min}, \bar{\lambda}_{\max}]^2 = [0.5, 2.0]^2$, plus uniform $(\bar{\lambda}_1, \bar{\lambda}_2, \theta)$ testing grids.
- **Pure-NumPy Analytical DNN Surrogate (`fe2_surrogate/surrogate/numpy_model.py`)**:
  - Supports both **Block Type 4** and **Block Type 5** ResNet-1D-CNN architectures with **matrix-free batched forward-mode analytical Jacobian propagation** (`< 1e-8` vs. central FD, `< 1e-13` vs. PyTorch autograd), automatic frame indifference via $(\bar{\mathbf{C}}, \bar{\mathbf{S}})$, and exact microstructure rotation $\mathbf{Q}(\alpha)$.
- **Modern PyTorch Sobolev ($H^1$) Training (`fe2_surrogate/surrogate/architectures.py`, `training.py`)**:
  - Implements **all 5 DNN architectures** from Paper Fig. 10 (exact Table 2 parameter counts: 13,523 / 14,006), Regular MSE loss, and **Sobolev $H^1$ derivative-constrained training** with both **Scaling Strategy 1** (full-dataset) and **Scaling Strategy 2** (mini-batch), with direct weight export to `.mat`/NumPy format.
- **Macroscale Nonlinear $\text{FE}^2$ Solver (`fe2_surrogate/fea/macro_solver.py`)**:
  - Adaptive and fixed-step Newton-Raphson (load control and displacement control with tangent predictor) supporting both **DNN surrogate** and **direct nested homogenization** modes, preserving quadratic NR convergence (3–5 iterations to $< 10^{-12}$ energy norm).
- **ParaView Visualization Pipeline (`fe2_surrogate/postprocess/vtk_exporter.py`, `scripts/render_paraview.py`, `scripts/build_animations.py`)**:
  - Zero-dependency VTK XML (`.vtu`) and time-series `.pvd` exporter for macro meshes (with nodal displacements, $\bar{\mathbf{F}}$, $\bar{\mathbf{P}}$, von Mises stress, $J$, stretches, and pointwise error contours) and periodically tiled $N_x \times N_y$ RVEs, plus headless `pvpython` rendering.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete file-by-file MATLAB-to-Python mapping and [docs/PARAVIEW_GUIDE.md](docs/PARAVIEW_GUIDE.md) for ParaView usage.

---

## Methodology & Surrogate Architecture

To enforce **frame indifference (objectivity)** automatically without data augmentation, the surrogate operates on the symmetric material tensor pair $(\bar{\mathbf{C}}, \bar{\mathbf{S}})$ with $\bar{\mathbf{C}} = \bar{\mathbf{F}}^\top \bar{\mathbf{F}}$ and recovers macroscopic 1st PK stress and mixed tangent via exact push-forward:

$$
\bar{\mathbf{S}} = \mathcal{N}_\theta(\bar{\mathbf{C}}), \qquad
\bar{\mathbf{P}} = \bar{\mathbf{F}}\bar{\mathbf{S}}, \qquad
\bar{\mathbf{A}} = (\bar{\mathbf{S}}^\top \otimes \mathbf{I}_2) + (\mathbf{I}_2 \otimes \bar{\mathbf{F}})\left(2\frac{\partial \bar{\mathbf{S}}}{\partial \bar{\mathbf{C}}}\right)(\mathbf{I}_2 \otimes \bar{\mathbf{F}}^\top)
$$

```mermaid
flowchart LR
    A["Macro Deformation<br/>F_bar (2×2)"] --> B["Optional Rotation Q(α)<br/>& C_bar = F'^T F' (3×1)"]
    B --> C["Z-Score<br/>Normalize"]
    C --> D["3× ResNet-1D-CNN Blocks<br/>FC(80, ReLU) + 2×Conv1D(k=2, c=32)<br/>+ Skip Connection"]
    D --> E["Linear Output<br/>FC(80→3) + Un-norm"]
    E --> F["Push-Forward & Un-rotate<br/>P_bar (4×1), A_bar (4×4)"]
    D -. "Exact Matrix-Free<br/>Analytical Jacobian dS/dC" .-> F
```

---

## Quantitative Verification & Benchmarks

### Surrogate Accuracy on Archived FE² Testing States

Evaluated across the 100 finite-strain states in `data/models/*/testing_data.mat`:

| Unit Cell RVE | Architecture | Stress $\bar{\mathbf{S}}$ $R^2$ | Stress Rel. $L_2$ | Tangent $\partial\bar{\mathbf{S}}/\partial\bar{\mathbf{C}}$ $R^2$ | Tangent Rel. $L_2$ | Analytical vs. Central FD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unit Cell 1** (3-Phase Rectangular Q4) | Block 4 (Sobolev) | **`0.999999`** | **`0.0925%`** | **`0.999424`** | **`2.29%`** | **`< 1e-8`** |
| **Unit Cell 2** (2-Phase Hex Leaf T3) | Block 4 (Sobolev) | **`0.999999`** | **`0.1000%`** | **`0.999661`** | **`1.75%`** | **`< 1e-8`** |
| **Unit Cell 2** (2-Phase Hex Leaf T3) | Block 5 (Sobolev) | **`0.999999`** | **`0.0911%`** | **`0.999695`** | **`1.66%`** | **`< 1e-8`** |

![Surrogate Parity Validation Plot](docs/dnn_surrogate_validation.png)

### Macroscale Nonlinear FE² Benchmarks (Python vs. MATLAB & Direct Homogenization)

| Structural Benchmark | RVE / Mesh | Steps | Python DNN Final Metric | MATLAB DNN Reference | Max Abs Diff (Py vs. MATLAB) | Direct FE² Homogenization | Max Field Error ($\bar{\mathbf{F}}$ / $\bar{\mathbf{P}}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cook's Membrane ($0^\circ$)** | UC1 / 200 Q4 | 12 | Tip $u_y = 18.398011$ | $18.398011$ | **`7.1e-15`** | $18.404800$ | $0.11\%$ / $3.27\%$ |
| **Cook's Membrane ($90^\circ$)** | UC1 / 200 Q4 | 12 | Tip $u_y = 18.743339$ | $18.743339$ | **`4.4e-15`** | $18.753801$ | $0.12\%$ / $3.53\%$ |
| **Half Arch Bridge** | UC2 / 629 Q4 | 12 | Crown $u_y = -29.746577$ | $-29.746577$ | **`3.9e-14`** | $-29.718373$ | $0.12\%$ / $11.39\%$ |
| **Shallow Arch Snap-Through** | UC1 / 640 Q4 | 52 | Final $R = 0.201186$ | $0.201186$ | **`2.1e-14`** | $0.202157$ | $0.06\%$ / $9.87\%$ |

![Multiscale Benchmarks Load-Displacement Summary](docs/benchmarks_summary.png)

### Computational Speedup (Single Integration Point)

Measured in pure Python/NumPy (`scripts/run_cpu_benchmark.py`, Apple Silicon CPU) for $\bar{\lambda}_1 = 1 + 2\lambda,\; \bar{\lambda}_2 = 1 - \lambda$ across $\lambda \in [0.1, 0.5]$ and $\theta \in \{0^\circ, 45^\circ\}$:

| Unit Cell RVE | Mesh Size | DNN Surrogate Time | Direct Homogenization Time | Measured Speedup | Relative Stress Error |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Unit Cell 1** (3-Phase Q4) | 2,012 elements / 2,093 nodes | **`0.25 ms`** | $665\text{ – }1{,}021\text{ ms}$ | **`2,631× – 4,002×`** | $0.11\%\text{ – }0.57\%$ |
| **Unit Cell 2** (2-Phase Hex T3) | 14,008 elements / 7,125 nodes | **`0.26 ms`** | $2{,}438\text{ – }6{,}029\text{ ms}$ | **`9,439× – 23,389×`** | $0.14\%\text{ – }0.43\%$ |

![CPU Speedup Comparison Plot](docs/cpu_speedup.png)

---

## Quick Start

### 1. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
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

### 3. Generate Data & Train a Sobolev DNN Surrogate (PyTorch)

```bash
# Generate a radial-LHS homogenization dataset from Unit Cell 1
python scripts/run_data_generation.py --unit-cell uc1 --n-paths 20 --nsteps-min 10 --output results/uc1_dataset.npz

# Train Block Type 5 with Sobolev H^1 loss (Scaling Strategy 2) and export NumPy/MATLAB weights
python scripts/train_surrogate.py --dataset results/uc1_dataset.npz --block-type block5 --scaling-strategy 2 --epochs 300
```

### 4. Python API Example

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

### 5. ParaView Rendering & Animations

```bash
# Re-generate all 4 ParaView animations and publication figures
python scripts/build_animations.py --pvpython /Applications/ParaView-5.10.1.app/Contents/bin/pvpython
```

### 6. Original MATLAB Reference Usage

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
│   ├── io/                              # FEAP/Abaqus mesh reader & .mat/.npz loader
│   ├── fea/                             # Q4/T3 elements, Neo-Hookean, periodic RVE BCs,
│   │                                    # microscale homogenization, macroscale FE2 solver
│   ├── surrogate/                       # Pure-NumPy analytical surrogate (Block 4 & 5)
│   │                                    # + PyTorch Block 1–5 & Sobolev H^1 training
│   ├── data_generation/                 # Radial LHS & uniform grid RVE sampling
│   ├── postprocess/                     # Error metrics, smoothing, VTK (.vtu/.pvd) exporter
│   └── benchmarks/                      # Canonical builders for all paper RVEs & BVPs
├── scripts/                             # End-to-end runnable CLI & ParaView rendering scripts
│   ├── run_single_element.py
│   ├── run_cooks_membrane.py
│   ├── run_half_arch.py
│   ├── run_shallow_arch.py
│   ├── run_cpu_benchmark.py
│   ├── run_data_generation.py
│   ├── train_surrogate.py
│   ├── render_paraview.py               # pvpython offscreen ParaView renderer
│   └── build_animations.py              # Multiscale animation & figure pipeline
├── data/
│   ├── meshes/                          # Macro BVP & micro RVE meshes (UC1 Q4, UC2 T3)
│   ├── models/                          # Archived Sobolev-trained weights (UC1 & UC2)
│   └── reference/                       # Extracted MATLAB reference curves & fields
├── tests/                               # 31-test pytest verification suite
├── docs/
│   ├── ARCHITECTURE.md                  # Detailed MATLAB-to-Python architecture guide
│   ├── PARAVIEW_GUIDE.md                # ParaView GUI & headless rendering guide
│   ├── animations/                      # Generated ParaView multiscale GIF animations
│   ├── dnn_surrogate_validation.png     # Parity plots for UC1 & UC2 (S and dS/dC)
│   ├── benchmarks_summary.png           # Load-displacement & stretch-envelope summary
│   └── cpu_speedup.png                  # CPU speedup plots (UC1 & UC2)
├── python/                              # Backward-compatible thin wrapper (dnn_surrogate.py)
├── trained_model/                       # Original MATLAB reference surrogate (.m & .mat)
├── testing_data/                        # Original 100-state testing_data.mat
├── dnn_material_test.m                  # Original MATLAB test driver
├── paper/                               # Published Computers & Structures (2022) PDF
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Verification & Tests

Run the full 31-test verification suite covering analytical vs. finite-difference tangents, Neo-Hookean laws, Q4/T3 kinematics, periodic microscale homogenization against MATLAB `testing_data.mat`, LHS sampling, PyTorch Sobolev training & export parity, all four macroscopic nonlinear $\text{FE}^2$ benchmarks against MATLAB reference curves, and VTK/ParaView export:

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
