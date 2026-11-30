# Machine Learning Surrogates for Finite-Strain Multiscale (FE²) Analysis

[![Paper DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.compstruc.2022.106742-1E3A5F)](https://doi.org/10.1016/j.compstruc.2022.106742)
[![Journal](https://img.shields.io/badge/Computers%20%26%20Structures-Vol.%20263%20(2022)-0F766E)](https://www.sciencedirect.com/science/article/pii/S0045794922000025)
[![Languages](https://img.shields.io/badge/MATLAB%20%7C%20Python%20(NumPy)-3.10%2B-2563EB)](#quick-start-matlab--python)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A trained **ResNet-1D-CNN deep neural network (DNN) constitutive surrogate** with **exact analytical backpropagation** for accelerating finite-strain two-scale computational homogenization (FE²) of periodic hyperelastic metamaterials and composites.

This repository accompanies:

> **Nan Feng, Guodong Zhang, and Kapil Khandelwal**, *"Finite strain FE² analysis with data-driven homogenization using deep neural networks"*, *Computers & Structures*, Vol. 263, 106742, 2022. DOI: [10.1016/j.compstruc.2022.106742](https://doi.org/10.1016/j.compstruc.2022.106742) *(preprint included in `paper/`)*.

---

## Table of Contents

1. [Key Highlights & Methodology](#key-highlights--methodology)
2. [Surrogate Architecture](#surrogate-architecture)
3. [Multiscale Arch Benchmark (FE² vs. DNN)](#multiscale-arch-benchmark-fe-vs-dnn)
4. [Surrogate Validation Metrics](#surrogate-validation-metrics)
5. [Quick Start (MATLAB & Python)](#quick-start-matlab--python)
6. [Repository Structure](#repository-structure)
7. [Citation](#citation)
8. [License](#license)

---

## Key Highlights & Methodology

Direct finite-strain FE² multiscale simulations require solving a nonlinear micro-scale Representative Volume Element (RVE) boundary value problem at **every macroscopic Gauss point** and **every Newton-Raphson iteration**, making large-scale nonlinear structural analysis computationally prohibitive.

This repository provides a drop-in **data-driven constitutive subroutine** trained on RVE homogenization data that directly maps the macroscopic Right Cauchy-Green deformation tensor $`\bar{\mathbf{C}} = [\bar{C}_{11},\, \bar{C}_{21},\, \bar{C}_{22}]^\top`$ to:

1. **Macroscopic 2nd Piola-Kirchhoff stress**:

   ```math
   \bar{\mathbf{S}} = \begin{bmatrix} \bar{S}_{11} & \bar{S}_{21} & \bar{S}_{22} \end{bmatrix}^\top = \mathcal{N}_{\theta}(\bar{\mathbf{C}})
   ```

2. **Exact analytical material tangent stiffness** via explicit layer-by-layer Jacobian backpropagation through every fully connected, 1D-convolutional, ReLU, and residual skip layer:

   ```math
   \bar{\mathbb{C}}_M = \frac{\partial \bar{\mathbf{S}}}{\partial \bar{\mathbf{C}}} \in \mathbb{R}^{3 \times 3}
   ```

Because $`\bar{\mathbb{C}}_M`$ is the **exact analytical derivative** of $`\mathcal{N}_\theta(\bar{\mathbf{C}})`$ (verified to $`< 10^{-8}`$ relative error against central finite differences), the surrogate preserves **quadratic Newton-Raphson convergence** when plugged into any macroscopic nonlinear finite-element solver — in both **MATLAB** (`trained_model/`) and **pure Python/NumPy** (`python/dnn_surrogate.py`).

---

## Surrogate Architecture

```mermaid
flowchart LR
    A["Input<br/>C_bar (3×1)"] --> B["Z-Score<br/>Normalize"]
    B --> C["ResNet Block 0<br/>FC(80, ReLU)<br/>+ 2×Conv1D(k=2, c=32)<br/>+ Skip"]
    C --> D["ResNet Block 1<br/>FC(80, ReLU)<br/>+ 2×Conv1D(k=2, c=32)<br/>+ Skip"]
    D --> E["ResNet Block 2<br/>FC(80, ReLU)<br/>+ 2×Conv1D(k=2, c=32)<br/>+ Skip"]
    E --> F["Linear Output<br/>FC(80→3) + Un-norm"]
    F --> G["Macro Stress<br/>S_bar (3×1)"]
    E -. "Exact Chain-Rule<br/>Jacobian Backprop" .-> H["Material Tangent<br/>CM_bar = dS/dC (9×1)"]
```

---

## Multiscale Arch Benchmark (FE² vs. DNN)

The trained DNN constitutive subroutine is embedded into a macroscopic finite-strain arch composed of a periodic two-phase hyperelastic microstructure (clover-shaped inclusion inside a hexagonal RVE):

![Multiscale Arch Problem Setup and Periodic RVE](arch_problem.png)

Comparing all four components of the macroscopic 1st Piola-Kirchhoff stress tensor $`\bar{\mathbf{P}} = [\bar{P}_{11}, \bar{P}_{12};\, \bar{P}_{21}, \bar{P}_{22}]`$ on the deformed arch shows near-indistinguishable agreement between full FE² homogenization and the DNN surrogate at a fraction of the computational cost:

![Macroscopic 1st Piola-Kirchhoff Stress Comparison: Homogenization vs DNN](arch_results.png)

---

## Surrogate Validation Metrics

Evaluated across all **100 finite-strain test states** archived in `testing_data/testing_data.mat` using the exact archived network weights (`trained_model/final_constrained_model_weights.mat`):

| Homogenized Output Quantity | $`R^2`$ Score | Relative $`L_2`$ Error | Analytical Tangent vs. Central FD |
| :--- | :---: | :---: | :---: |
| **Macroscopic 2nd PK Stress** $`\bar{\mathbf{S}}`$ (`3` components) | **`0.999999`** | **`0.0925%`** | — |
| **Macroscopic Tangent** $`\bar{\mathbb{C}}_M = \partial \bar{\mathbf{S}} / \partial \bar{\mathbf{C}}`$ (`9` components) | **`0.999424`** | **`2.2891%`** | **`< 1e-8` (exact)** |

![ResNet-1D-CNN Surrogate Validation Parity Plot](docs/dnn_surrogate_validation.png)

---

## Quick Start (MATLAB & Python)

### Option 1: MATLAB (Original Reference Implementation)

Requires MATLAB (no Deep Learning Toolbox needed — inference and analytical backpropagation are implemented directly in pure MATLAB).

```matlab
% From the repository root in MATLAB:
run('dnn_material_test.m')
```

Or invoke the surrogate directly inside your own finite-element material routine:

```matlab
addpath('trained_model');
load('final_constrained_model_weights.mat');
load('normalization_statistics.mat');

C_vec = [1.20; 0.05; 0.92];  % [C11; C21; C22]
[S_vec, CM_vec] = model_reconstruct(C_vec, model_weights, norm_stat);
```

### Option 2: Python (Zero-MATLAB NumPy Mirror)

```bash
pip install -r requirements.txt

# Evaluate across all 100 FE2 test states
python python/dnn_surrogate.py

# Run verification tests (accuracy + analytical Jacobian vs. central FD)
pytest -v tests/
```

Python API usage:

```python
import numpy as np
from python.dnn_surrogate import MultiscaleDNNSurrogate

model = MultiscaleDNNSurrogate()
S, CM = model.predict(np.array([1.20, 0.05, 0.92]))  # [C11, C21, C22]
print("Macroscopic 2nd PK stress S:", S)
print("Analytical tangent dS/dC (3x3):\n", CM.reshape((3, 3), order="F"))
```

---

## Repository Structure

```text
Machine-Learning-Surrogate-for-Multiscale-Analysis/
├── dnn_material_test.m                  # MATLAB test & plotting driver across testing_data.mat
├── trained_model/
│   ├── model_reconstruct.m              # Forward pass + exact analytical backpropagation in MATLAB
│   ├── conv_1d.m                        # 1D convolution layer + exact layer Jacobian
│   ├── fc_layer.m                       # Fully-connected layer with optional ReLU
│   ├── final_constrained_model_weights.mat  # Trained ResNet-1D-CNN weights
│   └── normalization_statistics.mat     # Input/output Z-score normalization stats
├── python/
│   ├── dnn_surrogate.py                 # Pure-NumPy mirror of model_reconstruct.m
│   └── generate_validation_plot.py      # Reproducible validation parity plot generator
├── testing_data/
│   └── testing_data.mat                 # 100 finite-strain FE2 test states (C, S, CM)
├── tests/
│   └── test_surrogate.py                # Pytest accuracy & finite-difference Jacobian verification
├── paper/
│   └── Finite strain FE2 analysis with data-driven homogenization using deep neural networks.pdf
├── docs/
│   └── dnn_surrogate_validation.png     # Parity plots for stress S and tangent CM
├── arch_problem.png                     # Multiscale arch geometry & RVE microstructure
├── arch_results.png                     # Homogenization vs. DNN stress fields
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Citation

If you use this model, dataset, or methodology in your research, please cite:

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
