# ParaView Visualization & Animation Guide

Every macroscopic $\text{FE}^2$ benchmark and microscale RVE homogenization workflow in this repository exports standard VTK XML UnstructuredGrid (`.vtu`) time series indexed by ParaView Data collection (`.pvd`) files.

---

## 1. Generating `.vtu` / `.pvd` Datasets

Run any benchmark script to generate complete time-series VTK outputs under `results/`:

```bash
# Cook's membrane (0° and 90° rotated microstructure + 2x2 periodic Point-A RVE)
python scripts/run_cooks_membrane.py --rot 0 90

# Half Arch with Unit Cell 2 hexagonal leaf RVE (+ 2x2 periodic Point-A RVE)
python scripts/run_half_arch.py

# Shallow Arch snap-through buckling (52 load steps)
python scripts/run_shallow_arch.py

# Single-element validation tests with VTU export
python scripts/run_single_element.py --unit-cell both --export-vtu results/single_element
```

### Exported Point & Cell Arrays

| Dataset Type | Point Data Arrays | Cell Data Arrays |
| :--- | :--- | :--- |
| **Macroscale FE²** | `displacement` (3D vector), `disp_magnitude`, `F11`, `F21`, `F12`, `F22`, `P11`, `P21`, `P12`, `P22`, `von_mises_stress`, `J_detF`, `lambda_1`, `lambda_2`, and (on final step when reference is available) `err_F_rel_pct`, `err_P_rel_pct` | `P11_cell`..`P22_cell`, `F11_cell`..`F22_cell`, `von_mises_cell`, `J_detF_cell` |
| **Microscale RVE** | `displacement`, `F11`, `F21`, `F12`, `F22`, `P11`, `P21`, `P12`, `P22`, `von_mises_stress`, `J_detF` | `material_phase` (1/2/3), `tile_id` (for $N_x \times N_y$ periodic mosaics), `von_mises_cell`, `P11_cell`, `P12_cell`, `P22_cell` |

---

## 2. Interactive Inspection in ParaView GUI

1. Open **ParaView** (`>= 5.10`) and choose **File → Open...** → select any `.pvd` file (e.g., `results/shallow_arch/macro/shallow_arch.pvd`), then click **Apply**.
2. Add a **Warp By Vector** filter (`Filters → Common → Warp By Vector`):
   - Set **Vectors** = `displacement`, **Scale Factor** = `1.0`, click **Apply**.
3. *(Optional for Half Arch)* Add a **Reflect** filter (`Filters → Alphabetical → Reflect`) with **Plane** = `X Max` and **Copy Input** checked to display the full symmetric arch bridge.
4. Set **Coloring** to `von_mises_stress`, `P11`, `P22`, `lambda_2`, or `err_P_rel_pct`, choose **Surface With Edges**, and press **Play** on the ParaView animation toolbar to step through the finite-strain deformation history!
5. *(Optional)* Keep the original `.pvd` source visible as a light gray **Wireframe** to overlay the undeformed reference configuration.

---

## 3. Automated Headless Rendering (`pvpython`) & Animations

Render any `.pvd` series to PNG frames headlessly via ParaView's bundled `pvpython`:

```bash
/Applications/ParaView-5.10.1.app/Contents/bin/pvpython scripts/render_paraview.py \
    --input results/shallow_arch/macro/shallow_arch.pvd \
    --output-dir results/frames/shallow_arch \
    --field von_mises_stress \
    --colormap "Plasma (matplotlib)" \
    --ghost --width 960 --height 360
```

Or regenerate **all four research animations** (`docs/animations/*.gif`) and **static publication figures** (`docs/*.png`) end-to-end with one command:

```bash
python scripts/build_animations.py --pvpython /Applications/ParaView-5.10.1.app/Contents/bin/pvpython
```
