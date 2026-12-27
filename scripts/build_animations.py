"""Generate publication-quality ParaView animations and benchmark summary figures.

Orchestrates:
    1. Smooth macroscopic FE2 & periodic microscale RVE simulations + VTU/PVD export
    2. Offscreen ParaView rendering via ``pvpython scripts/render_paraview.py``
    3. Multi-panel compositing (ParaView renders + live synchronized load-displacement curves)
    4. Optimized animated GIF export to ``docs/animations/`` and static figures to ``docs/``
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

REPO_SCRIPTS_PARENT = Path(__file__).resolve().parents[1]
if str(REPO_SCRIPTS_PARENT) not in sys.path:
    sys.path.insert(0, str(REPO_SCRIPTS_PARENT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fe2_surrogate.benchmarks import (
    DATA_DIR,
    REPO_ROOT,
    load_rve_solver,
    load_surrogate,
    make_cooks_membrane_solver,
    make_half_arch_solver,
    make_shallow_arch_solver,
)
from fe2_surrogate.fea.elements import build_element_kinematics
from fe2_surrogate.fea.macro_solver import MacroFE2Solver, MacroSolverConfig
from fe2_surrogate.io.mesh_reader import read_macro_mesh
from fe2_surrogate.postprocess import (
    compute_field_relative_error,
    compute_principal_stretches,
    export_macro_series_vtu,
    export_rve_series_vtu,
    export_rve_state_vtu,
    write_pvd,
)
from fe2_surrogate.surrogate import rotate_deformation_gradient

PVPYTHON_DEFAULT = "/Applications/ParaView-5.10.1.app/Contents/bin/pvpython"
RENDER_SCRIPT = REPO_ROOT / "scripts" / "render_paraview.py"
WORK_DIR = REPO_ROOT / "results" / "viz_build"
ANIM_DIR = REPO_ROOT / "docs" / "animations"
DOCS_DIR = REPO_ROOT / "docs"


def _find_pvpython(explicit: Optional[str] = None) -> str:
    if explicit and Path(explicit).exists():
        return explicit
    if Path(PVPYTHON_DEFAULT).exists():
        return PVPYTHON_DEFAULT
    found = shutil.which("pvpython")
    if found:
        return found
    raise FileNotFoundError("Could not locate pvpython. Pass --pvpython /path/to/pvpython.")


def _run_pvpython(pvpython: str, args: List[str]) -> List[Path]:
    cmd = [pvpython, str(RENDER_SCRIPT)] + args
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"pvpython failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    out_dir = Path(args[args.index("--output-dir") + 1])
    frames = sorted(out_dir.glob("frame_*.png"))
    if not frames:
        raise RuntimeError(f"No frames rendered in {out_dir}")
    print(" ", proc.stdout.strip().splitlines()[-1])
    return frames


def _load_font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _save_gif(frames: List[Image.Image], out_path: Path, fps: int = 12, hold_last_ms: int = 1200) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dur_ms = int(round(1000.0 / fps))
    durations = [dur_ms] * len(frames)
    durations[0] = max(dur_ms, 350)
    durations[-1] = hold_last_ms
    # Convert to adaptive 256-color palette for crisp, compact GitHub GIFs
    pal_frames = [im.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT) for im in frames]
    pal_frames[0].save(
        out_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved animation -> {out_path} ({len(frames)} frames, {size_mb:.2f} MB)")


def _fig_to_pil(fig: plt.Figure) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=fig.dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _deformed_gp_coords(res, elem_idx: int, gp_idx: int) -> np.ndarray:
    """Return deformed world coordinates (nsteps, 2) of a macro Gauss point across all steps."""
    kin = build_element_kinematics(res.mesh)
    N_gp = kin.N[elem_idx, gp_idx]
    conn = kin.connectivity[elem_idx]
    X_nodes = res.mesh.coords[conn]
    coords = np.zeros((res.nsteps, 2), dtype=np.float64)
    for s_idx, st in enumerate(res.steps):
        coords[s_idx] = N_gp @ (X_nodes + st.nodal_disp[conn])
    return coords


def _project_world_to_pixel(xw: float, yw: float, meta: dict) -> Tuple[float, float]:
    """Exact orthographic projection matching ParaView RenderView CameraParallelScale."""
    scale = float(meta["height"]) / (2.0 * float(meta["half_h"]))
    px = 0.5 * float(meta["width"]) + (xw - float(meta["cx"])) * scale
    py = 0.5 * float(meta["height"]) - (yw - float(meta["cy_cam"])) * scale
    return px, py


def _draw_point_marker(
    im: Image.Image,
    px: float,
    py: float,
    label: str = "Point A",
    offset: Tuple[int, int] = (34, 26),
) -> Image.Image:
    """Overlay a high-contrast target dot + leader + callout pill for Point A."""
    out = im.copy()
    draw = ImageDraw.Draw(out)
    font = _load_font(13, bold=True)

    # Compute label pill center clamped safely inside frame bounds (above colorbar band)
    bbox = draw.textbbox((0, 0), label, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 7, 4
    box_w, box_h = tw + 2 * pad_x, th + 2 * pad_y

    lx = min(max(px + offset[0], 8 + box_w / 2), out.width - 8 - box_w / 2)
    ly = min(max(py + offset[1], 8 + box_h / 2), out.height - 62 - box_h / 2)
    x0, y0 = int(round(lx - box_w / 2)), int(round(ly - box_h / 2))
    x1, y1 = int(round(lx + box_w / 2)), int(round(ly + box_h / 2))

    # Crisp white-haloed leader line
    draw.line([(px, py), (lx, ly)], fill=(255, 255, 255), width=4)
    draw.line([(px, py), (lx, ly)], fill=(220, 38, 38), width=2)

    # High-contrast target ring at exact Gauss point (px, py)
    r_outer, r_mid, r_inner = 7.5, 5.2, 2.2
    draw.ellipse([px - r_outer, py - r_outer, px + r_outer, py + r_outer], fill=(255, 255, 255), outline=(15, 23, 42), width=1)
    draw.ellipse([px - r_mid, py - r_mid, px + r_mid, py + r_mid], fill=(220, 38, 38))
    draw.ellipse([px - r_inner, py - r_inner, px + r_inner, py + r_inner], fill=(255, 255, 255))

    # Callout pill badge
    draw.rounded_rectangle([x0, y0, x1, y1], radius=6, fill=(255, 255, 255), outline=(220, 38, 38), width=2)
    draw.text((x0 + pad_x, y0 + pad_y - bbox[1]), label, fill=(185, 28, 28), font=font)
    return out


def build_shallow_arch_animation(pvpython: str, ref: dict) -> Tuple[Path, dict]:
    """Animation 1: Shallow Arch Snap-Through Buckling (ParaView + Live Load-Disp Curve)."""
    print("\n=== Building Animation 1: Shallow Arch Snap-Through ===")
    res = make_shallow_arch_solver(mode="dnn", verbose=False).solve()
    support_nodes = [1, 2, 3, 4, 5, 801, 802, 803, 804, 805]
    u_dnn = -res.node_displacement(405, 1)
    r_dnn = res.sum_reaction(support_nodes, 1)
    u_homo = ref["shallow_homo_disp"]
    r_homo = ref["shallow_homo_load"]

    pvd = export_macro_series_vtu(
        res,
        WORK_DIR / "shallow_arch" / "vtu",
        prefix="shallow_arch",
        reference_F_last=ref["shallow_homo_F_last"],
        reference_P_last=ref["shallow_homo_P_last"],
    )
    frame_paths = _run_pvpython(
        pvpython,
        [
            "--input", str(pvd),
            "--output-dir", str(WORK_DIR / "shallow_arch" / "frames"),
            "--field", "von_mises_stress",
            "--colormap", "Plasma (matplotlib)",
            "--cbar-title", "Macro von Mises Stress",
            "--width", "960",
            "--height", "360",
            "--ghost",
            "--vmin", "0.0",
            "--pad", "0.10",
            "--stride", "2",
        ],
    )
    # Match stride=2 frame indices
    indices = list(range(0, res.nsteps, 2))
    if indices[-1] != res.nsteps - 1:
        indices.append(res.nsteps - 1)

    peak_idx = int(np.argmax(r_dnn[: len(r_dnn) // 2]))
    valley_idx = peak_idx + int(np.argmin(r_dnn[peak_idx:]))

    title_font = _load_font(22, bold=True)
    sub_font = _load_font(15, bold=False)
    composed: List[Image.Image] = []

    for fpath, sidx in zip(frame_paths, indices):
        pv_im = Image.open(fpath).convert("RGB")

        # Synchronized snap-through load-displacement subplot
        fig, ax = plt.subplots(figsize=(9.6, 2.7), dpi=100)
        ax.axhline(0.0, color="#94A3B8", lw=0.9, ls="-")
        ax.plot(u_homo, r_homo, color="#DC2626", lw=2.3, label="Direct FE² Homogenization (MATLAB)")
        ax.plot(u_dnn, r_dnn, color="#2563EB", lw=2.0, ls="--", label="DNN Surrogate (Python)")
        ax.plot(u_dnn[: sidx + 1], r_dnn[: sidx + 1], color="#1D4ED8", lw=2.8)
        ax.scatter([u_dnn[sidx]], [r_dnn[sidx]], color="#F59E0B", edgecolor="#111827", s=95, zorder=6)

        # Annotate States A, B, C
        for lbl, idx_m, dx_pt, dy_pt in [
            ("A (Peak)", peak_idx, 0, 10),
            ("B (Trough)", valley_idx, 0, -16),
            ("C (Inverted)", len(u_dnn) - 1, -18, 10),
        ]:
            ax.scatter([u_dnn[idx_m]], [r_dnn[idx_m]], color="#0F172A", s=24, zorder=4)
            ax.annotate(lbl, (u_dnn[idx_m], r_dnn[idx_m]), xytext=(dx_pt, dy_pt),
                        textcoords="offset points", ha="center", fontsize=9, color="#334155", fontweight="bold")

        ax.set_xlim(-1.0, 42.8)
        ax.set_ylim(-0.02, 0.34)
        ax.set_xlabel("Applied Crown Downward Displacement  $-\\bar{u}_y$", fontsize=11)
        ax.set_ylabel("Support Reaction Force", fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.legend(loc="upper right", fontsize=9.5, frameon=True, framealpha=0.92)
        fig.tight_layout(pad=0.9)
        plot_im = _fig_to_pil(fig)

        # Assemble vertical canvas with clean header
        header_h = 56
        canvas = Image.new("RGB", (pv_im.width, header_h + pv_im.height + plot_im.height), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        draw.text((20, 8), "Finite-Strain FE² Shallow Arch Snap-Through Buckling (Unit Cell 1, 3-Phase RVE)", fill=(15, 23, 42), font=title_font)
        draw.text(
            (20, 35),
            f"ParaView 5.10 Render  |  Step {sidx:02d}/{res.nsteps - 1}  |  Crown u_y = -{u_dnn[sidx]:.1f}  |  Reaction R = {r_dnn[sidx]:+.4f}",
            fill=(71, 85, 105),
            font=sub_font,
        )
        canvas.paste(pv_im, (0, header_h))
        canvas.paste(plot_im, (0, header_h + pv_im.height))
        composed.append(canvas)

    out_gif = ANIM_DIR / "shallow_arch_snapthrough.gif"
    _save_gif(composed, out_gif, fps=10, hold_last_ms=1400)
    return out_gif, {"result": res, "u_dnn": u_dnn, "r_dnn": r_dnn}


def build_cooks_membrane_animation(pvpython: str, ref: dict) -> Tuple[Path, dict]:
    """Animation 2: Cook's Membrane 0-deg vs 90-deg Rotation + Zoomed 2x2 Periodic RVE at Point A."""
    print("\n=== Building Animation 2: Cook's Membrane (0 deg vs 90 deg + Point-A RVE) ===")
    mesh = read_macro_mesh(DATA_DIR / "meshes" / "macro_cooks_membrane_20x10.txt")
    surr = load_surrogate("uc1")
    n_frames = 20

    # Fixed 20 uniform load steps for silky-smooth animation motion
    res0 = MacroFE2Solver(
        mesh, surrogate=surr, config=MacroSolverConfig(scheme_type=1, num_steps=n_frames, rot_angle=0.0, verbose=False)
    ).solve()
    res90 = MacroFE2Solver(
        mesh, surrogate=surr, config=MacroSolverConfig(scheme_type=1, num_steps=n_frames, rot_angle=0.5 * np.pi, verbose=False)
    ).solve()

    pvd0 = export_macro_series_vtu(
        res0, WORK_DIR / "cooks" / "vtu_0", prefix="cook0",
        reference_F_last=ref["cook0_homo_F_last"], reference_P_last=ref["cook0_homo_P_last"],
    )
    pvd90 = export_macro_series_vtu(
        res90, WORK_DIR / "cooks" / "vtu_90", prefix="cook90",
        reference_F_last=ref["cook90_homo_F_last"], reference_P_last=ref["cook90_homo_P_last"],
    )

    # Synchronized microscale 2x2 periodic RVE at Point A (Paper Figs. 24, 29, 34: elem 12 / 0-based 11, GP 2)
    ele_a, gp_a = 11, 2
    pts_a_0 = _deformed_gp_coords(res0, ele_a, gp_a)
    pts_a_90 = _deformed_gp_coords(res90, ele_a, gp_a)

    rve = load_rve_solver("uc1", ini_incr=0.2, max_incr=0.5)
    rve_dir = WORK_DIR / "cooks" / "vtu_rve"
    rve_entries = []
    for s_idx, st in enumerate(res0.steps):
        fv = st.ele_strain[ele_a, gp_a]
        F_A = np.array([[fv[0], fv[2]], [fv[1], fv[3]]], dtype=np.float64)
        hres = rve.solve(F_A)
        fname = f"rve_A_{s_idx:04d}.vtu"
        export_rve_state_vtu(
            rve_dir / fname, rve.mesh, hres.u_micro, hres.F_micro_elem, hres.P_micro_elem,
            F_A, L1=rve.rve.L1, L2=rve.rve.L2, tile=(2, 2),
        )
        rve_entries.append((st.load_ratio, fname))
    pvd_rve = write_pvd(rve_dir / "rve_A.pvd", rve_entries)

    # Shared stress scale for 0-deg and 90-deg panels so anisotropic difference is directly comparable
    frames0 = _run_pvpython(
        pvpython,
        [
            "--input", str(pvd0),
            "--output-dir", str(WORK_DIR / "cooks" / "frames_0"),
            "--field", "von_mises_stress",
            "--colormap", "Viridis (matplotlib)",
            "--cbar-title", "Macro von Mises Stress",
            "--width", "360",
            "--height", "440",
            "--ghost",
            "--vmin", "0.0",
            "--vmax", "10.0",
            "--pad", "0.08",
        ],
    )
    frames90 = _run_pvpython(
        pvpython,
        [
            "--input", str(pvd90),
            "--output-dir", str(WORK_DIR / "cooks" / "frames_90"),
            "--field", "von_mises_stress",
            "--colormap", "Viridis (matplotlib)",
            "--cbar-title", "Macro von Mises Stress",
            "--width", "360",
            "--height", "440",
            "--ghost",
            "--vmin", "0.0",
            "--vmax", "10.0",
            "--pad", "0.08",
        ],
    )
    frames_rve = _run_pvpython(
        pvpython,
        [
            "--input", str(pvd_rve),
            "--output-dir", str(WORK_DIR / "cooks" / "frames_rve"),
            "--field", "von_mises_stress",
            "--colormap", "Inferno (matplotlib)",
            "--cbar-title", "Micro von Mises (Point A)",
            "--width", "380",
            "--height", "440",
            "--no-edges",
            "--vmin", "0.0",
            "--pad", "0.10",
        ],
    )

    title_font = _load_font(21, bold=True)
    col_font = _load_font(15, bold=True)
    sub_font = _load_font(13, bold=False)

    u0 = res0.node_displacement(231, 1)
    u90 = res90.node_displacement(231, 1)
    composed: List[Image.Image] = []
    header_h = 84

    meta0 = json.loads((WORK_DIR / "cooks" / "frames_0" / "camera_meta.json").read_text())
    meta90 = json.loads((WORK_DIR / "cooks" / "frames_90" / "camera_meta.json").read_text())

    for idx, (f0, f90, fr) in enumerate(zip(frames0, frames90, frames_rve)):
        im0 = Image.open(f0).convert("RGB")
        im90 = Image.open(f90).convert("RGB")
        imr = Image.open(fr).convert("RGB")

        px0, py0 = _project_world_to_pixel(pts_a_0[idx, 0], pts_a_0[idx, 1], meta0)
        px90, py90 = _project_world_to_pixel(pts_a_90[idx, 0], pts_a_90[idx, 1], meta90)
        im0 = _draw_point_marker(im0, px0, py0, label="Point A", offset=(40, 32))
        im90 = _draw_point_marker(im90, px90, py90, label="Point A", offset=(40, 32))

        W = im0.width + im90.width + imr.width
        H = header_h + im0.height
        canvas = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        lf = res0.steps[idx].load_ratio

        draw.text((18, 8), "Anisotropic Cook's Membrane FE²: Microstructure Rotation (0° vs 90°) & Point-A RVE", fill=(15, 23, 42), font=title_font)
        draw.text((18, 34), f"ParaView 5.10 Render  |  Load Ratio λ = {lf:.2f}  |  Tip u_y(0°) = {u0[idx]:.2f},  u_y(90°) = {u90[idx]:.2f}", fill=(71, 85, 105), font=sub_font)
        draw.text((48, 60), "Macro Cook's Membrane (0° RVE)", fill=(30, 64, 175), font=col_font)
        draw.text((im0.width + 42, 60), "Macro Cook's Membrane (90° RVE)", fill=(15, 118, 110), font=col_font)
        draw.text((im0.width + im90.width + 45, 60), "2×2 Periodic RVE at Point A", fill=(180, 83, 9), font=col_font)

        canvas.paste(im0, (0, header_h))
        canvas.paste(im90, (im0.width, header_h))
        canvas.paste(imr, (im0.width + im90.width, header_h))
        # Subtle vertical dividers
        draw.line([(im0.width, header_h), (im0.width, H)], fill=(226, 232, 240), width=2)
        draw.line([(im0.width + im90.width, header_h), (im0.width + im90.width, H)], fill=(226, 232, 240), width=2)
        composed.append(canvas)

    out_gif = ANIM_DIR / "cooks_membrane_rotation.gif"
    _save_gif(composed, out_gif, fps=10, hold_last_ms=1400)
    return out_gif, {"res0": res0, "res90": res90, "pvd0": pvd0, "pvd90": pvd90}


def build_arch_bridge_animation(pvpython: str, ref: dict) -> Tuple[Path, dict]:
    """Animation 3: Full Symmetric Arch Bridge (ParaView Reflect) + 2x2 Hexagonal Flower RVE."""
    print("\n=== Building Animation 3: Arch Bridge + Hexagonal Flower RVE (UC2) ===")
    mesh = read_macro_mesh(DATA_DIR / "meshes" / "macro_arch_bridge_half.txt")
    surr = load_surrogate("uc2")
    n_frames = 20

    res = MacroFE2Solver(
        mesh, surrogate=surr, config=MacroSolverConfig(scheme_type=1, num_steps=n_frames, verbose=False)
    ).solve()
    pvd_arch = export_macro_series_vtu(
        res, WORK_DIR / "arch" / "vtu_macro", prefix="half_arch",
        reference_F_last=ref["arch_homo_F_last"], reference_P_last=ref["arch_homo_P_last"],
    )

    # Locate Point A GP matching Paper Figs. 35 & 40 (elem 18 / 0-based 17, GP 1)
    F_target_A = np.array([1.2851, -0.0532, 0.0191, 0.8993], dtype=np.float64)
    F_last_flat = res.steps[-1].ele_strain.reshape(-1, 4)
    idx_a = int(np.argmin(np.linalg.norm(F_last_flat - F_target_A[None, :], axis=1)))
    ele_a, gp_a = divmod(idx_a, 4)
    pts_a_arch = _deformed_gp_coords(res, ele_a, gp_a)

    rve = load_rve_solver("uc2", ini_incr=0.2, max_incr=0.5)
    rve_dir = WORK_DIR / "arch" / "vtu_rve"
    rve_entries = []
    for s_idx, st in enumerate(res.steps):
        fv = st.ele_strain[ele_a, gp_a]
        F_A = np.array([[fv[0], fv[2]], [fv[1], fv[3]]], dtype=np.float64)
        hres = rve.solve(F_A)
        fname = f"rve_flower_{s_idx:04d}.vtu"
        export_rve_state_vtu(
            rve_dir / fname, rve.mesh, hres.u_micro, hres.F_micro_elem, hres.P_micro_elem,
            F_A, L1=rve.rve.L1, L2=rve.rve.L2, tile=(2, 2),
        )
        rve_entries.append((st.load_ratio, fname))
    pvd_rve = write_pvd(rve_dir / "rve_flower.pvd", rve_entries)

    frames_arch = _run_pvpython(
        pvpython,
        [
            "--input", str(pvd_arch),
            "--output-dir", str(WORK_DIR / "arch" / "frames_macro"),
            "--field", "von_mises_stress",
            "--colormap", "Plasma (matplotlib)",
            "--cbar-title", "Macro von Mises Stress",
            "--width", "600",
            "--height", "440",
            "--mirror-xmax",
            "--ghost",
            "--vmin", "0.0",
            "--pad", "0.08",
        ],
    )
    frames_rve = _run_pvpython(
        pvpython,
        [
            "--input", str(pvd_rve),
            "--output-dir", str(WORK_DIR / "arch" / "frames_rve"),
            "--field", "von_mises_stress",
            "--colormap", "Inferno (matplotlib)",
            "--cbar-title", "Micro von Mises (Hex Flower RVE)",
            "--width", "440",
            "--height", "440",
            "--no-edges",
            "--vmin", "0.0",
            "--pad", "0.10",
        ],
    )

    title_font = _load_font(21, bold=True)
    col_font = _load_font(15, bold=True)
    sub_font = _load_font(13, bold=False)

    crown_u = -res.node_displacement(13, 1)
    composed: List[Image.Image] = []
    header_h = 84

    meta_arch = json.loads((WORK_DIR / "arch" / "frames_macro" / "camera_meta.json").read_text())

    for idx, (fa, fr) in enumerate(zip(frames_arch, frames_rve)):
        ima = Image.open(fa).convert("RGB")
        imr = Image.open(fr).convert("RGB")
        pxa, pya = _project_world_to_pixel(pts_a_arch[idx, 0], pts_a_arch[idx, 1], meta_arch)
        ima = _draw_point_marker(ima, pxa, pya, label="Point A", offset=(-48, 30))
        W = ima.width + imr.width
        H = header_h + ima.height
        canvas = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        lf = res.steps[idx].load_ratio

        draw.text((18, 8), "Multiscale FE² Arch Bridge with Hexagonal Leaf-Inclusion RVE (Unit Cell 2)", fill=(15, 23, 42), font=title_font)
        draw.text((18, 34), f"ParaView 5.10 Render (Mirrored Full Arch)  |  Load Ratio λ = {lf:.2f}  |  Crown Deflection = {crown_u[idx]:.2f}", fill=(71, 85, 105), font=sub_font)
        draw.text((135, 60), "Macroscale Arch Structure (629×2 Q4 Elements)", fill=(30, 64, 175), font=col_font)
        draw.text((ima.width + 62, 60), "2×2 Periodic Hex Flower RVE (Point A)", fill=(180, 83, 9), font=col_font)

        canvas.paste(ima, (0, header_h))
        canvas.paste(imr, (ima.width, header_h))
        draw.line([(ima.width, header_h), (ima.width, H)], fill=(226, 232, 240), width=2)
        composed.append(canvas)

    out_gif = ANIM_DIR / "arch_bridge_multiscale.gif"
    _save_gif(composed, out_gif, fps=10, hold_last_ms=1400)
    return out_gif, {"result": res, "pvd_arch": pvd_arch}


def build_rve_modes_animation(pvpython: str) -> Path:
    """Animation 4: Periodic 2x2 Unit Cell 1 & Unit Cell 2 under Tension -> Shear -> Biaxial Compression."""
    print("\n=== Building Animation 4: Periodic Microscale RVE Deformation Gallery ===")
    rve1 = load_rve_solver("uc1", ini_incr=0.2, max_incr=0.5)
    rve2 = load_rve_solver("uc2", ini_incr=0.2, max_incr=0.5)

    # Smooth periodic trajectory across 3 iconic finite-strain loading modes (24 frames)
    def make_mode_schedule():
        frames_spec = []
        # 1. Uniaxial tension: F11: 1 -> 1.45, F22: 1 -> 0.85
        for t in np.linspace(0.0, 1.0, 8):
            s = np.sin(np.pi * t)  # 0 -> 1 -> 0
            F = np.array([[1.0 + 0.45 * s, 0.0], [0.0, 1.0 - 0.15 * s]])
            frames_spec.append(("Uniaxial Tension", F))
        # 2. Simple shear: F12: 0 -> 0.45 -> 0
        for t in np.linspace(0.0, 1.0, 9)[1:]:
            s = np.sin(np.pi * t)
            F = np.array([[1.0, 0.45 * s], [0.0, 1.0]])
            frames_spec.append(("Simple Shear", F))
        # 3. Biaxial compression / stretch: F11: 1 -> 0.78, F22: 1 -> 1.25
        for t in np.linspace(0.0, 1.0, 9)[1:]:
            s = np.sin(np.pi * t)
            F = np.array([[1.0 - 0.22 * s, 0.0], [0.0, 1.0 + 0.25 * s]])
            frames_spec.append(("Pure Shear / Compression", F))
        return frames_spec

    schedule = make_mode_schedule()
    dir1 = WORK_DIR / "rve_modes" / "vtu_uc1"
    dir2 = WORK_DIR / "rve_modes" / "vtu_uc2"
    ent1, ent2 = [], []
    for i, (_, F) in enumerate(schedule):
        h1 = rve1.solve(F)
        h2 = rve2.solve(F)
        f1, f2 = f"uc1_{i:04d}.vtu", f"uc2_{i:04d}.vtu"
        export_rve_state_vtu(dir1 / f1, rve1.mesh, h1.u_micro, h1.F_micro_elem, h1.P_micro_elem, F, L1=rve1.rve.L1, L2=rve1.rve.L2, tile=(2, 2))
        export_rve_state_vtu(dir2 / f2, rve2.mesh, h2.u_micro, h2.F_micro_elem, h2.P_micro_elem, F, L1=rve2.rve.L1, L2=rve2.rve.L2, tile=(2, 2))
        ent1.append((float(i), f1))
        ent2.append((float(i), f2))
    pvd1 = write_pvd(dir1 / "uc1.pvd", ent1)
    pvd2 = write_pvd(dir2 / "uc2.pvd", ent2)

    frames1 = _run_pvpython(
        pvpython,
        [
            "--input", str(pvd1), "--output-dir", str(WORK_DIR / "rve_modes" / "frames_uc1"),
            "--field", "von_mises_stress", "--colormap", "Plasma (matplotlib)",
            "--cbar-title", "Micro von Mises Stress", "--width", "480", "--height", "440",
            "--no-edges", "--vmin", "0.0", "--vmax", "38.0", "--pad", "0.10",
        ],
    )
    frames2 = _run_pvpython(
        pvpython,
        [
            "--input", str(pvd2), "--output-dir", str(WORK_DIR / "rve_modes" / "frames_uc2"),
            "--field", "von_mises_stress", "--colormap", "Plasma (matplotlib)",
            "--cbar-title", "Micro von Mises Stress", "--width", "480", "--height", "440",
            "--no-edges", "--vmin", "0.0", "--vmax", "38.0", "--pad", "0.10",
        ],
    )

    title_font = _load_font(20, bold=True)
    col_font = _load_font(15, bold=True)
    sub_font = _load_font(13, bold=False)

    composed: List[Image.Image] = []
    header_h = 84
    for (mode_name, F), f1, f2 in zip(schedule, frames1, frames2):
        im1 = Image.open(f1).convert("RGB")
        im2 = Image.open(f2).convert("RGB")
        W = im1.width + im2.width
        H = header_h + im1.height
        canvas = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        draw.text((18, 8), "Finite-Strain Periodic Homogenization: 2×2 Microstructure Deformation Modes", fill=(15, 23, 42), font=title_font)
        draw.text(
            (18, 34),
            f"Mode: {mode_name}  |  F = [[{F[0,0]:.2f}, {F[0,1]:.2f}], [{F[1,0]:.2f}, {F[1,1]:.2f}]]  |  ParaView 5.10 Render",
            fill=(71, 85, 105),
            font=sub_font,
        )
        draw.text((75, 60), "Unit Cell 1: 3-Phase Square/Ellipse/Circle (Q4)", fill=(30, 64, 175), font=col_font)
        draw.text((im1.width + 75, 60), "Unit Cell 2: 2-Phase Hexagonal Leaf (T3)", fill=(15, 118, 110), font=col_font)
        canvas.paste(im1, (0, header_h))
        canvas.paste(im2, (im1.width, header_h))
        draw.line([(im1.width, header_h), (im1.width, H)], fill=(226, 232, 240), width=2)
        composed.append(canvas)

    out_gif = ANIM_DIR / "rve_homogenization_modes.gif"
    _save_gif(composed, out_gif, fps=9, hold_last_ms=700)
    return out_gif


def build_static_publication_figures(pvpython: str, ref: dict) -> None:
    """Generate publication-quality static validation, benchmark summary, and CPU speedup figures."""
    print("\n=== Building Static Publication Figures ===")
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Surrogate Validation Parity Plot (UC1 & UC2: Stress S and Analytical Tangent CM)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.6), dpi=180)
    configs = [
        ("Unit Cell 1 (3-Phase Rectangular RVE)", "uc1", "unit_cell_1_3phase", "block4"),
        ("Unit Cell 2 (2-Phase Hexagonal Leaf RVE)", "uc2", "unit_cell_2_hex_flower", "block4"),
    ]
    colors_S = ["#1D4ED8", "#0F766E", "#D97706"]
    labels_S = [r"$\bar{S}_{11}$", r"$\bar{S}_{21}$", r"$\bar{S}_{22}$"]

    for row, (title, uc, mdir, btype) in enumerate(configs):
        surr = load_surrogate(uc, block_type=btype)
        ev = surr.evaluate_dataset(DATA_DIR / "models" / mdir / "testing_data.mat")

        axS = axes[row, 0]
        lo, hi = float(ev["S_true"].min()), float(ev["S_true"].max())
        pad = 0.05 * (hi - lo)
        axS.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1.2, alpha=0.6, label="Ideal $y=x$")
        for c in range(3):
            axS.scatter(ev["S_true"][:, c], ev["S_pred"][:, c], s=26, alpha=0.82, color=colors_S[c], label=labels_S[c])
        axS.set_title(f"{title}\nMacro 2nd PK Stress $\\bar{{\\mathbf{{S}}}}$ ($R^2={ev['r2_S']:.6f}$, Rel. $L_2={100*ev['rel_S']:.3f}\\%$)", fontsize=10.5, fontweight="bold")
        axS.set_xlabel("Direct FE² Homogenization $\\bar{S}_{ij}$")
        axS.set_ylabel("DNN Surrogate Prediction $\\hat{S}_{ij}$")
        axS.grid(True, ls=":", alpha=0.5)
        axS.legend(loc="upper left", fontsize=8.5, ncol=2)

        axC = axes[row, 1]
        lo_c, hi_c = float(ev["CM_true"].min()), float(ev["CM_true"].max())
        pad_c = 0.05 * (hi_c - lo_c)
        axC.plot([lo_c - pad_c, hi_c + pad_c], [lo_c - pad_c, hi_c + pad_c], "k--", lw=1.2, alpha=0.6, label="Ideal $y=x$")
        axC.scatter(ev["CM_true"].ravel(), ev["CM_pred"].ravel(), s=16, alpha=0.55, color="#7C3AED", label="All 9 components")
        axC.set_title(f"{title}\nAnalytical Tangent $\\partial\\bar{{\\mathbf{{S}}}}/\\partial\\bar{{\\mathbf{{C}}}}$ ($R^2={ev['r2_CM']:.6f}$, Rel. $L_2={100*ev['rel_CM']:.2f}\\%$)", fontsize=10.5, fontweight="bold")
        axC.set_xlabel("Direct FE² Homogenization $(\\partial\\bar{S}/\\partial\\bar{C})_{ijkl}$")
        axC.set_ylabel("Analytical Backprop $(\\partial\\hat{S}/\\partial\\bar{C})_{ijkl}$")
        axC.grid(True, ls=":", alpha=0.5)
        axC.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Sobolev-Trained ResNet-1D-CNN Surrogate Parity Validation (Unit Cell 1 & Unit Cell 2)", fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(DOCS_DIR / "dnn_surrogate_validation.png", dpi=180)
    plt.close(fig)
    print(f"Saved -> {DOCS_DIR / 'dnn_surrogate_validation.png'}")

    # 2. Benchmarks Summary (All 3 Macro Benchmarks Load-Disp + Principal Stretch Envelope)
    res_c0 = make_cooks_membrane_solver(rot_deg=0.0, mode="dnn", verbose=False).solve()
    res_c90 = make_cooks_membrane_solver(rot_deg=90.0, mode="dnn", verbose=False).solve()
    res_arch = make_half_arch_solver(mode="dnn", verbose=False).solve()
    res_sa = make_shallow_arch_solver(mode="dnn", verbose=False).solve()

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.2), dpi=180)

    # (a) Cook's membrane 0 deg & 90 deg
    ax = axes[0, 0]
    ax.plot(ref["cook0_homo_disp"], ref["cook0_homo_load"], color="#DC2626", lw=2.3, label="Direct FE² (0° RVE)")
    ax.plot(res_c0.node_displacement(231, 1), res_c0.load_ratios(), "o--", color="#2563EB", ms=4.5, lw=1.7, label="Python DNN (0° RVE)")
    ax.plot(ref["cook90_homo_disp"], ref["cook90_homo_load"], color="#059669", lw=2.3, label="Direct FE² (90° RVE)")
    ax.plot(res_c90.node_displacement(231, 1), res_c90.load_ratios(), "s--", color="#D97706", ms=4.2, lw=1.7, label="Python DNN (90° RVE)")
    ax.set_title("(a) Cook's Membrane: Anisotropic 0° vs 90° Rotation (UC1)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Tip Vertical Displacement $\\bar{u}_y$ (Node 231)")
    ax.set_ylabel("Normalized Load Factor $\\lambda$")
    ax.grid(True, ls=":", alpha=0.55)
    ax.legend(fontsize=8.5)

    # (b) Half Arch (UC2)
    ax = axes[0, 1]
    ax.plot(-ref["arch_homo_disp"], ref["arch_homo_load"], color="#DC2626", lw=2.3, label="Direct FE² Homogenization (UC2)")
    ax.plot(-res_arch.node_displacement(13, 1), res_arch.load_ratios(), "o--", color="#2563EB", ms=4.5, lw=1.8, label="Python DNN Surrogate (UC2)")
    ax.set_title("(b) Arch Bridge with Hexagonal Leaf RVE (UC2)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Crown Downward Deflection $-\\bar{u}_y$ (Node 13)")
    ax.set_ylabel("Normalized Load Factor $\\lambda$")
    ax.grid(True, ls=":", alpha=0.55)
    ax.legend(fontsize=8.5)

    # (c) Shallow Arch Snap-Through (UC1)
    ax = axes[1, 0]
    supp_sa = [1, 2, 3, 4, 5, 801, 802, 803, 804, 805]
    ax.axhline(0.0, color="#94A3B8", lw=0.9)
    ax.plot(ref["shallow_homo_disp"], ref["shallow_homo_load"], color="#DC2626", lw=2.3, label="Direct FE² Homogenization (UC1)")
    ax.plot(-res_sa.node_displacement(405, 1), res_sa.sum_reaction(supp_sa, 1), "--", color="#2563EB", lw=2.1, label="Python DNN Surrogate (UC1)")
    ax.set_title("(c) Shallow Arch Snap-Through Buckling (UC1)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Crown Downward Displacement $-\\bar{u}_y$ (Node 405)")
    ax.set_ylabel("Total Support Reaction Force")
    ax.grid(True, ls=":", alpha=0.55)
    ax.legend(fontsize=8.5)

    # (d) Principal stretch envelope across all benchmarks inside [0.5, 2.0]^2 training box
    ax = axes[1, 1]
    box_x = [0.5, 2.0, 2.0, 0.5, 0.5]
    box_y = [0.5, 0.5, 2.0, 2.0, 0.5]
    ax.fill(box_x, box_y, color="#FEF08A", alpha=0.35, edgecolor="#CA8A04", lw=1.6, label="Training Domain $[0.5, 2.0]^2$")
    for lbl, r_obj, col in [
        ("Cook's Membrane (0°)", res_c0, "#2563EB"),
        ("Arch Bridge (UC2)", res_arch, "#059669"),
        ("Shallow Arch (UC1)", res_sa, "#DC2626"),
    ]:
        F_all = np.concatenate([st.ele_strain.reshape(-1, 4) for st in r_obj.steps[1:]], axis=0)
        lams = compute_principal_stretches(F_all)
        stride = max(1, len(lams) // 2500)
        ax.scatter(lams[::stride, 0], lams[::stride, 1], s=5, alpha=0.45, color=col, label=lbl)
    ax.set_xlim(0.35, 2.15)
    ax.set_ylim(0.35, 2.15)
    ax.set_aspect("equal")
    ax.set_title("(d) Macroscale Principal Stretch Envelope vs Training Space", fontsize=10.5, fontweight="bold")
    ax.set_xlabel(r"Principal Stretch $\bar{\lambda}_1$")
    ax.set_ylabel(r"Principal Stretch $\bar{\lambda}_2$")
    ax.grid(True, ls=":", alpha=0.55)
    ax.legend(loc="lower right", fontsize=8.0, markerscale=2.2)

    fig.suptitle("Finite-Strain FE² Multiscale Benchmarks: Python DNN Surrogate vs Direct Homogenization", fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(DOCS_DIR / "benchmarks_summary.png", dpi=180)
    plt.close(fig)
    print(f"Saved -> {DOCS_DIR / 'benchmarks_summary.png'}")

    # 3. CPU Efficiency & Speedup Plot (Paper Figs. 22-23)
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_cpu_benchmark", REPO_ROOT / "scripts" / "run_cpu_benchmark.py")
    cpu_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(cpu_mod)
    cpu = cpu_mod.run_cpu_benchmark(n_dnn_repeats=150)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=180)
    for ax, (uc, title) in zip(
        axes,
        [
            ("uc1", "Unit Cell 1: 3-Phase Q4 RVE (2,012 elements)"),
            ("uc2", "Unit Cell 2: 2-Phase Hexagonal Leaf T3 RVE (14,008 elements)"),
        ],
    ):
        d0 = cpu[uc]["theta_0"]
        d45 = cpu[uc]["theta_45"]
        ax.semilogy(d0["lams"], d0["t_homo"] * 1e3, "o-", color="#DC2626", lw=2.0, label="Direct Homogenization ($\\theta=0°$)")
        ax.semilogy(d45["lams"], d45["t_homo"] * 1e3, "s--", color="#EA580C", lw=2.0, label="Direct Homogenization ($\\theta=45°$)")
        ax.semilogy(d0["lams"], d0["t_dnn"] * 1e3, "^-", color="#2563EB", lw=2.0, label="DNN Surrogate ($\\theta=0°$)")
        ax.semilogy(d45["lams"], d45["t_dnn"] * 1e3, "v--", color="#0F766E", lw=2.0, label="DNN Surrogate ($\\theta=45°$)")
        sp_min = min(d0["speedup"].min(), d45["speedup"].min())
        sp_max = max(d0["speedup"].max(), d45["speedup"].max())
        ax.set_title(f"{title}\nSpeedup: {sp_min:,.0f}× – {sp_max:,.0f}×", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(r"Loading Parameter $\lambda$  ($\bar{\lambda}_1=1+2\lambda,\; \bar{\lambda}_2=1-\lambda$)")
        ax.set_ylabel("Wall-Clock Time per Gauss Point (ms, log scale)")
        ax.grid(True, which="both", ls=":", alpha=0.55)
        ax.legend(fontsize=8.2)

    fig.suptitle("Single-Integration-Point Evaluation Time: Pure-NumPy DNN Surrogate vs Direct RVE Homogenization", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(DOCS_DIR / "cpu_speedup.png", dpi=180)
    plt.close(fig)
    print(f"Saved -> {DOCS_DIR / 'cpu_speedup.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ParaView animations and publication figures.")
    parser.add_argument("--pvpython", type=str, default=None)
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["all", "shallow", "cooks", "arch", "rve_modes", "figures"],
        default=["all"],
        help="Subset of artifacts to regenerate.",
    )
    args = parser.parse_args()

    pvpython = _find_pvpython(args.pvpython)
    ref = np.load(DATA_DIR / "reference" / "matlab_reference_curves.npz")
    ANIM_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    targets = set(args.only)
    run_all = "all" in targets
    if run_all or "shallow" in targets:
        build_shallow_arch_animation(pvpython, ref)
    if run_all or "cooks" in targets:
        build_cooks_membrane_animation(pvpython, ref)
    if run_all or "arch" in targets:
        build_arch_bridge_animation(pvpython, ref)
    if run_all or "rve_modes" in targets:
        build_rve_modes_animation(pvpython)
    if run_all or "figures" in targets:
        build_static_publication_figures(pvpython, ref)
    print("\nRequested animations and figures generated successfully!")


if __name__ == "__main__":
    main()
