"""ParaView (pvpython) offscreen rendering pipeline for finite-strain FE2 visualizations.

Run with ParaView's Python interpreter::

    /Applications/ParaView-5.10.1.app/Contents/bin/pvpython scripts/render_paraview.py \\
        --input results/shallow_arch/macro/shallow_arch.pvd \\
        --output-dir results/frames/shallow_arch \\
        --field von_mises_stress \\
        --colormap "Plasma (matplotlib)" \\
        --width 1100 --height 480

Supports:
    - Macroscale deformed meshes via ``WarpByVector`` (optional undeformed wireframe ghost)
    - Symmetric full-arch mirroring via ParaView ``Reflect`` filter (``--mirror-xmax``)
    - Periodic microscale RVE mosaics (Q4 and T3) colored by stress or material phase
    - Fixed camera framing and fixed color range across all time steps for smooth animations
"""

from __future__ import annotations

import argparse
import json
import os
import xml.etree.ElementTree as ET

import paraview.simple as pvs


def _parse_pvd_files(pvd_path: str):
    """Return list of (timestep, abs_vtu_path) from a .pvd collection."""
    tree = ET.parse(pvd_path)
    base_dir = os.path.dirname(os.path.abspath(pvd_path))
    entries = []
    for ds in tree.findall(".//DataSet"):
        t = float(ds.attrib.get("timestep", "0"))
        f = ds.attrib["file"]
        entries.append((t, os.path.join(base_dir, f)))
    return entries


def _compute_global_bounds_and_range(vtu_files, field_name, assoc, mirror_xmax, warp_scale):
    """Scan start, middle, and final VTU files to lock camera bounds & color range across frames."""
    sample_indices = sorted(set([0, len(vtu_files) // 2, len(vtu_files) - 1]))
    xmin, xmax = 1e30, -1e30
    ymin, ymax = 1e30, -1e30
    fmin, fmax = 1e30, -1e30

    for idx in sample_indices:
        reader = pvs.XMLUnstructuredGridReader(FileName=[vtu_files[idx]])
        src = reader
        if warp_scale > 0.0:
            src = pvs.WarpByVector(Input=src)
            src.Vectors = ["POINTS", "displacement"]
            src.ScaleFactor = warp_scale
        if mirror_xmax:
            src = pvs.Reflect(Input=src)
            src.Plane = "X Max"
            src.CopyInput = 1
        src.UpdatePipeline()
        info = src.GetDataInformation()
        b = info.GetBounds()
        xmin = min(xmin, b[0])
        xmax = max(xmax, b[1])
        ymin = min(ymin, b[2])
        ymax = max(ymax, b[3])

        if assoc == "POINTS":
            arr_info = info.GetPointDataInformation().GetArrayInformation(field_name)
        else:
            arr_info = info.GetCellDataInformation().GetArrayInformation(field_name)
        if arr_info is not None:
            r = arr_info.GetComponentRange(0)
            fmin = min(fmin, r[0])
            fmax = max(fmax, r[1])
        pvs.Delete(src)
        if src is not reader:
            pvs.Delete(reader)

    return (xmin, xmax, ymin, ymax), (fmin, fmax)


def render_pvd_frames(
    pvd_path: str,
    output_dir: str,
    field_name: str = "von_mises_stress",
    assoc: str = "POINTS",
    colormap: str = "Plasma (matplotlib)",
    cbar_title: str = "von Mises Stress",
    width: int = 960,
    height: int = 640,
    show_edges: bool = True,
    show_ghost: bool = False,
    mirror_xmax: bool = False,
    warp_scale: float = 1.0,
    vmin: float | None = None,
    vmax: float | None = None,
    pad_frac: float = 0.08,
    bg_rgb=(1.0, 1.0, 1.0),
    show_colorbar: bool = True,
    step_stride: int = 1,
    only_last: bool = False,
):
    """Render every selected frame of a ParaView ``.pvd`` series to crisp PNG images."""
    os.makedirs(output_dir, exist_ok=True)
    entries = _parse_pvd_files(pvd_path)
    if not entries:
        raise RuntimeError(f"No DataSet entries found in {pvd_path}")

    vtu_files = [e[1] for e in entries]
    bounds, (auto_min, auto_max) = _compute_global_bounds_and_range(
        vtu_files, field_name, assoc, mirror_xmax, warp_scale
    )
    cmin = auto_min if vmin is None else vmin
    cmax = auto_max if vmax is None else vmax
    if cmax <= cmin + 1e-12:
        cmax = cmin + 1.0

    # Configure fixed 2D orthographic camera spanning all frames
    xmin, xmax, ymin, ymax = bounds
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    dx = max(xmax - xmin, 1e-6)
    dy = max(ymax - ymin, 1e-6)
    aspect = float(width) / float(height)
    # ParaView ParallelScale is half the vertical viewport height
    half_h = max(0.5 * dy, 0.5 * dx / aspect) * (1.0 + pad_frac)
    cy_cam = cy
    if show_colorbar:
        # Leave clean bottom band for the horizontal scalar bar
        half_h *= 1.15
        cy_cam = cy - 0.14 * half_h

    if only_last:
        frame_indices = [len(entries) - 1]
    else:
        frame_indices = list(range(0, len(entries), step_stride))
        if frame_indices[-1] != len(entries) - 1:
            frame_indices.append(len(entries) - 1)

    pvs._DisableFirstRenderCameraReset()

    # Optional undeformed ghost wireframe from frame 0
    ghost_src = None
    view = pvs.CreateRenderView()
    view.ViewSize = [width, height]
    try:
        view.UseColorPaletteForBackground = 0
    except Exception:
        pass
    view.Background = list(bg_rgb)
    view.OrientationAxesVisibility = 0
    view.InteractionMode = "2D"
    view.CameraParallelProjection = 1
    view.CameraPosition = [cx, cy_cam, 10.0 * max(dx, dy)]
    view.CameraFocalPoint = [cx, cy_cam, 0.0]
    view.CameraViewUp = [0.0, 1.0, 0.0]
    view.CameraParallelScale = half_h

    if show_ghost:
        ghost_reader = pvs.XMLUnstructuredGridReader(FileName=[vtu_files[0]])
        ghost_src = ghost_reader
        if mirror_xmax:
            ghost_src = pvs.Reflect(Input=ghost_src)
            ghost_src.Plane = "X Max"
            ghost_src.CopyInput = 1
        gdisp = pvs.Show(ghost_src, view)
        gdisp.Representation = "Wireframe"
        gdisp.AmbientColor = [0.72, 0.75, 0.80]
        gdisp.DiffuseColor = [0.72, 0.75, 0.80]
        gdisp.Opacity = 0.45
        gdisp.LineWidth = 1.0

    # Prepare color transfer function once
    lut = pvs.GetColorTransferFunction(field_name)
    try:
        lut.ApplyPreset(colormap, True)
    except Exception:
        lut.ApplyPreset("Cool to Warm", True)
    lut.RescaleTransferFunction(cmin, cmax)

    rendered_paths = []
    for out_idx, f_idx in enumerate(frame_indices):
        reader = pvs.XMLUnstructuredGridReader(FileName=[vtu_files[f_idx]])
        src = reader
        if warp_scale > 0.0:
            src = pvs.WarpByVector(Input=src)
            src.Vectors = ["POINTS", "displacement"]
            src.ScaleFactor = warp_scale
        if mirror_xmax:
            src = pvs.Reflect(Input=src)
            src.Plane = "X Max"
            src.CopyInput = 1

        disp = pvs.Show(src, view)
        disp.Representation = "Surface With Edges" if show_edges else "Surface"
        if show_edges:
            disp.EdgeColor = [0.22, 0.24, 0.28]
            disp.LineWidth = 0.45
        pvs.ColorBy(disp, (assoc, field_name))
        disp.LookupTable = lut
        lut.RescaleTransferFunction(cmin, cmax)

        if show_colorbar:
            disp.SetScalarBarVisibility(view, True)
            sb = pvs.GetScalarBar(lut, view)
            sb.Title = cbar_title
            sb.ComponentTitle = ""
            sb.Orientation = "Horizontal"
            sb.WindowLocation = "Lower Center"
            sb.ScalarBarLength = 0.46
            sb.ScalarBarThickness = 14
            sb.TitleFontSize = 15
            sb.LabelFontSize = 13
            sb.TitleColor = [0.12, 0.14, 0.18]
            sb.LabelColor = [0.12, 0.14, 0.18]
            sb.TitleBold = 1
            sb.AutomaticLabelFormat = 0
            sb.LabelFormat = "%-#6.2g"
        else:
            disp.SetScalarBarVisibility(view, False)

        pvs.Render(view)
        out_png = os.path.join(output_dir, f"frame_{out_idx:04d}.png")
        pvs.SaveScreenshot(out_png, view, ImageResolution=[width, height])
        rendered_paths.append(out_png)

        pvs.Hide(src, view)
        pvs.Delete(src)
        if src is not reader:
            pvs.Delete(reader)

    pvs.Delete(view)
    meta_path = os.path.join(output_dir, "camera_meta.json")
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(
            {
                "width": int(width),
                "height": int(height),
                "cx": float(cx),
                "cy_cam": float(cy_cam),
                "half_h": float(half_h),
                "bounds": [float(xmin), float(xmax), float(ymin), float(ymax)],
                "frame_indices": [int(i) for i in frame_indices],
            },
            mf,
            indent=2,
        )
    print(f"Rendered {len(rendered_paths)} ParaView frames -> {output_dir} (range=[{cmin:.3g}, {cmax:.3g}])")
    return rendered_paths


def main():
    parser = argparse.ArgumentParser(description="ParaView pvpython offscreen renderer for FE2 .pvd series.")
    parser.add_argument("--input", required=True, help="Path to .pvd file.")
    parser.add_argument("--output-dir", required=True, help="Directory for rendered PNG frames.")
    parser.add_argument("--field", default="von_mises_stress")
    parser.add_argument("--assoc", choices=["POINTS", "CELLS"], default="POINTS")
    parser.add_argument("--colormap", default="Plasma (matplotlib)")
    parser.add_argument("--cbar-title", default="von Mises Stress")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--no-edges", action="store_true")
    parser.add_argument("--ghost", action="store_true", help="Overlay undeformed reference wireframe.")
    parser.add_argument("--mirror-xmax", action="store_true", help="Mirror geometry across X Max (for half-arch).")
    parser.add_argument("--warp-scale", type=float, default=1.0)
    parser.add_argument("--vmin", type=float, default=None)
    parser.add_argument("--vmax", type=float, default=None)
    parser.add_argument("--pad", type=float, default=0.08)
    parser.add_argument("--no-colorbar", action="store_true")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--only-last", action="store_true")
    args = parser.parse_args()

    render_pvd_frames(
        pvd_path=args.input,
        output_dir=args.output_dir,
        field_name=args.field,
        assoc=args.assoc,
        colormap=args.colormap,
        cbar_title=args.cbar_title,
        width=args.width,
        height=args.height,
        show_edges=not args.no_edges,
        show_ghost=args.ghost,
        mirror_xmax=args.mirror_xmax,
        warp_scale=args.warp_scale,
        vmin=args.vmin,
        vmax=args.vmax,
        pad_frac=args.pad,
        show_colorbar=not args.no_colorbar,
        step_stride=args.stride,
        only_last=args.only_last,
    )


if __name__ == "__main__":
    main()
