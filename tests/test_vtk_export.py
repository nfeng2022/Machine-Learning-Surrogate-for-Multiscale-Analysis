"""Verification tests for VTK XML (.vtu) and ParaView (.pvd) exporters."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

from fe2_surrogate.benchmarks import load_rve_solver, make_single_element_solver
from fe2_surrogate.postprocess import export_macro_series_vtu, export_rve_series_vtu


def test_macro_and_rve_vtu_pvd_export(tmp_path: Path) -> None:
    """Verify exported .vtu and .pvd files are valid XML with expected fields & counts."""
    # Macro Q4 time series
    res_mac = make_single_element_solver("uc1", "tension", mode="dnn", n_steps=3).solve()
    pvd_mac = export_macro_series_vtu(res_mac, tmp_path / "macro", prefix="test_mac")
    assert pvd_mac.exists()

    pvd_tree = ET.parse(pvd_mac)
    datasets = pvd_tree.findall(".//DataSet")
    assert len(datasets) == res_mac.nsteps

    vtu_path = pvd_mac.parent / datasets[-1].attrib["file"]
    vtu_tree = ET.parse(vtu_path)
    piece = vtu_tree.find(".//Piece")
    assert piece is not None
    assert int(piece.attrib["NumberOfPoints"]) == 4
    assert int(piece.attrib["NumberOfCells"]) == 1
    pt_names = {el.attrib["Name"] for el in vtu_tree.findall(".//PointData/DataArray")}
    assert {"displacement", "P11", "P22", "von_mises_stress", "lambda_1", "lambda_2"}.issubset(pt_names)

    # Micro RVE T3 (UC2 hexagonal) 2x2 periodic tiled export
    rve = load_rve_solver("uc2", ini_incr=0.5, max_incr=0.5)
    hres = rve.solve(np.array([[1.08, 0.02], [0.02, 0.96]]), record_all_steps=True)
    pvd_rve = export_rve_series_vtu(rve, hres, tmp_path / "rve_uc2", prefix="rve2", tile=(2, 2))
    assert pvd_rve.exists()
    rve_datasets = ET.parse(pvd_rve).findall(".//DataSet")
    assert len(rve_datasets) == len(hres.steps)
    rve_piece = ET.parse(pvd_rve.parent / rve_datasets[-1].attrib["file"]).find(".//Piece")
    assert rve_piece is not None
    assert int(rve_piece.attrib["NumberOfPoints"]) == 4 * rve.mesh.nnodes
    assert int(rve_piece.attrib["NumberOfCells"]) == 4 * rve.mesh.nele
