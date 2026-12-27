"""Build a publication-grade editable PowerPoint (.pptx) methodology flowchart and export PDF & PNG.

Generates:
    - ``docs/surrogate_architecture.pptx``  (native editable PowerPoint slide)
    - ``docs/surrogate_architecture.pdf``   (vector PDF via LibreOffice Impress headless)
    - ``docs/surrogate_architecture.png``   (300-DPI raster PNG via Poppler pdftoppm)

Zero third-party Python slide dependencies: writes valid OOXML PresentationML / DrawingML
directly using Python's standard library.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple
from xml.sax.saxutils import escape

EMU_PER_INCH = 914400
SLIDE_W_IN = 13.333
SLIDE_H_IN = 5.45
SLIDE_W = int(round(SLIDE_W_IN * EMU_PER_INCH))
SLIDE_H = int(round(SLIDE_H_IN * EMU_PER_INCH))

FONT_SANS = "Helvetica Neue"
FONT_FALLBACK = "Arial"

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
SOFFICE_DEFAULT = "/Applications/LibreOffice.app/Contents/MacOS/soffice"
PDFTOPPM_DEFAULT = "/opt/homebrew/bin/pdftoppm"


def emu(inches: float) -> int:
    return int(round(inches * EMU_PER_INCH))


class SlideBuilder:
    """Minimal OOXML DrawingML builder for clean vector PowerPoint slides."""

    def __init__(self, width_emu: int = SLIDE_W, height_emu: int = SLIDE_H) -> None:
        self.width = width_emu
        self.height = height_emu
        self._id = 10
        self._shapes: List[str] = []

    def _next_id(self) -> int:
        self._id += 1
        return self._id

    @staticmethod
    def _run_xml(
        text: str,
        size_pt: float = 10.0,
        color: str = "0F172A",
        bold: bool = False,
        italic: bool = False,
        baseline: int = 0,
        font: str = FONT_SANS,
    ) -> str:
        attrs = [f'lang="en-US"', f'sz="{int(round(size_pt * 100))}"', 'dirty="0"']
        if bold:
            attrs.append('b="1"')
        if italic:
            attrs.append('i="1"')
        if baseline != 0:
            attrs.append(f'baseline="{baseline}"')
        rpr = (
            f'<a:rPr {" ".join(attrs)}>'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
            f'<a:latin typeface="{font}"/>'
            f'<a:cs typeface="{font}"/>'
            f"</a:rPr>"
        )
        return f"<a:r>{rpr}<a:t>{escape(text)}</a:t></a:r>"

    @classmethod
    def _para_xml(
        cls,
        runs: List[Tuple],
        align: str = "ctr",
        space_before_pt: float = 0.0,
        space_after_pt: float = 0.0,
        line_spacing_pct: Optional[int] = None,
    ) -> str:
        ppr_inner = ""
        if line_spacing_pct is not None:
            ppr_inner += f'<a:lnSpc><a:spcPct val="{line_spacing_pct * 1000}"/></a:lnSpc>'
        if space_before_pt > 0:
            ppr_inner += f'<a:spcBef><a:spcPts val="{int(round(space_before_pt * 100))}"/></a:spcBef>'
        if space_after_pt > 0:
            ppr_inner += f'<a:spcAft><a:spcPts val="{int(round(space_after_pt * 100))}"/></a:spcAft>'
        ppr = f'<a:pPr algn="{align}">{ppr_inner}</a:pPr>'
        runs_xml = "".join(cls._run_xml(*r) for r in runs)
        return f"<a:p>{ppr}{runs_xml}</a:p>"

    def add_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: Optional[str] = "FFFFFF",
        stroke: Optional[str] = None,
        stroke_pt: float = 1.0,
        dash: Optional[str] = None,
        rounded: bool = True,
        radius_adj: int = 8000,
        shadow: bool = False,
        paragraphs: Optional[List[str]] = None,
        anchor: str = "ctr",
        pad_lr_in: float = 0.08,
        pad_tb_in: float = 0.04,
        geom: Optional[str] = None,
    ) -> None:
        sid = self._next_id()
        prst = geom if geom is not None else ("roundRect" if rounded else "rect")
        av_lst = (
            f'<a:avLst><a:gd name="adj" fmla="val {radius_adj}"/></a:avLst>'
            if prst == "roundRect"
            else "<a:avLst/>"
        )
        fill_xml = (
            f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
            if fill is not None
            else "<a:noFill/>"
        )
        if stroke is not None:
            dash_xml = f'<a:prstDash val="{dash}"/>' if dash else ""
            ln_xml = (
                f'<a:ln w="{int(round(stroke_pt * 12700))}">'
                f'<a:solidFill><a:srgbClr val="{stroke}"/></a:solidFill>'
                f"{dash_xml}</a:ln>"
            )
        else:
            ln_xml = "<a:ln><a:noFill/></a:ln>"

        effect_xml = (
            '<a:effectLst><a:outerShdw blurRad="88900" dist="25400" dir="5400000" algn="ctr" rotWithShape="0">'
            '<a:srgbClr val="0F172A"><a:alpha val="12000"/></a:srgbClr>'
            "</a:outerShdw></a:effectLst>"
            if shadow
            else ""
        )

        body_pr = (
            f'<a:bodyPr wrap="square" lIns="{emu(pad_lr_in)}" rIns="{emu(pad_lr_in)}" '
            f'tIns="{emu(pad_tb_in)}" bIns="{emu(pad_tb_in)}" anchor="{anchor}"/>'
        )
        p_xml = "".join(paragraphs) if paragraphs else '<a:p><a:endParaRPr lang="en-US"/></a:p>'

        self._shapes.append(
            f'<p:sp>'
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="Shape {sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr>'
            f'<a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="{prst}">{av_lst}</a:prstGeom>'
            f"{fill_xml}{ln_xml}{effect_xml}"
            f"</p:spPr>"
            f'<p:txBody>{body_pr}<a:lstStyle/>{p_xml}</p:txBody>'
            f"</p:sp>"
        )

    def add_textbox(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        paragraphs: List[str],
        anchor: str = "ctr",
        pad_lr_in: float = 0.02,
        pad_tb_in: float = 0.01,
    ) -> None:
        self.add_rect(
            x, y, w, h, fill=None, stroke=None, rounded=False,
            paragraphs=paragraphs, anchor=anchor, pad_lr_in=pad_lr_in, pad_tb_in=pad_tb_in,
        )

    def add_line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "334155",
        width_pt: float = 1.75,
        dash: Optional[str] = None,
        arrow_end: bool = True,
        arrow_size: str = "med",
    ) -> None:
        sid = self._next_id()
        x = min(x1, x2)
        y = min(y1, y2)
        w = abs(x2 - x1)
        h = abs(y2 - y1)
        flip_h = ' flipH="1"' if x2 < x1 else ""
        flip_v = ' flipV="1"' if y2 < y1 else ""
        dash_xml = f'<a:prstDash val="{dash}"/>' if dash else ""
        tail_xml = f'<a:tailEnd type="triangle" w="{arrow_size}" len="{arrow_size}"/>' if arrow_end else ""
        self._shapes.append(
            f"<p:cxnSp>"
            f'<p:nvCxnSpPr><p:cNvPr id="{sid}" name="Line {sid}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>'
            f"<p:spPr>"
            f'<a:xfrm{flip_h}{flip_v}><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="line"><a:avLst/></a:prstGeom>'
            f'<a:ln w="{int(round(width_pt * 12700))}" cap="flat">'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
            f"{dash_xml}{tail_xml}</a:ln>"
            f"</p:spPr>"
            f"</p:cxnSp>"
        )

    def write_pptx(self, out_path: Path) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slides/slide1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>
  <Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>
  <Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>
  <Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>
</Types>"""

        root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
</Relationships>"""

        presentation_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
                xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>
  <p:sldIdLst><p:sldId id="256" r:id="rId2"/></p:sldIdLst>
  <p:sldSz cx="{self.width}" cy="{self.height}" type="custom"/>
  <p:notesSz cx="{self.height}" cy="{self.width}"/>
</p:presentation>"""

        pres_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide1.xml"/>
</Relationships>"""

        slide_master_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
             xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
             xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
    </p:spTree>
  </p:cSld>
  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
  <p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>
</p:sldMaster>"""

        master_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>
</Relationships>"""

        slide_layout_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
             xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
             xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1">
  <p:cSld name="Blank">
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
    </p:spTree>
  </p:cSld>
</p:sldLayout>"""

        layout_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>
</Relationships>"""

        theme_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="EditorialFE2">
  <a:themeElements>
    <a:clrScheme name="Editorial">
      <a:dk1><a:srgbClr val="0F172A"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>
      <a:dk2><a:srgbClr val="334155"/></a:dk2><a:lt2><a:srgbClr val="F8FAFC"/></a:lt2>
      <a:accent1><a:srgbClr val="1E3A5F"/></a:accent1><a:accent2><a:srgbClr val="0F766E"/></a:accent2>
      <a:accent3><a:srgbClr val="2563EB"/></a:accent3><a:accent4><a:srgbClr val="7C3AED"/></a:accent4>
      <a:accent5><a:srgbClr val="B45309"/></a:accent5><a:accent6><a:srgbClr val="475569"/></a:accent6>
      <a:hlink><a:srgbClr val="2563EB"/></a:hlink><a:folHlink><a:srgbClr val="7C3AED"/></a:folHlink>
    </a:clrScheme>
    <a:fontScheme name="CleanSans">
      <a:majorFont><a:latin typeface="{FONT_SANS}"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont>
      <a:minorFont><a:latin typeface="{FONT_SANS}"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont>
    </a:fontScheme>
    <a:fmtScheme name="Clean">
      <a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>
      <a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="28575"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>
      <a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>
      <a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>
    </a:fmtScheme>
  </a:themeElements>
</a:theme>"""

        slide_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
       xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
      {"".join(self._shapes)}
    </p:spTree>
  </p:cSld>
</p:sld>"""

        slide_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
</Relationships>"""

        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("_rels/.rels", root_rels)
            zf.writestr("ppt/presentation.xml", presentation_xml)
            zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
            zf.writestr("ppt/slideMasters/slideMaster1.xml", slide_master_xml)
            zf.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", master_rels)
            zf.writestr("ppt/slideLayouts/slideLayout1.xml", slide_layout_xml)
            zf.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", layout_rels)
            zf.writestr("ppt/theme/theme1.xml", theme_xml)
            zf.writestr("ppt/slides/slide1.xml", slide_xml)
            zf.writestr("ppt/slides/_rels/slide1.xml.rels", slide_rels)
        return out_path


def build_methodology_slide(pptx_path: Path) -> Path:
    """Construct the clean widescreen editorial PowerPoint diagram."""
    sb = SlideBuilder(SLIDE_W, SLIDE_H)
    P = sb._para_xml

    # ── Header Band ──────────────────────────────────────────────────────────
    sb.add_textbox(
        0.30, 0.16, 12.73, 0.36,
        [P([
            ("Frame-Indifferent FE", 18.0, "0F172A", True),
            ("2", 18.0, "0F172A", True, False, 30000),
            (" Constitutive Surrogate & Exact Analytical Tangent Pipeline", 18.0, "0F172A", True),
        ], align="l")],
    )
    sb.add_textbox(
        0.30, 0.50, 12.73, 0.26,
        [P([
            ("Objectivity-preserving (C̄, S̄) material formulation  ·  Sobolev-trained ResNet-1D-CNN (PyTorch)  ·  Matrix-free forward-mode Jacobian backpropagation", 10.2, "64748B", False),
        ], align="l")],
    )
    sb.add_line(0.30, 0.84, 13.03, 0.84, color="E2E8F0", width_pt=1.0, arrow_end=False)

    # Helper for elevated stage cards with top accent stripe + step badge
    def add_stage_card(x: float, y: float, w: float, h: float, step_num: str, title: str, accent: str, dashed: bool = False):
        sb.add_rect(
            x, y, w, h, fill="FFFFFF",
            stroke=accent if dashed else "CBD5E1",
            stroke_pt=1.5 if dashed else 1.0,
            dash="dash" if dashed else None,
            rounded=True, radius_adj=4500, shadow=True,
        )
        # Top colored accent bar (flush inset)
        sb.add_rect(x + 0.06, y + 0.05, w - 0.12, 0.06, fill=accent, stroke=None, rounded=True, radius_adj=50000)
        # Numbered pill badge
        sb.add_rect(
            x + 0.14, y + 0.18, 0.42, 0.24, fill=accent, stroke=None,
            rounded=True, radius_adj=50000,
            paragraphs=[P([(step_num, 8.8, "FFFFFF", True)], align="ctr")],
            pad_lr_in=0.02, pad_tb_in=0.0,
        )
        # Stage title
        sb.add_textbox(
            x + 0.62, y + 0.17, w - 0.74, 0.26,
            [P([(title, 10.2, accent, True)], align="l")],
            pad_lr_in=0.0, pad_tb_in=0.0,
        )
        sb.add_line(x + 0.14, y + 0.49, x + w - 0.14, y + 0.49, color="E2E8F0", width_pt=0.75, arrow_end=False)

    # ── STAGE 01: Macro Input, Rotation & Normalization ─────────────────────
    c1x, c1y, c1w, c1h = 0.30, 1.02, 2.58, 3.56
    add_stage_card(c1x, c1y, c1w, c1h, "01", "MACRO INPUT", "1E3A5F")

    # 1a: Deformation Gradient
    sb.add_rect(
        c1x + 0.16, c1y + 0.62, c1w - 0.32, 0.68,
        fill="F8FAFC", stroke="CBD5E1", stroke_pt=0.9, rounded=True, radius_adj=10000,
        paragraphs=[
            P([("Macro Deformation Gradient", 8.6, "475569", True)], align="ctr", space_after_pt=2),
            P([
                ("F̄", 11.0, "0F172A", True),
                (" ∈ ℝ", 10.5, "0F172A", False),
                ("2×2", 10.0, "0F172A", False, False, 30000),
                (",  angle ", 9.5, "475569", False),
                ("α", 10.8, "1E3A5F", True, True),
            ], align="ctr"),
        ],
    )
    sb.add_line(c1x + c1w / 2, c1y + 1.32, c1x + c1w / 2, c1y + 1.50, color="64748B", width_pt=1.3, arrow_size="sm")

    # 1b: Rotation
    sb.add_rect(
        c1x + 0.16, c1y + 1.52, c1w - 0.32, 0.68,
        fill="EFF6FF", stroke="93C5FD", stroke_pt=0.9, rounded=True, radius_adj=10000,
        paragraphs=[
            P([("Microstructure Rotation (Optional)", 8.4, "1E40AF", True)], align="ctr", space_after_pt=2),
            P([
                ("F̄′", 10.8, "1E3A5F", True),
                (" = ", 10.5, "1E3A5F", False),
                ("Q", 10.8, "1E3A5F", True),
                ("(", 10.5, "1E3A5F", False),
                ("α", 10.5, "1E3A5F", True, True),
                (")", 10.5, "1E3A5F", False),
                ("T", 9.6, "1E3A5F", True, False, 30000),
                (" ", 10.5, "1E3A5F", False),
                ("F̄", 10.8, "1E3A5F", True),
                (" ", 10.5, "1E3A5F", False),
                ("Q", 10.8, "1E3A5F", True),
                ("(", 10.5, "1E3A5F", False),
                ("α", 10.5, "1E3A5F", True, True),
                (")", 10.5, "1E3A5F", False),
            ], align="ctr"),
        ],
    )
    sb.add_line(c1x + c1w / 2, c1y + 2.22, c1x + c1w / 2, c1y + 2.40, color="1E3A5F", width_pt=1.3, arrow_size="sm")

    # 1c: Right Cauchy-Green + Z-Score
    sb.add_rect(
        c1x + 0.16, c1y + 2.42, c1w - 0.32, 0.78,
        fill="EFF6FF", stroke="1E3A5F", stroke_pt=1.1, rounded=True, radius_adj=10000,
        paragraphs=[
            P([("Frame-Indifferent Input & Z-Score", 8.4, "1E3A5F", True)], align="ctr", space_after_pt=2),
            P([
                ("C̄", 10.5, "0F172A", True),
                (" = ", 10.2, "0F172A", False),
                ("F̄′", 10.5, "0F172A", True),
                ("T", 9.6, "0F172A", True, False, 30000),
                (" F̄′", 10.5, "0F172A", True),
                ("  →  ", 10.0, "64748B", False),
                ("Ĉ", 10.5, "1E3A5F", True),
                (" ∈ ℝ", 10.2, "1E3A5F", False),
                ("3", 9.8, "1E3A5F", False, False, 30000),
            ], align="ctr", space_after_pt=1),
            P([
                ("Ĉ = (C̄ − μ", 8.6, "475569", False),
                ("C", 8.0, "475569", False, True, -25000),
                (") / σ", 8.6, "475569", False),
                ("C", 8.0, "475569", False, True, -25000),
                ("   (float64)", 8.4, "64748B", False, True),
            ], align="ctr"),
        ],
    )
    sb.add_textbox(
        c1x + 0.12, c1y + 3.25, c1w - 0.24, 0.24,
        [P([("Rigid rotations eliminated automatically", 8.2, "64748B", False, True)], align="ctr")],
    )

    # Connector 01 -> 02
    sb.add_line(c1x + c1w + 0.03, 2.80, 3.30, 2.80, color="1E3A5F", width_pt=2.2, arrow_size="med")
    sb.add_textbox(
        c1x + c1w + 0.02, 2.52, 0.42, 0.22,
        [P([("Ĉ", 10.0, "1E3A5F", True)], align="ctr")],
    )

    # ── STAGE 02: ResNet-1D-CNN Backbone (with Internal Architecture!) ──────
    c2x, c2y, c2w, c2h = 3.33, 1.02, 3.34, 3.56
    add_stage_card(c2x, c2y, c2w, c2h, "02", "RESNET-1D-CNN", "0F766E")

    # "×3 Blocks" pill top-right
    sb.add_rect(
        c2x + c2w - 0.96, c2y + 0.18, 0.82, 0.24,
        fill="CCFBF1", stroke="5EEAD4", stroke_pt=0.8, rounded=True, radius_adj=50000,
        paragraphs=[P([("×3 Blocks", 8.4, "0F766E", True)], align="ctr")],
        pad_lr_in=0.02, pad_tb_in=0.0,
    )

    # Inner dashed repeated-block frame
    ix, iy, iw, ih = c2x + 0.16, c2y + 0.60, c2w - 0.32, 2.60
    sb.add_rect(
        ix, iy, iw, ih, fill="F0FDFA", stroke="5EEAD4", stroke_pt=1.1, dash="dash",
        rounded=True, radius_adj=6000,
    )

    # Layer boxes stacked cleanly on left side of inner frame, leaving clean channel on right for Skip connection
    bx, bw = ix + 0.14, iw - 0.78
    # Layer 1: FC(80, ReLU)
    sb.add_rect(
        bx, iy + 0.14, bw, 0.46, fill="FFFFFF", stroke="0F766E", stroke_pt=1.1, rounded=True, radius_adj=12000,
        paragraphs=[
            P([("Dense FC (80 neurons)", 9.2, "0F172A", True)], align="ctr"),
            P([("ReLU activation", 8.0, "0F766E", False, True)], align="ctr"),
        ],
    )
    # Arrow L1 -> L2
    sb.add_line(bx + bw / 2, iy + 0.62, bx + bw / 2, iy + 0.78, color="0F766E", width_pt=1.4, arrow_size="sm")

    # Layer 2: Conv1D(32, k=2)
    sb.add_rect(
        bx, iy + 0.80, bw, 0.46, fill="FFFFFF", stroke="0D9488", stroke_pt=1.0, rounded=True, radius_adj=12000,
        paragraphs=[
            P([("Conv1D (32 filters, k = 2)", 9.2, "0F172A", True)], align="ctr"),
            P([("equal padding + ReLU", 8.0, "475569", False, True)], align="ctr"),
        ],
    )
    # Arrow L2 -> L3
    sb.add_line(bx + bw / 2, iy + 1.28, bx + bw / 2, iy + 1.44, color="0F766E", width_pt=1.4, arrow_size="sm")

    # Layer 3: Conv1D(1, k=2)
    sb.add_rect(
        bx, iy + 1.46, bw, 0.46, fill="FFFFFF", stroke="0D9488", stroke_pt=1.0, rounded=True, radius_adj=12000,
        paragraphs=[
            P([("Conv1D (1 filter, k = 2)", 9.2, "0F172A", True)], align="ctr"),
            P([("equal padding, linear", 8.0, "475569", False, True)], align="ctr"),
        ],
    )
    # Arrow L3 -> Add circle
    sb.add_line(bx + bw / 2, iy + 1.94, bx + bw / 2, iy + 2.13, color="0F766E", width_pt=1.4, arrow_size="sm")

    # Residual summation circle (+)
    add_cx = bx + bw / 2
    add_cy = iy + 2.31
    add_r = 0.16
    sb.add_rect(
        add_cx - add_r, add_cy - add_r, 2 * add_r, 2 * add_r,
        fill="0F766E", stroke="0F766E", stroke_pt=1.0, geom="ellipse",
        paragraphs=[P([("+", 13.0, "FFFFFF", True)], align="ctr")],
        pad_lr_in=0.0, pad_tb_in=0.0,
    )

    # Clean orthogonal Skip Connection bypass from right edge of FC(80) down to (+) node!
    skip_x = ix + iw - 0.26
    l1_mid_y = iy + 0.37
    sb.add_line(bx + bw, l1_mid_y, skip_x, l1_mid_y, color="0F766E", width_pt=1.6, arrow_end=False)
    sb.add_line(skip_x, l1_mid_y, skip_x, add_cy, color="0F766E", width_pt=1.6, arrow_end=False)
    sb.add_line(skip_x, add_cy, add_cx + add_r + 0.02, add_cy, color="0F766E", width_pt=1.6, arrow_size="sm")
    # Crisp pill badge centered cleanly on the skip wire so text never clashes with the line
    sb.add_rect(
        skip_x - 0.22, iy + 1.22, 0.44, 0.24,
        fill="CCFBF1", stroke="5EEAD4", stroke_pt=0.75, rounded=True, radius_adj=50000,
        paragraphs=[P([("Skip", 8.0, "0F766E", True)], align="ctr")],
        pad_lr_in=0.02, pad_tb_in=0.0,
    )

    # Card 02 footer
    sb.add_textbox(
        c2x + 0.12, c2y + 3.25, c2w - 0.24, 0.24,
        [P([("Block 4 & Block 5  ·  14,006 trainable parameters", 8.3, "475569", False, True)], align="ctr")],
    )

    # ── Dual Parallel Connectors: 02 -> 03a (Forward) & 02 -> 03b (Tangent) ─
    # Split rail at x = 6.91 with clean junction dot
    split_x = 6.91
    sb.add_line(c2x + c2w + 0.02, 2.80, split_x, 2.80, color="334155", width_pt=2.0, arrow_end=False)
    # Upper branch -> 03a (y = 1.84)
    sb.add_line(split_x, 2.80, split_x, 1.84, color="2563EB", width_pt=2.0, arrow_end=False)
    sb.add_line(split_x, 1.84, 7.18, 1.84, color="2563EB", width_pt=2.0, arrow_size="med")
    # Lower branch -> 03b (y = 3.74)
    sb.add_line(split_x, 2.80, split_x, 3.74, color="7C3AED", width_pt=2.0, dash="dash", arrow_end=False)
    sb.add_line(split_x, 3.74, 7.18, 3.74, color="7C3AED", width_pt=2.0, dash="dash", arrow_size="med")
    # Clean junction dot at (split_x, 2.80)
    sb.add_rect(split_x - 0.045, 2.80 - 0.045, 0.09, 0.09, fill="334155", stroke=None, geom="ellipse")

    # ── STAGE 03a (Top): Stress Forward Pass ────────────────────────────────
    c3x, c3w = 7.21, 2.66
    c3ay, c3ah = 1.02, 1.66
    add_stage_card(c3x, c3ay, c3w, c3ah, "3a", "STRESS FORWARD PASS", "2563EB")

    sb.add_rect(
        c3x + 0.16, c3ay + 0.60, c3w - 0.32, 0.34,
        fill="EFF6FF", stroke="BFDBFE", stroke_pt=0.9, rounded=True, radius_adj=16000,
        paragraphs=[P([("Linear FC (80 → 3)  +  Un-normalize", 8.7, "1E40AF", True)], align="ctr")],
    )
    sb.add_textbox(
        c3x + 0.12, c3ay + 1.00, c3w - 0.24, 0.32,
        [P([
            ("S̄", 11.4, "1D4ED8", True),
            (" = ", 11.0, "0F172A", False),
            ("N", 11.2, "1D4ED8", True, True),
            ("θ", 9.4, "1D4ED8", True, True, -25000),
            ("(C̄) ∈ ℝ", 11.0, "0F172A", False),
            ("3", 10.0, "0F172A", False, False, 30000),
        ], align="ctr")],
    )
    sb.add_textbox(
        c3x + 0.12, c3ay + 1.34, c3w - 0.24, 0.24,
        [P([("2nd PK Stress  ·  R", 8.2, "64748B", False), ("2", 7.8, "64748B", False, False, 30000), (" = 0.999999", 8.2, "64748B", False)], align="ctr")],
    )

    # ── STAGE 03b (Bottom): Exact Matrix-Free Analytical Backprop ───────────
    c3by, c3bh = 2.90, 1.68
    add_stage_card(c3x, c3by, c3w, c3bh, "3b", "ANALYTICAL TANGENT", "7C3AED", dashed=True)

    sb.add_rect(
        c3x + 0.16, c3by + 0.60, c3w - 0.32, 0.34,
        fill="F5F3FF", stroke="DDD6FE", stroke_pt=0.9, rounded=True, radius_adj=16000,
        paragraphs=[P([("Matrix-Free Batched BLAS JVP", 8.7, "6D28D9", True)], align="ctr")],
    )
    sb.add_textbox(
        c3x + 0.12, c3by + 1.00, c3w - 0.24, 0.32,
        [P([
            ("C̄", 11.4, "6D28D9", True),
            ("M", 9.0, "6D28D9", True, True, -25000),
            (" = ∂S̄ / ∂C̄ ∈ ℝ", 11.0, "0F172A", False),
            ("3×3", 10.0, "0F172A", False, False, 30000),
        ], align="ctr")],
    )
    sb.add_textbox(
        c3x + 0.10, c3by + 1.35, c3w - 0.20, 0.24,
        [P([
            ("< 10", 8.2, "5B21B6", False, True),
            ("−8", 7.6, "5B21B6", False, True, 30000),
            (" vs. FD  ·  < 10", 8.2, "5B21B6", False, True),
            ("−13", 7.6, "5B21B6", False, True, 30000),
            (" vs. PyTorch", 8.2, "5B21B6", False, True),
        ], align="ctr")],
    )

    # ── Converging Connectors: 03a & 03b -> 04 ──────────────────────────────
    c4x, c4y, c4w, c4h = 10.35, 1.02, 2.68, 3.56
    sb.add_line(c3x + c3w + 0.03, 1.84, c4x - 0.03, 1.84, color="2563EB", width_pt=2.0, arrow_size="med")
    sb.add_textbox(c3x + c3w + 0.03, 1.56, 0.42, 0.22, [P([("S̄", 10.0, "2563EB", True)], align="ctr")])

    sb.add_line(c3x + c3w + 0.03, 3.74, c4x - 0.03, 3.74, color="7C3AED", width_pt=2.0, dash="dash", arrow_size="med")
    sb.add_textbox(c3x + c3w + 0.01, 3.46, 0.46, 0.22, [P([("C̄", 10.0, "7C3AED", True), ("M", 8.0, "7C3AED", True, True, -25000)], align="ctr")])

    # ── STAGE 04: Continuum Push-Forward & Un-rotate ────────────────────────
    add_stage_card(c4x, c4y, c4w, c4h, "04", "PUSH-FORWARD & FE²", "B45309")

    # 4a: Spatial 1st PK Stress
    sb.add_rect(
        c4x + 0.16, c4y + 0.62, c4w - 0.32, 0.96,
        fill="FFFBEB", stroke="FCD34D", stroke_pt=1.0, rounded=True, radius_adj=10000,
        paragraphs=[
            P([("1st Piola–Kirchhoff Stress", 8.6, "92400E", True)], align="ctr", space_after_pt=3),
            P([("P̄′ = F̄′ S̄", 10.6, "0F172A", True)], align="ctr", space_after_pt=2),
            P([
                ("P̄ = Q P̄′ Q", 10.6, "B45309", True),
                ("T", 9.4, "B45309", True, False, 30000),
                (" ∈ ℝ", 10.2, "0F172A", False),
                ("4", 9.6, "0F172A", False, False, 30000),
            ], align="ctr"),
        ],
    )

    # 4b: Exact Mixed Tangent
    sb.add_rect(
        c4x + 0.16, c4y + 1.72, c4w - 0.32, 1.12,
        fill="FFFBEB", stroke="F59E0B", stroke_pt=1.1, rounded=True, radius_adj=10000,
        paragraphs=[
            P([("Exact Mixed FE² Tangent", 8.6, "92400E", True)], align="ctr", space_after_pt=3),
            P([
                ("Ā′ = S̄", 8.9, "0F172A", True),
                ("T", 8.0, "0F172A", True, False, 30000),
                ("⊗I", 8.9, "0F172A", True),
                ("2", 7.8, "0F172A", False, False, -25000),
                (" + (I", 8.9, "0F172A", False),
                ("2", 7.8, "0F172A", False, False, -25000),
                ("⊗F̄′)(2 C̄", 8.9, "0F172A", True),
                ("M", 7.6, "0F172A", True, True, -25000),
                (")(I", 8.9, "0F172A", False),
                ("2", 7.8, "0F172A", False, False, -25000),
                ("⊗F̄′", 8.9, "0F172A", True),
                ("T", 8.0, "0F172A", True, False, 30000),
                (")", 8.9, "0F172A", False),
            ], align="ctr", space_after_pt=3),
            P([
                ("Ā = Q", 10.6, "B45309", True),
                ("m", 8.8, "B45309", True, True, -25000),
                (" Ā′ Q", 10.6, "B45309", True),
                ("m", 8.8, "B45309", True, True, -25000),
                ("T", 9.4, "B45309", True, False, 30000),
                (" ∈ ℝ", 10.2, "0F172A", False),
                ("4×4", 9.6, "0F172A", False, False, 30000),
            ], align="ctr"),
        ],
    )

    # Bottom pill: Quadratic NR
    sb.add_rect(
        c4x + 0.16, c4y + 2.98, c4w - 0.32, 0.42,
        fill="FEF3C7", stroke="F59E0B", stroke_pt=0.9, rounded=True, radius_adj=25000,
        paragraphs=[P([
            ("Quadratic NR: 3–5 iters (< 10", 8.4, "92400E", True),
            ("−12", 7.8, "92400E", True, False, 30000),
            (")", 8.4, "92400E", True),
        ], align="ctr")],
    )

    # ── Bottom Key-Properties Summary Ribbon ────────────────────────────────
    ry, rh = 4.78, 0.46
    sb.add_rect(0.30, ry, 12.73, rh, fill="F8FAFC", stroke="E2E8F0", stroke_pt=1.0, rounded=True, radius_adj=16000)
    ribbon_items = [
        ("Objectivity: ", "Symmetric (C̄, S̄) + rotation Q(α)", "1E3A5F"),
        ("Sobolev H¹ Accuracy: ", "0.09% – 0.10% stress Rel. L₂", "0F766E"),
        ("Analytical Tangent: ", "Exact BLAS JVP (< 10⁻⁸ vs. FD)", "7C3AED"),
        ("FE² Speedup: ", "2,631× – 23,389× per Gauss point", "B45309"),
    ]
    col_w = 12.73 / 4.0
    for idx, (lbl, val, col) in enumerate(ribbon_items):
        rx = 0.30 + idx * col_w
        if idx > 0:
            sb.add_line(rx, ry + 0.10, rx, ry + rh - 0.10, color="CBD5E1", width_pt=0.8, arrow_end=False)
        sb.add_textbox(
            rx + 0.08, ry + 0.04, col_w - 0.16, rh - 0.08,
            [P([(lbl, 8.6, col, True), (val, 8.6, "334155", False)], align="ctr")],
        )

    return sb.write_pptx(pptx_path)


def export_pdf_and_png(
    pptx_path: Path,
    pdf_path: Path,
    png_path: Path,
    soffice: str = SOFFICE_DEFAULT,
    pdftoppm: str = PDFTOPPM_DEFAULT,
    dpi: int = 300,
) -> None:
    """Convert .pptx -> vector .pdf (LibreOffice) -> crisp high-DPI .png (Poppler)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        # LibreOffice needs a writable HOME/profile inside sandboxed environments
        env_profile = tmp_dir / "lo_profile"
        cmd_lo = [
            soffice,
            f"-env:UserInstallation=file://{env_profile}",
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(tmp_dir),
            str(pptx_path),
        ]
        proc = subprocess.run(cmd_lo, capture_output=True, text=True, check=False)
        gen_pdf = tmp_dir / f"{pptx_path.stem}.pdf"
        if proc.returncode != 0 or not gen_pdf.exists():
            raise RuntimeError(f"LibreOffice PDF export failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
        shutil.copy2(gen_pdf, pdf_path)

        png_stem = tmp_dir / "slide_render"
        cmd_ppm = [pdftoppm, "-png", "-r", str(dpi), "-singlefile", str(pdf_path), str(png_stem)]
        proc2 = subprocess.run(cmd_ppm, capture_output=True, text=True, check=False)
        gen_png = tmp_dir / "slide_render.png"
        if proc2.returncode != 0 or not gen_png.exists():
            raise RuntimeError(f"pdftoppm PNG export failed:\nSTDOUT:{proc2.stdout}\nSTDERR:{proc2.stderr}")
        shutil.copy2(gen_png, png_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate editable PowerPoint methodology slide, PDF, and PNG.")
    parser.add_argument("--pptx", type=Path, default=DOCS_DIR / "surrogate_architecture.pptx")
    parser.add_argument("--pdf", type=Path, default=DOCS_DIR / "surrogate_architecture.pdf")
    parser.add_argument("--png", type=Path, default=DOCS_DIR / "surrogate_architecture.png")
    parser.add_argument("--dpi", type=int, default=240)
    args = parser.parse_args()

    build_methodology_slide(args.pptx)
    print(f"Saved editable PowerPoint slide -> {args.pptx}")
    export_pdf_and_png(args.pptx, args.pdf, args.png, dpi=args.dpi)
    print(f"Exported vector PDF             -> {args.pdf}")
    print(f"Exported {args.dpi}-DPI PNG          -> {args.png}")


if __name__ == "__main__":
    main()
