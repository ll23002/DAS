"""
Publication-Grade Scientific Manuscript Builder (RESULTADOS_DAS.docx).
Generates a journal-ready IMRaD Word (.docx) manuscript complete with:
- Formal academic title block, bilingual Resumen/Abstract + Keywords
- XML booktabs three-line tables with repeat headers & cantSplit protection
- 300-dpi mathtext numbered equations
- Subscript/superscript/italic/bold native typography (Georgia 10.5 pt)
- Running header, Page X of Y footer, and keep-with-next figure/caption pairs.
"""

import math
import os
import re
import tempfile
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from .borehole import BOREHOLE_META, DOWNHOLE_LAYERS, LITHOLOGY_HORIZONS, compute_borehole_vs30

NAVY = RGBColor(20, 40, 75)
SLATE = RGBColor(51, 65, 85)
CHARCOAL = RGBColor(30, 36, 43)
MUTED = RGBColor(100, 116, 139)

FONT_BODY = "Georgia"
FONT_SANS = "Calibri"


def _set_cell_shading(cell, fill_hex: str):
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shd)


def _set_cell_margins(cell, top=75, bottom=75, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_cell_borders(cell, top=None, bottom=None, left="none", right="none"):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{edge}")
        if spec is None or spec == "none":
            node.set(qn("w:val"), "none")
        else:
            sz, color_hex = spec
            node.set(qn("w:val"), "single")
            node.set(qn("w:sz"), str(sz))
            node.set(qn("w:space"), "0")
            node.set(qn("w:color"), color_hex)
        tcBorders.append(node)
    tcPr.append(tcBorders)


def _set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def _set_row_header(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def _add_paragraph_border_bottom(paragraph, color_hex="14284B", sz=8):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(sz))
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), color_hex)
    pBdr.append(bottom)
    pPr.append(pBdr)


def _add_paragraph_border_top(paragraph, color_hex="14284B", sz=8):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    top = OxmlElement("w:top")
    top.set(qn("w:val"), "single")
    top.set(qn("w:sz"), str(sz))
    top.set(qn("w:space"), "6")
    top.set(qn("w:color"), color_hex)
    pBdr.append(top)
    pPr.append(pBdr)


def _add_field(run, field_name: str):
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {field_name} "
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "separate")
    fld3 = OxmlElement("w:fldChar")
    fld3.set(qn("w:fldCharType"), "end")
    run._r.append(fld1)
    run._r.append(instr)
    run._r.append(fld2)
    run._r.append(fld3)


_RICH_TOKEN = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|_\{[^}]+\}|\^\{[^}]+\})")


def _emit_run(p, text: str, font_name: str, size_pt: float, color: RGBColor,
              bold: bool = False, italic: bool = False, sub: bool = False, sup: bool = False):
    r = p.add_run(text)
    r.font.name = font_name
    r.font.size = Pt(size_pt)
    r.font.color.rgb = color
    r.bold = bold
    r.italic = italic
    if sub:
        r.font.subscript = True
    if sup:
        r.font.superscript = True


def _add_rich_runs(p, text: str, font_name=FONT_BODY, size_pt=10.5, color=CHARCOAL,
                   bold: bool = False, italic: bool = False):
    pos = 0
    for m in _RICH_TOKEN.finditer(text):
        if m.start() > pos:
            _emit_run(p, text[pos:m.start()], font_name, size_pt, color, bold=bold, italic=italic)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            _add_rich_runs(p, tok[2:-2], font_name=font_name, size_pt=size_pt, color=color, bold=True, italic=italic)
        elif tok.startswith("*") and tok.endswith("*"):
            _add_rich_runs(p, tok[1:-1], font_name=font_name, size_pt=size_pt, color=color, bold=bold, italic=True)
        elif tok.startswith("`") and tok.endswith("`"):
            _emit_run(p, tok[1:-1], "Consolas", max(8.0, size_pt - 0.8), SLATE, bold=bold, italic=italic)
        elif tok.startswith("_{") and tok.endswith("}"):
            _emit_run(p, tok[2:-1], font_name, size_pt, color, bold=bold, italic=italic, sub=True)
        elif tok.startswith("^{") and tok.endswith("}"):
            _emit_run(p, tok[2:-1], font_name, size_pt, color, bold=bold, italic=italic, sup=True)
        else:
            _emit_run(p, tok, font_name, size_pt, color, bold=bold, italic=italic)
        pos = m.end()
    if pos < len(text):
        _emit_run(p, text[pos:], font_name, size_pt, color, bold=bold, italic=italic)


def _render_equation_png(lines: List[str], out_path: str, fontsize: int = 13, dpi: int = 300):
    plt.rcParams["mathtext.fontset"] = "cm"
    n = len(lines)
    fig_h = max(0.58, 0.52 * n + 0.16)
    fig = plt.figure(figsize=(6.4, fig_h), dpi=dpi)
    fig.patch.set_facecolor("white")
    for idx, line in enumerate(lines):
        y = 0.5 if n == 1 else (1.0 - (idx + 0.5) / n)
        fig.text(0.5, y, line, ha="center", va="center", fontsize=fontsize, color="#14284B")
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)


def _set_fixed_table_grid(tbl, col_widths_in: Sequence[float]):
    """Forces tblW, tblLayout=fixed, tblGrid, columns, and all cell tcW to exact inch widths."""
    col_dxa = [int(round(float(w) * 1440.0)) for w in col_widths_in]
    total_dxa = sum(col_dxa)

    tblPr = tbl._tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.insert(0, tblW)
    tblW.set(qn("w:w"), str(total_dxa))
    tblW.set(qn("w:type"), "dxa")

    tblLayout = tblPr.find(qn("w:tblLayout"))
    if tblLayout is None:
        tblLayout = OxmlElement("w:tblLayout")
        tblPr.append(tblLayout)
    tblLayout.set(qn("w:type"), "fixed")

    tblGrid = tbl._tbl.tblGrid
    for gc in list(tblGrid):
        tblGrid.remove(gc)
    for d in col_dxa:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(d))
        tblGrid.append(gc)

    for col, w in zip(tbl.columns, col_widths_in):
        col.width = Inches(float(w))

    for row in tbl.rows:
        for cell, d in zip(row.cells, col_dxa):
            tcPr = cell._tc.get_or_add_tcPr()
            tcW = tcPr.find(qn("w:tcW"))
            if tcW is None:
                tcW = OxmlElement("w:tcW")
                tcPr.insert(0, tcW)
            tcW.set(qn("w:w"), str(d))
            tcW.set(qn("w:type"), "dxa")


_SITE_CLASS_MAP = {
    "Clase A": ("Clase A: roca dura", "NEHRP Class A: hard rock"),
    "Clase B": ("Clase B: roca", "NEHRP Class B: rock"),
    "Clase C": ("Clase C: suelo muy denso / roca blanda", "NEHRP Class C: very dense soil / soft rock"),
    "Clase D": ("Clase D: suelo rígido", "NEHRP Class D: stiff soil"),
    "Clase E": ("Clase E: suelo blando", "NEHRP Class E: soft soil"),
}


def _format_site_class(raw_cls: str, lang: str = "es") -> str:
    s = str(raw_cls or "").strip()
    for prefix, (es_txt, en_txt) in _SITE_CLASS_MAP.items():
        if s.startswith(prefix):
            return en_txt if lang == "en" else es_txt
    return s


def _format_cfl_es(cfl_msg: str, mode: str, prose: bool = False) -> str:
    txt = str(cfl_msg or "").strip()
    if not txt:
        return ""
    if mode == "acustico":
        m_cfl = re.search(r"CFL number:\s*([0-9]+(?:\.[0-9]+)?)", txt)
        m_pts = re.search(r"wavelength:\s*([0-9]+(?:\.[0-9]+)?)", txt)
        if m_cfl and m_pts:
            cfl_s, pts_s = m_cfl.group(1), m_pts.group(1)
            if prose:
                return f"número de Courant CFL = {cfl_s} y {pts_s} nodos por longitud de onda mínima"
            return f"CFL = {cfl_s}; {pts_s} nodos/λ_{{mín}}"
    elif mode == "elastico":
        m_sub = re.search(r"substeps=(\d+)", txt)
        m_dt = re.search(r"dt_el=([0-9]+(?:\.[0-9]+)?)\s*s", txt)
        m_cfl = re.search(r"CFL_P=([0-9]+(?:\.[0-9]+)?)", txt)
        m_pts = re.search(r"Rayleigh wl:\s*([0-9]+(?:\.[0-9]+)?)", txt)
        if m_sub and m_dt and m_cfl and m_pts:
            sub_s, cfl_s, pts_s = m_sub.group(1), m_cfl.group(1), m_pts.group(1)
            dt_ms = float(m_dt.group(1)) * 1000.0
            if prose:
                return (
                    f"{sub_s} sub-pasos temporales (Δt_{{el}} = {dt_ms:.2f} ms, CFL_{{P}} = {cfl_s}) "
                    f"con {pts_s} nodos por longitud de onda mínima de Rayleigh"
                )
            return f"{sub_s} sub-pasos (Δt_{{el}} = {dt_ms:.2f} ms, CFL_{{P}} = {cfl_s}); {pts_s} nodos/λ_{{R}}"
    return ""


def _fmt_vs_range(vals: Sequence[float]) -> str:
    lo = int(round(min(vals)))
    hi = int(round(max(vals)))
    return f"{lo}" if lo == hi else f"{lo}–{hi}"


def build_das_guide_docx(
    output_dir: str,
    docx_path: str = None,
    parameters=None,
    energy_rows=None,
    metrics: Optional[Dict[str, object]] = None,
) -> str:
    """
    Builds RESULTADOS_DAS.docx formatted as a publication-grade scientific manuscript
    integrating ETESAL OPGW geometry, Acajutla borehole validation, Rayleigh 1D inversion,
    and dual acoustic/elastic P-SV TSW-RTM imaging.
    """
    if docx_path is None:
        docx_path = os.path.join(output_dir, "RESULTADOS_DAS.docx")

    m = metrics or {}
    bh_vs30_val, bh_cls = compute_borehole_vs30()

    # Extract metrics with safe fallbacks
    n_files = int(m.get("n_files", 8))
    total_ch_h5 = int(m.get("total_channels_h5", 10891))
    ch0 = int(m.get("channel_start", 100))
    ch1 = int(m.get("channel_end", 3099))
    n_ch = int(m.get("num_channels", 3000))
    fs_orig = float(m.get("fs_orig", 500.0))
    fs_proc = float(m.get("fs_proc", 50.0))
    fmin = float(m.get("fmin", 0.8))
    fmax = float(m.get("fmax", 4.5))
    fk_vmin = float(m.get("fk_vmin", 700.0))
    fk_vmax = float(m.get("fk_vmax", 3500.0))
    ricker_f0 = float(m.get("ricker_f0", 2.0))
    loc_ch0 = int(m.get("loc_ch_start", ch0))
    loc_ch1 = int(m.get("loc_ch_end", ch0 + min(n_ch, 800)))
    dx_fiber = float(m.get("dx_fiber", 5.133))
    dx_ground = float(m.get("dx_ground", dx_fiber))
    slack = float(m.get("slack_factor", dx_fiber / max(dx_ground, 1e-6)))

    coil_ranges = m.get("coil_ranges", [])
    if len(coil_ranges) >= 4:
        ch_acaj = int(coil_ranges[0][1])
        ch_sons0 = int(coil_ranges[2][0])
        ch_sons1 = int(coil_ranges[2][1])
        ch_ateos = int(coil_ranges[3][0])
    else:
        max_ch = max(0, total_ch_h5 - 1)
        ch_acaj = min(int(round(436.0 / max(dx_fiber, 0.5))), max_ch)
        ch_sons0 = min(int(round(25700.0 / max(dx_fiber, 0.5))), max_ch)
        ch_sons1 = min(int(round(26337.0 / max(dx_fiber, 0.5))), max_ch)
        ch_ateos = min(int(round(55820.0 / max(dx_fiber, 0.5))), max_ch)

    ign_list = [f"{float(f):g}" for f in m.get("ignore_freqs", [10, 20, 30, 60])]
    if len(ign_list) >= 2:
        ignore_str = ", ".join(ign_list[:-1]) + " y " + ign_list[-1]
    elif len(ign_list) == 1:
        ignore_str = ign_list[0]
    else:
        ignore_str = "ninguna"
    total_g_km = float(m.get("total_ground_km", 52.64))
    total_f_km = float(m.get("total_fiber_km", 55.91))
    n_towers = int(m.get("n_towers", 355))
    n_towers_online = int(m.get("n_towers_online", 236))
    n_tower_stations = int(m.get("n_tower_stations", 186))
    n_tower_spans = int(m.get("n_tower_spans", max(0, n_tower_stations - 1)))
    n_twin_towers = max(0, n_towers_online - n_tower_stations)
    tower_span_mean_m = float(m.get("tower_span_mean_m", 282.3))
    tower_span_median_m = float(m.get("tower_span_median_m", 294.6))
    bh_dist_m = float(m.get("bh_dist_m", 1553.0))
    bh_s_km = float(m.get("bh_s_km", 1.62))
    bh_ch = int(m.get("bh_ch", 426))

    file_dur_s = float(m.get("file_duration_s", 60.0))
    total_dur_min = float(m.get("total_duration_min", n_files * file_dur_s / 60.0))
    ts_start = str(m.get("timestamp_start", ""))
    ts_end = str(m.get("timestamp_end", ""))

    qc_valid = int(m.get("qc_valid", n_ch))
    qc_valid_min = int(m.get("qc_valid_min", qc_valid))
    qc_valid_max = int(m.get("qc_valid_max", qc_valid))
    qc_inv = max(0, n_ch - qc_valid)
    qc_summary = m.get("qc_summary", [])
    qc_runs = m.get("qc_top_runs", [])

    vs30_das = float(m.get("vs30_das", 0.0))
    cls_das = str(m.get("site_class_das", ""))
    vs30_bh = float(m.get("vs30_bh", bh_vs30_val))
    cls_bh = str(m.get("site_class_bh", bh_cls))
    vs30_hyb = float(m.get("vs30_hybrid", bh_vs30_val))
    cls_hyb = str(m.get("site_class_hybrid", bh_cls))
    cls_das_es = _format_site_class(cls_das, "es")
    cls_bh_es = _format_site_class(cls_bh, "es")
    cls_hyb_es = _format_site_class(cls_hyb, "es")
    cls_bh_en = _format_site_class(cls_bh, "en")
    cls_hyb_en = _format_site_class(cls_hyb, "en")
    vs30_bias_pct = 100.0 * (vs30_das / max(vs30_bh, 1.0) - 1.0) if vs30_das > 0.0 else 0.0
    z_min_res = float(m.get("z_min_resolved", 9.5))
    z_max_res = float(m.get("z_max_resolved", 640.0))
    z_cons_res = z_max_res * (2.0 / 3.0)
    cr_ratio = float(m.get("cr_ratio", 0.9414))
    inv_rms = float(m.get("inv_rms_ms", float("nan")))
    inv_rms_rel = float(m.get("inv_rms_rel_pct", float("nan")))
    inv_edges = m.get("inv_edges", [])
    inv_vs = m.get("inv_vs", [])
    has_deep_lvz = (len(inv_vs) >= 6 and float(inv_vs[5]) < float(inv_vs[4]))
    rms_pct_txt = f" ({inv_rms_rel:.1f}% relativo)" if math.isfinite(inv_rms_rel) else ""
    rms_pct_inline = f", {inv_rms_rel:.1f}% relativo" if math.isfinite(inv_rms_rel) else ""
    rms_pct_inline_en = f", {inv_rms_rel:.1f}% rel." if math.isfinite(inv_rms_rel) else ""

    cfl_ac_tbl = _format_cfl_es(m.get("cfl_ac_msg", ""), "acustico", prose=False)
    cfl_el_tbl = _format_cfl_es(m.get("cfl_el_msg", ""), "elastico", prose=False)
    cfl_ac_prose = _format_cfl_es(m.get("cfl_ac_msg", ""), "acustico", prose=True)
    cfl_el_prose = _format_cfl_es(m.get("cfl_el_msg", ""), "elastico", prose=True)

    origen_modelo = str(m.get("origen_modelo", "datos"))
    fault_label = str(m.get("fault_label", "Máximo gradiente lateral"))
    fault_x_km = float(m.get("fault_x_km", 7.1))
    v_min_2d = float(m.get("base_vel_min", 476.0))
    v_max_2d = float(m.get("base_vel_max", 2600.0))
    vp_max_2d = float(m.get("vp_max", 4800.0))
    dt_sim = float(m.get("dt_sim", 0.0012))
    max_lag_s = float(m.get("max_lag_s", 8.0))
    runtimes = m.get("rtm_runtimes", {})
    sim_e = m.get("sim_energy", {})
    real_e = m.get("real_energy", {})
    fk_rows = m.get("fk_rows", [])

    runtime_str = ""
    s_win_start_km = float(m.get("s_win_start_km", 0.07))
    s_win_end_km = float(m.get("s_win_end_km", s_win_start_km + n_ch * dx_ground / 1000.0))
    multi_well_on = bool(m.get("multi_well_enabled", False))
    well_catalog = list(m.get("well_catalog", []) or [])
    n_wells_tot = len(well_catalog)
    n_wells_corr = sum(1 for w in well_catalog if w.get("is_corridor"))
    n_wells_reg = max(0, n_wells_tot - n_wells_corr)
    inv_acaj = m.get("inv_acaj")
    inv_sons = m.get("inv_sons")
    sons_ch0 = m.get("sons_ch_start")
    sons_ch1 = m.get("sons_ch_end")
    vs30_sons_das = float(m.get("vs30_sons_das", float("nan")))
    cls_sons_das = str(m.get("site_class_sons_das", ""))
    cls_sons_es = _format_site_class(cls_sons_das, "es") if cls_sons_das else ""
    cr_ratio_sons = float(m.get("cr_ratio_sons", 0.930))
    z_nf_range = tuple(m.get("z_nf_range_m", (28.0, 28.0)))
    vp_vs_range = tuple(m.get("vp_vs_range_2d", (1.85, 2.40)))
    anchor_decay_m = float(m.get("anchor_decay_m", 4000.0))
    bends_in_win = list(m.get("bends_in_window", []) or [])
    pseudo2d_sw_ne = dict(m.get("pseudo2d_sw_ne", {}) or {})

    has_multi_tbl = multi_well_on and len(well_catalog) > 0
    tbl_qc_lbl = "Tabla 3" if has_multi_tbl else "Tabla 2"
    tbl_vel_lbl = "Tabla 4" if has_multi_tbl else "Tabla 3"
    tbl_eng_lbl = "Tabla 5" if has_multi_tbl else "Tabla 4"
    has_corr_fig = os.path.exists(os.path.join(output_dir, "3_b_correlacion_pozos_vs2d.png"))
    fig_rtm_lbl = "Figura 12" if has_corr_fig else "Figura 11"
    fig_eng_lbl = "Figura 13" if has_corr_fig else "Figura 12"

    doc = Document()

    # Configure base style and academic page layout (1.0 in margins, running header/footer)
    normal_style = doc.styles["Normal"]
    normal_style.font.name = FONT_BODY
    normal_style.font.size = Pt(10.5)
    normal_style.font.color.rgb = CHARCOAL

    for sec in doc.sections:
        sec.top_margin = Inches(0.95)
        sec.bottom_margin = Inches(0.95)
        sec.left_margin = Inches(0.95)
        sec.right_margin = Inches(0.95)
        sec.different_first_page_header_footer = True

        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r_hdr = hdr.add_run("Caracterización sísmica DAS-OPGW Acajutla–Sonsonate y migración TSW-RTM dual")
        r_hdr.font.name = FONT_SANS
        r_hdr.font.size = Pt(8.5)
        r_hdr.font.italic = True
        r_hdr.font.color.rgb = MUTED
        _add_paragraph_border_bottom(hdr, color_hex="CBD5E1", sz=4)

        ftr = sec.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_f1 = ftr.add_run("Página ")
        r_p = ftr.add_run()
        _add_field(r_p, "PAGE")
        r_f2 = ftr.add_run(" de ")
        r_n = ftr.add_run()
        _add_field(r_n, "NUMPAGES")
        for rr in (r_f1, r_p, r_f2, r_n):
            rr.font.name = FONT_SANS
            rr.font.size = Pt(8.5)
            rr.font.color.rgb = MUTED

    def add_body(text: str, space_after: float = 5.0, first_line_in: float = 0.0):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.15
        if first_line_in > 0:
            p.paragraph_format.first_line_indent = Inches(first_line_in)
        _add_rich_runs(p, text, font_name=FONT_BODY, size_pt=10.5, color=CHARCOAL)
        return p

    def add_section(num_title: str):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(num_title.upper())
        r.bold = True
        r.font.name = FONT_SANS
        r.font.size = Pt(11.5)
        r.font.color.rgb = NAVY
        _add_paragraph_border_bottom(p, color_hex="14284B", sz=8)
        return p

    def add_subsection(title: str):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(3.5)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        r.bold = True
        r.font.name = FONT_SANS
        r.font.size = Pt(10.5)
        r.font.color.rgb = SLATE
        return p

    def add_equation(eq_lines: List[str], eq_num: str, tmp_dir: str):
        from PIL import Image
        eq_path = os.path.join(tmp_dir, f"eq_{eq_num}.png")
        _render_equation_png(eq_lines, eq_path)
        with Image.open(eq_path) as im:
            w_px, _ = im.size
        target_w = min(5.55, max(2.0, (w_px / 300.0) * 0.90))

        tbl = doc.add_table(rows=1, cols=2)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        _set_row_cant_split(tbl.rows[0])
        _set_fixed_table_grid(tbl, (5.85, 0.75))
        c_eq, c_num = tbl.rows[0].cells
        c_eq.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        c_num.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        for cell in (c_eq, c_num):
            _set_cell_borders(cell, top="none", bottom="none", left="none", right="none")
            _set_cell_margins(cell, top=40, bottom=40, left=40, right=40)
        p_eq = c_eq.paragraphs[0]
        p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_eq.add_run().add_picture(eq_path, width=Inches(target_w))
        p_num = c_num.paragraphs[0]
        p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r_n = p_num.add_run(f"({eq_num})")
        r_n.font.name = FONT_BODY
        r_n.font.size = Pt(10.0)
        r_n.font.color.rgb = SLATE
        p_sp = doc.add_paragraph()
        p_sp.paragraph_format.space_after = Pt(3)

    def add_figure(filename: str, fig_label: str, caption_text: str, width_in: float = 6.25):
        fpath = os.path.join(output_dir, filename) if not os.path.isabs(filename) else filename
        if not os.path.exists(fpath):
            add_body(f"*[Figura omitida: {filename} no generada en esta ejecución]*")
            return
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(7)
        p_img.paragraph_format.space_after = Pt(2)
        p_img.paragraph_format.keep_with_next = True
        p_img.add_run().add_picture(fpath, width=Inches(width_in))

        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_cap.paragraph_format.space_before = Pt(0)
        p_cap.paragraph_format.space_after = Pt(8)
        p_cap.paragraph_format.line_spacing = 1.08
        r_lbl = p_cap.add_run(f"{fig_label}. ")
        r_lbl.bold = True
        r_lbl.font.name = FONT_SANS
        r_lbl.font.size = Pt(9.0)
        r_lbl.font.color.rgb = NAVY
        _add_rich_runs(p_cap, caption_text, font_name=FONT_SANS, size_pt=9.0, color=SLATE)

    def add_booktabs_table(
        table_label: str,
        caption_text: str,
        headers: Sequence[str],
        rows: Sequence[Sequence[str]],
        col_widths_in: Sequence[float],
        right_align_cols: Sequence[int] = (),
        font_size_pt: float = 8.8,
    ):
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_cap.paragraph_format.space_before = Pt(8)
        p_cap.paragraph_format.space_after = Pt(3)
        p_cap.paragraph_format.keep_with_next = True
        r_lbl = p_cap.add_run(f"{table_label}. ")
        r_lbl.bold = True
        r_lbl.font.name = FONT_SANS
        r_lbl.font.size = Pt(9.2)
        r_lbl.font.color.rgb = NAVY
        _add_rich_runs(p_cap, caption_text, font_name=FONT_SANS, size_pt=9.2, color=SLATE)

        tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False

        # Header row (top rule 1.5pt=12, bottom rule 0.75pt=6)
        hdr_row = tbl.rows[0]
        _set_row_cant_split(hdr_row)
        _set_row_header(hdr_row)
        for ci, (cell, htext, w_in) in enumerate(zip(hdr_row.cells, headers, col_widths_in)):
            cell.width = Inches(w_in)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_shading(cell, "EFF4FA")
            _set_cell_margins(cell, top=80, bottom=80, left=85, right=85)
            _set_cell_borders(cell, top=(12, "14284B"), bottom=(6, "14284B"), left="none", right="none")
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if ci in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            _add_rich_runs(p, f"**{htext}**", font_name=FONT_SANS, size_pt=font_size_pt, color=NAVY)

        n_rows = len(rows)
        for ri, row_vals in enumerate(rows):
            row = tbl.rows[ri + 1]
            _set_row_cant_split(row)
            is_last = (ri == n_rows - 1)
            bot_spec = (12, "14284B") if is_last else (2, "E2E8F0")
            for ci, (cell, val, w_in) in enumerate(zip(row.cells, row_vals, col_widths_in)):
                cell.width = Inches(w_in)
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                if ri % 2 == 1:
                    _set_cell_shading(cell, "FAFBFD")
                _set_cell_margins(cell, top=60, bottom=60, left=85, right=85)
                _set_cell_borders(cell, top=None, bottom=bot_spec, left="none", right="none")
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if ci in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                _add_rich_runs(p, str(val), font_name=FONT_SANS, size_pt=font_size_pt, color=CHARCOAL)

        _set_fixed_table_grid(tbl, col_widths_in)
        p_after = doc.add_paragraph()
        p_after.paragraph_format.space_after = Pt(4)

    with tempfile.TemporaryDirectory() as tmp_eq_dir:
        # ARTICLE TITLE BLOCK + BILINGUAL ABSTRACT (PAGE 1)
        p_kick = doc.add_paragraph()
        p_kick.paragraph_format.space_after = Pt(4)
        rk = p_kick.add_run("MANUSCRITO CIENTÍFICO  |  GEOFÍSICA APLICADA Y SISMOLOGÍA DE ONDAS SUPERFICIALES")
        rk.font.name = FONT_SANS
        rk.font.size = Pt(8.5)
        rk.font.bold = True
        rk.font.color.rgb = MUTED

        p_title = doc.add_paragraph()
        p_title.paragraph_format.space_before = Pt(2)
        p_title.paragraph_format.space_after = Pt(6)
        p_title.paragraph_format.line_spacing = 1.15
        title_txt = (
            "Caracterización sísmica multi-pozo del subsuelo y migración en reversa temporal (TSW-RTM) "
            "sobre fibra OPGW entre Acajutla y Sonsonate–Izalco mediante sensores acústicos distribuidos (DAS)"
            if has_multi_tbl else
            "Caracterización sísmica del subsuelo y migración en reversa temporal (TSW-RTM) "
            "sobre infraestructura OPGW mediante sensores acústicos distribuidos (DAS) "
            "calibrados con sondeo Down-Hole en Acajutla, El Salvador"
        )
        rt = p_title.add_run(title_txt)
        rt.font.name = FONT_BODY
        rt.font.size = Pt(15.5)
        rt.font.bold = True
        rt.font.color.rgb = NAVY

        p_auth = doc.add_paragraph()
        p_auth.paragraph_format.space_after = Pt(2)
        ra = p_auth.add_run("Autor(es) por definir¹*  |  Proyecto de Monitoreo Sísmico con Fibra Óptica ETESAL")
        ra.font.name = FONT_SANS
        ra.font.size = Pt(9.8)
        ra.font.bold = True
        ra.font.color.rgb = SLATE

        p_aff = doc.add_paragraph()
        p_aff.paragraph_format.space_after = Pt(8)
        ts_window_str = f", ventana {ts_start[:19]} a {ts_end[:19]}" if (ts_start and ts_end) else ""
        wells_aff = (
            f" y correlacionado con {n_wells_tot} perforaciones ({n_wells_corr} de corredor Acajutla–Sonsonate y {n_wells_reg} de control regional; MARN / SGG-CA / ANDA / Perforaciones Vivas)."
            if has_multi_tbl else
            " calibrado con el Pozo N.º 1 (C.E. Santa Águeda, MARN / SGG-CA)."
        )
        raf = p_aff.add_run(
            f"¹ Análisis integrado de {n_files} registros continuos DAS ({total_dur_min:.1f} min totales{ts_window_str}; ETESAL Acajutla–Ateos, "
            f"{datetime.now():%Y-%m-%d}){wells_aff}"
        )
        raf.font.name = FONT_SANS
        raf.font.size = Pt(8.8)
        raf.font.italic = True
        raf.font.color.rgb = MUTED
        _add_paragraph_border_bottom(p_aff, color_hex="14284B", sz=10)

        # Resumen
        p_res_hdr = doc.add_paragraph()
        p_res_hdr.paragraph_format.space_before = Pt(6)
        p_res_hdr.paragraph_format.space_after = Pt(2)
        p_res_hdr.paragraph_format.keep_with_next = True
        r_rh = p_res_hdr.add_run("RESUMEN")
        r_rh.font.name = FONT_SANS
        r_rh.font.size = Pt(9.5)
        r_rh.font.bold = True
        r_rh.font.color.rgb = NAVY

        if math.isfinite(inv_rms):
            if inv_acaj is not None and inv_sons is not None:
                inv_phrase = (
                    f"La inversión 1D no lineal por matriz delta reducida (1.8–14.5 Hz) reduce el error global (RMS = **{inv_rms:.1f} m/s{rms_pct_inline}**) "
                    f"al separarse por dominios geológicos: en **Acajutla (SW)** alcanza **RMS = {inv_acaj['rms_ms']:.1f} m/s** "
                    f"({inv_acaj['rms_rel_pct']:.1f}%, V_{{s30}} = {inv_acaj['vs30_ms']:.1f} m/s) y en **Sonsonate/Izalco (NE)** alcanza "
                    f"**RMS = {inv_sons['rms_ms']:.1f} m/s** ({inv_sons['rms_rel_pct']:.1f}%, V_{{s30}} = {inv_sons['vs30_ms']:.1f} m/s), "
                    f"confirmando un fuerte gradiente lateral entre la cuenca marina-piroclástica costera y los paquetes lávicos del piedemonte. "
                )
                inv_phrase_en = (
                    f". Separately, domain-partitioned delta-matrix Rayleigh inversion improves the global misfit (**{inv_rms:.1f} m/s{rms_pct_inline_en}**) "
                    f"to **{inv_acaj['rms_ms']:.1f} m/s** in the SW Acajutla basin (**V_{{s30}} = {inv_acaj['vs30_ms']:.1f} m/s**) and "
                    f"**{inv_sons['rms_ms']:.1f} m/s** in the NE Sonsonate–Izalco volcanic piedmont (**V_{{s30}} = {inv_sons['vs30_ms']:.1f} m/s**)"
                )
            elif has_deep_lvz:
                inv_phrase = (
                    f"Una inversión 1D no lineal de ondas de Rayleigh con el método de matriz delta reducida reproduce la dispersión observada con un ajuste "
                    f"RMS de **{inv_rms:.1f} m/s{rms_pct_txt}** (1.8–14.5 Hz) e identifica la inversión de velocidad asociada a paleosuelos/tefras bajo la avalancha volcánica **s3a**. "
                )
                inv_phrase_en = (
                    f" via fast delta-matrix Rayleigh inversion allowing velocity inversions (RMS misfit **{inv_rms:.1f} m/s{rms_pct_inline_en}**, "
                    f"recovering a low-velocity drop beneath unit **s3a**)"
                )
            else:
                inv_phrase = (
                    f"Una inversión 1D elastodinámica con el método de matriz delta reducida (que admite perfiles no monótonos) reproduce la dispersión fundamental en 1.8–14.5 Hz "
                    f"con un ajuste RMS de **{inv_rms:.1f} m/s{rms_pct_txt}**, preservando la inversión somera del pozo (5–19 m) y convergiendo a un gradiente creciente bajo 50 m sin resolver capas delgadas profundas. "
                )
                inv_phrase_en = (
                    f" via non-monotonic delta-matrix Rayleigh modeling (RMS misfit **{inv_rms:.1f} m/s{rms_pct_inline_en}**), preserving the shallow borehole LVZ (5–19 m) "
                    f"and converging to a smoothly increasing velocity gradient below 50 m"
                )
        else:
            inv_phrase = ""
            inv_phrase_en = ""

        multi_res_es = (
            f"La integración de **{n_wells_tot} sondeos** ({n_wells_corr} en el corredor ≤2.5 km y {n_wells_reg} de control regional hasta 288 m) "
            f"pondera lateralmente el anclaje somero del Down-Hole (σ = {anchor_decay_m/1000:.1f} km) y parametriza una razón elástica 2D "
            f"V_{{p}}/V_{{s}}(x,z) = {vp_vs_range[0]:.2f}–{vp_vs_range[1]:.2f} guiada por la superficie freática interpolada y suavizada (z_{{NF}} = {z_nf_range[0]:.1f}–{z_nf_range[1]:.1f} m) y las coladas lávicas. "
            if has_multi_tbl else ""
        )
        multi_res_en = (
            f"Integrating **{n_wells_tot} boreholes** ({n_wells_corr} along the corridor up to 288 m depth plus {n_wells_reg} regional controls) "
            f"provides spatially decayed shallow anchoring (σ = {anchor_decay_m/1000:.1f} km) and a 2D water-table/lava-guided V_{{p}}/V_{{s}}(x,z) field ({vp_vs_range[0]:.2f}–{vp_vs_range[1]:.2f}). "
            if has_multi_tbl else ""
        )

        add_body(
            f"Se presenta la caracterización sísmica somera y la migración bidimensional de ondas superficiales transmitidas (TSW-RTM) "
            f"a partir de **{n_files} archivos continuos de {file_dur_s:.0f} s ({total_dur_min:.1f} minutos totales)** registrados sobre el cable aéreo OPGW de transmisión eléctrica ETESAL "
            f"(Acajutla–Sonsonate–Ateos, **{total_f_km:.2f} km** ópticos sobre **{total_g_km:.2f} km** de trazado geográfico; "
            f"**{n_tower_stations} puntos de apoyo / {n_tower_spans} vanos**, vano medio ~**{tower_span_mean_m:.0f} m**, de {n_towers} estructuras en el corredor). La georreferenciación del tramo analizado (**canales {ch0}–{ch1}**, **{n_ch} canales**, s = **{s_win_start_km:.2f}–{s_win_end_km:.2f} km**) "
            f"corrige el exceso geométrico de catenaria y bucles OPGW (**factor {slack:.4f}**, reduciendo el paso espacial aparente "
            f"de Δx_{'{fibra}'} = **{dx_fiber:.3f} m** a Δx_{'{terreno}'} = **{dx_ground:.3f} m**) y ubica el **Pozo Down-Hole N.º 1 de Acajutla** "
            f"a **{bh_dist_m:.0f} m** perpendiculares frente al canal **~{bh_ch}**. El ensayo Down-Hole revela un suelo superficial blando "
            f"(0–1.9 m, V_{{s}} = 137.3 m/s) sobre lahares saturados bajo el nivel freático (28 m, V_{{p}}/V_{{s}} ≈ 2.40, "
            f"ρ ≈ 2350 kg/m³) y la avalancha de escombros del volcán de Santa Ana (intervalo HQ 29.3–53.5 m; intervalo Down-Hole 29.6–50.0 m, V_{{s}} = 1063.4 m/s), con "
            f"**V_{{s30}} = {vs30_bh:.1f} m/s ({cls_bh_es})**. Frente a la sobrestimación del DAS puro por la zona ciega (z < {z_min_res:.1f} m, V_{{s30}} = {vs30_das:.1f} m/s), "
            f"el perfil híbrido calibrado Pozo+DAS en Acajutla (c_{{R}}/V_{{s}} = {cr_ratio:.3f}) restaura **V_{{s30}} = {vs30_hyb:.1f} m/s ({cls_hyb_es})**. "
            f"{multi_res_es}{inv_phrase}"
            f"Finalmente, el modelo pseudo-2D calibrado se migra mediante **TSW-RTM dual (Acústico 2D vs. Elástico P-SV 2D de Levander)** "
            f"y se cuantifica la partición direccional de energía F-K (transmitida +x = {real_e.get('mean_fwd_pct', 0.0):.1f}% vs. "
            f"retrodispersada -x = {real_e.get('mean_bwd_pct', 0.0):.1f}%).",
            space_after=4,
        )
        p_kw = add_body(
            "**Palabras clave:** *Sensores acústicos distribuidos (DAS); fibra OPGW; interferometría sísmica; "
            "dispersión de ondas Rayleigh; integración multi-pozo; TSW-RTM elástico P-SV; Acajutla–Sonsonate.*",
            space_after=6,
        )

        # Abstract
        p_abs_hdr = doc.add_paragraph()
        p_abs_hdr.paragraph_format.space_before = Pt(3)
        p_abs_hdr.paragraph_format.space_after = Pt(2)
        p_abs_hdr.paragraph_format.keep_with_next = True
        r_ah = p_abs_hdr.add_run("ABSTRACT")
        r_ah.font.name = FONT_SANS
        r_ah.font.size = Pt(9.5)
        r_ah.font.bold = True
        r_ah.font.color.rgb = NAVY

        add_body(
            f"We present shallow subsurface seismic characterization and 2D Transmitted Surface Wave Reverse Time Migration (TSW-RTM) "
            f"derived from **{n_files} continuous {file_dur_s:.0f}-s DAS recordings ({total_dur_min:.1f} min total)** acquired along an aerial OPGW transmission line (ETESAL Acajutla–Ateos, "
            f"El Salvador; **{total_f_km:.2f} km** optical length over **{total_g_km:.2f} km** ground distance across **{n_tower_stations} distinct support stations / {n_tower_spans} spans**, mean span ~{tower_span_mean_m:.0f} m out of {n_towers} corridor structures). "
            f"Shapefile georeferencing across **channels {ch0}–{ch1}** (s = **{s_win_start_km:.2f}–{s_win_end_km:.2f} km**) corrects the optical excess factor (**{slack:.4f}**, effective ground spacing "
            f"Δx_{'{ground}'} = **{dx_ground:.3f} m**) and locates the **Acajutla Down-Hole Borehole** (**{bh_dist_m:.0f} m** perpendicular offset at "
            f"channel **~{bh_ch}**). Direct Down-Hole logs measure a very soft organic cap (0–1.9 m, V_{{s}} = 137.3 m/s) over saturated laharic deposits "
            f"below the 28 m water table (V_{{p}}/V_{{s}} ≈ 2.40) and the Santa Ana volcano debris-avalanche (HQ core 29.3–53.5 m; Down-Hole interval 29.6–50.0 m; **V_{{s30}} = {vs30_bh:.1f} m/s, {cls_bh_en}**). "
            f"Because DAS surface-wave dispersion resolves depths z ≥ {z_min_res:.1f} m, standalone DAS yields V_{{s30}} = {vs30_das:.1f} m/s, whereas "
            f"our borehole-calibrated hybrid profile restores **V_{{s30}} = {vs30_hyb:.1f} m/s ({cls_hyb_en})**{inv_phrase_en}. "
            f"{multi_res_en}Dual **2D Acoustic** and **4th-order Levander Elastic P-SV** "
            f"TSW-RTM migration of the data-driven pseudo-2D model illustrates the physical suppression of downward dipole arcs under free-surface "
            f"stress imaging and ties lateral velocity variations to mapped stratigraphic transitions.",
            space_after=4,
        )
        p_akw = add_body(
            "**Keywords:** *Distributed Acoustic Sensing (DAS); OPGW cable; seismic interferometry; Rayleigh-wave inversion; "
            "multi-well correlation; elastic P-SV TSW-RTM; debris avalanche.*",
            space_after=8,
        )
        _add_paragraph_border_bottom(p_akw, color_hex="94A3B8", sz=6)

        # 1. INTRODUCCIÓN
        add_section("1. Introducción")
        add_body(
            "La detección acústica distribuida (*Distributed Acoustic Sensing*, **DAS**) convierte cables de fibra óptica existentes en arreglos "
            "sísmicos ultradensos de miles de canales coherentes mediante reflectometría óptica coherente en el dominio temporal sensible a fase "
            "(φ-OTDR; Zhan, 2020). Combinada con interferometría sísmica multicanal (Aki, 1957; Bensen et al., 2007; Wapenaar et al., 2010), "
            "esta tecnología permite caracterizar la estructura de velocidades de onda de corte (V_{s}) e iluminar heterogeneidades laterales "
            "someras sin requerir fuentes explosivas ni despliegue físico adicional en zonas urbanas o corredores de infraestructura energética."
        )
        add_body(
            "Sin embargo, la aplicación cuantitativa de DAS sobre líneas eléctricas aéreas equipadas con cable compuesto fibra-tierra (**OPGW**, "
            "*Optical Ground Wire*) entre la planicie costera de Acajutla y el piedemonte de Sonsonate–Izalco plantea cuatro desafíos geofísicos críticos "
            "que suelen ignorarse en flujos convencionales: (1) el exceso longitudinal de fibra debido a la catenaria entre torres y bobinas de reserva "
            "en subestaciones, que sobrestima sistemáticamente las velocidades aparentes si se emplea el paso óptico nominal; (2) la pérdida de sensibilidad "
            "superficial por encima de la longitud de onda mínima resuelta (z < λ_{min}/2), crítica cuando existe un suelo blando muy somero y variable lateralmente; "
            "(3) la transición estratigráfica lateral desde una cuenca costera de sedimentos marinos y piroclastos hasta coladas masivas de lava volcánica, "
            "donde extrapolar un único sondeo somero induciría sesgos severos; y (4) las limitaciones cinemáticas de emplear propagadores acústicos escalares 2D "
            "en lugar de ecuaciones elastodinámicas P-SV con superficie libre exacta y razón V_{p}/V_{s}(x,z) realista (Levander, 1988; Li et al., 2020)."
        )
        intro_wells_txt = (
            f", el control litológico e hidrogeológico de **{n_wells_tot} sondeos** ({n_wells_corr} pozos a ≤2.5 km del trazado hasta 288 m de profundidad "
            f"y {n_wells_reg} pozos de control regional, incluido registro eléctrico SP/resistividad en Metalío; Díaz, 1974; Franco Medina, 2013; ANDA, 2024; Machuca Gómez, s.f.)"
            if has_multi_tbl else ""
        )
        add_body(
            "En este estudio integramos directamente la cartografía oficial del tendido OPGW de **ETESAL** (Acajutla–Ateos), las mediciones "
            "sísmicas **Down-Hole** (0–50 m; Mondet, 2019) y el registro litológico de núcleo **HQ** (0–70 m; Hernández, 2019) del **Pozo N.º 1 C.E. Santa Águeda**"
            f"{intro_wells_txt}, un algoritmo de modelado e inversión 1D de Rayleigh por matriz delta reducida (Dunkin, 1965; Buchen & Ben-Hador, 1996) "
            "y un motor dual de migración **TSW-RTM acústico y elástico P-SV** calibrado in situ."
        )

        # 2. MARCO GEOLÓGICO Y GEOMETRÍA DAS-OPGW
        add_section("2. Marco geológico, red multi-pozo y geometría del arreglo DAS-OPGW")
        add_body(
            "El extremo suroeste del corredor (Acajutla) se asienta sobre la facies distal de la **avalancha de escombros del volcán de Santa Ana** "
            "(miembro **s3a**, *Tobas Color Café* de la Formación San Salvador; Bosse et al., 1978; Pullinger, 1998; edad <57 ka según Rose et al., 1999; Siebert et al., 2004). "
            "Este depósito recorrió ~43 km desde el edificio volcánico con una razón H/L ≈ 0.05, invadió la línea de costa y dejó "
            "un relieve irregular dominado por montículos de bloques lávicos (*hummocks*) intercalados con depresiones rellenas por flujos de "
            "detritos laharíticos y sedimentos lacustrinos finos (**Q_{f}**; Hernández, 2019). Bajo s3a y los niveles de paleosuelos y tefras subyacentes (Kitamura, 2016; Hernández, 2019), "
            "los pozos profundos de la cuenca costera (IVU 138 m, Col. La Magdalena 141 m y Acajutla N.º 5 133.2 m; Díaz, 1974; Franco Medina, 2013; ANDA, 2024) "
            "atraviesan una potente secuencia de tobas, piroclastos con pómez y **sedimentos marinos fosilíferos (conchas y crustáceos entre 32 y 122 m)** sin alcanzar un basamento lávico masivo."
        )
        if has_multi_tbl:
            add_body(
                "Hacia el noreste (s ≈ 15.8–23.9 km), el tendido asciende desde la planicie costera (~30–40 msnm) hacia el **piedemonte volcánico de Sonsonate–Izalco** "
                "(171–429 msnm en los pozos San Andrés, San Felipe, Jardines de Sonsonate, Las Victorias, Santa Eugenia Norte y Las Palmeras). "
                "En este dominio aparecen paquetes acumulados de **coladas de lava basáltica y andesítica compacta** (hasta 96 m continuos en Santa Eugenia Norte "
                "de 18–114 m y 69 m basales de 219–288 m, encajonando un horizonte de 66 m de ceniza y arcilla entre 153 y 219 m; y coladas compactas sin "
                "fracturamiento en Las Palmeras de 12–43 m), interrumpidos localmente por rellenos piroclástico-aluviales sin lavas en Jardines de Sonsonate (0% lava, 152.4 m). "
                "Como control regional externo al trazado (d > 7 km), el pozo El Caulote en Metalío aporta registro eléctrico SP/resistividad (0–128 m) que "
                "contrasta picos resistivos en lava fisurada (~60 Ω·pie, 12–18 m) frente a horizontes conductivos de arcilla y pómez (84–114 m), mientras San Alfonso "
                "(Nahuizalco, 570 msnm) documenta la cobertura de tobas, aglomerados y escorias en el flanco volcánico alto (Tabla 2)."
            )

        bends_note = ""
        bends_ne_range_str = "18.0–22.4 km"
        if bends_in_win:
            bends_ne = [b for b in bends_in_win if b["s_km"] > 5.0]
            if bends_ne:
                b_s_lo = min(b["s_km"] for b in bends_ne)
                b_s_hi = max(b["s_km"] for b in bends_ne)
                b_max_ang = max(b["angle_deg"] for b in bends_ne)
                bends_ne_range_str = f"{b_s_lo:.1f}–{b_s_hi:.1f} km"
                bends_note = (
                    f" Entre s = **{b_s_lo:.1f} y {b_s_hi:.1f} km** el trazado presenta {len(bends_ne)} cambios azimutales ≥15° (hasta {b_max_ang:.1f}°) "
                    "al aproximarse al piedemonte de Sonsonate, los cuales se documentan explícitamente en la interpretación direccional."
                )

        add_body(
            f"La línea OPGW analizada parte desde la **Subestación ETESAL Acajutla** (canal 0; 13.5806° N, -89.8265° W) hacia el noreste "
            f"pasando por la **Subestación Sonsonate / Izalco** (23.38 km en trazado horizontal; bobinas identificadas entre los canales "
            f"{ch_sons0} y {ch_sons1}) hasta alcanzar la **Subestación ETESAL Ateos** ({total_g_km:.2f} km geográficos; canal terminal ~{ch_ateos} de "
            f"{total_ch_h5} canales totales a {fs_orig:g} Hz de muestreo). En el shapefile de ETESAL constan {n_towers} estructuras en el corredor de líneas "
            f"paralelas/ramales, de las cuales **{n_towers_online}** caen a ≤50 m de la traza OPGW analizada; al descontar {n_twin_towers} estructuras gemelas/doble circuito separadas ≤20 m entre sí, el tendido comprende **{n_tower_stations} puntos de apoyo distintos ({n_tower_spans} vanos aéreos)** sobre {total_g_km:.2f} km, con un vano promedio de "
            f"~**{tower_span_mean_m:.0f} m** (mediana **{tower_span_median_m:.0f} m**, coherente con {total_g_km*1000.0/max(n_tower_spans, 1):.0f} m por vano). Los primeros {ch_acaj} canales (0–{ch_acaj * dx_fiber / 1000.0:.2f} km) corresponden al patio de bobinas de entrada, seguidos por dos codos pronunciados "
            f"(59.9° en vtx 1, ch ~50, y 40.7° en vtx 2, ch ~80). Por ello, la ventana principal de análisis se fija en los **canales {ch0}–{ch1}** "
            f"({n_ch} canales, s = **{s_win_start_km:.2f}–{s_win_end_km:.2f} km**), evitando las bobinas de entrada en Acajutla y las de Sonsonate (ch {ch_sons0}). "
            f"En el tramo costero, el cable pasa entre **La Magdalena** (851 m al NW, s = 1.69 km) y el **Pozo Down-Hole N.º 1 Santa Águeda** "
            f"(**{bh_dist_m:.0f} m** al SE, s = **{bh_s_km:.2f} km**, canal **~{bh_ch}**; Figura 1).{bends_note} Calibrando las distancias entre "
            f"hitos físicos, el espaciamiento horizontal efectivo en terreno resulta:"
        )
        add_equation(
            [r"$\Delta x_{\mathrm{terreno}} = \frac{\Delta x_{\mathrm{fibra}}}{f_{\mathrm{OPGW}}}, \qquad f_{\mathrm{OPGW}} = \frac{L_{\mathrm{óptica}}}{L_{\mathrm{terreno}}}$"],
            "1",
            tmp_eq_dir,
        )
        add_body(
            f"donde Δx_{'{fibra}'} = **{dx_fiber:.4f} m** y el factor de exceso OPGW en la ventana activa vale f_{'{OPGW}'} = **{slack:.4f}**, "
            f"rindiendo Δx_{'{terreno}'} = **{dx_ground:.4f} m** (corrección de **-{(1.0 - 1.0/slack)*100:.1f}%** respecto al paso nominal); los parámetros integrados de adquisición, geometría OPGW, red de sondeos y modelado numérico se resumen en la Tabla 1."
        )

        fig1_caption = (
            f"Georreferenciación de la línea OPGW ETESAL (Acajutla–Sonsonate–Ateos, {total_g_km:.2f} km terrestres; {n_tower_stations} apoyos/{n_tower_spans} vanos) "
            f"mostrando (a) el trazado regional y la red completa de {n_wells_tot} pozos, (b) el zoom Cuenca Acajutla (4 pozos flanqueando el cable) y "
            f"(c) el zoom Piedemonte Sonsonate–Izalco (6 pozos ANDA y codos >15° en {bends_ne_range_str})."
            if has_multi_tbl else
            f"Georreferenciación de la línea OPGW ETESAL (Acajutla–Sonsonate–Ateos, {total_g_km:.2f} km terrestres; {n_tower_stations} apoyos/{n_tower_spans} vanos sobre traza de {n_towers} estructuras en el corredor) "
            f"mostrando (a) el trazado regional completo con subestaciones y codos >15°, y (b) el corredor local Acajutla–Pozo donde "
            f"el sondeo N.º 1 C.E. Santa Águeda se ubica a {bh_dist_m:.0f} m del canal ~{bh_ch}."
        )
        add_figure(
            "0_mapa_cable_etesal_pozo.png",
            "Figura 1",
            fig1_caption,
            width_in=6.5,
        )

        # Tabla 1: Parámetros generales de adquisición, OPGW y Pozo
        modelo_desc = "modelo pseudo-2D derivado de datos" if origen_modelo == "datos" else "modelo paramétrico de dos bloques"
        t1_rows = [
            ("Sistema DAS y duración", f"{n_files} archivos HDF5 × {file_dur_s:.0f} s ({total_dur_min:.1f} min totales; {total_ch_h5} ch)", f"F_{{s}} original = {fs_orig:g} Hz → {fs_proc:g} Hz"),
            ("Ventana activa y paso", f"Canales {ch0}–{ch1} ({n_ch} ch; s = {s_win_start_km:.2f}–{s_win_end_km:.2f} km)", f"Δx_{{fibra}} = {dx_fiber:.3f} m | Δx_{{terreno}} = {dx_ground:.3f} m (×{slack:.4f})"),
            ("Infraestructura OPGW", f"3 subestaciones; {n_tower_stations} apoyos ({n_tower_spans} vanos, vano ~{tower_span_mean_m:.0f} m; {n_towers} estr. corredor)", f"Trazado {total_g_km:.2f} km | Fibra {total_f_km:.2f} km"),
            ("Red multi-pozo integrada", f"{n_wells_tot} pozos ({n_wells_corr} corredor ≤2.5 km; {n_wells_reg} control regional)" if has_multi_tbl else "Pozo Down-Hole N.º 1 (13.580053° N, -89.804306° W)", f"Sísmico DH: Sta. Águeda 0–50 m (d = {bh_dist_m:.0f} m, ch ~{bh_ch}); litología hasta 288 m" if has_multi_tbl else f"Prof. DH = 50 m (núcleo HQ 70 m); NF = 28 m; d = {bh_dist_m:.0f} m (ch ~{bh_ch})"),
            ("Malla TSW-RTM y fuente", f"{m.get('nx', 1500)} × {m.get('nz', 120)} celdas ({m.get('dx_sim', 9.5):.2f} × {m.get('dz_sim', 10.0):g} m)", f"Ricker f_{{0}} = {ricker_f0:g} Hz; Δt = {dt_sim:g} s; T = {max_lag_s:g} s; {modelo_desc}"),
        ]
        if cfl_ac_tbl or cfl_el_tbl:
            stab_parts = []
            if cfl_ac_tbl:
                stab_parts.append(f"Acústico: {cfl_ac_tbl}")
            if cfl_el_tbl:
                stab_parts.append(f"Elástico P-SV: {cfl_el_tbl}")
            t1_rows.append(("Estabilidad FDTD (4.º orden)", "Criterio CFL y resolución mínima de malla", " | ".join(stab_parts)))
        add_booktabs_table(
            "Tabla 1",
            "Resumen de parámetros instrumentales, duración del registro, geometría OPGW, red de sondeos y configuración numérica.",
            ("Componente", "Especificación / Cobertura", "Valores clave calibrados"),
            t1_rows,
            (1.70, 2.40, 2.50),
        )

        # Tabla 2: Catálogo multi-pozo (solo si multi_well_enabled)
        if has_multi_tbl:
            role_labels = {
                "corredor_acajutla": "Corredor SW",
                "corredor_sonsonate": "Corredor NE",
                "control_regional": "Control reg.",
            }
            dtype_labels = {
                "downhole_sismico": "Down-Hole + HQ",
                "litologia_anda": "Litología ANDA",
                "litologia_registro_electrico": "Litología + SP/Res",
            }
            t2_cat_rows = []
            for w in well_catalog:
                elev_s = f"{w['elevation_m']:.0f}" if w["elevation_m"] is not None else "—"
                nf_s = f"{w['water_table_m']:.1f}" if w["water_table_m"] is not None else "N/C"
                top_l_s = f"{w['top_lava_m']:.1f}" if w["top_lava_m"] is not None else "—"
                obs_parts = [dtype_labels.get(w["data_type"], w["data_type"])]
                if w["has_marine_fossils"]:
                    obs_parts.append("fósiles marinos")
                if w["well_id"] == "santa_eugenia_norte":
                    obs_parts.append("Horiz. ceniza/arcilla 153–219 m")
                elif w["well_id"] == "jardines_sonsonate":
                    obs_parts.append("0% lava")
                elif w["well_id"] == "metalio":
                    obs_parts.append("SP/Res 0–128 m")
                t2_cat_rows.append((
                    w["short_name"],
                    role_labels.get(w["role"], w["role"]),
                    f"{w['s_km']:.2f}",
                    f"{w['dist_m']:.0f} ({w['side']})",
                    elev_s,
                    f"{w['total_depth_m']:.1f}",
                    nf_s,
                    f"{w['lava_pct']:.1f}% ({top_l_s})",
                    "; ".join(obs_parts),
                ))
            add_booktabs_table(
                "Tabla 2",
                "Catálogo depurado de los 12 pozos proyectados sobre el trazado ETESAL Acajutla–Ateos. Nota: únicamente el Pozo N.º 1 Santa Águeda dispone de ensayo sísmico directo Down-Hole (Vs/Vp); los restantes aportan control litológico e hidrogeológico (N/C: N.E. marcado 0.00 sin confirmar; % lava incluye lavas compactas y areniscas/escorias fracturadas, con techo en m).",
                ("Pozo", "Dominio", "s (km)", "Dist. cable", "Elev. (m)", "Prof. (m)", "N.E. (m)", "% Lava (techo)", "Tipo de dato / Rasgo"),
                t2_cat_rows,
                (0.95, 0.72, 0.45, 0.68, 0.48, 0.50, 0.48, 0.80, 1.54),
                right_align_cols=(2, 3, 4, 5, 6, 7),
                font_size_pt=7.5,
            )

        # 3. DATOS Y METODOLOGÍA
        add_section("3. Datos y metodología")

        add_subsection("3.1 Preprocesamiento de ruido ambiental y control de calidad OPGW")
        add_body(
            f"Cada registro continuo de tasa de deformación u̇_{{xx}}(x, t) se somete a decimación anti-aliasing ({fs_orig:g} Hz → {fs_proc:g} Hz para "
            f"interferometría; {fs_orig:g} Hz → 250 Hz para dispersión de banda ancha hasta 98 Hz), filtrado pasabanda Butterworth de orden 4 "
            f"en fase cero ({fmin:g}–{fmax:g} Hz), enmascaramiento automático de canales muertos o incoherentes (RMS < 15% del percentil 90 o "
            "correlación adyacente < 0.25) y clasificación física según su proximidad a bobinas de subestación, torres ETESAL o vanos "
            "suspendidos. Para suprimir eventos sísmicos transitorios e igualar el espectro sísmico se aplica normalización temporal de 1-bit "
            "y blanqueamiento espectral regularizado por nivel de agua global (Bensen et al., 2007):"
        )
        add_equation(
            [
                r"$\tilde{d}_i(t) = \mathrm{sgn}\!\left(d_i(t)\right), \qquad \hat{d}_i(\omega) = \frac{\mathcal{F}\{\tilde{d}_i\}(\omega)}{\max\!\left(\langle|\mathcal{F}\{\tilde{d}_i\}|\rangle_\omega,\; w_0\right)} \, W_{\mathrm{BP}}(\omega)$"
            ],
            "2",
            tmp_eq_dir,
        )

        add_subsection("3.2 Dispersión F-K/F-V e inversión no lineal 1D de ondas de Rayleigh por dominios")
        dom_inv_desc = (
            " Para evitar mezclar el subsuelo costero con el piedemonte lávico, la inversión se ejecuta adicionalmente sobre dos subventanas locales independientes: "
            "**Dominio SW (Acajutla)**, con anclaje Down-Hole en 0–50 m y priors amplios (σ = 0.30–0.42) alineados con IVU/La Magdalena hasta 160 m; y "
            "**Dominio NE (Sonsonate/Izalco)**, sin anclaje costero, parametrizado con los contactos profundos de Santa Eugenia Norte (hasta 288 m)."
            if (inv_acaj is not None and inv_sons is not None) else ""
        )
        add_body(
            f"El espectro promedio de potencia F-K en banda ancha (suprimiendo armónicos estacionarios eléctricos en {ignore_str} Hz "
            "±0.2 Hz) se transforma al dominio frecuencia–velocidad de fase (v = f/|k|) y se extrae la curva de dispersión normal mediante "
            "programación dinámica de Viterbi tras atenuar modos aéreos estacionarios del cable OPGW. A partir de esta curva se comparan "
            f"tres descripciones: (i) perfil escalonado DAS puro mediante mapeo λ/2 con razón calibrada c_{{R}}/V_{{s}} = "
            f"{cr_ratio:.3f} (Viktorov, 1967, para ν ≈ 0.40); (ii) perfil híbrido Pozo+DAS con transición cosenoidal en la zona ciega "
            f"superficial (<{z_min_res:.1f} m); y (iii) inversión 1D no lineal mediante mínimos cuadrados amortiguados de Tikhonov acoplados "
            f"al propagador exacto de matriz delta reducida (Dunkin, 1965; Buchen & Ben-Hador, 1996) sin restricción de monotonía.{dom_inv_desc}"
        )
        add_equation(
            [
                r"$\mathcal{D}(f, c) = X_5(z=0) = 0$",
                r"$\Phi(\mathbf{m}) = \|\mathbf{W}_d\,(\mathbf{c}_{M0}(\mathbf{m}) - \mathbf{c}_{\mathrm{obs}})\|_2^2 + \|\mathbf{W}_p(\mathbf{m}-\mathbf{m}_{\mathrm{pozo}})\|_2^2 + \lambda_s \|\mathbf{L}\mathbf{m}\|_2^2$",
            ],
            "3",
            tmp_eq_dir,
        )
        add_body(
            "donde D(f, c) es el determinante de dispersión por matriz delta reducida (componente X_{5} en superficie libre), "
            "c_{M0}(m) y c_{obs} son las curvas de velocidad de fase modelada y observada del modo fundamental, m_{pozo} es el perfil "
            "a priori con matriz de pesos W_{p} (y pesos de datos W_{d}), y λ_{s}∥Lm∥_{2}^{2} es el término de regularización de Tikhonov."
        )

        if has_multi_tbl:
            add_subsection("3.3 Modelo pseudo-2D calibrado y campos elásticos 2D por nivel freático")
            add_body(
                f"En la construcción de V_{{s}}(x, z) mediante ventanas deslizantes F-V, el perfil Down-Hole de Santa Águeda (0–50 m, "
                f"promediado armónicamente sobre la malla vertical de 10 m según Backus, 1962) no se extrapola de forma "
                f"uniforme al piedemonte, sino ponderado por un decaimiento gaussiano lateral centrado en x_{{DH}} (σ_{{x}} = {anchor_decay_m/1000:.1f} km). "
                f"Asimismo, la razón elástica V_{{p}}/V_{{s}}(x, z) y la densidad ρ(x, z) combinan la saturación bajo la superficie freática interpolada "
                f"z_{{NF}}(x) ({z_nf_range[0]:.1f}–{z_nf_range[1]:.1f} m) y la fracción lávica suave f_{{lava}}(x, z) derivada de los {n_wells_corr} pozos del corredor "
                "(los pozos litológicos no imponen valores duros de V_{s}):"
            )
            add_equation(
                [
                    r"$w_{\mathrm{ancla}}(x,z) = \exp\!\left(-\frac{(x-x_{\mathrm{DH}})^2}{2\sigma_x^2}\right) w_z(z)$",
                    r"$\frac{V_p}{V_s}(x,z) = r_{\mathrm{roca}} + \left[r_{\mathrm{ns}} + \left(r_{\mathrm{sat}}(1-f_{\mathrm{lava}}) + r_{\mathrm{ns}} f_{\mathrm{lava}} - r_{\mathrm{ns}}\right)\sigma_{\mathrm{NF}}(x,z) - r_{\mathrm{roca}}\right] w_{\mathrm{som}}(z)$",
                ],
                "4",
                tmp_eq_dir,
            )
            add_body(
                "donde w_{z}(z) y w_{som}(z) son funciones suaves de transición vertical hacia el semiespacio profundo, σ_{NF}(x, z) es la "
                "transición sigmoide de saturación bajo z_{NF}(x), y r_{roca}, r_{ns} y r_{sat} representan las razones V_{p}/V_{s} del basamento "
                "profundo, del medio no saturado o lávico y de los sedimentos saturados calibrados con el Down-Hole."
            )
            eq_int_num, eq_wave_num, eq_img_num = "5", "6", "7"
            sub_int_lbl, sub_rtm_lbl = "3.4", "3.5"
        else:
            eq_int_num, eq_wave_num, eq_img_num = "4", "5", "6"
            sub_int_lbl, sub_rtm_lbl = "3.3", "3.4"

        add_subsection(f"{sub_int_lbl} Interferometría sísmica y funciones de Green empíricas")
        add_body(
            "Mediante correlación cruzada normalizada apilada entre fuentes virtuales ubicadas en canales acoplados y los receptores a lo largo "
            "del tramo se reconstruyen las componentes causal (τ > 0) y acausal (τ < 0) de la función de Green empírica (Aki, 1957; Wapenaar "
            f"et al., 2010), seguidas de un filtro direccional F-K en la ventana de velocidades aparentes de ondas superficiales ({fk_vmin:g}–{fk_vmax:g} m/s):"
        )
        add_equation(
            [
                r"$G_{AB}(\tau) \propto -\frac{d}{d\tau} C_{AB}(\tau), \qquad C_{AB}(\tau) = \frac{1}{N}\sum_{k=1}^{N} \int d_{A,\mathrm{bl}}^{(k)}(t)\,d_{B,\mathrm{bl}}^{(k)}(t+\tau)\,dt$"
            ],
            eq_int_num,
            tmp_eq_dir,
        )
        add_body(
            "donde τ es el tiempo de retardo y d_{A,bl}^{(k)}(t) denota la traza en el dominio temporal obtenida mediante transformada inversa "
            "del espectro blanqueado de la Ecuación (2) en el registro k."
        )

        add_subsection(f"{sub_rtm_lbl} Migración TSW-RTM dual: propagador acústico vs. elástico P-SV 2D")
        add_body(
            "Siguiendo el método de inundación dual de velocidades (*Velocity Flood*; Li et al., 2020), el campo directo se propaga desde "
            "la fuente virtual en el modelo inundado lento y el registro observado invertido en tiempo se retropropaga desde la línea receptora "
            "en el modelo inundado rápido, rodeados por una capa absorbente esponjosa de Cerjan et al. (1985). Contrastamos dos motores numéricos "
            "compilados en C/OpenMP:"
        )
        add_equation(
            [
                r"$\mathrm{Acústico:}\quad \frac{1}{c^2}\frac{\partial^2 p}{\partial t^2} = \nabla^2 p \qquad (p|_{z=0}=0)$",
                r"$\mathrm{Elástico\ P\text{-}SV:}\quad \rho\frac{\partial \mathbf{v}}{\partial t} = \nabla\cdot\boldsymbol{\sigma},\quad \frac{\partial\boldsymbol{\sigma}}{\partial t} = \mathbf{C}:\nabla\mathbf{v} \qquad (\sigma_{zz}=\sigma_{xz}=0|_{z=0})$",
            ],
            eq_wave_num,
            tmp_eq_dir,
        )
        add_body(
            "La condición de imagen de correlación cruzada a retardo cero se normaliza por el nivel de iluminación de la fuente (2%). En el motor "
            "acústico (donde las reflexiones internas generan artefactos de bajo número de onda) se aplica posteriormente un filtro Laplaciano 2D; "
            "en el motor elástico P-SV de 4.º orden escalonado (Levander, 1988) el Laplaciano amplificaría la discontinuidad de esfuerzos en la "
            "superficie libre, por lo que se aplica normalización horizontal amortiguada por profundidad siguiendo a Li et al. (2020):"
        )
        add_equation(
            [
                r"$I(x,z) = \frac{\sum_{s}\int_0^T F_s(x,z,t)\,B_s(x,z,t)\,dt}{\sqrt{\sum_s \int_0^T F_s^2(x,z,t)\,dt} + \epsilon}$",
                r"$I_{\mathrm{el}}(x,z) = \frac{I(x,z)}{\max_x |I(x,z)| + 0.30\,\max_{x,z}|I|}$",
            ],
            eq_img_num,
            tmp_eq_dir,
        )
        add_body(
            "donde F_{s}(x, z, t) y B_{s}(x, z, t) son los campos de onda directo y retropropagado asociados a la fuente virtual s, "
            "T es la duración de migración y ε es el término de estabilización (2% de la iluminación máxima)."
        )
        if cfl_ac_prose or cfl_el_prose:
            stab_txt = "; ".join(x for x in (
                f"en el motor acústico, {cfl_ac_prose}" if cfl_ac_prose else "",
                f"en el motor elástico P-SV, {cfl_el_prose}" if cfl_el_prose else "",
            ) if x)
            add_body(
                f"La estabilidad temporal y la dispersión numérica en la malla FDTD de 4.º orden espacial ({m.get('nx', 1500)} × {m.get('nz', 120)} celdas "
                f"de {m.get('dx_sim', 9.5):.2f} × {m.get('dz_sim', 10.0):g} m, Δt = {dt_sim:g} s) se verifican explícitamente antes de migrar: "
                f"{stab_txt}, superando en ambos casos el umbral de ≥5 nodos por longitud de onda mínima requerido para suprimir dispersión espuria de malla (Levander, 1988)."
            )

        # 4. RESULTADOS
        add_section("4. Resultados")

        add_subsection("4.1 Control de calidad y diagnóstico físico del cable OPGW")
        qc_range_note = (
            f" (variando entre {qc_valid_min} y {qc_valid_max} canales válidos a lo largo de los {n_files} archivos de {file_dur_s:.0f} s)"
            if qc_valid_min != qc_valid_max
            else ""
        )
        add_body(
            f"El control de calidad aplicado sobre el registro representativo identificó **{qc_valid}/{n_ch} canales válidos ({100*qc_valid/max(n_ch,1):.1f}%)**{qc_range_note} y "
            f"enmascaró **{qc_inv} canales ({100*qc_inv/max(n_ch,1):.1f}%)** antes de la correlación cruzada (Figura 2). Al cruzar esta "
            f"máscara con la posición de las torres, codos y cajas de empalme ETESAL en dicho registro ({tbl_qc_lbl}), las caídas de coherencia local se asocian con "
            "vanos aéreos expuestos a vibración eólica, cambios azimutales y puntos de anclaje en torres de celosía."
        )
        add_figure(
            "1_das_qc_preprocessing.png",
            "Figura 2",
            f"Comparación espacio-temporal en el tramo calibrado (canales {ch0}–{ch1}, paso Δx_{{terreno}} = {dx_ground:.3f} m): "
            f"(izquierda) tasa de deformación bruta y (derecha) señal preprocesada tras decimación, filtro pasabanda {fmin:g}–{fmax:g} Hz, "
            "normalización 1-bit y blanqueamiento espectral.",
            width_in=6.35,
        )

        if qc_summary:
            t2_rows = [
                (r["categoria"], f"{r['canales']}", f"{r['porcentaje']:.1f}%",
                 "Señal sísmica coherente útil" if "Activo" in r["categoria"] else (
                     "Fibra enrollada en cámara/patio" if "Bobina" in r["categoria"] else (
                         "Cambio de orientación azimutal" if "Codo" in r["categoria"] else (
                             "Acoplamiento discreto o amortiguador" if "Torre" in r["categoria"] else
                             "Vibración catenaria / desacoplo suelo-torre"
                         )
                     )
                 ))
                for r in qc_summary
            ]
            add_booktabs_table(
                tbl_qc_lbl,
                f"Clasificación física de canales en el archivo de referencia QC (ventana {ch0}–{ch1}) al cruzar con el trazado OPGW ETESAL.",
                ("Categoría OPGW", "Canales", "% ventana", "Mecanismo físico dominante"),
                t2_rows,
                (1.95, 0.75, 0.80, 3.10),
                right_align_cols=(1, 2),
            )

        add_subsection("4.2 Espectros de dispersión, inversión de Rayleigh por dominios y validación multi-pozo")
        inv_deep_desc = (
            "Asimismo, en profundidad recupera una caída de velocidad entre 50 y 70 m coincidente con las tefras/paleosuelos bajo la avalancha **s3a**."
            if has_deep_lvz
            else f"Bajo los 50 m del sondeo, pese a admitir inversiones de velocidad en la parametrización, el ajuste global de banda limitada (1.8–14.5 Hz) converge hacia un gradiente creciente con la profundidad hasta la sensibilidad conservadora (λ_{{máx}}/3 ≈ {z_cons_res:.0f} m; límite teórico λ_{{máx}}/2 ≈ {z_max_res:.0f} m), por debajo de la cual las capas profundas actúan como zona de transición y semiespacio de cierre suavizado."
        )
        add_body(
            "La Figura 3 muestra el espectro F-K en banda ancha tras la corrección geométrica Δx_{terreno}, revelando una cresta dispersiva "
            "definida entre ~1.0 km/s (altas frecuencias) y >2.2 km/s (bajas frecuencias). En el dominio frecuencia–velocidad de fase "
            "(Figura 4a), la inversión global por matriz delta reducida reproduce la rama fundamental M_{0}(f) en 1.8–14.5 Hz con un error "
            f"**RMS = {inv_rms:.1f} m/s{rms_pct_txt}** y demuestra que la banda energética horizontal en ~1.0–1.25 km/s por encima de 15 Hz coincide con la "
            f"transición hacia el primer modo superior **M_{{1}}(f)** mientras M_{{0}}(f) cae abruptamente hacia ~130–350 m/s al quedar confinado "
            f"en los primeros 1.9 m de suelo orgánico superficial. {inv_deep_desc}"
        )
        if inv_acaj is not None or inv_sons is not None:
            dom_parts = []
            if inv_acaj is not None:
                ac_vs = inv_acaj["vs_layers_ms"]
                ac_edges = inv_acaj["edges_m"]
                ac_lvz_txt = ""
                if len(ac_vs) >= 7:
                    has_ac_lvz = float(ac_vs[6]) < float(ac_vs[5]) or float(ac_vs[5]) < float(ac_vs[4])
                    if has_ac_lvz:
                        ac_lvz_txt = f"recuperando una inversión de velocidad en los estratos marinos/tefríticos (50–120 m: {ac_vs[5]:.0f}–{ac_vs[6]:.0f} m/s)."
                    elif len(ac_vs) >= 10:
                        ac_lvz_txt = (
                            f"mostrando un perfil más lento en la secuencia marina/piroclástica profunda "
                            f"(70–120 m: {ac_vs[6]:.0f} m/s; 120–160 m: {ac_vs[7]:.0f} m/s; 260–420 m: {ac_vs[9]:.0f} m/s, "
                            "por debajo del basamento rígido del promedio global y del piedemonte NE)."
                        )
                    else:
                        ac_lvz_txt = f"mostrando velocidades moderadas en la secuencia marina/piroclástica (50–120 m: {ac_vs[5]:.0f}–{ac_vs[6]:.0f} m/s)."
                dom_parts.append(
                    f"En el **Dominio SW (Acajutla, ch {loc_ch0}–{loc_ch1})**, la inversión local anclada al Down-Hole mejora sustancialmente el ajuste a "
                    f"**RMS = {inv_acaj['rms_ms']:.1f} m/s ({inv_acaj['rms_rel_pct']:.1f}%)** con **V_{{s30}} = {inv_acaj['vs30_ms']:.1f} m/s**, {ac_lvz_txt}"
                )
            if inv_sons is not None:
                sn_vs = inv_sons["vs_layers_ms"]
                has_sn_sh_lvz = len(sn_vs) >= 2 and float(sn_vs[1]) < float(sn_vs[0])
                has_sn_dp_lvz = len(sn_vs) >= 5 and float(sn_vs[4]) < float(sn_vs[3])
                sn_sh_txt = (
                    f"identifica un contraste somero con inversión de velocidad entre 18–55 m ({sn_vs[0]:.0f} → {sn_vs[1]:.0f} m/s, coherente con coladas lávicas sobre piroclastos en San Andrés/Las Palmeras)"
                    if has_sn_sh_lvz else
                    f"estima {sn_vs[0]:.0f}–{sn_vs[1]:.0f} m/s en los primeros 55 m"
                )
                sn_dp_txt = (
                    f"y resuelve una caída de velocidad en 153–219 m ({sn_vs[4]:.0f} m/s frente a {sn_vs[3]:.0f} m/s suprayacente)."
                    if has_sn_dp_lvz else
                    f"y converge a un fuerte gradiente rígido entre 55 y 288 m ({sn_vs[2]:.0f} → {sn_vs[5]:.0f} m/s) consistente con las potentes coladas de Santa Eugenia Norte, sin aislar individualmente el estrato ceniza-arcilla de 153–219 m debido a la pérdida de sensibilidad vertical en capas delgadas encapsuladas bajo >130 m de lavas."
                )
                sn_ch_txt = f"ch {sons_ch0}–{sons_ch1}" if (sons_ch0 is not None and sons_ch1 is not None) else "tramo NE"
                sn_cls_inv = _format_site_class("Clase B" if inv_sons["vs30_ms"] > 760 else "Clase C", "es")
                dom_parts.append(
                    f"En el **Dominio NE (Sonsonate/Izalco, {sn_ch_txt})**, la inversión alcanza un ajuste estrecho de "
                    f"**RMS = {inv_sons['rms_ms']:.1f} m/s ({inv_sons['rms_rel_pct']:.1f}%)** y **V_{{s30}} = {inv_sons['vs30_ms']:.1f} m/s ({sn_cls_inv}; DAS puro λ/2: {vs30_sons_das:.1f} m/s)**; "
                    f"{sn_sh_txt}, {sn_dp_txt}"
                )
            if dom_parts:
                add_body(" ".join(dom_parts))

        add_figure(
            "2_1_fk_dispersion_c.png",
            "Figura 3",
            "Espectro de dispersión F-K apilado en banda ancha (k = f/v usando Δx_{terreno}) con pendientes de referencia a 1 km/s y 4 km/s.",
            width_in=5.2,
        )
        add_figure(
            "2_2_fv_and_1d_profile.png",
            "Figura 4",
            f"(a) Espectro F-V normalizado con la curva extraída v(f) y las curvas teóricas M_{{0}} (RMS = {inv_rms:.1f} m/s{rms_pct_inline}) y M_{{1}} de "
            f"la inversión Rayleigh global; (b) comparación del modelo 1D (0–1000 m; sensibilidad conservadora λ_{{máx}}/3 ≈ {z_cons_res:.0f} m y límite teórico λ_{{máx}}/2 ≈ {z_max_res:.0f} m) obtenido por λ/2, perfil híbrido Pozo+DAS "
            "e inversión no lineal sin restricción de monotonía.",
            width_in=6.35,
        )
        add_body(
            f"La validación directa contra el ensayo Down-Hole (Figura 5 y Figura 6) explica por qué el DAS puro sobrestima V_{{s30}} en Acajutla "
            f"(**{vs30_das:.1f} m/s, {cls_das_es}**): por encima de λ_{{min}}/2 ≈ **{z_min_res:.1f} m** (z < {z_min_res:.1f} m), el arreglo superficial resulta ciego "
            f"al estrato somero orgánico/lacustrino de 0–1.9 m (V_{{s}} = **137.3 m/s**), el cual por sí solo concentra el 31% del tiempo de "
            f"viaje en los primeros 30 m. Entre 10.3 y 50 m, las velocidades medidas en pozo (media armónica **946.7 m/s**, alcanzando "
            f"**1063.4 m/s** en el intervalo Down-Hole **s3a** de 29.6–50.0 m) concuerdan estrechamente con la ventana local DAS (ch {loc_ch0}–{loc_ch1}) y con el perfil "
            f"híbrido calibrado, el cual restaura **V_{{s30}} = {vs30_hyb:.1f} m/s ({cls_hyb_es})** frente al valor exacto de pozo "
            f"**{vs30_bh:.1f} m/s ({cls_bh_es})**. La representación complementaria en el dominio frecuencia–lentitud de fase se presenta en la Figura 7, "
            f"mientras que el resumen numérico de las capas Down-Hole y las inversiones Rayleigh global y por dominios se compila en la {tbl_vel_lbl}."
        )
        add_figure(
            "2_2_c_vs30_depth_zoom.png",
            "Figura 5",
            f"Perfil somero (0–400 m) comparando DAS puro (V_{{s30}} = {vs30_das:.1f} m/s), perfil híbrido calibrado "
            f"(V_{{s30}} = {vs30_hyb:.1f} m/s), inversión Rayleigh y registro Down-Hole directo (V_{{s30}} = {vs30_bh:.1f} m/s).",
            width_in=5.3,
        )
        fig6_cap = (
            f"(a) Dominio SW Acajutla (0–150 m): Down-Hole medido, DAS local, perfil híbrido, inversión 1D Acajutla (RMS = {inv_acaj['rms_ms']:.1f} m/s) y "
            "columnas litológicas de Acajutla; (b) Dominio NE Sonsonate–Izalco (0–300 m): DAS local NE, inversión 1D Sonsonate "
            f"(RMS = {inv_sons['rms_ms']:.1f} m/s) y columnas con coladas lávicas y horizonte ceniza/arcilla en Sta. Eugenia Norte; "
            "(c) razón V_{p}/V_{s} y coeficiente de Poisson ν del Down-Hole."
            if (inv_acaj is not None and inv_sons is not None) else
            f"(a) Validación directa entre los estratos del Pozo Acajutla, la dispersión local DAS frente al pozo (d = {bh_dist_m:.0f} m), "
            "el perfil híbrido y la inversión Rayleigh; (b) razón V_{p}/V_{s} y coeficiente de Poisson ν medidos en pozo destacando la saturación bajo el nivel freático (28 m)."
        )
        add_figure(
            "2_2_d_borehole_local_validation.png",
            "Figura 6",
            fig6_cap,
            width_in=6.5,
        )
        add_figure(
            "2_3_fs_spectrum.png",
            "Figura 7",
            "Representación en dominio frecuencia–lentitud de fase (f-s, s = 1/v) con guías en 0.33, 0.50 y 1.00 s/km.",
            width_in=5.1,
        )

        # Tabla 3 o 4: Columnas Down-Hole + Inversiones 1D (Global y por Dominios)
        t3_rows = []
        for lyr in DOWNHOLE_LAYERS:
            t3_rows.append((
                f"{lyr.z_top_m:.1f}–{lyr.z_bot_m:.1f} m",
                f"{lyr.vp_ms:.1f}",
                f"{lyr.vs_ms:.1f}",
                f"{lyr.vp_vs:.2f} / {lyr.nu:.2f}",
                f"{lyr.rho_kgm3:.0f}",
                f"DH Sta. Águeda: {lyr.lithology}",
            ))
        if inv_edges and inv_vs and len(inv_edges) > 6:
            z_cons_bound = min(float(inv_edges[-2]), max(130.0, z_cons_res))
            res_segs, ext_segs = [], []
            res_vs_vals, ext_vs_vals = [], []
            for a, b, v in zip(inv_edges[5:-1], inv_edges[6:], inv_vs[5:]):
                if float(b) <= z_cons_bound + 1e-3 and float(b) < 1000.0:
                    res_segs.append(f"{a:.0f}–{b:.0f}: {v:.0f}")
                    res_vs_vals.append(float(v))
                else:
                    ext_segs.append(f"{a:.0f}–{b:.0f}: {v:.0f}")
                    ext_vs_vals.append(float(v))
            if not res_segs and ext_segs:
                a0, b0, v0 = inv_edges[5], inv_edges[6], inv_vs[5]
                res_segs.append(f"{a0:.0f}–{b0:.0f}: {v0:.0f}")
                res_vs_vals.append(float(v0))
                ext_segs.pop(0)
                ext_vs_vals.pop(0)
            if res_segs:
                res_top = float(inv_edges[5 + len(res_segs)])
                t3_rows.append((
                    f"50–{res_top:.0f} m (≤λ_{{máx}}/3)",
                    "1.85–2.25×V_{s}",
                    _fmt_vs_range(res_vs_vals),
                    "1.85–2.25",
                    "2320–2550",
                    f"Inv. Global resuelta (RMS {inv_rms:.1f} m/s): {'; '.join(res_segs)} m/s",
                ))
            if ext_segs:
                ext_bot = float(inv_edges[5 + len(res_segs)])
                t3_rows.append((
                    f"{ext_bot:.0f}–1000 m (>λ_{{máx}}/3)",
                    "1.85×V_{s}",
                    _fmt_vs_range(ext_vs_vals),
                    "1.85",
                    "2450–2580",
                    f"Inv. Global cierre (>λ_{{máx}}/3; lím. λ_{{máx}}/2 ≈ {z_max_res:.0f} m): {'; '.join(ext_segs)} m/s",
                ))
        if inv_acaj is not None:
            ac_e, ac_v = inv_acaj["edges_m"], inv_acaj["vs_layers_ms"]
            ac_txt = "; ".join(f"{a:.0f}–{b:.0f}: {v:.0f}" for a, b, v in zip(ac_e[5:10], ac_e[6:11], ac_v[5:10]))
            t3_rows.append((
                "50–420 m (SW Acaj.)",
                "1.90–2.35×V_{s}",
                _fmt_vs_range(ac_v[5:10]),
                "1.90–2.35",
                "2240–2520",
                f"Inv. Dominio Acajutla (RMS {inv_acaj['rms_ms']:.1f} m/s; V_{{s30}}={inv_acaj['vs30_ms']:.0f} m/s): {ac_txt} m/s",
            ))
        if inv_sons is not None:
            sn_e, sn_v = inv_sons["edges_m"], inv_sons["vs_layers_ms"]
            sn_txt = "; ".join(f"{a:.0f}–{b:.0f}: {v:.0f}" for a, b, v in zip(sn_e[:6], sn_e[1:7], sn_v[:6]))
            t3_rows.append((
                "0–288 m (NE Sons.)",
                "1.90–2.25×V_{s}",
                _fmt_vs_range(sn_v[:6]),
                "1.90–2.25",
                "2050–2520",
                f"Inv. Dominio Sonsonate (RMS {inv_sons['rms_ms']:.1f} m/s; V_{{s30}}={inv_sons['vs30_ms']:.0f} m/s): {sn_txt} m/s",
            ))

        add_booktabs_table(
            tbl_vel_lbl,
            f"Parámetros sísmicos directos del Pozo Down-Hole N.º 1 (0–50.0 m; Mondet, 2019; s3a en DH 29.6–50.0 m / núcleo HQ 29.3–53.5 m según Hernández, 2019) e inversiones 1D de Rayleigh global y por dominios geológicos (criterio conservador λ_{{máx}}/3 ≈ {z_cons_res:.0f} m frente a límite teórico λ_{{máx}}/2 ≈ {z_max_res:.0f} m).",
            ("Intervalo z / Dominio", "V_{p} (m/s)", "V_{s} (m/s)", "V_{p}/V_{s} / ν", "ρ (kg/m³)", "Unidad geológica / Modelo Rayleigh"),
            t3_rows,
            (1.18, 0.72, 0.72, 0.88, 0.72, 2.38),
            right_align_cols=(1, 2, 3, 4),
            font_size_pt=8.0,
        )

        add_subsection("4.3 Interferometría de ruido ambiental y funciones de Green")
        add_body(
            "La Figura 8 presenta la función de correlación cruzada apilada C(τ) y la función de Green empírica dC/dτ recuperadas tras apilar los "
            f"{n_files} registros ({total_dur_min:.1f} min totales) en la banda {fmin:g}–{fmax:g} Hz. Se observan arribos superficiales coherentes con velocidades de grupo entre ~0.9 y ~2.1 km/s "
            "en ambas ramas (causal y acausal), mientras la asimetría energética refleja la distribución predominante de fuentes sísmicas y costeras "
            "desde el suroeste. La Figura 9 muestra el disparo virtual común filtrado en F-K empleado directamente como dato de entrada para la migración."
        )
        add_figure(
            "5_ccf_green_src0.png",
            "Figura 8",
            "Función de correlación cruzada apilada C(τ), función de Green empírica dC/dτ en ramas acausal | causal y traza sísmica 1D representativa.",
            width_in=6.35,
        )
        add_figure(
            "2_virtual_shot_gather.png",
            "Figura 9",
            f"Disparo virtual común apilado tras filtrado direccional F-K ({fk_vmin:g}–{fk_vmax:g} m/s) inyectado en los receptores durante la retropropagación TSW-RTM.",
            width_in=5.5,
        )

        add_subsection("4.4 Modelo pseudo-2D calibrado, correlación estratigráfica y migración TSW-RTM dual")
        lat_contrast_txt = ""
        if pseudo2d_sw_ne:
            parts_swne = [
                f"a {zk} m de {vals[0]:.0f} a {vals[1]:.0f} m/s ({vals[2]:+.1f}%)"
                for zk, vals in sorted(pseudo2d_sw_ne.items()) if zk in (50, 100, 150, 200)
            ]
            if parts_swne:
                joined_swne = ", ".join(parts_swne[:-1]) + " y " + parts_swne[-1] if len(parts_swne) > 1 else parts_swne[0]
                lat_contrast_txt = f" A lo largo de la sección pseudo-2D (de SW Acajutla a NE Sonsonate), la velocidad de corte aumenta {joined_swne}."
        anchor_desc = (
            f"con decaimiento lateral gaussiano σ_{{x}} = {anchor_decay_m/1000:.1f} km desde el Pozo Down-Hole N.º 1 y razón elástica 2D V_{{p}}/V_{{s}}(x, z) = {vp_vs_range[0]:.2f}–{vp_vs_range[1]:.2f} guiada por nivel freático y coladas lávicas"
            if has_multi_tbl else
            "mediante promediado armónico de Backus (1962) sobre celdas de 10 m"
        )
        add_body(
            f"La Figura 10 exhibe el modelo de velocidad **pseudo-2D construido a partir de los datos** (ventanas deslizantes F-V ancladas en superficie "
            f"{anchor_desc}, abarcando V_{{s}} = **{v_min_2d:.0f}–{v_max_2d:.0f} m/s** y máximo gradiente "
            f"lateral en x ≈ **{fault_x_km:.2f} km**), junto con las inundaciones laterales hacia ambos lados.{lat_contrast_txt}"
        )
        add_figure(
            "3_das_flood_models.png",
            "Figura 10",
            f"(a) Modelo de referencia pseudo-2D V_{{s}}(x, z) calibrado con Pozo+DAS ({fault_label.lower()} en x = {fault_x_km:.2f} km), "
            "(b) modelo de inundación izquierda para propagación directa y (c) modelo de inundación derecha para retropropagación.",
            width_in=5.8,
        )
        if has_corr_fig:
            add_body(
                "La Figura 11 integra directamente los pozos del corredor sobre el modelo pseudo-2D V_{s}(x, z), el perfil topográfico en cota absoluta (msnm) y "
                "la imagen migrada elástica P-SV. Se observa que el máximo gradiente lateral de V_{s}(x, z) y el aumento sostenido de rigidez por encima de ~1600–2400 m/s "
                "entre 100 y 250 m de profundidad coinciden con el tránsito desde la cuenca costera marino-piroclástica de Acajutla hacia los paquetes lávicos "
                "basáltico-andesíticos del piedemonte de Sonsonate–Izalco, mientras la superficie piezométrica asciende en cota absoluta siguiendo el relieve de 30 a 429 msnm."
            )
            add_figure(
                "3_b_correlacion_pozos_vs2d.png",
                "Figura 11",
                f"Correlación geológica–geofísica integrada sobre el corredor OPGW (s = {s_win_start_km:.2f}–{s_win_end_km:.2f} km): "
                "(a) columnas litológicas y nivel freático z_{NF}(x) sobre V_{s}(x, z) en profundidad (0–350 m); (b) sección estructural en cota absoluta (msnm) "
                "mostrando el ascenso topográfico de la planicie costera al piedemonte volcánico; y (c) imagen migrada TSW-RTM superpuesta con contornos V_{p}/V_{s}(x, z) y pozos.",
                width_in=6.5,
            )

        video_note = (
            "Videos S1 y S2: 4_das_migrated_fault_image_acustico.mp4 y 4_das_migrated_fault_image_elastico.mp4"
            if ("acustico" in runtimes and "elastico" in runtimes) else
            "Material Suplementario MP4"
        )
        add_body(
            f"Las migraciones resultantes ({fig_rtm_lbl}) evidencian la diferencia física esencial entre ambos motores: mientras el propagador **Acústico 2D** "
            f"(tiempo de cómputo **{runtimes.get('acustico', 0.0):.1f} s**) introduce arcos circulares de difracción vertical y oscilaciones de alta frecuencia bajo la línea receptora "
            f"al aplicarse el filtro Laplaciano, el motor **Elástico P-SV 2D de Levander** (**{runtimes.get('elastico', 0.0):.1f} s**, V_{{p,max}} = **{vp_max_2d:.0f} m/s** "
            f"con sub-pasos CFL estables) confina la energía a la profundidad física de penetración de Rayleigh y ofrece lóbulos laterales limpios libres de ruido superficial. "
            f"Las secuencias temporales completas cuadro a cuadro pueden inspeccionarse en el Material Suplementario ({video_note})."
        )

        if os.path.exists(os.path.join(output_dir, "4_das_migrated_fault_comparison.png")):
            add_figure(
                "4_das_migrated_fault_comparison.png",
                fig_rtm_lbl,
                "Comparación directa de las imágenes TSW-RTM finales superpuestas sobre V_{s}(x, z): (arriba) motor Acústico escalar 2D con filtrado "
                "Laplaciano y (abajo) motor Elástico P-SV 2D de Levander calibrado con V_{p}/V_{s}(x, z) multi-pozo y normalización horizontal por profundidad (Li et al., 2020).",
                width_in=6.35,
            )
        else:
            add_figure(
                "4_das_migrated_fault_image.png",
                fig_rtm_lbl,
                "Imagen migrada TSW-RTM final superpuesta sobre el modelo de velocidad de referencia.",
                width_in=6.0,
            )

        add_body(
            f"La {tbl_eng_lbl} y la {fig_eng_lbl} comparan dos métricas energéticas distintas: (a) en la modelación sintética 2D mediante flujo de Poynting "
            "sobre el plano de discontinuidad lateral, la energía transmitida más la reflejada suman el 100% del flujo incidente (balance cerrado de conservación); "
            "(b) en los datos reales DAS, las razones post/pre falla reportadas (**Energía media/canal transmitida post / incidente pre** y "
            "**Energía media/canal reflejada pre / incidente pre**) dividen densidades espectrales medias por canal entre subarreglos espacialmente separados "
            "del cable aéreo OPGW. Al no constituir un balance energético cerrado, razones superiores al 100% en tramos aguas abajo reflejan fuentes locales de "
            "ruido cultural/tráfico, amplificación somera de sitio o variaciones en el acoplamiento mecánico cable–torre y no una falta de conservación de energía."
        )
        if energy_rows:
            t4_rows = list(energy_rows)
            if parameters:
                for grp, pname, pval in parameters[:6]:
                    t4_rows.append((grp, pname, pval))
            add_booktabs_table(
                tbl_eng_lbl,
                "Cuantificación de partición energética (flujo 2D de Poynting vs. F-K direccional DAS; en datos reales DAS las razones post/pre corresponden a energía media por canal y no a un balance cerrado de conservación) y parámetros de modelado.",
                ("Dominio / Bloque", "Métrica o parámetro", "Valor medido / calibrado"),
                t4_rows,
                (1.75, 2.75, 2.10),
            )

        add_figure(
            "4_3_wave_energy_partition.png",
            fig_eng_lbl,
            "Balance porcentual de energía sísmica (a) mediante flujo de Poynting 2D a través del límite lateral frente a la cota escalar somera 1D (0–400 m), "
            "y (b) mediante separación direccional F-K (+x directa/transmitida vs. -x retrodispersada) sobre las funciones de Green reales DAS.",
            width_in=6.35,
        )

        # =========================================================================
        # 5. DISCUSIÓN
        # =========================================================================
        add_section("5. Discusión")
        add_body(
            "**Efecto del factor OPGW y acoplamiento en torres:** Omitir la razón L_{{óptica}}/L_{{terreno}} ({:.4f} en los canales {ch0}–{ch1}) "
            "induciría una sobrestimación lineal de +{:.1f}% en todas las velocidades de fase y de corte derivadas del DAS. Asimismo, los {} puntos de apoyo ({} vanos, vano promedio ~{:.0f} m) "
            "sobre la traza OPGW principal (de {} estructuras cartografiadas incluyendo líneas paralelas y apoyos gemelos) "
            "actúan como acopladores puntuales mientras los vanos intermedios oscilan mecánicamente y captan armónicos eléctricos "
            "({ignore_str} Hz). Suprimir selectivamente dichas frecuencias discretas y enmascarar los tramos de bobina garantiza que el espectro F-V "
            "preserve la dispersión sísmica verdadera del suelo.".format(
                slack, (slack - 1.0) * 100.0, n_tower_stations, n_tower_spans, tower_span_mean_m, n_towers, ch0=ch0, ch1=ch1, ignore_str=ignore_str
            )
        )
        bias_phrase = (
            f"una sobrestimación de ~{vs30_bias_pct:.0f}% en V_{{s30}}"
            if vs30_bias_pct > 1.0
            else "un sesgo en la velocidad sísmica superficial V_{s30}"
        )
        if has_multi_tbl:
            add_body(
                f"**Variabilidad lateral cuantificada, zonificación de V_{{s30}} y contraste petrofísico multi-pozo:** En el extremo costero SW, la calibración directa "
                f"con el Pozo Down-Hole N.º 1 demuestra que la zona ciega del DAS (<{z_min_res:.0f} m) impide muestrear el suelo orgánico de 1.9 m (V_{{s}} = 137.3 m/s), "
                f"produciendo {bias_phrase} (**{vs30_das:.1f} m/s** frente a **{vs30_bh:.1f} m/s** medido y **{vs30_hyb:.1f} m/s** híbrido). "
                f"Sin embargo, los {n_wells_tot} sondeos permiten superar la limitación de extrapolar un único pozo puntual a lo largo del trazado: "
                f"en Acajutla el cable pasa flanqueado entre La Magdalena (851 m NW) y Santa Águeda (1553 m SE), mientras IVU (935 m NW) y Acajutla N.º 5 (1094 m NW) "
                "confirman la continuidad lateral de sedimentos marinos y piroclásticos hasta 133–141 m sin basamento rígido. En contraste, el dominio NE de Sonsonate–Izalco "
                "exhibe velocidades sustancialmente mayores y coladas lávicas masivas (hasta 64.6% de espesor lávico/escoriáceo en Santa Eugenia Norte y 48.6% en Las Palmeras), "
                "pero también heterogeneidad local drástica como el relleno 100% piroclástico-aluvial de Jardines de Sonsonate (0% lava, probable paleocauce o sector de menor competencia)."
            )
            add_body(
                "**Alcance metodológico de los pozos litológicos, codos de traza y registro eléctrico regional:** Debe destacarse explícitamente que únicamente el Pozo Santa Águeda "
                "posee mediciones sísmicas directas Down-Hole; los 11 pozos adicionales aportan litología de perforación, niveles estáticos y, en Metalío, un registro eléctrico SP/resistividad "
                "que ilustra el contraste petrofísico entre lavas someras resistivas (~60 Ω·pie) y arcillas/pómez profundas conductivas. Por ello, los pozos ANDA no se utilizan para fijar "
                "velocidades sintéticas duras, sino para definir horizontes estructurales, restringir la inversión por dominios con priors amplios (σ = 0.30–0.45) y parametrizar la saturación "
                "V_{p}/V_{s}(x, z) bajo el nivel freático sin contaminar la señal observada del DAS. Asimismo, en las trazas del piedemonte deben considerarse el gradiente topográfico "
                f"acumulado (30 → 429 msnm) y los cambios azimutales ≥15° en {bends_ne_range_str} al interpretar velocidades aparentes en el extremo NE."
            )
        else:
            add_body(
                f"**Sesgo superficial de V_{{s30}} e incertidumbre de extrapolación lateral:** La comparación con el Pozo N.º 1 demuestra que el límite de muestreo espacial "
                f"de la fibra impide resolver directamente los primeros ~{z_min_res:.0f} m del subsuelo, precisamente donde una capa orgánico-lacustrina "
                f"de 1.9 m con V_{{s}} = 137.3 m/s degrada la clasificación geotécnica del sitio a **{cls_bh_es} ({vs30_bh:.1f} m/s)**. Ignorar el estrato somero "
                f"produce {bias_phrase} en evaluaciones de riesgo sísmico portuario. No obstante, dado que la avalancha de escombros **s3a** posee un relieve "
                f"caótico (*hummocky*) con bloques rígidos discontinuos (como el horizonte lávico de 1.9–5.2 m a 1534.8 m/s) intercalados con depresiones lagunares, "
                f"proyectar un perfil estratigráfico puntual a **{bh_dist_m:.0f} m** de distancia perpendicular introduce incertidumbre lateral en los espesores exactos "
                f"someros bajo el tendido; por ello, el perfil híbrido representa una cota geotécnica calibrada de referencia más que una estratigrafía uniforme exacta."
            )

        if total_dur_min < 60.0:
            add_body(
                f"**Alcance de ventana temporal e iluminación sísmica:** El conjunto analizado comprende **{n_files} archivos continuos ({total_dur_min:.1f} minutos totales)**; "
                "a diferencia de apilados ambientales multidiarios de semanas, esta ventana constituye una prueba piloto de corta duración. Cuando los registros "
                "incluyen arribos sísmicos locales transitorios sobre un intervalo acotado, el blanqueamiento espectral y la normalización 1-bit atenúan contrastes de amplitud "
                "en la interferometría, pero las direcciones azimutales dominantes de fuente y la convergencia estadística de los modos dispersivos en profundidad "
                f"(por encima de la sensibilidad conservadora λ_{{máx}}/3 ≈ {z_cons_res:.0f} m y hasta el límite teórico λ_{{máx}}/2 ≈ {z_max_res:.0f} m) deben interpretarse con cautela y contrastarse con lotes de mayor duración."
            )
        bwd_pct_val = float(real_e.get("mean_bwd_pct", 50.7))
        add_body(
            "**Acústico vs. Elástico P-SV en TSW-RTM y heterogeneidad estructural del corredor:** Como confirman tanto el modelo pseudo-2D como los "
            f"datos reales ({fig_rtm_lbl}) y la elevada componente retrodispersada (-x = {bwd_pct_val:.1f}% en {fig_eng_lbl}b), el subsuelo entre Acajutla y "
            "Sonsonate exhibe una fuerte transición lateral desde la cuenca costera heterogénea de la avalancha **s3a** hacia las coladas lávicas del piedemonte, "
            "con intensa dispersión múltiple. Bajo condiciones elásticas reales con superficie libre exacta (σ_{zz} = σ_{xz} = 0) y campos 2D "
            f"V_{{p}}/V_{{s}}(x, z) = {vp_vs_range[0]:.2f}–{vp_vs_range[1]:.2f} calibrados con el nivel freático y las litofacies de pozo, el propagador de "
            "Levander evita los arcos dipolares acústicos hacia gran profundidad y concentra la correlación en la franja guiada de ondas Rayleigh."
        )

        # =========================================================================
        # 6. CONCLUSIONES
        # =========================================================================
        add_section("6. Conclusiones")
        conc3_lvz = (
            f", y al descomponerse por dominios geológicos reduce el desajuste en Acajutla (RMS = {inv_acaj['rms_ms']:.1f} m/s) y Sonsonate (RMS = {inv_sons['rms_ms']:.1f} m/s), cuantificando la transición lateral entre la cuenca marina-piroclástica (V_{{s30}} = {inv_acaj['vs30_ms']:.1f} m/s) y el piedemonte lávico (V_{{s30}} = {inv_sons['vs30_ms']:.1f} m/s)."
            if (inv_acaj is not None and inv_sons is not None) else
            (f" y recupera la caída de velocidad bajo la avalancha **s3a** sin forzar perfiles monótonos (error RMS = {inv_rms:.1f} m/s{rms_pct_inline})."
             if has_deep_lvz
             else f" (error RMS = {inv_rms:.1f} m/s{rms_pct_inline}) preservando la inversión somera del pozo y acotando la zona bien resuelta hasta λ_{{máx}}/3 ≈ {z_cons_res:.0f} m (límite teórico λ_{{máx}}/2 ≈ {z_max_res:.0f} m).")
        )
        concs = [
            f"La integración geográfica del tendido OPGW ETESAL corrige el exceso de fibra ({total_f_km:.2f} km ópticos vs. {total_g_km:.2f} km en terreno), "
            f"estableciendo Δx_{{terreno}} = **{dx_ground:.3f} m** y delimitando la ventana activa útil (ch {ch0}–{ch1}, s = {s_win_start_km:.2f}–{s_win_end_km:.2f} km) libre de bobinas en subestaciones.",
            f"La calibración con el Pozo Down-Hole N.º 1 (V_{{s30}} = **{vs30_bh:.1f} m/s**, {cls_bh_es}) corrige el sesgo de la zona ciega somera "
            f"del DAS (<{z_min_res:.1f} m) en Acajutla (**V_{{s30}} = {vs30_hyb:.1f} m/s**), mientras el decaimiento lateral (σ_{{x}} = {anchor_decay_m/1000:.1f} km) evita extrapolar artificialmente ese suelo blando hacia las lavas someras de Sonsonate.",
            f"La inversión no lineal de ondas Rayleigh con matriz delta reducida reproduce la rama fundamental y explica el modo superior **M_{{1}}(f)** por encima de 15 Hz{conc3_lvz}",
        ]
        if has_multi_tbl:
            concs.append(
                f"La red de **{n_wells_tot} sondeos** valida de forma independiente el gradiente lateral SW→NE observado en las ventanas F-V del DAS y permite "
                f"construir un campo elástico 2D V_{{p}}/V_{{s}}(x, z) = {vp_vs_range[0]:.2f}–{vp_vs_range[1]:.2f} físicamente consistente con el nivel freático interpolado (z_{{NF}} = {z_nf_range[0]:.1f}–{z_nf_range[1]:.1f} m) y las coladas volcánicas."
            )
        concs.append(
            "El esquema dual **TSW-RTM Elástico P-SV de Levander**, parametrizado con el campo V_{p}/V_{s} calibrado y normalización horizontal por "
            "profundidad, elimina los arcos dipolares no físicos del propagador acústico 2D y confina la energía migrada al dominio físico de las ondas superficiales."
        )
        for idx_c, conc in enumerate(concs, 1):
            add_body(f"**{idx_c}.** {conc}", space_after=4)

        # =========================================================================
        # REFERENCIAS
        # =========================================================================
        add_section("Referencias")
        refs = [
            "Aki, K. (1957). Space and time spectra of stationary stochastic waves, with special reference to microtremors. *Bulletin of the Earthquake Research Institute, University of Tokyo*, 35, 415–456.",
            "ANDA — Gerencia de Estudios de Recursos Hídricos (2024). *Litología de pozos de plantas de bombeo en Acajutla, Sonsonate, San Antonio del Monte, Izalco y Nahuizalco* (Informes técnicos solicitud UES). Administración Nacional de Acueductos y Alcantarillados, El Salvador.",
            "Backus, G. E. (1962). Long-wave elastic anisotropy produced by horizontal layering. *Journal of Geophysical Research*, 67(11), 4427–4440. https://doi.org/10.1029/JZ067i011p04427",
            "Bensen, G. D., Ritzwoller, M. H., Barmin, M. P., Levshin, A. L., Lin, F., Moschetti, M. P., Shapiro, N. M., & Yang, Y. (2007). Processing seismic ambient noise data to obtain reliable broad-band surface wave dispersion measurements. *Geophysical Journal International*, 169(3), 1239–1260.",
            "Bosse, R. H., Lorenz, W., Merino, A., et al. (1978). *Mapa Geológico de la República de El Salvador, escala 1:100,000*. Misión Geológica Alemana, Hannover.",
            "Buchen, P. W., & Ben-Hador, R. (1996). Free-mode surface-wave computations. *Geophysical Journal International*, 124(3), 869–887.",
            "Cerjan, C., Kosloff, D., Kosloff, R., & Reshef, M. (1985). A nonreflecting boundary condition for discrete acoustic and elastic wave equations. *Geophysics*, 50(4), 705–708.",
            "Díaz, J. (1974). *Perfil geológico del Pozo Acajutla N.º 5* (Archivo Técnico, junio de 1974). Departamento de Hidrogeología, ANDA, El Salvador.",
            "Dunkin, J. W. (1965). Computation of modal solutions in layered, elastic media at high frequencies. *Bulletin of the Seismological Society of America*, 55(2), 335–358.",
            "Franco Medina, J. I. (2013). *Análisis litológico del Pozo Colonia La Magdalena, ciudad de Acajutla, Sonsonate*. Administración Nacional de Acueductos y Alcantarillados (ANDA), El Salvador.",
            "Hernández, W. (2019). *Informe análisis geológico del sondeo con recuperación de núcleo de perforación de Acajutla*. Ministerio de Medio Ambiente y Recursos Naturales (MARN), El Salvador.",
            "Kitamura, S. (2016). Tephrochronological data for correlation of distal air-fall tephra from Ilopango Caldera in the central highlands of El Salvador. *Bull. Fac. Soc. Work Hirosaki Gakuin Univ.*, 17, 21–34.",
            "Levander, A. R. (1988). Fourth-order finite-difference P-SV seismograms. *Geophysics*, 53(11), 1425–1436.",
            "Li, H.-P., Li, J.-L., Gu, N., Gao, J., & Zhang, H.-J. (2020). Ambient noise surface wave reverse time migration for fault imaging. *Journal of Geophysical Research: Solid Earth*, 125(12), e2020JB020381. https://doi.org/10.1029/2020JB020381",
            "Machuca Gómez, W. E. (s.f.). *Descripción litológica y registro eléctrico del pozo exploratorio y de producción en Caserío El Caulote, Cantón Metalío, Acajutla*. Perforaciones Vivas S.A. de C.V., El Salvador.",
            "Mondet, M. (2019). *Estudio sísmico Down Hole — Informe Final Pozo N.º 1 Centro Escolar Santa Águeda, Acajutla* (Cód. 1914e). Studio di Geología e Geofísica Centroamérica (SGG-CA S.A. de C.V.).",
            "Pullinger, C. (1998). *Evolution of the Santa Ana volcanic complex, El Salvador*. M.S. Thesis, Michigan Technological University, 151 pp.",
            "Rose, W. I., Conway, F. M., Pullinger, C. R., Deino, A., & McIntosh, W. C. (1999). An improved age framework for late Quaternary silicic eruptions in northern Central America. *Bulletin of Volcanology*, 61(1), 106–120.",
            "Siebert, L., Kimberly, P., & Pullinger, C. (2004). The voluminous Acajutla debris avalanche from Santa Ana volcano, western El Salvador. *Geological Society of America Special Paper 375*, 5–23.",
            "Viktorov, I. A. (1967). *Rayleigh and Lamb Waves: Physical Theory and Applications*. Plenum Press, New York.",
            "Wapenaar, K., Draganov, D., Snieder, R., Campman, X., & Verdel, A. (2010). Tutorial on seismic interferometry: Part 1 — Basic principles and applications. *Geophysics*, 75(5), 75A195–75A209.",
            "Zhan, Z. (2020). Distributed acoustic sensing turns fiber-optic cables into sensitive seismic antennas. *Seismological Research Letters*, 91(1), 1–15. https://doi.org/10.1785/0220190112",
        ]
        for ref in refs:
            p_r = doc.add_paragraph()
            p_r.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p_r.paragraph_format.left_indent = Inches(0.28)
            p_r.paragraph_format.first_line_indent = Inches(-0.28)
            p_r.paragraph_format.space_after = Pt(3.5)
            p_r.paragraph_format.line_spacing = 1.08
            _add_rich_runs(p_r, ref, font_name=FONT_BODY, size_pt=9.2, color=CHARCOAL)

        # =========================================================================
        # APÉNDICE A: ESPECTROS F-K INDIVIDUALES
        # =========================================================================
        doc.add_page_break()
        add_section("Apéndice A. Control espectral F-K individual por archivo")
        n_batches = math.ceil(max(n_files, 1) / 3)
        fig_range = "Figura A.1" if n_batches == 1 else f"Figuras A.1–A.{n_batches}"
        add_body(
            "Para documentar la estabilidad temporal del registro sísmico y la consistencia direccional entre los "
            f"{n_files} archivos continuos HDF5 ({total_dur_min:.1f} min totales) antes del apilado interferométrico, se adjuntan los paneles F-K individuales ({fig_range}) "
            "junto con sus métricas espectrales integradas (Tabla A.1)."
        )
        for b in range(1, n_batches + 1):
            b_name = f"6_fk_batch{b}.png"
            if os.path.exists(os.path.join(output_dir, b_name)):
                start_f = (b - 1) * 3 + 1
                end_f = min(n_files, b * 3)
                add_figure(
                    b_name,
                    f"Figura A.{b}",
                    f"Espectros de potencia F-K individuales de banda ancha (hasta 25 Hz) para los archivos {start_f} a {end_f}.",
                    width_in=6.25,
                )

        if fk_rows:
            ta_rows = [
                (
                    str(r.get("file", ""))[-28:],
                    f"{100.0 * float(r.get('frac_in_velocity_window', 0.0)):.1f}%",
                    f"{100.0 * float(r.get('frac_slow_below_vmin', 0.0)):.1f}%",
                    f"{float(r.get('pos_k_over_neg_k', 0.0)):.2f}",
                    f"{float(r.get('peak_over_rms', 0.0)):.1f}",
                )
                for r in fk_rows
            ]
            add_booktabs_table(
                "Tabla A.1",
                f"Métricas espectrales F-K en banda {fmin:g}–{fmax:g} Hz y relación pico/RMS por archivo HDF5.",
                ("Archivo (sufijo)", "% Ventana v_{app}", "% Modo lento", "Razón +k / -k", "Pico / RMS"),
                ta_rows,
                (2.45, 1.05, 1.00, 1.05, 1.05),
                right_align_cols=(1, 2, 3, 4),
                font_size_pt=8.2,
            )

    doc.save(docx_path)
    print(f"Generated publication-grade manuscript: {docx_path}")
    return docx_path
