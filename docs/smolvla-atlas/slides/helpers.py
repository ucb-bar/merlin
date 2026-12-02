"""Model-mapping slides v2 for the 11/13 team deck (built on the team template's blank slide)."""

import copy
import sys

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

NAVY = RGBColor(0x00, 0x26, 0x76)
GOLD = RGBColor(0xFD, 0xB5, 0x15)
LBLUE = RGBColor(0x9F, 0xD1, 0xFF)
MBLUE = RGBColor(0x3B, 0x7D, 0xD8)
ORANGE = RGBColor(0xFC, 0x93, 0x13)
GRAY = RGBColor(0x59, 0x59, 0x59)
MGRAY = RGBColor(0xA6, 0xA6, 0xA6)
LGRAY = RGBColor(0xE4, 0xE4, 0xE4)
TINT = RGBColor(0xF2, 0xF5, 0xFB)
WARM = RGBColor(0xFF, 0xF3, 0xD6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLACK = RGBColor(0x1A, 0x1A, 0x1A)
RED = RGBColor(0xC0, 0x39, 0x2B)
FONT = "Inter"

src, dst, nslides = sys.argv[1], sys.argv[2], int(sys.argv[3])
prs = Presentation(src)
slides = list(prs.slides)
NEW = iter(slides[6 : 6 + nslides])

L = Inches(0.5)
TOP = Inches(1.3)
CW = Inches(9.0)


def I(v):
    return Inches(v)


def setup(title):
    s = next(NEW)
    t = s.shapes.title
    t.text_frame.paragraphs[0].runs[0].text = title
    for sh in list(s.shapes):
        if sh.is_placeholder and sh != t:
            sh._element.getparent().remove(sh._element)
    return s


def fmt(run, size, color=BLACK, bold=False, italic=False):
    f = run.font
    f.name = FONT
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = color


def tx(s, x, y, w, h, paras, size=11, color=BLACK, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT, name=None, margin=0.04):
    tb = s.shapes.add_textbox(I(x), I(y), I(w), I(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = I(margin)
    tf.margin_top = tf.margin_bottom = I(0.02)
    tf.vertical_anchor = anchor
    first = True
    for p in paras:
        if isinstance(p, str):
            p = {"runs": [(p, {})]}
        elif isinstance(p, list):
            p = {"runs": p}
        para = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        para.alignment = p.get("align", align)
        if p.get("space") is not None:
            para.space_after = Pt(p["space"])
        if p.get("bullet"):
            pPr = para._p.get_or_add_pPr()
            pPr.set("marL", str(Emu(I(0.16))))
            pPr.set("indent", str(-Emu(I(0.14))))
            pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
        for t, o in p["runs"]:
            r = para.add_run()
            r.text = t
            fmt(r, o.get("size", size), o.get("color", color), o.get("bold", False), o.get("italic", False))
    return tb


def box(
    s,
    x,
    y,
    w,
    h,
    lines=(),
    fill=TINT,
    color=NAVY,
    size=10,
    line=None,
    shape=MSO_SHAPE.ROUNDED_RECTANGLE,
    name=None,
    align=PP_ALIGN.CENTER,
    anchor=MSO_ANCHOR.MIDDLE,
    bold_first=True,
    radius=0.08,
):
    b = s.shapes.add_shape(shape, I(x), I(y), I(w), I(h))
    if name:
        b.name = name
    if fill is None:
        b.fill.background()
    else:
        b.fill.solid()
        b.fill.fore_color.rgb = fill
    if line is None:
        b.line.fill.background()
    else:
        b.line.color.rgb = line
        b.line.width = Pt(1)
    b.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        b.adjustments[0] = radius
    tf = b.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = I(0.05)
    tf.margin_top = tf.margin_bottom = I(0.02)
    tf.vertical_anchor = anchor
    for k, ln in enumerate(lines):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = align
        if isinstance(ln, tuple):
            t, o = ln
        else:
            t, o = ln, {}
        r = p.add_run()
        r.text = t
        fmt(r, o.get("size", size), o.get("color", color), o.get("bold", bold_first and k == 0), o.get("italic", False))
    return b


def arrow(s, x1, y1, x2, y2, color=GRAY, width=1.25, name=None, dash=False):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, I(x1), I(y1), I(x2), I(y2))
    if name:
        c.name = name
    c.line.color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    if dash:
        ln.append(ln.makeelement(qn("a:prstDash"), {"val": "dash"}))
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return c


def table(s, x, y, w, rows, colw, size=9.5, rowh=0.3, name=None, first_bold=True, hl=(), align_right=()):
    nr, nc = len(rows), len(rows[0])
    gf = s.shapes.add_table(nr, nc, I(x), I(y), I(w), I(rowh * nr))
    if name:
        gf.name = name
    tbl = gf.table
    tbl._tbl.tblPr.set("bandRow", "0")
    for j, cw in enumerate(colw):
        tbl.columns[j].width = I(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = I(rowh)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = I(0.05)
            c.margin_top = c.margin_bottom = I(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if i == 0 else (WARM if i in hl else (WHITE if i % 2 else TINT))
            p = c.text_frame.paragraphs[0]
            c.text_frame.word_wrap = True
            if j in align_right and i > 0:
                p.alignment = PP_ALIGN.RIGHT
            r = p.add_run()
            r.text = str(val)
            if i == 0:
                fmt(r, size, WHITE, bold=True)
            else:
                fmt(r, size, NAVY if (j == 0 and first_bold) else BLACK, bold=(j == 0 and first_bold))
    return gf


def chart(
    s,
    kind,
    x,
    y,
    w,
    h,
    cats,
    series,
    colors,
    title=None,
    legend=True,
    numfmt="0.0",
    labels=True,
    size=9,
    name=None,
    maxv=None,
    minv=None,
    gap=60,
    label_pos=XL_LABEL_POSITION.OUTSIDE_END,
    overlap=None,
    reverse=False,
    axis_title=None,
    log=False,
):
    cd = CategoryChartData()
    cd.categories = cats
    for n, v in series:
        cd.add_series(n, v)
    gf = s.shapes.add_chart(kind, I(x), I(y), I(w), I(h), cd)
    if name:
        gf.name = name
    ch = gf.chart
    ch.font.name = FONT
    ch.font.size = Pt(size)
    ch.font.color.rgb = GRAY
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(size)
        ch.legend.font.name = FONT
    if title:
        ch.has_title = True
        ch.chart_title.text_frame.text = title
        r = ch.chart_title.text_frame.paragraphs[0].runs[0]
        r.font.size = Pt(size + 1)
        r.font.bold = True
        r.font.color.rgb = NAVY
        r.font.name = FONT
    else:
        ch.has_title = False
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = LGRAY
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size)
    va.tick_labels.font.color.rgb = GRAY
    if maxv is not None:
        va.maximum_scale = maxv
    if minv is not None:
        va.minimum_scale = minv
    if axis_title:
        va.has_title = True
        va.axis_title.text_frame.text = axis_title
        rr = va.axis_title.text_frame.paragraphs[0].runs[0]
        rr.font.size = Pt(size)
        rr.font.bold = False
        rr.font.color.rgb = GRAY
        rr.font.name = FONT
    if log:
        scaling = va._element.find(qn("c:scaling"))
        lb = scaling.makeelement(qn("c:logBase"), {"val": "10"})
        scaling.insert(0, lb)
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(size)
    ca.tick_labels.font.color.rgb = GRAY
    ca.format.line.color.rgb = LGRAY
    ca.has_major_gridlines = False
    if reverse:
        ca.reverse_order = True
    pl = ch.plots[0]
    if hasattr(pl, "gap_width"):
        pl.gap_width = gap
    if overlap is not None:
        pl.overlap = overlap
    if labels:
        pl.has_data_labels = True
        pl.data_labels.number_format = numfmt
        pl.data_labels.number_format_is_linked = False
        if label_pos is not None:
            pl.data_labels.position = label_pos
        pl.data_labels.font.size = Pt(size - 0.5)
        pl.data_labels.font.name = FONT
        pl.data_labels.font.color.rgb = BLACK
    for ser, col in zip(pl.series, colors):
        if kind in (XL_CHART_TYPE.LINE_MARKERS, XL_CHART_TYPE.LINE):
            ser.format.line.color.rgb = col
            ser.format.line.width = Pt(2.25)
            ser.smooth = False
            ser.marker.format.fill.solid()
            ser.marker.format.fill.fore_color.rgb = col
            ser.marker.format.line.color.rgb = col
        else:
            ser.format.fill.solid()
            ser.format.fill.fore_color.rgb = col
    return ch


def note(s, y, lead, body, h=0.5, x=0.5, w=9.0, size=10):
    return tx(
        s, x, y, w, h, [[(lead, {"bold": True, "color": NAVY, "size": size}), (body, {"size": size, "color": GRAY})]]
    )
