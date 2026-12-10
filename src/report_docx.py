"""Build report.docx (IEEE-style two-column layout) from report.md. Local, no GPU; needs pypandoc_binary and python-docx.

  python -m src.report_docx        # writes report.docx next to report.md

Layout: title + author block span the page, the rest is two columns (IEEE A4 conference margins, Times 10 pt).
Tables with long cells and images wider than 2:1 span both columns via continuous section breaks.
"""
import re
from copy import deepcopy

import pypandoc
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor
from docx.table import Table
from docx.text.paragraph import Paragraph

SRC, OUT = "report.md", "report.docx"
FONT, COL_GAP = "Times New Roman", Mm(4.22)
TEXT_W = Mm(210 - 2 * 14.32)
COL_W = (TEXT_W - COL_GAP) // 2
WIDE_TABLES = ("TABEL II.", "TABEL III.")  # IEEE table*: too many columns or long cells for one column


def set_font(style_or_run, size=None, name=FONT):
    """Set an explicit font; pandoc's styles use theme fonts, which win over a plain w:ascii."""
    rpr = style_or_run.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for a in list(fonts.attrib):
        if a.endswith("Theme"):
            del fonts.attrib[a]
    for a in ("ascii", "hAnsi", "cs", "eastAsia"):
        fonts.set(qn(f"w:{a}"), name)
    if size:
        style_or_run.font.size = Pt(size)


def rules(table):
    """IEEE tables: horizontal rules only."""
    borders = OxmlElement("w:tblBorders")
    for edge, sz in (("top", "8"), ("bottom", "8"), ("insideH", "4")):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"), e.set(qn("w:sz"), sz), e.set(qn("w:color"), "000000")
        borders.append(e)
    table._tbl.tblPr.append(borders)


def fit(table, width, cap):
    """Fixed column widths: each column fits its longest word (no mid-number wraps), and the rest of the
    width goes in proportion to the longest data cell (up to `cap` chars). Pandoc's widths and Word's
    autofit both squeeze numbers until they wrap."""
    cols = list(zip(*[[c.text for c in r.cells] for r in table.rows]))
    pad, per_char = 400, 90  # twips: cell margins + slack, one 8 pt character
    minw = [pad + per_char * max(len(w) for s in col for w in s.split() or [""]) for col in cols]
    want = [max(min(len(s), cap) for s in col[1:]) or 1 for col in cols]
    extra = max(0, width / 635 - sum(minw))  # EMU -> twips
    widths = [int(m + extra * n / sum(want)) for m, n in zip(minw, want)]  # EMU -> twips
    tbl = table._tbl
    tblW = tbl.tblPr.find(qn("w:tblW"))
    tblW.set(qn("w:type"), "dxa"), tblW.set(qn("w:w"), str(sum(widths)))
    layout = tbl.tblPr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tbl.tblPr.append(layout)
    layout.set(qn("w:type"), "fixed")
    for gc, w in zip(tbl.tblGrid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(w))
    for row in table.rows:
        row._tr.get_or_add_trPr().insert(0, OxmlElement("w:cantSplit"))  # a row never breaks across columns
        for cell, w in zip(row.cells, widths):
            cell.width = w * 635  # twips -> EMU


def end_section(doc, el, cols):
    """Make `el` the last block of a section with `cols` columns (adds an empty paragraph after a table)."""
    if el.tag != qn("w:p"):
        p = OxmlElement("w:p")
        el.addnext(p)
        el = p
        Paragraph(el, doc._body).paragraph_format.space_after = Pt(0)
    para = Paragraph(el, doc._body)
    if para.alignment != WD_ALIGN_PARAGRAPH.CENTER:  # Word fully justifies a line that ends in a section break
        para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    s = deepcopy(doc.element.body.sectPr)
    s.find(qn("w:cols")).set(qn("w:num"), str(cols))
    el.get_or_add_pPr().append(s)


def main():
    pypandoc.convert_file(SRC, "docx", outputfile=OUT, extra_args=["--resource-path=."])
    doc = Document(OUT)
    body = doc.element.body

    sec = doc.sections[0]  # IEEE A4 conference template margins
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.top_margin, sec.bottom_margin, sec.left_margin, sec.right_margin = Mm(19), Mm(43), Mm(14.32), Mm(14.32)
    cols = body.sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        body.sectPr.append(cols)
    cols.set(qn("w:space"), str(int(COL_GAP.twips)))

    names = {st.name for st in doc.styles}
    for name in ("Normal", "Body Text", "First Paragraph", "Compact", "Block Text"):
        if name in names:
            st = doc.styles[name]
            set_font(st, 10)
            st.paragraph_format.space_before = st.paragraph_format.space_after = Pt(0)
            st.paragraph_format.line_spacing = 1.0
    for name in ("Body Text", "First Paragraph"):
        pf = doc.styles[name].paragraph_format
        pf.alignment, pf.first_line_indent = WD_ALIGN_PARAGRAPH.JUSTIFY, Mm(3.6)
    for name, size in (("Heading 1", 22), ("Heading 2", 10), ("Heading 3", 10)):
        st = doc.styles[name]
        set_font(st, size)
        st.font.bold, st.font.italic, st.font.color.rgb = False, name == "Heading 3", RGBColor(0, 0, 0)
        st.font.small_caps = name == "Heading 2"
        pf = st.paragraph_format
        pf.keep_with_next = True
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER if name != "Heading 3" else WD_ALIGN_PARAGRAPH.LEFT
        pf.space_before, pf.space_after = Pt({"Heading 1": 0, "Heading 2": 8, "Heading 3": 4}[name]), Pt(4)
    if "Verbatim Char" in names:
        set_font(doc.styles["Verbatim Char"], 8.5, "Courier New")

    paras = doc.paragraphs
    in_refs = False
    for i, p in enumerate(paras):
        text, pf = p.text, p.paragraph_format
        if not p.style.name.startswith("Heading"):
            pf.keep_with_next = False  # pandoc chains keep-with-next through tables/figures
        if p.style.name == "Heading 2":
            in_refs = text.strip() == "Referensi"
        small = None
        if i == 1:  # author block under the title
            pf.alignment, pf.first_line_indent, pf.space_after = WD_ALIGN_PARAGRAPH.CENTER, 0, Pt(12)
        elif text.startswith(("Abstrak—", "Kata kunci—")):
            small, pf.first_line_indent, pf.space_after = 9, 0, Pt(6)
        elif text.startswith("TABEL "):
            small, pf.alignment, pf.first_line_indent, pf.keep_with_next = 8, WD_ALIGN_PARAGRAPH.CENTER, 0, True
            pf.space_before, pf.space_after = Pt(6), Pt(3)
            for r in p.runs:
                r.font.small_caps = True
        elif p._p.xpath(".//w:drawing"):  # image + caption after a hard line break
            small, pf.alignment, pf.first_line_indent = 8, WD_ALIGN_PARAGRAPH.CENTER, 0
            pf.space_before, pf.space_after = Pt(6), Pt(6)
        elif text.startswith("* "):  # table footnote
            small, pf.first_line_indent, pf.space_after = 8, 0, Pt(4)
        elif in_refs and re.match(r"\[\d+\]", text):
            small, pf.first_line_indent, pf.left_indent, pf.alignment = 8, -Mm(5), Mm(5), WD_ALIGN_PARAGRAPH.LEFT
        if small:
            for r in p.runs:
                r.font.size = Pt(small)

    for r in doc.element.body.iter(qn("w:r")):  # let long code paths break inside a narrow column
        if r.xpath("./w:rPr/w:rStyle[@w:val='VerbatimChar']"):
            for t in r.findall(qn("w:t")):
                t.text = re.sub(r"([/_.])", "\\1\u200b", t.text)

    wide = []  # (first, last) blocks that span both columns
    for t in doc.tables:
        cap = t._tbl.getprevious()
        is_wide = Paragraph(cap, doc._body).text.startswith(WIDE_TABLES)
        if is_wide:
            wide.append((cap, t._tbl))
        rules(t)
        fit(t, TEXT_W if is_wide else COL_W, 60 if is_wide else 16)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for ri, row in enumerate(t.rows):
            for ci, cell in enumerate(row.cells):
                for p in cell.paragraphs:
                    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.keep_with_next = ri < len(t.rows) - 1  # don't split a table across columns
                    for r in p.runs:
                        r.font.size = Pt(8)
                        if ri == 0:
                            r.font.bold = True

    for img in doc.inline_shapes:  # images wider than 2:1 span both columns
        p = img._inline.xpath("ancestor::w:p")[0]
        w = TEXT_W * 0.85 if img.width / img.height > 2 else COL_W
        img.height, img.width = int(img.height * w / img.width), int(w)
        if img.width / img.height > 2:
            wide.append((p, p))

    end_section(doc, paras[1]._p, 1)  # title block spans the page
    for first, last in wide:
        end_section(doc, first.getprevious(), 2)
        end_section(doc, last, 1)
    end_section(doc, body[-2], 2)  # a trailing continuous break balances the last page's columns
    body.sectPr.find(qn("w:cols")).set(qn("w:num"), "2")
    for s in doc.sections[1:]:
        s.start_type = WD_SECTION.CONTINUOUS

    doc.save(OUT)
    print("wrote", OUT, "-", len(doc.tables), "tables,", len(doc.inline_shapes), "images,", len(doc.sections), "sections")


if __name__ == "__main__":
    main()
