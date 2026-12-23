"""Build a clean, single-column, fully editable Microsoft Word (.docx) version
of paper/neuromind_ieee_paper_humanized.tex in normal paragraph format.

Includes:
  - Single-column US Letter layout (0.85 in margins, 6.8 in content width)
  - Real Word Heading styles (Navigation Pane ready)
  - Native Word bold, italic, inline monospace, subscripts, and superscripts
  - Formatted numbered equations (1)-(7)
  - Native editable Word tables (TABLE I - TABLE VIII) with merged headers
  - All 8 high-resolution PNG figures embedded inline with editable captions
  - Hanging-indent References [1]-[31] with strict first-appearance ordering
  - Anonymized document metadata (Anonymous Author, zero PII)
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"
DEFAULT_TEX = PAPER_DIR / "neuromind_ieee_paper_humanized.tex"
DEFAULT_DOCX = PAPER_DIR / "NeuroMindNet_v2_IEEE_Paper_Humanized.docx"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]


def extract_braced(s: str, open_idx: int) -> tuple[str, int]:
    assert s[open_idx] == "{", f"Expected '{{' at {open_idx}"
    depth = 0
    i = open_idx
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s) and s[i + 1] in "{}":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[open_idx + 1 : i], i + 1
        i += 1
    raise ValueError(f"Unclosed brace at {open_idx}")


def set_cell_shading(cell, hex_color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=45, bottom=45, left=65, right=65) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_booktabs(table, border_color="222222", inner_color="DDDDDD") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="10" w:space="0" w:color="{border_color}"/>'
        f'<w:bottom w:val="single" w:sz="10" w:space="0" w:color="{border_color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{inner_color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def set_table_borderless(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="none"/><w:bottom w:val="none"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/>'
        f'<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def set_row_bottom_border(row, sz=8, color="222222") -> None:
    for cell in row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'</w:tcBorders>'
        )
        tcPr.append(tcBorders)


def set_row_header_flags(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))


def set_row_cant_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def set_col_widths(table, widths_in: list[float]) -> None:
    table.autofit = False
    tblPr = table._tbl.tblPr
    tblLayout = parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>')
    tblPr.append(tblLayout)
    tblW = parse_xml(f'<w:tblW {nsdecls("w")} w:w="{int(sum(widths_in)*1440)}" w:type="dxa"/>')
    tblPr.append(tblW)
    tblGrid = table._tbl.tblGrid
    if tblGrid is not None:
        for child in list(tblGrid):
            tblGrid.remove(child)
        for w in widths_in:
            gc = OxmlElement("w:gridCol")
            gc.set(qn("w:w"), str(int(w * 1440)))
            tblGrid.append(gc)
    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            if idx < len(widths_in):
                cell.width = Inches(widths_in[idx])


def clean_plain_symbols(s: str) -> str:
    s = s.replace("---", "\u2014").replace("--", "\u2013")
    s = s.replace("``", "\u201c").replace("''", "\u201d")
    s = s.replace(r"\"{O}", "\u00d6").replace(r"\"{o}", "\u00f6").replace(r"\'{a}", "\u00e1")
    s = s.replace(r"\%", "%").replace(r"\&", "&").replace(r"\_", "_").replace(r"\#", "#")
    s = s.replace(r"{,}", ",").replace(r"\,", " ").replace(r"\;", " ").replace(r"\!", "")
    s = s.replace(r"\ ", " ").replace("~", "\u00a0")
    s = s.replace(r"\|", "\u2225")
    s = s.replace(r"\times", "\u00d7").replace(r"\pm", "\u00b1").replace(r"\approx", "\u2248")
    s = s.replace(r"\rightarrow", "\u2192").replace(r"\leftrightarrow", "\u2194")
    s = s.replace(r"\geq", "\u2265").replace(r"\ge", "\u2265")
    s = s.replace(r"\leq", "\u2264").replace(r"\le", "\u2264")
    s = s.replace(r"\in", "\u2208").replace(r"\sim", "~")
    s = s.replace(r"\Delta", "\u0394").replace(r"\delta", "\u03b4").replace(r"\theta", "\u03b8")
    s = s.replace(r"\alpha", "\u03b1").replace(r"\beta", "\u03b2").replace(r"\gamma", "\u03b3")
    s = s.replace(r"\lambda", "\u03bb").replace(r"\epsilon", "\u03b5").replace(r"\eta", "\u03b7")
    s = s.replace(r"\mu", "\u03bc").replace(r"\sigma", "\u03c3").replace(r"\tau", "\u03c4")
    s = s.replace(r"\top", "\u22a4").replace(r"\exp", "exp").replace(r"\log", "log")
    s = s.replace(r"\max", "max").replace(r"\operatorname{diag}", "diag").replace(r"\operatorname{sign}", "sign")
    s = s.replace(r"\operatorname{tr}", "tr").replace(r"\operatorname{softmax}", "softmax")
    s = s.replace(r"\operatorname{LN}", "LN").replace(r"\operatorname{Beta}", "Beta")
    s = s.replace(r"\operatorname{SmoothL1}", "SmoothL1").replace(r"\operatorname{Pool}", "Pool")
    s = s.replace(r"\mathbb{R}", "\u211d")
    s = s.replace(r"\mathcal{L}", "L").replace(r"\mathcal{R}", "R").replace(r"\mathcal{I}", "I")
    s = s.replace(r"\{", "{").replace(r"\}", "}")
    s = s.replace(r"\left", "").replace(r"\right", "")
    return s


def expand_refs_and_cites(s: str, cite_map: dict[str, int], label_map: dict[str, str]) -> str:
    def repl_cite(m):
        nums = sorted(cite_map[k.strip()] for k in m.group(1).split(",") if k.strip() in cite_map)
        parts = []
        i = 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                j += 1
            if j - i >= 2:
                parts.append(f"[{nums[i]}]\u2013[{nums[j]}]")
            elif j - i == 1:
                parts.append(f"[{nums[i]}], [{nums[j]}]")
            else:
                parts.append(f"[{nums[i]}]")
            i = j + 1
        return ", ".join(parts)

    s = re.sub(r"\\cite\{([^}]+)\}", repl_cite, s)
    s = re.sub(r"\\eqref\{([^}]+)\}", lambda m: f"({label_map.get(m.group(1), '?')})", s)
    s = re.sub(r"\\ref\{([^}]+)\}", lambda m: label_map.get(m.group(1), "?"), s)
    return s


def emit_run(p, text: str, font_name="Times New Roman", size_pt=10.5, bold=False, italic=False,
             sub=False, sup=False, color=None) -> None:
    if not text:
        return
    r = p.add_run(text)
    r.font.name = font_name
    r.font.size = Pt(size_pt)
    r.bold = bold
    r.italic = italic
    if sub:
        r.font.subscript = True
    if sup:
        r.font.superscript = True
    if color is not None:
        r.font.color.rgb = color


def emit_math(p, expr: str, size_pt=10.5, bold=False) -> None:
    """Emit inline LaTeX math into a Word paragraph with real sub/superscripts and Unicode symbols."""
    expr = expr.strip()
    # Accent macros -> combining marks
    for cmd, comb in ((r"\bar", "\u0304"), (r"\tilde", "\u0303"), (r"\hat", "\u0302")):
        while cmd + "{" in expr:
            idx = expr.find(cmd + "{")
            inner, end = extract_braced(expr, idx + len(cmd))
            # Handle nested \mathbf{Z} -> bold Z + combining mark
            m_b = re.fullmatch(r"\\mathbf\{([^}]+)\}", inner.strip())
            if m_b:
                expr = expr[:idx] + m_b.group(1) + comb + expr[end:]
            else:
                expr = expr[:idx] + inner + comb + expr[end:]

    # Flatten formatting commands inside math while marking bold via sentinel
    def emit_math_chunk(s: str, is_italic: bool = True, is_bold: bool = bold, sub: bool = False, sup: bool = False):
        i = 0
        n = len(s)
        while i < n:
            # Handle \mathbf{...}, \text{...}, \mathrm{...}, \operatorname{...}
            m = re.match(r"\\(mathbf|text|mathrm|operatorname|mathcal|mathbb)\{", s[i:])
            if m:
                cmd = m.group(1)
                inner, end = extract_braced(s, i + len(m.group(0)) - 1)
                if cmd == "mathbf":
                    emit_math_chunk(inner, is_italic=False, is_bold=True, sub=sub, sup=sup)
                elif cmd in ("text", "mathrm", "operatorname"):
                    emit_math_chunk(clean_plain_symbols(inner), is_italic=False, is_bold=is_bold, sub=sub, sup=sup)
                elif cmd == "mathcal":
                    emit_math_chunk(inner, is_italic=True, is_bold=is_bold, sub=sub, sup=sup)
                elif cmd == "mathbb":
                    emit_run(p, "\u211d" if inner == "R" else inner, size_pt=size_pt, bold=is_bold, italic=False, sub=sub, sup=sup)
                i = end
                continue
            # Superscript / Subscript
            if s[i] in ("^", "_") and i + 1 < n:
                kind = s[i]
                if s[i + 1] == "{":
                    inner, end = extract_braced(s, i + 1)
                    emit_math_chunk(inner, is_italic=is_italic, is_bold=is_bold,
                                    sub=(kind == "_" or sub), sup=(kind == "^" or sup))
                    i = end
                    continue
                else:
                    # Single token or command
                    m_tok = re.match(r"(\\[a-zA-Z]+|[A-Za-z0-9\*\-\+])", s[i + 1:])
                    if m_tok:
                        tok = m_tok.group(1)
                        emit_math_chunk(tok, is_italic=is_italic, is_bold=is_bold,
                                        sub=(kind == "_" or sub), sup=(kind == "^" or sup))
                        i += 1 + len(tok)
                        continue
            # Escaped symbol
            m_sym = re.match(r"\\[a-zA-Z]+", s[i:])
            if m_sym:
                raw = m_sym.group(0)
                conv = clean_plain_symbols(raw)
                emit_run(p, conv, size_pt=size_pt, bold=is_bold,
                         italic=(is_italic and conv.isalpha() and len(conv) == 1), sub=sub, sup=sup)
                i += len(raw)
                continue
            if s[i] in ("{", "}", "\\", "^", "_"):
                if s[i] == "\\":
                    if i + 1 < n:
                        emit_run(p, clean_plain_symbols(s[i : i + 2]), size_pt=size_pt, bold=is_bold, italic=False, sub=sub, sup=sup)
                        i += 2
                        continue
                elif s[i] in ("^", "_"):
                    emit_run(p, s[i], size_pt=size_pt, bold=is_bold, italic=False, sub=sub, sup=sup)
                i += 1
                continue
            # Plain run until next special char
            j = i
            while j < n and s[j] not in ("\\", "^", "_", "{", "}"):
                j += 1
            if j == i:
                i += 1
                continue
            chunk = s[i:j].replace("-", "\u2212") if (sub or sup) else s[i:j]
            # Render digits/operators upright, lone letters italic
            for seg in re.findall(r"[A-Za-z]+|[^A-Za-z]+", chunk):
                it = is_italic and seg.isalpha() and seg not in ("log", "exp", "max", "min", "tr", "diag", "sign", "softmax", "LN", "Beta", "SmoothL", "Pool", "lr", "pp", "Hz", "ms", "KB", "MB", "SD")
                emit_run(p, seg, size_pt=size_pt, bold=is_bold, italic=it, sub=sub, sup=sup)
            i = j

    expr = expr.replace(r"\%", "%").replace(r"\{", "{").replace(r"\}", "}").replace(r"\|", "\u2225")
    expr = expr.replace(r"{,}", ",").replace(r"\,", " ").replace(r"\;", " ").replace(r"\!", "")
    expr = expr.replace(r"\quad", "   ").replace(r"\left", "").replace(r"\right", "")
    emit_math_chunk(expr)


def emit_inline(p, text: str, cite_map: dict[str, int], label_map: dict[str, str],
                size_pt=10.5, bold=False, italic=False) -> None:
    """Recursively emit mixed LaTeX text ($...$, \\textbf, \\emph, \\texttt, etc.) into a Word paragraph."""
    text = expand_refs_and_cites(text, cite_map, label_map)
    # Remove literal \protect or stray spaces before citations already handled
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        # Inline math $...$
        if ch == "$":
            j = text.find("$", i + 1)
            if j != -1:
                emit_math(p, text[i + 1 : j], size_pt=size_pt, bold=bold)
                i = j + 1
                continue
        # Formatting commands
        m = re.match(r"\\(textbf|emph|textit|texttt|text|mathrm)\{", text[i:])
        if m:
            cmd = m.group(1)
            inner, end = extract_braced(text, i + len(m.group(0)) - 1)
            if cmd == "textbf":
                emit_inline(p, inner, cite_map, label_map, size_pt=size_pt, bold=True, italic=italic)
            elif cmd in ("emph", "textit"):
                emit_inline(p, inner, cite_map, label_map, size_pt=size_pt, bold=bold, italic=True)
            elif cmd == "texttt":
                mono = clean_plain_symbols(inner)
                emit_run(p, mono, font_name="Consolas", size_pt=max(size_pt - 1.0, 6.5), bold=bold, italic=italic)
            else:
                emit_inline(p, inner, cite_map, label_map, size_pt=size_pt, bold=bold, italic=italic)
            i = end
            continue
        # Plain chunk until next $ or \cmd{
        j = i + 1
        while j < n:
            if text[j] == "$":
                break
            if text[j] == "\\" and re.match(r"\\(?:textbf|emph|textit|texttt|text|mathrm)\{", text[j:]):
                break
            j += 1
        chunk = clean_plain_symbols(text[i:j])
        emit_run(p, chunk, size_pt=size_pt, bold=bold, italic=italic)
        i = j


def parse_tabular_rows(block: str) -> list[tuple[bool, list[str]]]:
    """Return list of (is_header, cells) from a LaTeX tabular environment."""
    m = re.search(r"\\begin\{tabular\}", block)
    if not m:
        return []
    brace_i = block.find("{", m.end())
    _, after_pos = extract_braced(block, brace_i)
    # Skip optional [t] etc. already past; next brace is column spec
    if block[after_pos : after_pos + 1] == "{":
        _, after_pos = extract_braced(block, after_pos)
    end_i = block.find(r"\end{tabular}", after_pos)
    inner = block[after_pos:end_i]
    raw_rows = re.split(r"\\\\", inner)
    rows: list[tuple[bool, list[str]]] = []
    in_header = True
    for rr in raw_rows:
        has_mid = r"\midrule" in rr
        rr_clean = re.sub(r"\\(?:toprule|midrule|bottomrule|hline|cmidrule(?:\([^)]*\))?\{[^}]*\})", "", rr).strip()
        if not rr_clean:
            if has_mid and rows:
                in_header = False
            continue
        if has_mid and rows:
            in_header = False
        # Split on unescaped &
        cells = [c.strip() for c in re.split(r"(?<!\\)&", rr_clean)]
        rows.append((in_header, cells))
    return rows


def add_latex_table(doc: Document, tab_idx: int, cap_raw: str, block: str,
                    cite_map: dict[str, int], label_map: dict[str, str]) -> None:
    # Caption above table (IEEE style)
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_before = Pt(10)
    cp.paragraph_format.space_after = Pt(3)
    cp.paragraph_format.keep_with_next = True
    emit_run(cp, f"TABLE {ROMAN[tab_idx - 1]}\n", size_pt=9.5, bold=True)
    emit_inline(cp, cap_raw, cite_map, label_map, size_pt=9.0, bold=False)

    raw_rows = parse_tabular_rows(block)
    if not raw_rows:
        return

    # Compute true grid column count considering \multicolumn
    def row_col_count(cells: list[str]) -> int:
        total = 0
        for c in cells:
            mc = re.match(r"\\multicolumn\{(\d+)\}", c)
            total += int(mc.group(1)) if mc else 1
        return total

    ncols = max(row_col_count(cs) for _, cs in raw_rows)
    tbl = doc.add_table(rows=len(raw_rows), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_booktabs(tbl)

    # Size fonts & column widths cleanly to 6.8 in total printable width
    if ncols >= 12:
        fsize = 6.8
        pad_lr = 30
        widths = [1.04] + [(6.8 - 1.04) / (ncols - 1)] * (ncols - 1)
    elif ncols >= 10:
        fsize = 7.2
        pad_lr = 35
        widths = [1.05] + [(6.8 - 1.05) / (ncols - 1)] * (ncols - 1)
    elif ncols == 8:
        fsize = 7.4
        pad_lr = 40
        widths = [0.85, 0.42] + [(6.8 - 1.27) / 6] * 6
    elif ncols == 7:
        fsize = 8.2
        pad_lr = 50
        widths = [1.15] + [(6.8 - 1.15) / 6] * 6
    elif ncols == 6:
        fsize = 8.5
        pad_lr = 55
        widths = [1.55] + [(6.8 - 1.55) / 5] * 5
    else:
        fsize = 8.5
        pad_lr = 60
        widths = [2.65, 1.05, 1.95, 1.15] if ncols == 4 else [6.8 / ncols] * ncols

    active_vmerge: dict[int, tuple[int, int]] = {}  # col -> (remaining_rows, start_row)
    last_hdr_row = -1

    for r_idx, (is_hdr, cells) in enumerate(raw_rows):
        row = tbl.rows[r_idx]
        if is_hdr:
            last_hdr_row = r_idx
            set_row_header_flags(row)
        else:
            set_row_cant_split(row)

        col_ptr = 0
        c_idx = 0
        while col_ptr < ncols:
            if col_ptr in active_vmerge:
                rem, _ = active_vmerge[col_ptr]
                if rem > 0:
                    # Vertically merge with cell above
                    tbl.cell(r_idx - 1, col_ptr).merge(tbl.cell(r_idx, col_ptr))
                    active_vmerge[col_ptr] = (rem - 1, active_vmerge[col_ptr][1])
                    if active_vmerge[col_ptr][0] == 0:
                        del active_vmerge[col_ptr]
                    # Consume empty placeholder cell from LaTeX row if present
                    if c_idx < len(cells) and cells[c_idx].strip() == "":
                        c_idx += 1
                    col_ptr += 1
                    continue

            if c_idx >= len(cells):
                col_ptr += 1
                continue
            raw_c = cells[c_idx].strip()
            c_idx += 1

            colspan = 1
            rowspan = 1
            content = raw_c

            mc = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$", content, re.S)
            if mc:
                colspan = int(mc.group(1))
                content = mc.group(2).strip()
            mr = re.match(r"\\multirow\{(\d+)\}\{[^}]*\}\{(.*)\}$", content, re.S)
            if mr:
                rowspan = int(mr.group(1))
                content = mr.group(2).strip()

            cell = tbl.cell(r_idx, col_ptr)
            if colspan > 1:
                cell = cell.merge(tbl.cell(r_idx, col_ptr + colspan - 1))
            if rowspan > 1:
                active_vmerge[col_ptr] = (rowspan - 1, r_idx)

            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=42, bottom=42, left=pad_lr, right=pad_lr)
            if is_hdr:
                set_cell_shading(cell, "F1F4F8")
            elif "Total" in content and col_ptr == 0:
                set_cell_shading(cell, "F8FAFC")

            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (col_ptr == 0 and not (is_hdr and colspan > 1)) else WD_ALIGN_PARAGRAPH.CENTER
            emit_inline(p, content, cite_map, label_map, size_pt=fsize, bold=is_hdr)
            col_ptr += colspan

    if last_hdr_row >= 0:
        set_row_bottom_border(tbl.rows[last_hdr_row], sz=7, color="222222")

    set_col_widths(tbl, widths)

    # Optional flushleft footnote
    note_m = re.search(r"\\begin\{flushleft\}\s*\\tiny\s*(.*?)\\end\{flushleft\}", block, re.S)
    if note_m:
        np_p = doc.add_paragraph()
        np_p.paragraph_format.space_before = Pt(2)
        np_p.paragraph_format.space_after = Pt(8)
        emit_inline(np_p, note_m.group(1).strip(), cite_map, label_map, size_pt=8.0, italic=True)
    else:
        sp = doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(6)


def add_equation(doc: Document, eq_num: str, eq_body: str) -> None:
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borderless(tbl)
    c0, c1 = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
    set_row_cant_split(tbl.rows[0])
    set_cell_margins(c0, top=40, bottom=40, left=40, right=40)
    set_cell_margins(c1, top=40, bottom=40, left=20, right=20)
    c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_after = Pt(2)
    p0.paragraph_format.space_before = Pt(2)
    emit_run(p0, eq_body, size_pt=10.5, italic=True)
    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_after = Pt(0)
    emit_run(p1, f"({eq_num})", size_pt=10.0)
    set_col_widths(tbl, [6.25, 0.55])


def build_docx(tex_path: Path = DEFAULT_TEX, out_path: Path = DEFAULT_DOCX) -> None:
    tex = tex_path.read_text(encoding="utf-8")

    # Title
    t_idx = tex.find(r"\title{") + len(r"\title")
    title, _ = extract_braced(tex, t_idx)
    title_clean = clean_plain_symbols(title)

    # Abstract & Keywords
    abstract_raw = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1).strip()
    keywords_raw = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", tex, re.S).group(1).strip()

    # Bibliography
    bib_sec = re.search(r"\\begin\{thebibliography\}\{[^}]*\}(.*?)\\end\{thebibliography\}", tex, re.S).group(1)
    raw_parts = [p.strip() for p in re.split(r"(?=\\bibitem\{)", bib_sec.strip()) if p.strip()]
    bib_items: list[tuple[int, str]] = []
    cite_map: dict[str, int] = {}
    for idx, part in enumerate(raw_parts, 1):
        m = re.match(r"\\bibitem\{([^}]+)\}\s*(.*)", part, re.S)
        if m:
            cite_map[m.group(1)] = idx
            bib_items.append((idx, m.group(2).strip()))

    # Body between \maketitle and \begin{thebibliography}
    body_raw = tex.split(r"\maketitle", 1)[1].split(r"\begin{thebibliography}", 1)[0]
    body_raw = re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", "", body_raw, flags=re.S)
    body_raw = re.sub(r"\\begin\{IEEEkeywords\}.*?\\end\{IEEEkeywords\}", "", body_raw, flags=re.S)

    # Labels map
    label_map: dict[str, str] = {}
    fig_c = tab_c = eq_c = 0
    for m in re.finditer(r"\\begin\{(figure\*?|table\*?|equation)\}(.*?)\\end\{\1\}", body_raw, re.S):
        env, content = m.group(1), m.group(2)
        lbl_m = re.search(r"\\label\{([^}]+)\}", content)
        if env.startswith("figure"):
            fig_c += 1
            if lbl_m:
                label_map[lbl_m.group(1)] = str(fig_c)
        elif env.startswith("table"):
            tab_c += 1
            if lbl_m:
                label_map[lbl_m.group(1)] = ROMAN[tab_c - 1]
        elif env == "equation":
            eq_c += 1
            if lbl_m:
                label_map[lbl_m.group(1)] = str(eq_c)

    # Create single-column Word document
    doc = Document()
    doc.core_properties.title = title_clean
    doc.core_properties.author = "Anonymous Author"
    doc.core_properties.subject = "Cross-Cohort Mindfulness EEG Assessment"

    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(0.80)
    sec.bottom_margin = Inches(0.80)
    sec.left_margin = Inches(0.85)
    sec.right_margin = Inches(0.85)

    # Base styles
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x11, 0x11, 0x11)
    normal.paragraph_format.line_spacing = 1.18
    normal.paragraph_format.space_after = Pt(6)
    normal.alignment = WD_ALIGN_PARAGRAPH.LEFT

    for hname, sz, sb, sa, it in (
        ("Heading 1", 12.5, 13, 4, False),
        ("Heading 2", 11.0, 9, 3, True),
        ("Heading 3", 10.5, 6, 2, True),
    ):
        st = doc.styles[hname]
        st.font.name = "Times New Roman"
        st.font.size = Pt(sz)
        st.font.bold = (hname != "Heading 2")
        st.font.italic = it
        st.font.color.rgb = RGBColor(0x11, 0x22, 0x3A) if hname == "Heading 1" else RGBColor(0x1F, 0x29, 0x37)
        st.paragraph_format.space_before = Pt(sb)
        st.paragraph_format.space_after = Pt(sa)
        st.paragraph_format.keep_with_next = True

    # Running subtle header text at top of document body
    rh = doc.add_paragraph()
    rh.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rh.paragraph_format.space_after = Pt(6)
    emit_run(rh, "IEEE TRANSACTIONS ON NEURAL SYSTEMS AND REHABILITATION ENGINEERING — ANONYMIZED EDITABLE DRAFT",
             size_pt=8.0, color=RGBColor(0x55, 0x55, 0x55))

    # Title block
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_before = Pt(2)
    tp.paragraph_format.space_after = Pt(6)
    tp.paragraph_format.line_spacing = 1.15
    emit_run(tp, title_clean, size_pt=15.5, bold=True)

    ap = doc.add_paragraph()
    ap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ap.paragraph_format.space_after = Pt(2)
    emit_run(ap, "Anonymous Author", size_pt=11.0)

    afp = doc.add_paragraph()
    afp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    afp.paragraph_format.space_after = Pt(12)
    emit_run(afp, "Anonymized editable manuscript (author name, affiliation, and contact details omitted). "
             "Public OpenNeuro datasets (ds003969, ds003816, ds001787) carry original IRB approval and informed consent "
             "under the Declaration of Helsinki.", size_pt=8.5, italic=True, color=RGBColor(0x44, 0x44, 0x44))

    # Abstract & Index Terms (normal editable paragraphs!)
    abp = doc.add_paragraph()
    abp.paragraph_format.space_after = Pt(6)
    abp.paragraph_format.line_spacing = 1.18
    emit_run(abp, "Abstract\u2014", size_pt=10.5, bold=True, italic=True)
    emit_inline(abp, abstract_raw, cite_map, label_map, size_pt=10.5)

    kwp = doc.add_paragraph()
    kwp.paragraph_format.space_after = Pt(10)
    emit_run(kwp, "Index Terms\u2014", size_pt=10.0, bold=True, italic=True)
    emit_inline(kwp, keywords_raw, cite_map, label_map, size_pt=10.0)

    # Readable Unicode equations (1)-(7)
    eq_map = {
        "eq:spd_cov": "S\u209c\u2090 = (Z\u0303\u2092 Z\u0303\u2092\u1d40) / (tr(Z\u0303\u2092 Z\u0303\u2092\u1d40) + \u03b5) + \u03b7 I\u2083\u2082,    \u03b5 = 10\u207b\u2075,  \u03b7 = 10\u207b\u00b3",
        "eq:spd_cov_clean": "S\u2090 = (Z\u0303\u2090 Z\u0303\u2090\u1d40) / (tr(Z\u0303\u2090 Z\u0303\u2090\u1d40) + \u03b5) + \u03b7 I\u2083\u2082,    \u03b5 = 10\u207b\u2075,  \u03b7 = 10\u207b\u00b3",
    }
    # Use crisp ASCII/Unicode subscripted notation that renders identically in Times New Roman on Windows
    def add_eq_rich(lbl: str, num: str) -> None:
        tbl = doc.add_table(rows=1, cols=2)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borderless(tbl)
        c0, c1 = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
        set_row_cant_split(tbl.rows[0])
        set_cell_margins(c0, top=38, bottom=38, left=30, right=30)
        set_cell_margins(c1, top=38, bottom=38, left=15, right=15)
        c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p0.paragraph_format.space_before = Pt(2)
        p0.paragraph_format.space_after = Pt(2)
        if lbl == "eq:spd_cov":
            emit_math(p0, r"\mathbf{S}_b = (\tilde{\mathbf{Z}}_b \tilde{\mathbf{Z}}_b^\top) / (\operatorname{tr}(\tilde{\mathbf{Z}}_b \tilde{\mathbf{Z}}_b^\top) + \epsilon) + \eta \mathbf{I}_{32}, \quad \epsilon=10^{-5},\ \eta=10^{-3}", size_pt=10.0)
        elif lbl == "eq:bimap":
            emit_math(p0, r"\mathbf{P}_b = \mathbf{W}_b \mathbf{S}_b \mathbf{W}_b^\top \in \mathbb{R}^{12\times 12}", size_pt=10.0)
        elif lbl == "eq:gate":
            emit_math(p0, r"\mathbf{w} = [w_t, w_c, w_s] = \operatorname{softmax}(g(\mathbf{u})) \in \Delta^2", size_pt=10.0)
        elif lbl == "eq:fusion":
            emit_math(p0, r"\mathbf{z} = \operatorname{LN}(w_t \mathbf{z}_t + w_c \mathbf{z}_c + w_s \mathbf{z}_s + 0.5\, r(\mathbf{u})) \in \mathbb{R}^{64}", size_pt=10.0)
        elif lbl == "eq:grl":
            emit_math(p0, r"\lambda(p) = 0.20\,(2 / (1 + \exp(-8p)) - 1), \quad p = \text{epoch}/(E-1) \in [0, 1]", size_pt=10.0)
        elif lbl == "eq:loss":
            emit_math(p0, r"\mathcal{L} = \mathcal{L}_{\text{CE}}^{\text{w}}(\hat{\mathbf{y}}, y) + 0.18(\mathcal{L}_t + \mathcal{L}_c + \mathcal{L}_s) + 0.15\,\mathcal{L}_{\text{CE}}(D_{\text{subj}}(\mathcal{R}_\lambda[\mathbf{z}_t\|\mathbf{z}_c]), s)", size_pt=9.7)
        elif lbl == "eq:ea":
            emit_math(p0, r"\mathbf{X}'_i = \bar{\mathbf{R}}_s^{-1/2}\mathbf{X}_i, \quad \bar{\mathbf{R}}_s = (1/N_s)\,\Sigma_{j\in \mathcal{I}_s}\,(\tilde{\mathbf{X}}_j \tilde{\mathbf{X}}_j^\top / L_t) + 10^{-3}\bar{\tau}_s \mathbf{I}_{32}", size_pt=9.8)
        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p1.paragraph_format.space_after = Pt(0)
        emit_run(p1, f"({num})", size_pt=10.0)
        set_col_widths(tbl, [6.25, 0.55])

    def emit_text_chunk(chunk: str) -> None:
        chunk = chunk.strip()
        if not chunk:
            return
        chunk = re.sub(r"\\IEEEPARstart\{([^}]+)\}\{([^}]+)\}", r"\1\2", chunk)
        parts = re.split(r"(\\begin\{(?:itemize|enumerate)\}.*?\\end\{(?:itemize|enumerate)\})", chunk, flags=re.S)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if part.startswith(r"\begin{itemize}") or part.startswith(r"\begin{enumerate}"):
                is_enum = part.startswith(r"\begin{enumerate}")
                inner = re.sub(r"^\\begin\{(?:itemize|enumerate)\}|\\end\{(?:itemize|enumerate)\}$", "", part).strip()
                items = [it.strip() for it in re.split(r"\\item\s+", inner) if it.strip()]
                for idx, it in enumerate(items, 1):
                    p = doc.add_paragraph()
                    p.paragraph_format.left_indent = Inches(0.32)
                    p.paragraph_format.first_line_indent = Inches(-0.18)
                    p.paragraph_format.space_after = Pt(3.5)
                    p.paragraph_format.line_spacing = 1.15
                    emit_run(p, f"{idx}. " if is_enum else "\u2022  ", size_pt=10.2, bold=is_enum)
                    emit_inline(p, it, cite_map, label_map, size_pt=10.2)
            else:
                for para in re.split(r"\n\s*\n", part):
                    para = " ".join(ln.strip() for ln in para.splitlines() if ln.strip() and not ln.strip().startswith("%"))
                    if para:
                        p = doc.add_paragraph()
                        p.paragraph_format.space_after = Pt(5.5)
                        p.paragraph_format.line_spacing = 1.18
                        emit_inline(p, para, cite_map, label_map, size_pt=10.5)

    # Sequential brace-balanced scanner
    token_re = re.compile(r"\\section\*?\{|\\subsection\{|\\subsubsection\{|\\begin\{(?:figure\*?|table\*?|equation)\}")
    sec_c = sub_c = subsub_c = fig_idx = tab_idx = eq_idx = 0
    pos = 0
    while True:
        m = token_re.search(body_raw, pos)
        if not m:
            emit_text_chunk(body_raw[pos:])
            break
        emit_text_chunk(body_raw[pos : m.start()])
        tok = m.group(0)
        if tok == r"\section*{":
            h, pos = extract_braced(body_raw, m.end() - 1)
            hp = doc.add_paragraph(style="Heading 1")
            emit_inline(hp, h.upper(), cite_map, label_map, size_pt=12.0, bold=True)
        elif tok == r"\section{":
            sec_c += 1
            sub_c = subsub_c = 0
            h, pos = extract_braced(body_raw, m.end() - 1)
            hp = doc.add_paragraph(style="Heading 1")
            emit_inline(hp, f"{ROMAN[sec_c - 1]}. {h.upper()}", cite_map, label_map, size_pt=12.0, bold=True)
        elif tok == r"\subsection{":
            sub_c += 1
            subsub_c = 0
            h, pos = extract_braced(body_raw, m.end() - 1)
            letter = chr(ord("A") + sub_c - 1)
            hp = doc.add_paragraph(style="Heading 2")
            emit_inline(hp, f"{letter}. {h}", cite_map, label_map, size_pt=11.0, italic=True)
        elif tok == r"\subsubsection{":
            subsub_c += 1
            h, pos = extract_braced(body_raw, m.end() - 1)
            hp = doc.add_paragraph(style="Heading 3")
            emit_inline(hp, f"{subsub_c}) {h}", cite_map, label_map, size_pt=10.5, bold=True, italic=True)
        else:
            env = re.match(r"\\begin\{([^}]+)\}", tok).group(1)
            end_tag = f"\\end{{{env}}}"
            end_i = body_raw.find(end_tag, m.end())
            block = body_raw[m.start() : end_i + len(end_tag)]
            pos = end_i + len(end_tag)

            if env.startswith("figure"):
                fig_idx += 1
                img_m = re.search(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", block)
                cap_idx = block.find(r"\caption{") + len(r"\caption")
                cap_raw, _ = extract_braced(block, cap_idx)
                img_path = PAPER_DIR / img_m.group(1).replace(".pdf", ".png")
                ip = doc.add_paragraph()
                ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
                ip.paragraph_format.space_before = Pt(8)
                ip.paragraph_format.space_after = Pt(2)
                ip.paragraph_format.keep_with_next = True
                w_in = 4.6 if ("fig5" in img_path.name or "fig6" in img_path.name) else 6.5
                ip.add_run().add_picture(str(img_path), width=Inches(w_in))

                cp = doc.add_paragraph()
                cp.paragraph_format.space_after = Pt(8)
                cp.paragraph_format.line_spacing = 1.12
                emit_run(cp, f"Fig. {fig_idx}. ", size_pt=9.0, bold=True)
                emit_inline(cp, cap_raw, cite_map, label_map, size_pt=9.0)
            elif env.startswith("table"):
                tab_idx += 1
                cap_idx = block.find(r"\caption{") + len(r"\caption")
                cap_raw, _ = extract_braced(block, cap_idx)
                add_latex_table(doc, tab_idx, cap_raw, block, cite_map, label_map)
            elif env == "equation":
                eq_idx += 1
                lbl_m = re.search(r"\\label\{([^}]+)\}", block)
                add_eq_rich(lbl_m.group(1) if lbl_m else "", str(eq_idx))

    # References
    rp_h = doc.add_paragraph(style="Heading 1")
    emit_run(rp_h, "REFERENCES", size_pt=12.0, bold=True)
    for idx, rtext in bib_items:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.38)
        p.paragraph_format.first_line_indent = Inches(-0.38)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.12
        emit_run(p, f"[{idx}]\t", size_pt=9.2)
        emit_inline(p, rtext, cite_map, label_map, size_pt=9.2)

    doc.save(str(out_path))
    print(f"Saved Word manuscript: {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"Sections: {sec_c} | Equations: {eq_idx} | Figures: {fig_idx} | Tables: {tab_idx} | References: [1]..[{len(bib_items)}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tex", type=Path, default=DEFAULT_TEX)
    parser.add_argument("--out", type=Path, default=DEFAULT_DOCX)
    args = parser.parse_args()
    build_docx(args.tex, args.out)
