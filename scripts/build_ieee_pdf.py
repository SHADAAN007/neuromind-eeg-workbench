"""Compile paper/neuromind_ieee_paper.tex into a clean double-column IEEE Transactions PDF.

Uses brace-balanced parsing (zero broken nested braces), strict [1]-[31] IEEE citation
numbering, crisp HTML/CSS booktabs tables, formal numbered equations (1)-(7),
all 8 high-resolution figures, and Chrome --no-pdf-header-footer.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"
TEX_PATH = PAPER_DIR / "neuromind_ieee_paper_humanized.tex"
HTML_PATH = PAPER_DIR / "neuromind_ieee_paper_humanized.html"
PDF_PATH = PAPER_DIR / "NeuroMindNet_v2_IEEE_Paper_Humanized.pdf"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]


def extract_braced(s: str, open_idx: int) -> tuple[str, int]:
    """Given s[open_idx] == '{', return (inner_text, index_after_closing_brace)."""
    assert s[open_idx] == "{", f"Expected '{{' at {open_idx}, got {s[open_idx:open_idx+10]}"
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
    raise ValueError(f"Unclosed brace starting at {open_idx}")


def replace_cmd_1arg(s: str, cmd: str, fn) -> str:
    """Replace every occurrence of \\cmd{...} respecting nested braces."""
    needle = "\\" + cmd + "{"
    out = []
    pos = 0
    while True:
        idx = s.find(needle, pos)
        if idx == -1:
            out.append(s[pos:])
            break
        out.append(s[pos:idx])
        inner, end = extract_braced(s, idx + len(needle) - 1)
        out.append(fn(inner))
        pos = end
    return "".join(out)


def math_to_html(expr: str) -> str:
    expr = expr.strip()
    # Accent macros before stripping braces
    expr = replace_cmd_1arg(expr, "bar", lambda x: f"{math_to_html(x)}&#772;")
    expr = replace_cmd_1arg(expr, "tilde", lambda x: f"{math_to_html(x)}&#771;")
    expr = replace_cmd_1arg(expr, "hat", lambda x: f"{math_to_html(x)}&#770;")
    expr = replace_cmd_1arg(expr, "mathbf", lambda x: f"<b>{x}</b>")
    expr = replace_cmd_1arg(expr, "mathbb", lambda x: "&#8477;" if x == "R" else x)
    expr = replace_cmd_1arg(expr, "mathcal", lambda x: f"<i>{x}</i>")
    expr = replace_cmd_1arg(expr, "operatorname", lambda x: f'<span class="rm">{x}</span>')
    expr = replace_cmd_1arg(expr, "text", lambda x: f'<span class="rm">{x}</span>')
    expr = replace_cmd_1arg(expr, "mathrm", lambda x: f'<span class="rm">{x}</span>')
    # Fractions
    while "\\frac{" in expr:
        idx = expr.find("\\frac{")
        num, mid = extract_braced(expr, idx + 5)
        den, end = extract_braced(expr, mid)
        expr = expr[:idx] + f"({num})/({den})" + expr[end:]

    sym = [
        (r"\times", "&times;"), (r"\pm", "&plusmn;"), (r"\approx", "&asymp;"),
        (r"\rightarrow", "&rarr;"), (r"\leftrightarrow", "&harr;"),
        (r"\geq", "&ge;"), (r"\ge", "&ge;"), (r"\leq", "&le;"), (r"\le", "&le;"),
        (r"\in", "&isin;"), (r"\sim", "&sim;"), (r"\Delta", "&Delta;"),
        (r"\delta", "&delta;"), (r"\theta", "&theta;"), (r"\alpha", "&alpha;"),
        (r"\beta", "&beta;"), (r"\gamma", "&gamma;"), (r"\lambda", "&lambda;"),
        (r"\epsilon", "&epsilon;"), (r"\eta", "&eta;"), (r"\mu", "&mu;"),
        (r"\sigma", "&sigma;"), (r"\tau", "&tau;"), (r"\top", "&#8868;"),
        (r"\|", "&#8741;"), (r"\{", "{"), (r"\}", "}"), (r"\%", "%"),
        (r"{,}", ","), (r"\,", " "), (r"\;", " "), (r"\!", ""), (r"\quad", "&ensp;"),
        (r"\exp", '<span class="rm">exp</span>'), (r"\log", '<span class="rm">log</span>'),
        (r"\max", '<span class="rm">max</span>'),
    ]
    for a, b in sym:
        expr = expr.replace(a, b)

    # Protect escaped characters / entities before converting ^{}, _{}
    expr = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", expr)
    expr = re.sub(r"\^([a-zA-Z0-9\*\-\+])", r"<sup>\1</sup>", expr)
    expr = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", expr)
    expr = re.sub(r"_(&[a-zA-Z0-9#]+;)", r"<sub>\1</sub>", expr)
    expr = re.sub(r"_([a-zA-Z0-9]+)", r"<sub>\1</sub>", expr)
    expr = expr.replace("{", "").replace("}", "")
    expr = expr.replace("-", "&minus;")
    return f'<span class="math">{expr}</span>'


def latex_inline(s: str, cite_map: dict[str, int], label_map: dict[str, str]) -> str:
    # Expand citations
    def repl_cite(m):
        nums = sorted(cite_map[k.strip()] for k in m.group(1).split(",") if k.strip() in cite_map)
        parts = []
        i = 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                j += 1
            if j - i >= 2:
                parts.append(f"[{nums[i]}]&ndash;[{nums[j]}]")
            elif j - i == 1:
                parts.append(f"[{nums[i]}], [{nums[j]}]")
            else:
                parts.append(f"[{nums[i]}]")
            i = j + 1
        return ", ".join(parts)

    s = re.sub(r"\\cite\{([^}]+)\}", repl_cite, s)
    s = re.sub(r"\\ref\{([^}]+)\}", lambda m: label_map.get(m.group(1), "?"), s)
    s = re.sub(r"\\eqref\{([^}]+)\}", lambda m: f"({label_map.get(m.group(1), '?')})", s)

    # Convert inline math segments $...$ using placeholders so text formatting ignores them
    math_slots: list[str] = []

    def stash_math(m):
        math_slots.append(math_to_html(m.group(1)))
        return f"\x00M{len(math_slots)-1}\x00"

    s = re.sub(r"\$([^$]+)\$", stash_math, s)

    # Escaped literals & punctuation
    s = s.replace(r"\&", "&amp;").replace(r"\%", "%").replace(r"\_", "_")
    s = s.replace(r"\#", "#").replace(r"\$", "$")
    s = s.replace(r"\cdot", "&middot;")
    s = s.replace("``", "&ldquo;").replace("''", "&rdquo;")
    s = s.replace("---", "&mdash;").replace("--", "&ndash;")
    s = s.replace("~", "&nbsp;").replace(r"\ ", " ")
    s = s.replace(r'\"{O}', "&Ouml;").replace(r"\'{a}", "&aacute;")

    # Brace-aware text styling commands (recursive!)
    s = replace_cmd_1arg(s, "textbf", lambda x: f"<strong>{x}</strong>")
    s = replace_cmd_1arg(s, "emph", lambda x: f"<em>{x}</em>")
    s = replace_cmd_1arg(s, "texttt", lambda x: f"<code>{x}</code>")
    # Repeat once in case of nested \textbf{\texttt{...}}
    s = replace_cmd_1arg(s, "textbf", lambda x: f"<strong>{x}</strong>")
    s = replace_cmd_1arg(s, "emph", lambda x: f"<em>{x}</em>")
    s = replace_cmd_1arg(s, "texttt", lambda x: f"<code>{x}</code>")

    # Restore math placeholders
    for idx, val in enumerate(math_slots):
        s = s.replace(f"\x00M{idx}\x00", val)
    return s


def render_tabular(tab_block: str, cite_map: dict[str, int], label_map: dict[str, str]) -> str:
    start = tab_block.find(r"\begin{tabular}")
    if start == -1:
        return ""
    col_brace = start + len(r"\begin{tabular}")
    _, after_colspec = extract_braced(tab_block, col_brace)
    end = tab_block.find(r"\end{tabular}", after_colspec)
    body = tab_block[after_colspec:end]

    lines = [ln.strip() for ln in body.split(r"\\")]
    header_rows, data_rows = [], []
    in_header = True
    # Track remaining rowspan counts per logical column so empty shadowed LaTeX cells are skipped
    active_rowspan: dict[int, int] = {}

    for ln in lines:
        if not ln:
            continue
        has_top = r"\toprule" in ln
        has_mid = r"\midrule" in ln
        ln = re.sub(r"\\(toprule|bottomrule|midrule)", "", ln)
        ln = re.sub(r"\\cmidrule(?:\([^)]*\))?\{[^}]*\}", "", ln).strip()
        if not ln:
            if has_mid:
                in_header = False
                active_rowspan.clear()
            continue
        if has_mid and not has_top and header_rows:
            in_header = False
            active_rowspan.clear()

        cells = [c.strip() for c in re.split(r"(?<!\\)&", ln)]
        rendered = []
        col_cursor = 0
        for c in cells:
            # Skip empty placeholder cells already covered by a previous row's rowspan
            if active_rowspan.get(col_cursor, 0) > 0 and c == "":
                active_rowspan[col_cursor] -= 1
                col_cursor += 1
                continue
            attrs = []
            span_c = 1
            span_r = 1
            if c.startswith(r"\multicolumn{"):
                ncols, mid = extract_braced(c, len(r"\multicolumn"))
                _, mid2 = extract_braced(c, mid)
                inner, _ = extract_braced(c, mid2)
                span_c = int(ncols)
                attrs.append(f'colspan="{ncols}"')
                c = inner
            if c.startswith(r"\multirow{"):
                nrows, mid = extract_braced(c, len(r"\multirow"))
                _, mid2 = extract_braced(c, mid)
                inner, _ = extract_braced(c, mid2)
                span_r = int(nrows)
                attrs.append(f'rowspan="{nrows}"')
                c = inner
            if span_r > 1:
                for cc in range(col_cursor, col_cursor + span_c):
                    active_rowspan[cc] = span_r - 1
            tag = "th" if in_header else "td"
            attr_str = (" " + " ".join(attrs)) if attrs else ""
            rendered.append(f"<{tag}{attr_str}>{latex_inline(c, cite_map, label_map)}</{tag}>")
            col_cursor += span_c
        cls = ' class="total-row"' if (not in_header and "Total" in ln) else ""
        row_html = f"<tr{cls}>" + "".join(rendered) + "</tr>"
        (header_rows if in_header else data_rows).append(row_html)

    return "<table><thead>" + "".join(header_rows) + "</thead><tbody>" + "".join(data_rows) + "</tbody></table>"


def build(tex_path: Path = TEX_PATH, html_path: Path = HTML_PATH, pdf_path: Path = PDF_PATH) -> None:
    tex = tex_path.read_text(encoding="utf-8")

    # Title
    t_idx = tex.find(r"\title{") + len(r"\title")
    title, _ = extract_braced(tex, t_idx)
    title = title.replace("--", "&ndash;")

    # Abstract & Keywords
    abstract_raw = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1).strip()
    keywords_raw = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", tex, re.S).group(1).strip()

    # Bibliography — strictly filter non-empty parts BEFORE enumerate(..., 1)
    bib_sec = re.search(r"\\begin\{thebibliography\}\{[^}]*\}(.*?)\\end\{thebibliography\}", tex, re.S).group(1)
    raw_parts = [p.strip() for p in re.split(r"(?=\\bibitem\{)", bib_sec.strip()) if p.strip()]
    bib_items = []
    cite_map: dict[str, int] = {}
    for idx, part in enumerate(raw_parts, 1):
        m = re.match(r"\\bibitem\{([^}]+)\}\s*(.*)", part, re.S)
        assert m, f"Bad bibitem: {part[:60]}"
        cite_map[m.group(1)] = idx
        bib_items.append((idx, m.group(2).strip()))

    # Body between \maketitle and \begin{thebibliography}
    body_raw = tex.split(r"\maketitle", 1)[1].split(r"\begin{thebibliography}", 1)[0]
    body_raw = re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", "", body_raw, flags=re.S)
    body_raw = re.sub(r"\\begin\{IEEEkeywords\}.*?\\end\{IEEEkeywords\}", "", body_raw, flags=re.S)

    # Labels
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

    # Formal equations (1)-(7)
    eq_html_map = {
        "eq:spd_cov": '<div class="eq-row"><span class="eq-math"><b>S</b><sub><i>b</i></sub> = <span class="frac"><span class="num"><b>Z</b>&#771;<sub><i>b</i></sub><b>Z</b>&#771;<sub><i>b</i></sub><sup>&#8868;</sup></span><span class="den">tr(<b>Z</b>&#771;<sub><i>b</i></sub><b>Z</b>&#771;<sub><i>b</i></sub><sup>&#8868;</sup>) + &epsilon;</span></span> + &eta;<b>I</b><sub>32</sub>, &ensp; &epsilon;=10<sup>&minus;5</sup>, &eta;=10<sup>&minus;3</sup></span><span class="eq-num">(1)</span></div>',
        "eq:bimap": '<div class="eq-row"><span class="eq-math"><b>P</b><sub><i>b</i></sub> = <b>W</b><sub><i>b</i></sub><b>S</b><sub><i>b</i></sub><b>W</b><sub><i>b</i></sub><sup>&#8868;</sup> &isin; &#8477;<sup>12&times;12</sup></span><span class="eq-num">(2)</span></div>',
        "eq:gate": '<div class="eq-row"><span class="eq-math"><b>w</b> = [<i>w<sub>t</sub></i>, <i>w<sub>c</sub></i>, <i>w<sub>s</sub></i>] = softmax(<i>g</i>(<b>u</b>)) &isin; &Delta;<sup>2</sup></span><span class="eq-num">(3)</span></div>',
        "eq:fusion": '<div class="eq-row"><span class="eq-math"><b>z</b> = LN(<i>w<sub>t</sub></i><b>z</b><sub><i>t</i></sub> + <i>w<sub>c</sub></i><b>z</b><sub><i>c</i></sub> + <i>w<sub>s</sub></i><b>z</b><sub><i>s</i></sub> + 0.5&thinsp;<i>r</i>(<b>u</b>)) &isin; &#8477;<sup>64</sup></span><span class="eq-num">(4)</span></div>',
        "eq:grl": '<div class="eq-row"><span class="eq-math">&lambda;(<i>p</i>) = 0.20<big>(</big><span class="frac"><span class="num">2</span><span class="den">1 + exp(&minus;8<i>p</i>)</span></span> &minus; 1<big>)</big>, &ensp; <i>p</i> = <span class="frac"><span class="num">epoch</span><span class="den"><i>E</i> &minus; 1</span></span></span><span class="eq-num">(5)</span></div>',
        "eq:loss": '<div class="eq-row"><span class="eq-math"><i>L</i> = <i>L</i><sub>CE</sub><sup>w</sup>(<b>y</b>&#770;, <i>y</i>) + 0.18(<i>L<sub>t</sub></i> + <i>L<sub>c</sub></i> + <i>L<sub>s</sub></i>) + 0.15&thinsp;<i>L</i><sub>CE</sub>(<i>D</i><sub>subj</sub>(<i>R</i><sub>&lambda;</sub>[<b>z</b><sub><i>t</i></sub>&#8741;<b>z</b><sub><i>c</i></sub>]), <i>s</i>)</span><span class="eq-num">(6)</span></div>',
        "eq:ea": '<div class="eq-row"><span class="eq-math"><b>X</b>&prime;<sub><i>i</i></sub> = <b>R</b>&#772;<sub><i>s</i></sub><sup>&minus;1/2</sup><b>X</b><sub><i>i</i></sub>, &ensp; <b>R</b>&#772;<sub><i>s</i></sub> = <span class="frac"><span class="num">1</span><span class="den"><i>N<sub>s</sub></i></span></span>&sum;<sub><i>j</i>&isin;<i>I<sub>s</sub></i></sub><span class="frac"><span class="num"><b>X</b>&#771;<sub><i>j</i></sub><b>X</b>&#771;<sub><i>j</i></sub><sup>&#8868;</sup></span><span class="den"><i>L<sub>t</sub></i></span></span> + 10<sup>&minus;3</sup>&tau;&#772;<sub><i>s</i></sub><b>I</b><sub>32</sub></span><span class="eq-num">(7)</span></div>',
    }

    def convert_text_chunk(chunk: str) -> str:
        chunk = chunk.strip()
        if not chunk:
            return ""
        chunk = re.sub(r"\\IEEEPARstart\{([^}]+)\}\{([^}]+)\}", r'<span class="dropcap">\1</span>\2', chunk)
        parts = re.split(r"(\\begin\{(?:itemize|enumerate)\}.*?\\end\{(?:itemize|enumerate)\})", chunk, flags=re.S)
        res = []
        for p in parts:
            p = p.strip()
            if not p:
                continue
            if p.startswith(r"\begin{itemize}") or p.startswith(r"\begin{enumerate}"):
                tag = "ol" if "enumerate" in p[:20] else "ul"
                inner = re.sub(r"^\\begin\{(?:itemize|enumerate)\}|\\end\{(?:itemize|enumerate)\}$", "", p).strip()
                items = [it.strip() for it in re.split(r"\\item\s+", inner) if it.strip()]
                lis = "".join(f"<li>{latex_inline(it, cite_map, label_map)}</li>" for it in items)
                res.append(f"<{tag}>{lis}</{tag}>")
            else:
                for para in re.split(r"\n\s*\n", p):
                    para = " ".join(ln.strip() for ln in para.splitlines() if ln.strip() and not ln.strip().startswith("%"))
                    if para:
                        res.append(f"<p>{latex_inline(para, cite_map, label_map)}</p>")
        return "\n".join(res)

    # Brace-balanced sequential scanner for sections, subsections, subsubsections, figures, tables, equations
    token_re = re.compile(
        r"\\section\*?\{|\\subsection\{|\\subsubsection\{|\\begin\{(?:figure\*?|table\*?|equation)\}"
    )
    out_blocks: list[str] = []
    sec_c = sub_c = subsub_c = fig_idx = tab_idx = 0
    pos = 0
    while True:
        m = token_re.search(body_raw, pos)
        if not m:
            out_blocks.append(convert_text_chunk(body_raw[pos:]))
            break
        out_blocks.append(convert_text_chunk(body_raw[pos : m.start()]))
        tok = m.group(0)
        if tok == r"\section*{":
            h, pos = extract_braced(body_raw, m.end() - 1)
            out_blocks.append(f'<h2 class="sec-unnum">{latex_inline(h, cite_map, label_map)}</h2>')
        elif tok == r"\section{":
            sec_c += 1; sub_c = subsub_c = 0
            h, pos = extract_braced(body_raw, m.end() - 1)
            out_blocks.append(f'<h2 class="sec">{ROMAN[sec_c-1]}. {latex_inline(h, cite_map, label_map)}</h2>')
        elif tok == r"\subsection{":
            sub_c += 1; subsub_c = 0
            h, pos = extract_braced(body_raw, m.end() - 1)
            letter = chr(ord("A") + sub_c - 1)
            out_blocks.append(f'<h3 class="subsec">{letter}. {latex_inline(h, cite_map, label_map)}</h3>')
        elif tok == r"\subsubsection{":
            subsub_c += 1
            h, pos = extract_braced(body_raw, m.end() - 1)
            out_blocks.append(f'<h4 class="subsubsec">{subsub_c}) {latex_inline(h, cite_map, label_map)}</h4>')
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
                img_abs = (PAPER_DIR / img_m.group(1).replace(".pdf", ".png")).as_uri()
                cls = "fig-wide" if env == "figure*" else "fig-col"
                out_blocks.append(f'<figure class="{cls}"><img src="{img_abs}" alt="Fig. {fig_idx}" /><figcaption><strong>Fig. {fig_idx}.</strong> {latex_inline(cap_raw, cite_map, label_map)}</figcaption></figure>')
            elif env.startswith("table"):
                tab_idx += 1
                cap_idx = block.find(r"\caption{") + len(r"\caption")
                cap_raw, _ = extract_braced(block, cap_idx)
                tab_html = render_tabular(block, cite_map, label_map)
                note_m = re.search(r"\\begin\{flushleft\}\s*\\tiny\s*(.*?)\\end\{flushleft\}", block, re.S)
                note_html = f'<div class="tab-note">{latex_inline(note_m.group(1).strip(), cite_map, label_map)}</div>' if note_m else ""
                cls = "tab-wide" if env == "table*" else "tab-col"
                out_blocks.append(f'<div class="{cls}"><div class="tab-cap">TABLE {ROMAN[tab_idx-1]}<br/><span>{latex_inline(cap_raw, cite_map, label_map)}</span></div>{tab_html}{note_html}</div>')
            elif env == "equation":
                lbl_m = re.search(r"\\label\{([^}]+)\}", block)
                out_blocks.append(eq_html_map.get(lbl_m.group(1) if lbl_m else "", ""))

    # Remove empty blocks and hoist any full-width float immediately after one or more bare headings
    # ahead of those headings so Chromium multi-column never orphans headings before column-span: all.
    out_blocks = [b for b in out_blocks if b]
    def _is_heading(b: str) -> bool:
        return b.startswith('<h2 class="sec') or b.startswith('<h3 class="subsec"')
    def _is_wide(b: str) -> bool:
        return b.startswith('<figure class="fig-wide">') or b.startswith('<div class="tab-wide">')
    i = 0
    while i < len(out_blocks):
        if _is_wide(out_blocks[i]):
            j = i
            while j > 0 and _is_heading(out_blocks[j - 1]):
                j -= 1
            if j < i:
                blk = out_blocks.pop(i)
                out_blocks.insert(j, blk)
        i += 1

    ref_html = []
    for idx, rtext in bib_items:
        rtext = re.sub(r"doi:\s*([0-9\.a-zA-Z/_\-]+)", r'doi: <span class="doi">\1</span>', rtext)
        ref_html.append(f'<div class="ref-item"><span class="ref-num">[{idx}]</span><span class="ref-body">{latex_inline(rtext, cite_map, label_map)}</span></div>')

    abs_html = latex_inline(abstract_raw, cite_map, label_map)
    kw_html = latex_inline(keywords_raw, cite_map, label_map)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>NeuroMindNet-v2 — IEEE Transactions Manuscript</title>
<style>
  @page {{
    size: letter;
    margin: 0.54in 0.50in 0.54in 0.50in;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
    font-size: 8.2pt;
    line-height: 1.15;
    color: #111;
    margin: 0;
    background: #fff;
    text-align: justify;
    hyphens: auto;
  }}
  .running-head {{
    font-size: 6.6pt;
    color: #444;
    display: flex;
    justify-content: space-between;
    border-bottom: 0.5pt solid #888;
    padding-bottom: 2pt;
    margin-bottom: 8pt;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .title-block {{
    text-align: center;
    margin-bottom: 8pt;
    padding: 0 14pt;
  }}
  h1.paper-title {{
    font-size: 16.5pt;
    font-weight: 400;
    line-height: 1.14;
    margin: 0 0 6pt 0;
    color: #000;
  }}
  .author {{ font-size: 10.2pt; margin: 0 0 3pt 0; color: #111; }}
  .affil {{ font-size: 7.1pt; color: #333; font-style: italic; margin: 0 0 6pt 0; line-height: 1.22; }}
  .ieee-columns {{
    column-count: 2;
    column-gap: 0.21in;
    column-fill: balance;
  }}
  .abstract-box {{ margin: 0 0 7pt 0; font-size: 7.7pt; line-height: 1.15; }}
  .abstract-box p {{ margin: 0 0 3.5pt 0; text-indent: 0; }}
  h2.sec, h2.sec-unnum {{
    font-size: 8.6pt;
    font-weight: 700;
    text-align: center;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    margin: 7.5pt 0 3pt 0;
    break-after: avoid;
    font-variant: small-caps;
  }}
  h3.subsec {{
    font-size: 8.2pt;
    font-weight: 400;
    font-style: italic;
    margin: 5.5pt 0 2pt 0;
    break-after: avoid;
  }}
  h4.subsubsec {{
    font-size: 7.9pt;
    font-weight: 700;
    font-style: italic;
    margin: 4pt 0 1pt 0;
    break-after: avoid;
  }}
  p {{ margin: 0 0 3pt 0; text-indent: 1em; }}
  .dropcap {{
    float: left;
    font-size: 24pt;
    line-height: 0.80;
    padding-right: 2.5pt;
    padding-top: 1.5pt;
    font-weight: 400;
  }}
  ul, ol {{ margin: 2pt 0 3.5pt 0; padding-left: 13pt; font-size: 7.9pt; }}
  li {{ margin-bottom: 1.6pt; }}
  code {{ font-family: "Courier New", Consolas, monospace; font-size: 7.1pt; }}
  .math {{ font-style: italic; }}
  .math b {{ font-style: normal; font-weight: 700; }}
  .math .rm {{ font-style: normal; }}
  .eq-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 3.8pt 0;
    font-size: 7.7pt;
    break-inside: avoid;
  }}
  .eq-math {{ flex: 1; text-align: center; }}
  .eq-num {{ min-width: 17pt; text-align: right; font-size: 7.7pt; }}
  .frac {{
    display: inline-flex;
    flex-direction: column;
    vertical-align: middle;
    text-align: center;
    font-size: 0.88em;
    line-height: 1.02;
    padding: 0 1pt;
  }}
  .frac .num {{ border-bottom: 0.5pt solid #111; padding: 0 2pt; }}
  .frac .den {{ padding: 0 2pt; }}
  .fig-wide, .tab-wide {{
    column-span: all;
    margin: 5.5pt 0 6.5pt 0;
    break-inside: avoid;
  }}
  .fig-col, .tab-col {{
    margin: 5pt 0 6pt 0;
    break-inside: avoid;
  }}
  figure img {{ width: 100%; height: auto; display: block; margin: 0 auto; }}
  figcaption {{ font-size: 7.0pt; line-height: 1.15; margin-top: 2.5pt; color: #111; text-align: justify; }}
  .tab-cap {{
    text-align: center;
    font-size: 7.0pt;
    line-height: 1.13;
    margin-bottom: 2.5pt;
    text-transform: uppercase;
    letter-spacing: 0.02em;
  }}
  .tab-cap span {{ font-variant: small-caps; text-transform: none; font-size: 7.1pt; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    border-top: 1.05pt solid #111;
    border-bottom: 1.05pt solid #111;
    font-size: 6.35pt;
    line-height: 1.16;
    text-align: center;
  }}
  .tab-col table {{ font-size: 6.2pt; }}
  thead th {{ border-bottom: 0.65pt solid #111; padding: 2.1pt 2pt; font-weight: 700; background: #fafafa; }}
  tbody td {{ padding: 1.65pt 2pt; border-bottom: 0.25pt solid #e5e7eb; }}
  tbody td:first-child, thead th:first-child {{ text-align: left; }}
  tbody tr.total-row td {{ border-top: 0.65pt solid #111; font-weight: 700; background: #f8fafc; }}
  .tab-note {{ font-size: 6.0pt; line-height: 1.14; color: #333; margin-top: 2pt; text-align: left; }}
  .refs-section {{ margin-top: 4pt; font-size: 6.55pt; line-height: 1.14; }}
  .ref-item {{ display: flex; gap: 3.5pt; margin-bottom: 1.8pt; text-align: justify; break-inside: avoid; }}
  .ref-num {{ min-width: 15pt; text-align: left; flex-shrink: 0; }}
  .ref-body {{ flex: 1; }}
  .doi {{ word-break: break-all; }}
</style>
</head>
<body>
  <div class="running-head">
    <span>IEEE Transactions on Neural Systems and Rehabilitation Engineering &mdash; Preprint Draft</span>
    <span>December 2026</span>
  </div>
  <div class="title-block">
    <h1 class="paper-title">{title}</h1>
    <div class="author">Anonymous Author</div>
    <div class="affil">Anonymized preprint draft (author name, affiliation, and contact details omitted). Public OpenNeuro datasets (ds003969, ds003816, ds001787) carry original IRB approval and informed consent under the Declaration of Helsinki.</div>
  </div>
  <div class="ieee-columns">
    <div class="abstract-box">
      <p><strong><em>Abstract</em>&mdash;{abs_html}</strong></p>
      <p><strong><em>Index Terms</em>&mdash;{kw_html}</strong></p>
    </div>
    {"".join(out_blocks)}
    <h2 class="sec-unnum">References</h2>
    <div class="refs-section">{"".join(ref_html)}</div>
  </div>
</body>
</html>
"""
    html_path.write_text(doc, encoding="utf-8")

    # Sanity audit: ensure ZERO raw LaTeX tokens leaked into HTML text
    leaks = re.findall(r"\\(?:mathbf|mathbb|mathcal|text|bar|tilde|multirow|multicolumn|sim|beta|delta|theta|alpha|gamma|lambda|toprule|midrule|bottomrule|cite|ref|eqref)", doc)
    print(f"References indexed: [1]..[{len(bib_items)}] | Equations: {eq_c} | Figures: {fig_c} | Tables: {tab_c} | LaTeX leaks: {len(leaks)}")
    if leaks:
        print("  LEAKS FOUND:", set(leaks))

    browser = CHROME if CHROME.exists() else EDGE
    cmd = [
        str(browser), "--headless=new", "--disable-gpu", "--no-sandbox",
        "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", html_path.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if not pdf_path.exists():
        raise RuntimeError(res.stderr)
    print(f"Compiled {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tex", type=Path, default=TEX_PATH)
    p.add_argument("--html", type=Path, default=HTML_PATH)
    p.add_argument("--pdf", type=Path, default=PDF_PATH)
    a = p.parse_args()
    build(a.tex, a.html, a.pdf)
