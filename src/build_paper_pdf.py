"""Convert PAPER_MANUSCRIPT.md into an IEEE two-column academic PDF via HTML + headless Chrome."""

from __future__ import annotations

import base64
import re
import subprocess
from pathlib import Path

import mistune


def _embed_local_images(html: str, base_dir: Path) -> str:
    """Inline local vector SVG (preferred over .pdf/.eps/.png for lossless vector PDFs)."""
    def _repl(match: re.Match) -> str:
        src = match.group(1)
        img_path = (base_dir / src).resolve()
        svg_path = img_path.with_suffix(".svg")
        if svg_path.is_file():
            b64 = base64.b64encode(svg_path.read_bytes()).decode("ascii")
            return f'src="data:image/svg+xml;base64,{b64}"'
        if img_path.is_file() and img_path.suffix.lower() == ".png":
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            return f'src="data:image/png;base64,{b64}"'
        return match.group(0)

    return re.sub(r'src="([^"]+\.(?:pdf|eps|svg|png))"', _repl, html, flags=re.I)


def _latex_expr_to_html(expr: str) -> str:
    """Convert a LaTeX math expression body into clean IEEE Times-compatible HTML."""
    s = expr.strip()
    if s == r"r_\nabla":
        return "<i>r</i><sub>&nabla;</sub>"

    # Expand common macros before sub/sup brace parsing
    macros = [
        (r"\left(", "("), (r"\right)", ")"),
        (r"\left[", "["), (r"\right]", "]"),
        (r"\left\{", "{"), (r"\right\}", "}"),
        (r"\big(", "("), (r"\big)", ")"),
        (r"\big\{", "{"), (r"\big\}", "}"),
        (r"\big\|", "&parallel;"), (r"\big\Vert", "&parallel;"),
        (r"\big\langle", "&lang;"), (r"\big\rangle", "&rang;"),
        (r"\|", "&parallel;"), (r"\Vert", "&parallel;"),
        (r"\{", "{"), (r"\}", "}"),
        (r" & ", " &nbsp; "),
        (r"\lfloor", "&lfloor;"), (r"\rfloor", "&rfloor;"),
        (r"\setminus", "&#8726;"), (r"\ominus", "&#8854;"), (r"\oplus", "&#8853;"),
        (r"\cap", "&cap;"), (r"\cup", "&cup;"),
        (r"\triangleq", "&#8796;"), (r"\mathcal{U}", "<i>U</i>"),
        (r"\quad", " &nbsp; "), (r"\,", " "), (r"\!", ""), (r"\\", "; "),
        (r"\times", "&times;"), (r"\cdot", "&middot;"), (r"\odot", "&odot;"),
        (r"\pm", "&plusmn;"), (r"\ge", "&ge;"), (r"\le", "&le;"),
        (r"\ll", "&ll;"), (r"\gg", "&gg;"), (r"\approx", "&approx;"),
        (r"\in", "&isin;"), (r"\to", "&rarr;"), (r"\rightarrow", "&rarr;"), (r"\leftarrow", "&larr;"),
        (r"\infty", "&infin;"), (r"\sum", "&Sigma;"), (r"\mathbb{I}", "I"),
        (r"\mathbb{R}", "&#8477;"), (r"\mathbb{E}", "<b>E</b>"),
        (r"\mathcal{L}", "&#8466;"), (r"\mathcal{R}", "<i>R</i>"), (r"\mathcal{W}", "<i>W</i>"),
        (r"\Delta", "&Delta;"), (r"\Phi", "&Phi;"), (r"\Sigma", "&Sigma;"),
        (r"\alpha", "&alpha;"), (r"\beta", "&beta;"), (r"\gamma", "&gamma;"), (r"\kappa", "&kappa;"),
        (r"\epsilon", "&epsilon;"), (r"\theta", "&theta;"), (r"\lambda", "&lambda;"),
        (r"\mu", "&mu;"), (r"\rho", "&rho;"), (r"\sigma", "&sigma;"),
        (r"\tau", "&tau;"), (r"\psi", "&psi;"),
        (r"\tanh", "##RM##tanh##/RM##"), (r"\log", "##RM##log##/RM##"),
        (r"\max", "##RM##max##/RM##"), (r"\min", "##RM##min##/RM##"),
        (r"\nabla", "&nabla;"), (r"\mapsto", "&#8614;"), (r"\omega", "&omega;"), (r"--", "&ndash;"),
        (r"\int", "&int;"), (r"\zeta", "&zeta;"), (r"\eta", "&eta;"),
        (r"\pi", "&pi;"), (r"\varepsilon", "&epsilon;"), (r"\neq", "&ne;"),
        (r"\mathcal{O}", "<i>O</i>"), (r"\sin", "##RM##sin##/RM##"), (r"\exp", "##RM##exp##/RM##"),
        (r"\circ", "&deg;"), (r"\Big[", "["), (r"\Big]", "]"), (r"\Big(", "("), (r"\Big)", ")"),
        (r"\equiv", "&equiv;"), (r"\implies", "&rArr;"), (r"\propto", "&prop;"),
        (r"\;", " "), (r"^\top", "<sup>T</sup>"), (r"^{\top}", "<sup>T</sup>"), (r"\top", "<sup>T</sup>"),
        (r"\partial", "&part;"), (r"\left\langle", "&lang;"), (r"\right\rangle", "&rang;"),
        (r"\langle", "&lang;"), (r"\rangle", "&rang;"),
        (r"\ln", "##RM##ln##/RM##"), (r"\forall", "&forall;"), (r"\text{Var}", "##RM##Var##/RM##"),
        (r"\begin{bmatrix}", "["), (r"\end{bmatrix}", "]"), (r"\otimes", "&otimes;"),
        (r"\sim", "&sim;"), (r"\Lambda", "&Lambda;"), (r"\checkmark", "&#10003;"),
    ]
    # Sort longest macro first so prefix tokens (\in before \infty, \right before \rightarrow) never collide
    for k, v in sorted(macros, key=lambda kv: -len(kv[0])):
        s = s.replace(k, v)

    s = re.sub(r"\\widetilde\{((?:[^{}]|\{[^{}]*\})+)\}", r"<span style='text-decoration:overline'>\1</span>", s)
    s = re.sub(r"\\tilde\{([^{}]+)\}", r"\1&#771;", s)
    s = re.sub(r"\\bar\{([^{}]+)\}", r'<span class="math-bar">\1</span>', s)
    s = re.sub(r"\\hat\{([^{}]+)\}", r"\1&#770;", s)
    s = re.sub(r"\\boldsymbol\{([^{}]+)\}", r"<b><i>\1</i></b>", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"&radic;(\1)", s)
    s = re.sub(r"\\(?:text|mathrm)\{([^{}]+)\}", r"##RM##\1##/RM##", s)
    s = re.sub(r"\\mathbf\{([^{}]+)\}", r"<b>\1</b>", s)
    s = s.replace("\\%", "%")

    # Convert \frac{num}{den} with balanced brace matching
    while r"\frac{" in s:
        idx = s.find(r"\frac{")
        def _extract_group(txt: str, pos: int) -> tuple[str, int] | None:
            if pos >= len(txt) or txt[pos] != "{":
                return None
            depth = 0
            for j in range(pos, len(txt)):
                if txt[j] == "{":
                    depth += 1
                elif txt[j] == "}":
                    depth -= 1
                    if depth == 0:
                        return txt[pos + 1 : j], j + 1
            return None
        g1 = _extract_group(s, idx + 5)
        if g1 is None:
            break
        num, nxt = g1
        g2 = _extract_group(s, nxt)
        if g2 is None:
            break
        den, end_idx = g2
        s = s[:idx] + f'<span class="frac"><span>{num}</span><span>{den}</span></span>' + s[end_idx:]

    # Convert ^{...} / ^x and _{...} / _x (iterative for nested cases & HTML entities)
    for _ in range(4):
        s = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", s)
        s = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", s)
        s = re.sub(r"\^(&[a-zA-Z0-9#]+;|[A-Za-z0-9])", r"<sup>\1</sup>", s)
        s = re.sub(r"_(&[a-zA-Z0-9#]+;|[A-Za-z0-9])", r"<sub>\1</sub>", s)

    # Italicize standalone single-letter math variables outside tags, entities, and ##RM## spans
    chunks = re.split(r"(<[^>]+>|&[A-Za-z0-9#]+;|##RM##.*?##/RM##)", s)
    s = "".join(
        c if (c.startswith("<") or c.startswith("&") or c.startswith("##RM##"))
        else re.sub(r"\b([A-Za-z])\b", r"<i>\1</i>", c)
        for c in chunks
    )

    s = s.replace("##RM##", '<span style="font-style:normal;">').replace("##/RM##", "</span>")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"(\d)\s*&times;\s*(\d)", r"\1&times;\2", s)
    # Keep Greek symbols and multiplication signs in crisp serif encoding so PDF extractors do not remap glyphs
    s = s.replace("&Delta;", '<span style="font-family:\'Times New Roman\',serif;font-style:normal;">&#916;</span>')
    s = s.replace("&kappa;", '<span style="font-family:\'Times New Roman\',serif;font-style:normal;">&#954;</span>')
    s = s.replace("&times;", '<span style="font-family:\'Times New Roman\',serif;font-style:normal;">&#215;</span>')
    return s


def _format_academic_math(md_text: str) -> str:
    """Replace LaTeX display ($$...$$) and inline ($...$) math with crisp IEEE HTML math."""
    eq_counter = [0]

    def _repl_display(m: re.Match) -> str:
        eq_counter[0] += 1
        html_math = _latex_expr_to_html(m.group(1))
        return f'\n\n<div class="eq-row"><span class="eq-math">{html_math}</span><span class="eq-num">({eq_counter[0]})</span></div>\n\n'

    def _repl_inline(m: re.Match) -> str:
        return f'<span class="math-inline">{_latex_expr_to_html(m.group(1))}</span>'

    out = re.sub(r"\$\$(.*?)\$\$", _repl_display, md_text, flags=re.S)
    out = re.sub(r"\$([^$\n]+)\$", _repl_inline, out)
    leftover = re.findall(r"\$[^$\n]+\$", out)
    if leftover:
        raise ValueError(f"Unconverted LaTeX math found: {leftover}")
    return out


def _apply_ieee_structure(body_html: str) -> str:
    """Wrap title/author header, two-column IEEE floats, captions, and references."""
    # Split off H1 title + author paragraph into a spanning header block
    header_match = re.match(
        r"^\s*<h1>(.*?)</h1>\s*<p>(.*?)</p>\s*(.*)$",
        body_html,
        flags=re.S,
    )
    if not header_match:
        raise ValueError("Expected leading <h1> title and <p> author block in manuscript")

    title_html, author_html, rest_html = header_match.groups()

    # Format IEEE Abstract and Index Terms
    rest_html = re.sub(
        r"<p>(<em>Abstract</em>—.*?)</p>",
        r'<p class="ieee-abstract">\1</p>',
        rest_html,
        count=1,
        flags=re.S,
    )
    rest_html = re.sub(
        r"<p>(<em>Index Terms</em>—.*?)</p>",
        r'<p class="ieee-keywords">\1</p>',
        rest_html,
        count=1,
        flags=re.S,
    )

    # Wrap wide IEEE tables (caption + table) into full-width two-column spanning blocks
    def _wrap_table(match: re.Match) -> str:
        tbl_num, tbl_title, tbl_html = match.group(1), match.group(2).strip(), match.group(3)
        extra_cls = " strict-cols" if tbl_num.strip() == "TABLE V" else ""
        return (
            f'<div class="wide-float table-float{extra_cls}">'
            f'<div class="ieee-table-num">{tbl_num}</div>'
            f'<div class="ieee-table-title">{tbl_title}</div>'
            f"{tbl_html}"
            "</div>"
        )

    rest_html = re.sub(
        r"<p><strong>(TABLE [IVX]+(?:-[A-Z0-9]+)?):?\s*(.*?)</strong></p>\s*(<table>.*?</table>)",
        _wrap_table,
        rest_html,
        flags=re.S,
    )

    # Wrap wide IEEE figures (<p><img ...></p> + <p><strong>Fig. N.</strong> ...</p>)
    rest_html = re.sub(
        r"<p>(<img [^>]+>)</p>\s*<p>(<strong>Fig\. \d+\.</strong>.*?)</p>",
        r'<div class="wide-float fig-float">\1<p class="ieee-fig-caption">\2</p></div>',
        rest_html,
        flags=re.S,
    )

    # Style REFERENCES section with hanging bracketed numbers [1]..[19]
    ref_parts = rest_html.split("<h2>REFERENCES</h2>", maxsplit=1)
    if len(ref_parts) == 2:
        before_refs, refs_html = ref_parts
        refs_html = re.sub(
            r"<li>(\[\d+\])\s*(.*?)</li>",
            r'<li class="ref-item"><span class="ref-idx">\1</span><span class="ref-body">\2</span></li>',
            refs_html,
            flags=re.S,
        )
        refs_html = refs_html.replace("<ul>", '<ul class="ieee-refs">', 1)
        rest_html = before_refs + '<h2 class="refs-heading">REFERENCES</h2>' + refs_html

    return (
        '<header class="ieee-header">'
        f'<h1 class="paper-title">{title_html}</h1>'
        f'<p class="author-block">{author_html}</p>'
        "</header>"
        f'<main class="ieee-columns">{rest_html}</main>'
    )


def main() -> None:
    root = Path(".")
    md_raw = (root / "PAPER_MANUSCRIPT.md").read_text(encoding="utf-8")
    md_clean = _format_academic_math(md_raw)
    markdown = mistune.create_markdown(escape=False, plugins=["table"])
    body_html = markdown(md_clean)
    body_html = _embed_local_images(body_html, root)
    structured_html = _apply_ieee_structure(body_html)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>When Does Underwater Image Enhancement Help? — IEEE Journal of Oceanic Engineering Manuscript</title>
<style>
  @page {{
    size: letter;
    margin: 0.72in 0.625in 0.80in 0.625in;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Times New Roman", "Liberation Serif", "DejaVu Sans", Times, serif;
    font-size: 10pt;
    line-height: 1.28;
    font-variant-ligatures: none;
    font-feature-settings: "liga" 0, "clig" 0;
    color: #000000;
    margin: 0;
  }}
  .ieee-header {{
    text-align: center;
    margin: 0 0 12pt 0;
  }}
  h1.paper-title {{
    font-size: 21pt;
    font-weight: normal;
    line-height: 1.15;
    text-align: center;
    margin: 0 0 10pt 0;
    color: #000000;
  }}
  p.author-block {{
    font-size: 11pt;
    text-align: center;
    text-indent: 0;
    margin: 0;
    color: #000000;
  }}
  p.author-block a {{
    color: #0b3d91;
    text-decoration: none;
  }}
  .ieee-columns {{
    column-count: 2;
    column-gap: 0.22in;
    column-fill: balance;
  }}
  p {{
    margin: 0 0 4pt 0;
    text-align: justify;
    text-indent: 1em;
    hyphens: auto;
    orphans: 3;
    widows: 3;
  }}
  p.ieee-abstract,
  p.ieee-keywords {{
    font-size: 9pt;
    font-weight: bold;
    line-height: 1.18;
    margin: 0 0 5pt 0;
    text-indent: 1em;
  }}
  p.ieee-abstract em,
  p.ieee-keywords em {{
    font-style: italic;
    font-weight: bold;
  }}
  h2 {{
    font-size: 10pt;
    font-weight: normal;
    font-variant: small-caps;
    text-align: center;
    letter-spacing: 0.03em;
    margin: 10pt 0 5pt 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10pt;
    font-weight: normal;
    font-style: italic;
    text-align: left;
    margin: 7pt 0 3pt 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  ol, ul {{
    margin: 3pt 0 5pt 0;
    padding-left: 15pt;
  }}
  li {{
    margin-bottom: 3pt;
    text-align: justify;
  }}
  code {{
    font-family: "Times New Roman", "DejaVu Sans", Times, serif;
    font-size: inherit;
    background: transparent;
    padding: 0;
  }}
  td:first-child code,
  td:first-child {{
    font-variant-ligatures: none;
  }}
  .table-float table code {{
    font-family: "Times New Roman", Times, serif;
    font-size: 1.0em;
    letter-spacing: 0.01em;
  }}
  .math-bar {{
    text-decoration: overline;
    text-decoration-thickness: 0.55pt;
  }}
  .math-inline {{
    font-family: "Times New Roman", "Cambria Math", "DejaVu Sans", serif;
  }}
  hr {{
    display: none;
  }}
  .eq-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 5pt 0;
    font-size: 8.6pt;
    break-inside: avoid;
  }}
  .eq-math {{
    flex: 1;
    text-align: center;
    white-space: normal;
  }}
  .eq-num {{
    margin-left: 6pt;
    white-space: nowrap;
  }}
  .frac {{
    display: inline-flex;
    flex-direction: column;
    vertical-align: middle;
    text-align: center;
    font-size: 8.4pt;
    line-height: 1.08;
    margin: 0 1.5pt;
  }}
  .frac > span:first-child {{
    border-bottom: 0.6pt solid #000000;
    padding: 0 2pt 1pt 2pt;
  }}
  .frac > span:last-child {{
    padding: 1pt 2pt 0 2pt;
  }}
  .wide-float {{
    column-span: all;
    break-inside: avoid;
    page-break-inside: avoid;
    margin: 8pt 0 10pt 0;
  }}
  .ieee-table-num {{
    text-align: center;
    font-size: 8.5pt;
    letter-spacing: 0.04em;
    margin: 0 0 1pt 0;
  }}
  .ieee-table-title {{
    text-align: center;
    font-size: 8.5pt;
    font-variant: small-caps;
    margin: 0 0 4pt 0;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 0 auto;
    font-size: 6.6pt;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
  }}
  th, td {{
    padding: 2.3pt 2.4pt;
    border: none;
  }}
  td:not(:first-child) {{
    white-space: nowrap;
  }}
  thead tr th {{
    border-top: 1.1pt solid #000000;
    border-bottom: 0.65pt solid #000000;
    font-weight: bold;
    background: transparent;
    vertical-align: bottom;
    text-align: center;
  }}
  tbody tr:last-child td {{
    border-bottom: 1.1pt solid #000000;
  }}
  sub, sup {{
    font-size: 72%;
    line-height: 0;
    position: relative;
    vertical-align: baseline;
  }}
  sub {{
    bottom: -0.24em;
  }}
  sup {{
    top: -0.36em;
  }}
  .strict-cols table {{
    font-variant-numeric: tabular-nums;
  }}
  .strict-cols th:nth-child(n+5),
  .strict-cols td:nth-child(n+5) {{
    border-left: 0.6pt solid #334155;
    border-right: 0.6pt solid #334155;
    padding: 2.2pt 4pt;
  }}
  .strict-cols th:nth-child(n+5) {{
    background: #f8fafc;
  }}
  .fig-float img {{
    display: block;
    max-width: 96%;
    height: auto;
    margin: 0 auto 4pt auto;
  }}
  p.ieee-fig-caption {{
    font-size: 8.3pt;
    line-height: 1.18;
    text-indent: 0;
    text-align: left;
    margin: 0 8pt;
  }}
  ul.ieee-refs {{
    list-style: none;
    padding: 0;
    margin: 2pt 0 0 0;
  }}
  li.ref-item {{
    display: flex;
    align-items: flex-start;
    font-size: 8pt;
    line-height: 1.16;
    margin-bottom: 3pt;
    text-align: justify;
  }}
  span.ref-idx {{
    flex: 0 0 21pt;
  }}
  span.ref-body {{
    flex: 1;
  }}
</style>
</head>
<body>
{structured_html}
</body>
</html>
"""
    scratch_dir = Path("results")
    html_path = scratch_dir / "_paper_render.html"
    html_path.write_text(html_doc, encoding="utf-8")

    pdf_path = Path("PAPER_MANUSCRIPT.pdf").resolve()
    chrome_exe = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if not chrome_exe.is_file():
        chrome_exe = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

    cmd = [
        str(chrome_exe),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    html_path.unlink(missing_ok=True)
    print(f"Generated {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
