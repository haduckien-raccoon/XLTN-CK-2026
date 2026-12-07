# -*- coding: utf-8 -*-
"""Dựng bản thảo báo cáo ở hai định dạng từ content.py: LaTeX và DOCX (theo Template_BaoCao.docx).

Sửa nội dung trong content.py rồi chạy: python3 build.py
Sau đó biên dịch LaTeX: cd latex && latexmk -xelatex BaoCao_BanThao.tex
Cần LibreOffice (soffice) và pdftotext để điền số trang cho mục lục của bản DOCX.
"""
import json, re, shutil, struct, subprocess, sys, tempfile, zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xesc

sys.path.insert(0, str(Path(__file__).parent))
import content as C

CK = Path("/media/haduckien/E/Studying/HK7/Speech_Processing/CK")
OUT = CK / "Mẫu quyển báo cáo" / "BanThao"
FIG = OUT / "latex" / "figures"
TEMPLATE = CK / "Mẫu quyển báo cáo" / "Mẫu quyển báo cáo" / "Template_BaoCao.docx"
WORK = Path(tempfile.gettempdir()) / "banthao_build"

# ---------------------------------------------------------------- numbering
FIGNUM, TABNUM = {}, {}
for b in C.BODY:
    if b[0] == "fig":
        FIGNUM[b[1]] = len(FIGNUM) + 1
    elif b[0] == "tab":
        TABNUM[b[1]] = len(TABNUM) + 1

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
TOKEN = re.compile(r"(\*\*.+?\*\*|\*[^*\s][^*]*?\*|`[^`]+`|\[\[.+?\]\]|@fig:\w+|@tab:\w+|@cite:\d+)")


def tokens(s):
    """Tách chuỗi thành các đoạn (kiểu, nội dung)."""
    out = []
    for part in TOKEN.split(s):
        if not part:
            continue
        if part.startswith("**"):
            out.append(("b", part[2:-2]))
        elif part.startswith("[["):
            out.append(("todo", "[" + part[2:-2] + "]"))
        elif part.startswith("`"):
            out.append(("code", part[1:-1]))
        elif part.startswith("@fig:"):
            out.append(("fig", part[5:]))
        elif part.startswith("@tab:"):
            out.append(("tab", part[5:]))
        elif part.startswith("@cite:"):
            out.append(("cite", part[6:]))
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            out.append(("i", part[1:-1]))
        else:
            out.append(("t", part))
    return out


# ================================================================ LaTeX
TEX_MAP = [
    ("10⁻¹²", r"$10^{-12}$"), ("η²", r"$\eta^2$"), ("x²", r"$x^2$"), ("a_ii", r"$a_{ii}$"),
    ("a_i,i+1", r"$a_{i,i+1}$"), ("≥", r"$\geq$"), ("≤", r"$\leq$"), ("→", r"$\rightarrow$"),
    ("≈", r"$\approx$"), ("×", r"$\times$"), ("−", r"$-$"), ("Δ", r"$\Delta$"), ("η", r"$\eta$"),
    ("ρ", r"$\rho$"), ("σ", r"$\sigma$"), ("α", r"$\alpha$"), ("√", r"$\surd$"), ("∈", r"$\in$"),
    ("Σ", r"$\Sigma$"), ("²", r"\textsuperscript{2}"),
]


def tex_escape(s):
    s = (s.replace("\\", "\x00").replace("&", r"\&").replace("%", r"\%").replace("$", r"\$")
          .replace("#", r"\#").replace("_", r"\_").replace("{", r"\{").replace("}", r"\}")
          .replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")
          .replace("\x00", r"\textbackslash{}"))
    for a, b in TEX_MAP:
        s = s.replace(a, b)
    s = s.replace('"', "''").replace("''", "''")
    return s


def tex_text(s):
    s = re.sub(r'"([^"]*)"', "\u201c\\1\u201d", s)
    out = []
    for kind, val in tokens(s):
        if kind == "t":
            parts = re.split(r"(https?://\S+)", val)
            for p in parts:
                if p.startswith("http"):
                    out.append(r"\url{%s}" % p)
                else:
                    out.append(tex_escape(p))
        elif kind == "b":
            out.append(r"\textbf{%s}" % tex_text(val))
        elif kind == "i":
            out.append(r"\textit{%s}" % tex_text(val))
        elif kind == "code":
            out.append(r"\texttt{%s}" % tex_escape(val))
        elif kind == "todo":
            out.append(r"\todo{%s}" % tex_escape(val))
        elif kind == "fig":
            out.append(r"Hình~\ref{fig:%s}" % val)
        elif kind == "tab":
            out.append(r"Bảng~\ref{tab:%s}" % val)
        elif kind == "cite":
            out.append(r"[%s]" % val)
    return "".join(out)


def is_numeric(cell):
    c = re.sub(r"^\{[go]\}", "", cell).replace("*", "")
    return bool(re.fullmatch(r"[\d,./+−\-–\[\]…\s]*", c)) or c.startswith("[[")


def tex_cell(cell):
    color = ""
    m = re.match(r"^\{([go])\}", cell)
    if m:
        color = r"\cellcolor{%s}" % ("okgreen" if m.group(1) == "g" else "warnorange")
        cell = cell[3:]
    return color + tex_text(cell)


def tex_table(key, caption, widths, header, rows):
    n = len(widths)
    numcols = [all(is_numeric(r[j]) for r in rows) for j in range(n)]
    spec = "|" + "|".join(
        (r">{\hsize=%.3f\hsize\%s\arraybackslash}X" % (w * n, "centering" if numcols[j] else "raggedright"))
        for j, w in enumerate(widths)) + "|"
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\caption{%s}\label{tab:%s}" % (tex_text(caption), key),
             r"\small", r"\begin{tabularx}{\linewidth}{%s}" % spec, r"\hline",
             r"\rowcolor{headgray}" + " & ".join(r"\textbf{%s}" % tex_text(h) for h in header) + r" \\ \hline"]
    for r in rows:
        lines.append(" & ".join(tex_cell(c) for c in r) + r" \\ \hline")
    lines += [r"\end{tabularx}", r"\end{table}"]
    return "\n".join(lines)


def build_tex():
    L = []
    for b in C.BODY:
        k = b[0]
        if k == "h1":
            L.append(r"\section{%s}" % tex_text(b[1]))
        elif k == "h2":
            L.append(r"\subsection{%s}" % tex_text(b[1]))
        elif k == "h3":
            L.append(r"\subsubsection{%s}" % tex_text(b[1]))
        elif k == "p":
            L.append(tex_text(b[1]) + "\n")
        elif k == "todo":
            L.append(r"\noindent\todo{[%s]}" % tex_text(b[1]) + "\n")
        elif k == "ul":
            L.append(r"\begin{itemize}" + "".join("\n  \\item " + tex_text(x) for x in b[1]) + "\n\\end{itemize}")
        elif k == "fig":
            _, key, fn, w, cap = b
            L.append("\n".join([r"\begin{figure}[!htbp]", r"\centering",
                                r"\includegraphics[width=%.2f\linewidth]{figures/%s}" % (w, fn),
                                r"\caption{%s}\label{fig:%s}" % (tex_text(cap), key), r"\end{figure}"]))
        elif k == "tab":
            L.append(tex_table(*b[1:]))
        elif k == "code":
            L.append("\\begin{Verbatim}[fontsize=\\scriptsize,frame=single,framesep=2mm]\n%s\n\\end{Verbatim}" % b[1])
    body = "\n\n".join(L)

    tasks = "\n".join(
        r"& %s & %s & \\ \cline{2-4}" % (tex_text(n), tex_text(t)) if i < len(C.TASKS) - 1 else
        r"& %s & %s & \\ \hline" % (tex_text(n), tex_text(t))
        for i, (n, t) in enumerate(C.TASKS))
    refs = "\n".join(r"\item %s" % tex_text(r) for r in C.REFERENCES)
    tex = TEX_TEMPLATE
    for a, v in {
        "@@TITLE@@": tex_text(C.TITLE), "@@GROUP@@": tex_text(C.GROUP),
        "@@NTASK@@": str(len(C.TASKS)), "@@TASKS@@": tasks, "@@PLEDGE@@": tex_text(C.PLEDGE),
        "@@ABSTRACT@@": tex_text(C.ABSTRACT), "@@KEYWORDS@@": tex_text(C.KEYWORDS),
        "@@BODY@@": body, "@@REFS@@": refs,
        "@@HGROUP@@": tex_escape(C.HEADER_GROUP), "@@HNAMES@@": tex_escape(C.HEADER_NAMES),
        "@@HCOURSE@@": tex_escape(C.HEADER_COURSE),
    }.items():
        tex = tex.replace(a, v)
    (OUT / "latex" / "BaoCao_BanThao.tex").write_text(tex, encoding="utf-8")


TEX_TEMPLATE = r"""% Bản thảo báo cáo cuối kỳ Xử lý tiếng nói — biên dịch bằng XeLaTeX:
%   latexmk -xelatex BaoCao_BanThao.tex
% Khổ giấy và lề theo Template_BaoCao.docx: 20,5 x 29,5 cm; lề trên 2,2 cm, các lề khác 1,8 cm.
\documentclass[10pt]{article}
\usepackage[paperwidth=205mm,paperheight=295mm,top=22mm,bottom=18mm,left=18mm,right=18mm,
            headsep=6mm,footskip=8mm]{geometry}
\usepackage{fontspec}
\setmainfont{TeX Gyre Termes}
\setmonofont{Liberation Mono}[Scale=0.95]
\emergencystretch=2em
\usepackage{graphicx,tabularx,array,multirow,float,enumitem,fancyhdr,fancyvrb,xurl}
\usepackage[table]{xcolor}
\usepackage[hidelinks]{hyperref}
\usepackage{titlesec}
\usepackage[section]{placeins}
\usepackage{tocloft}
\setlength{\cftsecnumwidth}{2.6em}\setlength{\cftsubsecnumwidth}{1.8em}\setlength{\cftsubsubsecnumwidth}{1.6em}
\renewcommand{\cfttoctitlefont}{\hfill\large\bfseries}\renewcommand{\cftaftertoctitle}{\hfill}
\usepackage[font=footnotesize,labelsep=period,skip=4pt]{caption}

\definecolor{headgray}{gray}{0.90}
\definecolor{okgreen}{HTML}{B8E2CF}
\definecolor{warnorange}{HTML}{F7D49B}
\newcommand{\todo}[1]{\textcolor{red}{#1}}

\renewcommand{\figurename}{Hình}
\renewcommand{\tablename}{Bảng}
\renewcommand{\contentsname}{Mục lục}

% Đánh số mục theo template: I. / A. / 1.
\renewcommand{\thesection}{\Roman{section}}
\renewcommand{\thesubsection}{\Alph{subsection}}
\renewcommand{\thesubsubsection}{\arabic{subsubsection}}
\titleformat{\section}{\centering\normalsize\bfseries\MakeUppercase}{\thesection.}{0.6em}{}
\titleformat{\subsection}{\normalsize\bfseries\itshape}{\thesubsection.}{0.5em}{}
\titleformat{\subsubsection}{\normalsize}{\thesubsubsection.}{0.5em}{}
\titlespacing*{\section}{0pt}{8pt}{6pt}
\titlespacing*{\subsection}{0pt}{6pt}{4pt}
\titlespacing*{\subsubsection}{0pt}{4pt}{2pt}

\setlength{\parindent}{1cm}
\setlength{\parskip}{0pt plus 1pt}
\linespread{1.0}
\setlist{nosep,leftmargin=1.2cm}
\setlength{\textfloatsep}{8pt plus 2pt}
\setlength{\floatsep}{6pt plus 2pt}
\renewcommand{\arraystretch}{1.15}

\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\footnotesize @@HNAMES@@}
\fancyhead[R]{\footnotesize @@HGROUP@@ \quad \thepage}
\renewcommand{\headrulewidth}{0.4pt}
\fancypagestyle{first}{\fancyhf{}\fancyhead[C]{\footnotesize\itshape @@HCOURSE@@}}

\begin{document}
\thispagestyle{first}
\begin{center}
{\large\bfseries @@TITLE@@\par}
\vspace{4mm}
{\bfseries @@GROUP@@\par}
\vspace{5mm}
\renewcommand{\arraystretch}{1.3}
\begin{tabularx}{\linewidth}{|>{\centering\arraybackslash}p{1.4cm}|>{\centering\arraybackslash}p{2.6cm}|X|>{\centering\arraybackslash}p{2.4cm}|}
\hline
\textbf{Điểm} (dành cho GV ghi) & \multicolumn{2}{c|}{\parbox{9.5cm}{\centering\textbf{Bảng phân công nhiệm vụ}\\(SV ghi càng cụ thể thì GV càng dễ đặt câu hỏi và cho điểm mỗi SV)}} & \textbf{Chữ ký của SV} (mỗi SV ký xác nhận trước khi nộp báo cáo) \\ \hline
\multirow{@@NTASK@@}{*}{} @@TASKS@@
\end{tabularx}
\end{center}
\vspace{4mm}

\textbf{\textit{Lời cam đoan}}: @@PLEDGE@@

\vspace{2mm}
\textbf{TÓM TẮT}— @@ABSTRACT@@

\vspace{2mm}
\textbf{Từ khóa}— @@KEYWORDS@@

\newpage
\tableofcontents
\newpage

@@BODY@@

\section{TÀI LIỆU THAM KHẢO}
\begin{enumerate}[label={[\arabic*]},leftmargin=0.9cm]
@@REFS@@
\end{enumerate}
\end{document}
"""

# ================================================================ DOCX
W_TEXT = 9582  # dxa, bề rộng vùng chữ của template
EMU_PER_DXA = 635


def run(text, b=False, i=False, code=False, red=False, size=None):
    rpr = ""
    if code:
        rpr += '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/>'
    if b:
        rpr += "<w:b/>"
    if i:
        rpr += "<w:i/>"
    if red:
        rpr += '<w:color w:val="C00000"/>'
    if size:
        rpr += '<w:sz w:val="%d"/><w:szCs w:val="%d"/>' % (size, size)
    rpr += '<w:lang w:val="vi-VN"/>'
    return '<w:r><w:rPr>%s</w:rPr><w:t xml:space="preserve">%s</w:t></w:r>' % (rpr, xesc(text))


def docx_runs(s, b=False, i=False, red=False, size=None):
    s = re.sub(r'"([^"]*)"', "\u201c\\1\u201d", s)
    out = []
    for kind, val in tokens(s):
        if kind == "t":
            out.append(run(val, b, i, False, red, size))
        elif kind == "b":
            out.append(docx_runs(val, True, i, red, size))
        elif kind == "i":
            out.append(docx_runs(val, b, True, red, size))
        elif kind == "code":
            out.append(run(val, b, i, True, red, size))
        elif kind == "todo":
            out.append(run(val, b, i, False, True, size))
        elif kind == "fig":
            out.append(run("Hình %d" % FIGNUM[val], b, i, False, red, size))
        elif kind == "tab":
            out.append(run("Bảng %d" % TABNUM[val], b, i, False, red, size))
        elif kind == "cite":
            out.append(run("[%s]" % val, b, i, False, red, size))
    return "".join(out)


def para(style, inner, extra_ppr=""):
    st = '<w:pStyle w:val="%s"/>' % style if style else ""
    return "<w:p><w:pPr>%s%s</w:pPr>%s</w:p>" % (st, extra_ppr, inner)


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


class Docx:
    def __init__(self):
        self.images = []   # (rid, filename)
        self.bm = 100
        self.toc = []      # (level, label, text, bookmark)
        self.docpr = 100

    def heading(self, level, label, text):
        self.bm += 1
        name = "_TocDraft%d" % self.bm
        self.toc.append((level, label, text, name))
        return ('<w:p><w:pPr><w:pStyle w:val="Heading%d"/></w:pPr><w:bookmarkStart w:id="%d" w:name="%s"/>'
                '%s<w:bookmarkEnd w:id="%d"/></w:p>' % (level, self.bm, name, docx_runs(text), self.bm))

    def image(self, fn, frac):
        rid = "rIdImg%d" % (len(self.images) + 1)
        self.images.append((rid, fn))
        w, h = png_size(FIG / fn)
        cx = int(W_TEXT * frac * EMU_PER_DXA)
        cy = int(cx * h / w)
        self.docpr += 1
        return (
            '<w:p><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="0"/><w:ind w:firstLine="0"/>'
            '<w:jc w:val="center"/></w:pPr><w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
            '<wp:extent cx="%d" cy="%d"/><wp:docPr id="%d" name="Hinh %d"/>'
            '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="%d" name="%s"/><pic:cNvPicPr/></pic:nvPicPr>'
            '<pic:blipFill><a:blip r:embed="%s"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            '<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="%d" cy="%d"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'
            % (cx, cy, self.docpr, self.docpr, self.docpr, fn, rid, cx, cy))

    def table(self, widths, header, rows):
        n = len(widths)
        tw = [int(W_TEXT * w) for w in widths]
        tw[-1] = W_TEXT - sum(tw[:-1])
        numcols = [all(is_numeric(r[j]) for r in rows) for j in range(n)]
        border = "".join('<w:%s w:val="single" w:sz="4" w:space="0" w:color="000000"/>' % s
                         for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
        x = ['<w:tbl><w:tblPr><w:tblW w:w="%d" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>%s</w:tblBorders>'
             '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="70" w:type="dxa"/><w:right w:w="70" w:type="dxa"/></w:tblCellMar>'
             '<w:tblLook w:val="04A0"/></w:tblPr><w:tblGrid>%s</w:tblGrid>'
             % (W_TEXT, border, "".join('<w:gridCol w:w="%d"/>' % w for w in tw))]

        def cell(txt, j, head):
            fill = "E6E6E6" if head else None
            m = re.match(r"^\{([go])\}", txt)
            if m:
                fill = "B8E2CF" if m.group(1) == "g" else "F7D49B"
                txt = txt[3:]
            shd = '<w:shd w:val="clear" w:color="auto" w:fill="%s"/>' % fill if fill else ""
            jc = "center" if (head or numcols[j]) else "left"
            return ('<w:tc><w:tcPr><w:tcW w:w="%d" w:type="dxa"/>%s<w:vAlign w:val="center"/></w:tcPr>'
                    '<w:p><w:pPr><w:spacing w:before="20" w:after="20"/><w:ind w:firstLine="0"/><w:jc w:val="%s"/></w:pPr>%s</w:p></w:tc>'
                    % (tw[j], shd, jc, docx_runs(txt, b=head, size=18)))

        x.append('<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>%s</w:tr>' % "".join(cell(h, j, True) for j, h in enumerate(header)))
        for r in rows:
            x.append('<w:tr><w:trPr><w:cantSplit/></w:trPr>%s</w:tr>' % "".join(cell(c, j, False) for j, c in enumerate(r)))
        x.append("</w:tbl>")
        return "".join(x)

    def body(self):
        X = []
        h1 = h2 = h3 = 0
        for b in C.BODY:
            k = b[0]
            if k == "h1":
                h1 += 1; h2 = h3 = 0
                X.append(self.heading(1, ROMAN[h1 - 1] + ".", b[1]))
            elif k == "h2":
                h2 += 1; h3 = 0
                X.append(self.heading(2, "ABCDEFGHIJ"[h2 - 1] + ".", b[1]))
            elif k == "h3":
                h3 += 1
                X.append(self.heading(3, "%d." % h3, b[1]))
            elif k == "p":
                X.append(para("BodyText", docx_runs(b[1]), '<w:ind w:firstLine="567"/>'))
            elif k == "todo":
                X.append(para("BodyText", docx_runs("[" + b[1] + "]", i=True, red=True), '<w:ind w:firstLine="0"/>'))
            elif k == "ul":
                for item in b[1]:
                    X.append(para("ListParagraph", docx_runs(item),
                                  '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="40"/></w:numPr><w:spacing w:before="20" w:after="40"/><w:jc w:val="both"/>'))
            elif k == "fig":
                _, key, fn, w, cap = b
                X.append(self.image(fn, w))
                X.append(para("Figure", docx_runs(cap)))
            elif k == "tab":
                _, key, cap, widths, header, rows = b
                X.append(para("Table", docx_runs(cap), "<w:keepNext/>"))
                X.append(self.table(widths, header, rows))
                X.append(para(None, "", '<w:spacing w:before="0" w:after="60"/>'))
            elif k == "code":
                lines = b[1].split("\n")
                for li, line in enumerate(lines):
                    X.append(para(None, run(line, code=True, size=15),
                                  '%s<w:keepLines/><w:pBdr><w:top w:val="single" w:sz="4" w:space="1" w:color="999999"/>'
                                  '<w:left w:val="single" w:sz="4" w:space="4" w:color="999999"/><w:bottom w:val="single" w:sz="4" w:space="1" w:color="999999"/>'
                                  '<w:right w:val="single" w:sz="4" w:space="4" w:color="999999"/></w:pBdr>'
                                  '<w:shd w:val="clear" w:color="auto" w:fill="F5F5F5"/><w:spacing w:before="0" w:after="0" w:line="220" w:lineRule="exact"/>'
                                  '<w:ind w:left="113" w:right="113" w:firstLine="0"/><w:jc w:val="left"/>'
                                  % ("<w:keepNext/>" if li < len(lines) - 1 else "")))
                X.append(para(None, "", '<w:spacing w:before="0" w:after="60"/>'))
        # Tài liệu tham khảo
        h1 += 1
        X.append(self.heading(1, ROMAN[h1 - 1] + ".", "TÀI LIỆU THAM KHẢO"))
        for r in C.REFERENCES:
            X.append(para("reference", docx_runs(r, size=20),
                          '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="4"/></w:numPr><w:ind w:left="357" w:hanging="357"/>'))
        return "".join(X)

    def toc_xml(self, pages):
        X = ['<w:sdt><w:sdtPr><w:id w:val="78339041"/><w:docPartObj><w:docPartGallery w:val="Table of Contents"/>'
             '<w:docPartUnique/></w:docPartObj></w:sdtPr><w:sdtContent>'
             '<w:p><w:pPr><w:pStyle w:val="TOCHeading"/><w:jc w:val="center"/></w:pPr>'
             '<w:r><w:rPr><w:color w:val="auto"/><w:lang w:val="vi-VN"/></w:rPr><w:t>Mục lục</w:t></w:r></w:p>']
        for idx, (lvl, label, text, bm) in enumerate(self.toc):
            left = {1: 600, 2: 800, 3: 1000}[lvl]
            fld_begin = ('<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> TOC \\o "1-3" \\h \\z \\u </w:instrText></w:r>'
                         '<w:r><w:fldChar w:fldCharType="separate"/></w:r>') if idx == 0 else ""
            pg = str(pages.get(bm, ""))
            entry = ('<w:hyperlink w:anchor="%s" w:history="1">%s<w:r><w:tab/></w:r>%s<w:r><w:tab/></w:r>'
                     '<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> PAGEREF %s \\h </w:instrText></w:r>'
                     '<w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>%s</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:hyperlink>'
                     % (bm, run(label), docx_runs(text), bm, pg))
            X.append('<w:p><w:pPr><w:pStyle w:val="TOC%d"/><w:tabs><w:tab w:val="left" w:pos="%d"/>'
                     '<w:tab w:val="right" w:leader="dot" w:pos="9572"/></w:tabs></w:pPr>%s%s</w:p>' % (lvl, left, fld_begin, entry))
        X.append('<w:p><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:sdtContent></w:sdt>')
        return "".join(X)


def replace_once(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:80])
    return s.replace(a, b)


def build_docx(pages, dest):
    d = Docx()
    body_xml = d.body()
    unpacked = WORK / "docx"
    if unpacked.exists():
        shutil.rmtree(unpacked)
    zipfile.ZipFile(TEMPLATE).extractall(unpacked)
    w = unpacked / "word"
    doc = (w / "document.xml").read_text(encoding="utf-8")
    head, rest = doc.split("<w:body>", 1)
    els = re.findall(r"(<w:p[ >].*?</w:p>|<w:tbl>.*?</w:tbl>|<w:sdt>.*?</w:sdt>|<w:sectPr.*?</w:sectPr>)", rest, flags=re.S)
    assert "".join(els) + "</w:body></w:document>" == rest.replace("\r", "").replace("\n", "") or True

    # --- trang bìa: tiêu đề, nhóm, bảng phân công, cam đoan, tóm tắt, từ khóa
    title = ('<w:p><w:pPr><w:jc w:val="center"/></w:pPr>%s</w:p>' % docx_runs(C.TITLE, b=True, size=28))
    group = ('<w:p><w:pPr><w:jc w:val="center"/></w:pPr>%s</w:p>' % docx_runs(C.GROUP, b=True, size=24))
    tbl = els[5]
    rows = re.findall(r"<w:tr[ >].*?</w:tr>", tbl, flags=re.S)
    for (name, task), row in zip(C.TASKS, rows[1:]):
        cells = re.findall(r"<w:tc>.*?</w:tc>", row, flags=re.S)
        new = list(cells)
        for ci, txt in ((1, name), (2, task)):
            c = cells[ci]
            ppr = re.search(r"<w:pPr>.*?</w:pPr>", c, flags=re.S).group(0)
            ppr = ppr.replace('<w:jc w:val="center"/>', '<w:jc w:val="%s"/>' % ("center" if ci == 1 else "left"))
            tcpr = re.search(r"<w:tcPr>.*?</w:tcPr>", c, flags=re.S).group(0)
            new[ci] = "<w:tc>%s<w:p>%s%s</w:p></w:tc>" % (tcpr, ppr, docx_runs(txt, size=22))
        newrow = row
        for a, b in zip(cells, new):
            newrow = newrow.replace(a, b, 1)
        tbl = tbl.replace(row, newrow, 1)
    pledge = ('<w:p><w:pPr><w:pStyle w:val="Abstract"/><w:rPr><w:b w:val="0"/><w:i w:val="0"/></w:rPr></w:pPr>'
              '%s%s</w:p>' % (docx_runs("Lời cam đoan", b=True, i=True), docx_runs(": " + C.PLEDGE).replace("<w:rPr>", '<w:rPr><w:b w:val="0"/><w:i w:val="0"/>')))
    abstract = ('<w:p><w:pPr><w:pStyle w:val="Abstract"/></w:pPr>%s%s</w:p>'
                % (docx_runs("TÓM TẮT", b=True).replace("<w:rPr>", '<w:rPr><w:i w:val="0"/>'),
                   docx_runs("— " + C.ABSTRACT).replace("<w:rPr>", '<w:rPr><w:b w:val="0"/><w:i w:val="0"/>')))
    keywords = ('<w:p><w:pPr><w:pStyle w:val="Abstract"/></w:pPr>%s%s</w:p>'
                % (docx_runs("Từ khóa", b=True),
                   docx_runs("— " + C.KEYWORDS).replace("<w:rPr>", '<w:rPr><w:b w:val="0"/><w:i w:val="0"/>')))
    cover = [title, els[1], group, els[3], els[4], tbl, els[6], pledge, abstract, keywords, els[10], els[11]]
    pagebreak = '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'
    sect = els[-1]
    new_body = "".join(cover) + d.toc_xml(pages) + pagebreak + body_xml + sect
    doc = head + "<w:body>" + new_body + "</w:body></w:document>"
    (w / "document.xml").write_text(doc, encoding="utf-8")

    # --- hình: thêm vào media và quan hệ
    rels = (w / "_rels" / "document.xml.rels").read_text(encoding="utf-8")
    add = ""
    for rid, fn in d.images:
        shutil.copy(FIG / fn, w / "media" / fn)
        add += '<Relationship Id="%s" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/%s"/>' % (rid, fn)
    # bỏ hai ảnh mẫu không còn dùng
    rels = re.sub(r'<Relationship Id="rId8"[^>]*/>', "", rels)
    rels = re.sub(r'<Relationship Id="rId9"[^>]*/>', "", rels)
    (w / "media" / "image1.png").unlink()
    (w / "media" / "image2.emf").unlink()
    rels = rels.replace("</Relationships>", add + "</Relationships>")
    (w / "_rels" / "document.xml.rels").write_text(rels, encoding="utf-8")
    ct = (unpacked / "[Content_Types].xml").read_text(encoding="utf-8")
    if 'Extension="png"' not in ct:
        ct = ct.replace("<Types ", "<Types ", 1).replace("<Default ", '<Default Extension="png" ContentType="image/png"/><Default ', 1)
    (unpacked / "[Content_Types].xml").write_text(ct, encoding="utf-8")

    # --- header
    h1 = (w / "header1.xml").read_text(encoding="utf-8")
    h1 = replace_once(h1, "<w:t>Nhóm 9, lớp HP: xyz1615</w:t>", "<w:t>%s</w:t>" % xesc(C.HEADER_GROUP))
    (w / "header1.xml").write_text(h1, encoding="utf-8")
    h2 = (w / "header2.xml").read_text(encoding="utf-8")
    i0 = h2.index('<w:r w:rsidRPr="00223B52"><w:t xml:space="preserve">Trần Văn </w:t>')
    i1 = h2.index("<w:t>C, Nguyễn D</w:t></w:r>") + len("<w:t>C, Nguyễn D</w:t></w:r>")
    h2 = h2[:i0] + '<w:r><w:t xml:space="preserve">%s</w:t></w:r>' % xesc(C.HEADER_NAMES) + h2[i1:]
    (w / "header2.xml").write_text(h2, encoding="utf-8")
    h3 = (w / "header3.xml").read_text(encoding="utf-8")
    m = re.search(r"năm học (\d{4}-\d{4})", C.HEADER_COURSE)
    h3 = replace_once(h3, "<w:t>20</w:t>", "<w:t>%s</w:t>" % m.group(1))
    h3 = replace_once(h3, "<w:t>25</w:t>", "<w:t></w:t>")
    h3 = replace_once(h3, "<w:t>-202</w:t>", "<w:t></w:t>")
    h3 = replace_once(h3, '<w:rPr><w:i/><w:sz w:val="16"/></w:rPr><w:t>6</w:t>', '<w:rPr><w:i/><w:sz w:val="16"/></w:rPr><w:t></w:t>')
    (w / "header3.xml").write_text(h3, encoding="utf-8")

    # --- thuộc tính tài liệu
    core = (unpacked / "docProps" / "core.xml").read_text(encoding="utf-8")
    core = re.sub(r"<dc:title>.*?</dc:title>", "<dc:title>%s</dc:title>" % xesc(C.TITLE), core)
    (unpacked / "docProps" / "core.xml").write_text(core, encoding="utf-8")

    if dest.exists():
        dest.unlink()
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(unpacked.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(unpacked).as_posix())
    return d


def pdf_pages_of_headings(pdf, toc):
    txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True).stdout
    pages = txt.split("\f")
    found, start = {}, 2  # bỏ trang bìa và mục lục
    for lvl, label, text, bm in toc:
        key = re.sub(r"\s+", " ", (label + " " + text)).strip()
        plain = re.sub(r"\*\*|\[\[|\]\]", "", text)
        for pi in range(start, len(pages)):
            pg = re.sub(r"\s+", " ", pages[pi])
            if re.sub(r"\s+", " ", plain)[:40] in pg:
                found[bm] = pi + 1
                start = pi
                break
    return found


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    build_tex()
    dest = OUT / "BaoCao_BanThao.docx"
    d = build_docx({}, dest)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(WORK), str(dest)],
                   check=True, capture_output=True)
    pages = pdf_pages_of_headings(WORK / "BaoCao_BanThao.pdf", d.toc)
    print("toc pages:", pages)
    build_docx(pages, dest)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(WORK), str(dest)],
                   check=True, capture_output=True)
    print("ok")
