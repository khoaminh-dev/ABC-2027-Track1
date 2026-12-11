"""Build the red-marked revised manuscript required by the CMT author-feedback form.

New or changed text is red, deleted text is hidden, and the layout must equal
the clean manuscript. Usage:
    python make_red.py OLD.tex NEW.tex CLEAN.pdf WORKDIR LATEXDIFF_SO
WORKDIR must contain format.tex, references.bib and figures/.
"""
import re
import subprocess
import sys
from pathlib import Path

import pypdf

old, new, clean_pdf, work, ldiff = sys.argv[1:6]
work = Path(work)


def run(cmd):
    subprocess.run(cmd, cwd=work, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=600)


cfg = r"PICTUREENV=(?:picture|DIFnomarkup|tabular|tikzpicture)[\w\d*@]*"
out = subprocess.run(["perl", ldiff, "--type=CFONT", "--math-markup=whole", "--graphics-markup=none",
                      "--disable-citation-markup", "--config=" + cfg, old, new],
                     capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL, timeout=600)
t = out.stdout
assert r"\begin{document}" in t, out.stderr[-500:]

# red additions, hidden deletions
t = t.replace(r"\providecommand{\DIFaddtex}[1]{{\protect\color{blue} \sf #1}}",
              r"\providecommand{\DIFaddtex}[1]{{\protect\color{red}#1}}")
t = t.replace(r"\providecommand{\DIFdeltex}[1]{{\protect\color{red} \scriptsize #1}}",
              r"\providecommand{\DIFdeltex}[1]{}")
assert r"\color{red}#1" in t and r"\DIFdeltex}[1]{}" in t

# new or substantially changed tables in red
for lab in ["tab:results", "tab:paired-delta", "tab:ablation", "tab:gates", "tab:complexity"]:
    m = re.search(r"\\label\{" + re.escape(lab) + r"\}", t)
    i = t.rfind(r"\begin{table}", 0, m.start())
    j = t.index("\n", i)
    t = t[:j + 1] + "\\color{red}\n" + t[j + 1:]

# old paragraph breaks inside deleted text
L = t.split("\n")
t = "\n".join(l for k, l in enumerate(L)
              if not (l.strip() == "" and 0 < k < len(L) - 1 and "%DIFDELCMD <" in L[k - 1]
                      and L[k + 1].startswith("%DIFDELCMD <")))

# deleted headings and deleted display math leave empty output
t = re.sub(r"\\(?:sub)*section\{\\DIFdel\{[^{}]*\}\}\n?%DIFAUXCMD\n?", "", t)
t = re.sub(r"\\addtocounter\{(?:sub)*section\}\{-1\}%DIFAUXCMD\n?", "", t)
t = re.sub(r"\\begin\{(align\*|displaymath|equation\*?)\}(.*?)\\end\{\1\}%DIFAUXCMD",
           lambda m: "" if ("\\DIFdel" in m.group(2) and "\\DIFadd" not in m.group(2)) else m.group(0),
           t, flags=re.S)

# spacing around hidden deletions and additions (TeX drops spaces after control words)
t = re.sub(r"\\DIFdelbegin (?:(?!\\DIFdelend).)*?\\DIFdelend",
           lambda m: re.sub(r"\}[ \t]*\n(?!%)", "}%\n", m.group(0)), t, flags=re.S)
t = re.sub(r"[ \t]+(\\DIFdelbegin (?:(?!\\DIFdelend).)*?\\DIFdelend)(\s*)(?=[.,;:)])", r"\1", t, flags=re.S)
t = re.sub(r"(?<=[A-Za-z0-9}])(\\DIFdelbegin (?:(?!\\DIFdelend).)*?\\DIFdelend)[ \t]+(?=[A-Za-z0-9$(])",
           r"\1{} ", t, flags=re.S)
t = re.sub(r"(\\DIFadd\{[^{}]*\s[^{}]*[^\s{(])\}\\DIFaddend[ \t]+(?=[A-Za-z0-9$(])", r"\1}\\DIFaddend{} ", t)
t = re.sub(r"(\\DIFaddend [a-z]+) \. ", r"\1. ", t)


def text(pdf):
    r = pypdf.PdfReader(pdf)
    return r, re.sub(r"\s+", " ", "".join(p.extract_text() for p in r.pages))


def build(src):
    (work / "red.tex").write_text(src, encoding="utf-8")
    for f in ("red.aux", "red.bbl"):
        (work / f).unlink(missing_ok=True)
    run(["pdflatex", "-interaction=nonstopmode", "red.tex"])
    run(["bibtex", "red"])
    run(["pdflatex", "-interaction=nonstopmode", "red.tex"])
    run(["pdflatex", "-interaction=nonstopmode", "red.tex"])


B, b = text(clean_pdf)
for _ in range(8):
    build(t)
    A, a = text(work / "red.pdf")
    breaks = [i for i in range(len(B.pages))
              if A.pages[i].extract_text().strip().splitlines()[-3:] != B.pages[i].extract_text().strip().splitlines()[-3:]]
    if not breaks:
        break
    # a heading stranded at a page bottom: start it on a new page as in the clean layout
    nxt = B.pages[breaks[0] + 1].extract_text().splitlines()
    head = next(l for l in nxt[1:] if re.match(r"^\d+(\.\d+)?\s+\S", l))
    title = re.sub(r"^\d+(\.\d+)?\s+", "", head).strip()[:25]
    m = re.search(r"\\(?:sub)?section\{(?:\\DIFadd\{)?" + re.escape(title), t)
    if not m:
        m = re.search(r"\\(?:sub)?section\{[^\n]*" + re.escape(title.split()[0]), t)
    s = t.rfind("\n", 0, m.start()) + 1
    t = t[:s] + "\\newpage\n" + t[s:]
print("pages", len(A.pages), len(B.pages), "identical text:", a == b, "same page breaks:", not breaks)
