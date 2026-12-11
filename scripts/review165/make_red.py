"""Build the CMT upload files for the Paper 165 major revision in one command.

    python scripts/review165/make_red.py            (from the repository root)

Outputs (output/submit_cmt/):
  165_revised_manuscript_with_responses.pdf  red-marked revised manuscript + response letter
  165_revision_supplement.pdf                revision supplement, metadata emptied

The red manuscript is the current paper/abc2027_ieee/main.tex compared with the
submitted version (git show OLD_REV:paper/abc2027_ieee/main.tex) by latexdiff
(vendored in vendor/latexdiff, GPL-3). Added text is red, deleted text is not
printed at all, and the markup is made layout-neutral instead of patched:

* deletion blocks (\\DIFdelbegin ... \\DIFdelend) and the empty begin/end markers
  are removed from the source, so what remains is exactly the new source with
  additions wrapped in \\DIFadd{...} (no spacing heuristics needed);
* \\DIFadd sets its colour only once a paragraph has started (through \\everypar
  when called in vertical mode), so no colour whatsit lands in the vertical list,
  where it would create a page-break point after a heading or list;
* table bodies are not diffed (tabular is a picture environment for latexdiff);
  every table whose tabular differs from all tables of the submitted version is
  coloured red as a whole.

The script then checks the result against a fresh build of the clean main.tex
and refuses to write the upload file if any check fails:
  same page count; References on the same page (and on --refs-page);
  the same characters on every page (so deleted text is invisible and the
  page ends are identical); the same line positions on every page;
  every character keeps its clean colour or is red, and some text is red.
PNG renders of a few pages are written to the work directory for a visual check.
Finally both upload PDFs get empty Author/Creator/Producer, no XMP and no PTEX.*
keys, and their raw and decompressed objects are scanned for identifying strings.

Requirements: perl, MiKTeX/TeX Live pdflatex + bibtex on PATH, Python with pymupdf.
"""
import argparse
import difflib
import getpass
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER = ROOT / "paper" / "abc2027_ieee"

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--old-rev", default="cd48e96", help="git revision of the submitted manuscript")
ap.add_argument("--latexdiff", default=str(HERE / "vendor" / "latexdiff" / "latexdiff-so"))
ap.add_argument("--work", default=str(ROOT / "tmp" / "review165_red"), help="build directory (recreated)")
ap.add_argument("--out", default=str(ROOT / "output" / "submit_cmt"))
ap.add_argument("--supplement", default=str(ROOT / "supplementary" / "review165" / "supplement_review165.pdf"))
ap.add_argument("--refs-page", type=int, default=16, help="page on which References must start (0: no check)")
ap.add_argument("--forbid", action="append", default=[], help="extra identifying string to scan for")
args = ap.parse_args()

work = Path(args.work)
out_dir = Path(args.out)
RED = 0xFF0000
# pdfTeX: no PTEX.* keys (file names, banner, info of included PDFs), no dates, fixed trailer ID
PDFTEX_ANON = r"\pdfsuppressptexinfo=-1\relax\pdfinfoomitdate=1\relax\pdftrailerid{}" + "\n"
failures = []


def check(ok, msg):
    print(("  PASS  " if ok else "  FAIL  ") + msg)
    if not ok:
        failures.append(msg)


def run(cmd, timeout=600):
    r = subprocess.run(cmd, cwd=work, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
    return r.returncode


def latex(job, bib):
    for ext in (".aux", ".bbl", ".pdf"):
        (work / (job + ext)).unlink(missing_ok=True)
    run(["pdflatex", "-interaction=nonstopmode", job + ".tex"])
    if bib:
        run(["bibtex", job])
    run(["pdflatex", "-interaction=nonstopmode", job + ".tex"])
    run(["pdflatex", "-interaction=nonstopmode", job + ".tex"])
    pdf = work / (job + ".pdf")
    if not pdf.exists():
        sys.exit(f"pdflatex failed for {job}.tex, see {work / (job + '.log')}")
    errs = [l for l in (work / (job + ".log")).read_text(encoding="latin-1").splitlines() if l.startswith("!")]
    if errs:
        print(f"  note: {job}.log has {len(errs)} TeX error line(s), first: {errs[0]}")
    return pdf


# ---------------------------------------------------------------- 1. inputs
print("1. inputs")
if work.exists():
    shutil.rmtree(work)
work.mkdir(parents=True)
for p in PAPER.iterdir():
    if p.is_file() and p.suffix in (".tex", ".bib", ".bst", ".sty", ".cls"):
        shutil.copy2(p, work / p.name)
for d in ("figures", "tables"):
    if (PAPER / d).is_dir():
        shutil.copytree(PAPER / d, work / d)
old_src = subprocess.run(["git", "show", f"{args.old_rev}:paper/abc2027_ieee/main.tex"], cwd=ROOT,
                         capture_output=True, check=True).stdout.decode("utf-8")
# LF everywhere: a CRLF checkout (core.autocrlf) makes latexdiff leave stray \r inside lines
old_src = old_src.replace("\r\n", "\n")
(work / "old.tex").write_text(old_src, encoding="utf-8", newline="\n")
new_src = (work / "main.tex").read_text(encoding="utf-8").replace("\r\n", "\n")
(work / "main.tex").write_text(new_src, encoding="utf-8", newline="\n")
print(f"  old: {args.old_rev}:paper/abc2027_ieee/main.tex, new: {PAPER / 'main.tex'}")

# ---------------------------------------------------------------- 2. latexdiff
print("2. latexdiff")
cfg = r"PICTUREENV=(?:picture|DIFnomarkup|tabular|tikzpicture)[\w\d*@]*"
r = subprocess.run(["perl", args.latexdiff, "--type=CFONT", "--math-markup=whole", "--graphics-markup=none",
                    "--disable-citation-markup", "--config=" + cfg, "old.tex", "main.tex"],
                   cwd=work, capture_output=True, stdin=subprocess.DEVNULL, timeout=600)
t = r.stdout.decode("utf-8").replace("\r", "")  # CRLF from perl or a CRLF checkout of latexdiff-so
if r"\begin{document}" not in t:
    sys.exit("latexdiff failed:\n" + r.stderr.decode("utf-8", "replace")[-2000:])
(work / "diff_raw.tex").write_text(t, encoding="utf-8", newline="\n")
head, body = t.split(r"\begin{document}", 1)

# red additions that start their colour only inside a paragraph; deletions print nothing
ADDTEX = (r"\makeatletter" "\n"
          r"\DeclareRobustCommand{\DIFaddtex}[1]{\ifvmode\expandafter\DIF@vadd\else\expandafter\DIF@hadd\fi{#1}}" "\n"
          r"\long\def\DIF@hadd#1{{\color{red}#1}}" "\n"
          # keep \clubpenalty set by \@afterheading when the group closes before the paragraph ends
          r"\long\def\DIF@vadd#1{{\everypar\expandafter{\the\everypar\color{red}}#1\xdef\DIF@cp{\the\clubpenalty}}\clubpenalty\DIF@cp\relax}" "\n"
          r"\makeatother")
old_add = r"\providecommand{\DIFaddtex}[1]{{\protect\color{blue} \sf #1}} %DIF PREAMBLE"
old_del = r"\providecommand{\DIFdeltex}[1]{{\protect\color{red} \scriptsize #1}} %DIF PREAMBLE"
assert old_add in head and old_del in head, "latexdiff preamble changed; update make_red.py"
head = head.replace(old_add, ADDTEX).replace(old_del, r"\providecommand{\DIFdeltex}[1]{}")

# deletion blocks: old-only material, printed as nothing anyway
n_del = len(re.findall(r"\\DIFdelbegin(?:FL)? ", body))
body = re.sub(r"\\DIFdelbeginFL .*?\\DIFdelendFL ", "", body, flags=re.S)
body = re.sub(r"\\DIFdelbegin .*?\\DIFdelend ", "", body, flags=re.S)
assert "\\DIFdelbegin" not in body and "\\DIFdelend" not in body, "unpaired deletion markers"


# empty begin/end markers of additions (with latexdiff's separator space); keep a control
# word apart from a following letter
def drop_marker(m):
    before = body_ref[0][max(0, m.start() - 40):m.start()]
    nxt = body_ref[0][m.end():m.end() + 1]
    return "{}" if re.search(r"\\[A-Za-z@]+$", before) and re.match(r"[A-Za-z@]", nxt) else ""


# a paragraph break that ends an addition would leave the colour reset in the vertical list
body = re.sub(r"\n(?:[ \t]*\n)+\}(?=\\DIFaddend(?:FL)? )", "}\n\n", body)
body_ref = [body]
body = re.sub(r"\\DIFadd(?:begin|end)(?:FL)? ", drop_marker, body)
n_add = body.count("\\DIFadd")


# latexdiff can still differ from the new source in whitespace (e.g. "neighbo\DIFadd{u}rhood ."
# for "neighbourhood."): unwrap \DIFadd{...}, compare with the new source token by token and
# repair whitespace-only differences in place; report anything else
def unwrap_map(s):
    """Indices of s that are content, i.e. not a \\DIFadd{ opener or its closing brace."""
    skip = set()
    for m in re.finditer(r"\\DIFadd(?:FL)?\{", s):
        depth, j = 0, m.end() - 1
        while j < len(s):
            if s[j] == "\\":
                j += 2
                continue
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            if depth == 0:
                break
            j += 1
        skip.update(range(m.start(), m.end()))
        skip.add(j)
    return [i for i in range(len(s)) if i not in skip]


def tokens(s):
    return [(m.start(), m.end(), m.group()) for m in re.finditer(r"\s+|\w+|[^\w\s]", s)]


keep = unwrap_map(body)
plain = "".join(body[i] for i in keep)
new_body = new_src.replace("\r\n", "\n").split(r"\begin{document}", 1)[1]
tp, tn = tokens(plain), tokens(new_body)
edits, other = [], []
sm = difflib.SequenceMatcher(None, [x[2] for x in tp], [x[2] for x in tn], autojunk=False)
for op, i1, i2, j1, j2 in sm.get_opcodes():
    if op == "equal":
        continue
    a = "".join(x[2] for x in tp[i1:i2])
    b = "".join(x[2] for x in tn[j1:j2])
    if a.strip() or b.strip():
        other.append((a, b))
        continue
    s = tp[i1][0] if i1 < len(tp) else len(plain)
    e = tp[i2 - 1][1] if i2 > i1 else s
    pos = [keep[k] for k in range(s, e)]
    at = keep[s] if s < len(keep) else len(body)
    edits.append((at, pos, b))
for at, pos, b in sorted(edits, key=lambda x: -x[0]):
    chars_ = list(body)
    for k in sorted(pos, reverse=True):
        del chars_[k]
    body = "".join(chars_[:at] + list(b) + chars_[at:])
print(f"  whitespace repairs against the new source: {len(edits)}"
      + "".join(f"\n    note: non-whitespace difference {a!r} -> {b!r}" for a, b in other[:10]))

# tables whose body is not in the submitted version: whole table red
def norm(s):
    return re.sub(r"\s+", " ", s).strip()


old_tabulars = {norm(m) for m in re.findall(r"\\begin\{tabular\}.*?\\end\{tabular\}", old_src, re.S)}
red_tables = []


def colour_table(m):
    tabs = re.findall(r"\\begin\{tabular\}.*?\\end\{tabular\}", m.group(0), re.S)
    if tabs and any(norm(x) not in old_tabulars for x in tabs):
        lab = re.search(r"\\label\{([^}]*)\}", m.group(0))
        red_tables.append(lab.group(1) if lab else "?")
        return m.group(1) + "\\color{red}" + m.group(2)
    return m.group(0)


body = re.sub(r"(\\begin\{table\*?\}(?:\[[^\]]*\])?)(.*?\\end\{table\*?\})", colour_table, body, flags=re.S)
t = PDFTEX_ANON + head + r"\begin{document}" + body
# close a red group before the paragraph break, not after it: a group that ends in vertical mode
# leaves a colour special there, which adds a page-break point before the next heading
t = re.sub(r"(\n[ \t]*\n)\}", r"}\1", t)
(work / "red.tex").write_text(t, encoding="utf-8", newline="\n")
print(f"  {n_del} deletion blocks removed, {n_add} \\DIFadd groups, tables in red: {', '.join(red_tables)}")

# ---------------------------------------------------------------- 3. build
print("3. pdflatex + bibtex + pdflatex x2 (clean, red, letter)")
clean_pdf = latex("main", bib=True)
red_pdf = latex("red", bib=True)
letter_src = (work / "response_letter.tex").read_text(encoding="utf-8")
(work / "letter.tex").write_text(PDFTEX_ANON + letter_src, encoding="utf-8")
letter_pdf = latex("letter", bib="\\bibliography" in letter_src)

# ---------------------------------------------------------------- 4. acceptance checks
print("4. acceptance checks (red.pdf vs fresh build of the clean main.tex)")
C, R = pymupdf.open(clean_pdf), pymupdf.open(red_pdf)


def chars(page):
    """Non-space characters in reading order with their colour."""
    res = []
    for b in page.get_text("rawdict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                res += [(c["c"], s["color"]) for c in s["chars"] if not c["c"].isspace()]
    return res


def lines(page):
    """Text lines grouped by baseline (robust to span splits caused by colour changes)."""
    rows = {}
    for w in page.get_text("words"):
        rows.setdefault(round(w[3]), []).append(w)
    return [(y, " ".join(w[4] for w in sorted(ws, key=lambda w: w[0]))) for y, ws in sorted(rows.items())]


def refs_page(doc):
    for i, p in enumerate(doc):
        if any(txt == "References" for _, txt in lines(p)):
            return i + 1
    return None


check(len(R) == len(C), f"same page count: red {len(R)}, clean {len(C)}")
rc, rr = refs_page(C), refs_page(R)
check(rc == rr, f"References start on the same page: red {rr}, clean {rc}")
if args.refs_page:
    check(rr == args.refs_page, f"References start on page {args.refs_page} (15-page body)")
txt_c = re.sub(r"\s+", " ", "".join(p.get_text() for p in C))
txt_r = re.sub(r"\s+", " ", "".join(p.get_text() for p in R))
check(txt_c == txt_r, "whole text equal after whitespace normalisation")
bad_text, bad_ends, bad_lines, bad_colour, n_red, n_all = [], [], [], [], 0, 0
for i in range(min(len(C), len(R))):
    cc, cr = chars(C[i]), chars(R[i])
    if [c for c, _ in cc] != [c for c, _ in cr]:
        bad_text.append(i + 1)
    else:
        for (_, kc), (_, kr) in zip(cc, cr):
            n_all += 1
            n_red += kr == RED
            if kr != kc and kr != RED:
                bad_colour.append(i + 1)
                break
    lc, lr = lines(C[i]), lines(R[i])
    if [x for _, x in lc][-3:] != [x for _, x in lr][-3:]:
        bad_ends.append(i + 1)
    if [y for y, _ in lc] != [y for y, _ in lr]:
        bad_lines.append(i + 1)
check(not bad_text, "same characters on every page" + (f" (differs on pages {bad_text})" if bad_text else ""))
check(not bad_ends, "every page ends with the same lines" + (f" (differs on pages {bad_ends})" if bad_ends else ""))
check(not bad_lines, "same line positions on every page" + (f" (differs on pages {bad_lines})" if bad_lines else ""))
check(not bad_colour, "every character keeps its clean colour or is red"
      + (f" (other colour on pages {bad_colour})" if bad_colour else ""))
check(n_red > 0, f"added text is red: {n_red} of {n_all} characters ({100 * n_red / max(n_all, 1):.0f}%)")
for i in sorted(set(bad_text + bad_ends + bad_lines))[:3]:
    a, b = [x for _, x in lines(C[i - 1])], [x for _, x in lines(R[i - 1])]
    k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
    print(f"    page {i}, first differing line {k + 1}:\n      clean: {a[k] if k < len(a) else '-'}"
          f"\n      red:   {b[k] if k < len(b) else '-'}")
print("  red characters per page: " + " ".join(
    f"{i + 1}:{sum(k == RED for _, k in chars(p))}" for i, p in enumerate(R)))
png = work / "png"
png.mkdir()
for i in sorted({0, 2, 7, len(R) // 2, (rr or 1) - 2} & set(range(len(R)))):
    R[i].get_pixmap(dpi=80).save(png / f"red_p{i + 1:02d}.png")
print(f"  page renders for a visual check: {png}")

# ---------------------------------------------------------------- 5. upload files
IDENT = [s for s in {getpass.getuser() and "Users/" + getpass.getuser(),
                     getpass.getuser() and "Users\\" + getpass.getuser(),
                     str(Path.home()), str(ROOT)} if s]
for key in ("user.name", "user.email"):
    v = subprocess.run(["git", "config", key], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if v:
        IDENT.append(v)
for line in subprocess.run(["git", "log", "--format=%an%n%ae"], cwd=ROOT, capture_output=True,
                           text=True).stdout.splitlines():
    if line.strip() and line.strip() not in IDENT:
        IDENT.append(line.strip())
IDENT += args.forbid
EMAIL = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def anonymise_save(doc, path, title=""):
    doc.set_metadata({"author": "", "creator": "", "producer": "", "title": title, "subject": "",
                      "keywords": "", "creationDate": "", "modDate": "", "trapped": ""})
    doc.del_xml_metadata()
    typ, info = doc.xref_get_key(-1, "Info")
    if typ == "xref":  # explicit empty strings rather than absent keys
        for k in ("Author", "Creator", "Producer"):
            doc.xref_set_key(int(info.split()[0]), k, "()")
    for x in range(1, doc.xref_length()):
        for k in doc.xref_get_keys(x):
            if k.startswith("PTEX."):
                doc.xref_set_key(x, k, "null")
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path, garbage=4, deflate=True, clean=True)
    doc.close()


def scan(path):
    """Identifying strings in the raw file and in every decompressed object."""
    d = pymupdf.open(path)
    fonts = set()  # embedded font programs carry their designers' copyright e-mails
    for x in range(1, d.xref_length()):
        for k in ("FontFile", "FontFile2", "FontFile3"):
            typ, val = d.xref_get_key(x, k)
            if typ == "xref":
                fonts.add(int(val.split()[0]))
    blobs = [(path.read_bytes(), False)]
    for x in range(1, d.xref_length()):
        blobs.append((d.xref_object(x, compressed=False).encode("latin-1", "replace"), False))
        if d.xref_is_stream(x):
            try:
                blobs.append((d.xref_stream(x) or b"", x in fonts))
            except Exception:
                pass
    meta = d.metadata
    d.close()
    hits, font_mails = set(), set()
    for s in IDENT:
        for enc in (s.encode("utf-8"), s.encode("utf-16-be")):
            if any(enc.lower() in b.lower() for b, _ in blobs):
                hits.add(s)
    for b, is_font in blobs:
        (font_mails if is_font else hits).update(m.decode("latin-1") for m in EMAIL.findall(b))
    if font_mails:
        print(f"  note: {path.name}: e-mails inside embedded font programs (font copyright): {sorted(font_mails)}")
    return meta, sorted(hits)


print("5. upload files")
up = out_dir / "165_revised_manuscript_with_responses.pdf"
if failures:  # never leave a stale upload file next to a failed build
    up.unlink(missing_ok=True)
    print(f"\nNOT WRITTEN: {len(failures)} acceptance check(s) failed (see {work}); {up.name} removed.")
    sys.exit(1)
for page in R:  # named-destination links (refs, citations) would be lost by insert_pdf
    for ln in page.get_links():
        if ln["kind"] == pymupdf.LINK_NAMED and ln.get("page", -1) >= 0:
            page.delete_link(ln)
            page.insert_link({"kind": pymupdf.LINK_GOTO, "from": ln["from"], "page": ln["page"],
                              "to": ln["to"], "zoom": 0})
doc = pymupdf.open()
doc.insert_pdf(R)
n_red_pages = len(doc)
doc.insert_pdf(pymupdf.open(letter_pdf))
toc = R.get_toc(simple=True) + [[1, "Response to the reviewers", n_red_pages + 1]]
doc.set_toc(toc)
anonymise_save(doc, up, title=R.metadata.get("title", ""))
sup = out_dir / "165_revision_supplement.pdf"
anonymise_save(pymupdf.open(args.supplement), sup)
for p in (up, sup):
    meta, hits = scan(p)
    d = pymupdf.open(p)
    n, mb = len(d), p.stat().st_size / 2 ** 20
    d.close()
    check(mb <= 20, f"{p.name}: {n} pages, {mb:.1f} MB (<= 20 MB)")
    check(not any(meta.get(k) for k in ("author", "creator", "producer")),
          f"{p.name}: Author/Creator/Producer empty {[meta.get(k) for k in ('author', 'creator', 'producer')]}")
    check(not hits, f"{p.name}: no identifying strings ({len(IDENT)} names/paths + e-mail pattern)"
          + (f" FOUND {hits}" if hits else ""))
print(f"  manuscript pages 1-{n_red_pages}, response letter from page {n_red_pages + 1}")
if failures:
    for p in (up, sup):
        p.unlink(missing_ok=True)
    sys.exit(f"\n{len(failures)} check(s) failed; upload files removed.")
print(f"\nALL CHECKS PASSED\n  {up}\n  {sup}")
