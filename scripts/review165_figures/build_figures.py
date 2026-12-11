"""Compile the TikZ sources of Figures 1-2 (paper 165) and render PNG previews.

Sources: paper/abc2027_ieee/figures/fig01_pipeline_ijabc.tex, fig02_architecture_clean.tex
(shared style fig_style.tex). Each is compiled with pdflatex in a temporary folder, and the PDF
replaces the file of the same name next to the source. main.tex includes both at width=\\linewidth,
which is scale 1 because both are drawn 345 pt wide.
Previews (PNG, 300 dpi) go to scripts/review165_figures/previews/.

Usage:  python scripts/review165_figures/build_figures.py [fig01 fig02 ...]
Needs pdflatex and pdftoppm (MiKTeX or TeX Live) on PATH.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "paper" / "abc2027_ieee" / "figures"
PREVIEW_DIR = Path(__file__).resolve().parent / "previews"
FIGURES = {
    "fig01": "fig01_pipeline_ijabc",
    "fig02": "fig02_architecture_clean",
}
TEXT_WIDTH_PT = 345.0  # \textwidth of main.tex (article, 10 pt)


def run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, errors="replace")


def page_width_pt(pdf: Path) -> float:
    out = run(["pdfinfo", str(pdf)], pdf.parent).stdout
    for line in out.splitlines():
        if line.startswith("Page size:"):
            return float(line.split()[2])
    return float("nan")


def build(stem: str) -> None:
    src = FIG_DIR / f"{stem}.tex"
    if not src.exists():
        print(f"skip {stem}: no source")
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name in (src.name, "fig_style.tex"):
            shutil.copy2(FIG_DIR / name, tmp / name)
        for extra in FIG_DIR.glob(f"{stem}_*.dat"):
            shutil.copy2(extra, tmp / extra.name)
        res = run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", src.name], tmp)
        pdf = tmp / f"{stem}.pdf"
        log = (tmp / f"{stem}.log").read_text(errors="replace") if (tmp / f"{stem}.log").exists() else ""
        if res.returncode != 0 or not pdf.exists():
            print(res.stdout[-3000:])
            raise SystemExit(f"pdflatex failed for {stem}")
        bad = [l for l in log.splitlines() if l.startswith(("Overfull", "Underfull", "! ", "LaTeX Warning"))]
        for line in bad:
            print(f"  {stem}: {line}")
        shutil.copy2(pdf, FIG_DIR / pdf.name)
        PREVIEW_DIR.mkdir(exist_ok=True)
        run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(pdf), str(PREVIEW_DIR / stem)], tmp)
        width = page_width_pt(FIG_DIR / pdf.name) * 72.27 / 72.0  # pdfinfo reports bp
        print(f"{stem}.pdf: width {width:.1f} pt (text width {TEXT_WIDTH_PT:.0f} pt, "
              f"scale at width=\\linewidth {TEXT_WIDTH_PT / width:.3f})")


def main(argv: list[str]) -> None:
    keys = argv or ["fig01", "fig02"]
    for key in keys:
        build(FIGURES.get(key, key))


if __name__ == "__main__":
    main(sys.argv[1:])
