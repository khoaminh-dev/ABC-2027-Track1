# IJABC manuscript source

This is the current anonymous manuscript converted from IEEEtran using the
supplied `paper/Template_IJABC.zip`. The working directory keeps its historical
name; `main.tex` now uses the one-column article class and `format.tex`.

## Overleaf

Upload `ABC2027_IJABC_20261110.zip` as a new project and select `main.tex`.
The package includes `format.tex`, `references.bib`, and the three referenced
vector PDF figures (pipeline, architecture, and results). Standard pdfLaTeX with BibTeX is sufficient on Overleaf;
local verification used Tectonic 0.17.0, including its BibTeX pass.

## Conversion and verification

- Kept the approved scientific scope and reported numerical results while
  shortening repeated explanations to meet the 8--10 page submission limit.
- Added the official `ignore_flagged`/`--ignore-flagged` scoring rule and the
  acquisition-context limitation described in the organizer README.
- Data characteristics include the recording setup, concatenated streams with
  0.2-s crossfades, and subject separation within each source corpus, as
  documented in the organizer README v1.1.
- Restored escaped LaTeX commands and mathematical notation, including the
  proposal gate and ranking equations.
- Retained the article template's default text area and paper size.
- Used Arabic section numbers, centered 10-point captions, IJABC running
  headers, a wrapped running-title footer, and the template's `plain` bibliography.
- Uses five semicolon-separated keywords and the existing slide-derived
  three-stage pipeline overview adapted to the article page size.
- Reports the primary results, matched-seed controls, event-gate comparison,
  limitations, and reproducibility details.
- All literature DOI/arXiv links are embedded as clickable links in the PDF.

The current rendering is 10 pages including references and uses the IJABC
article layout without shrinking margins or fonts. The PDF is anonymized:
the author line is `Anonymous submission`, PDF author metadata is empty, and
no author or affiliation appears in the manuscript. Enter the real authors
and affiliations separately in CMT only after every coauthor has approved.
The exact LOPDO-evaluation and challenge-summary references remain pending
organizer information; no substitute entries were invented.

The original pre-conversion source is retained locally as
`main_before_ijabc_20261109.tex.bak` (not included in the upload ZIP).
