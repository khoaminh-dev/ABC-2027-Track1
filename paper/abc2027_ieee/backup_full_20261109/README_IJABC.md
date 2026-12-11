# IJABC manuscript source

This is the current manuscript converted from IEEEtran using the supplied
`paper/Template_IJABC.zip`. The working directory keeps its historical name;
`main.tex` now uses the one-column article class and `format.tex`.

## Overleaf

Upload `ABC2027_IJABC_20261109.zip` as a new project and select `main.tex`.
The package includes `format.tex`, `references.bib`, and the five referenced
vector PDF figures. Standard pdfLaTeX with BibTeX is sufficient on Overleaf;
local verification used Tectonic 0.17.0, including its BibTeX pass.

## Conversion and verification

- Preserved the approved Abstract, Introduction, and Related Work wording.
- Preserved the other substantive sections and reported numerical results.
- Restored escaped LaTeX commands and mathematical notation, using the prior
  clean manuscript to recover the proposal gate and ranking equations.
- Retained the article template's default text area and paper size.
- Used Arabic section numbers, centered 10-point captions, IJABC running
  headers, a wrapped running-title footer, and the template's `plain` bibliography.
- Reduced the keyword list to five, as required in the supplied template.
- Split the wide metrics table into two panels without dropping any values.
- Inserted the existing five vector figures and resolved the AdamW citation key.

The complete preserved-content rendering is 21 pages, including references.
It exceeds the previously checked ABC guideline of 8--12 pages. Content editing
is still needed before submission; margins and fonts were not compressed to
force a page limit. Author metadata remains `Anonymous submission`.
The exact LOPDO-evaluation and challenge-summary references remain pending
organizer information; no substitute entries were invented.

The original pre-conversion source is retained locally as
`main_before_ijabc_20261109.tex.bak` (not included in the upload ZIP).
