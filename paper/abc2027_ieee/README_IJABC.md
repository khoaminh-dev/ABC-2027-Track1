# Anonymous IJABC manuscript: paper 165

This project uses the user-supplied `Template_IJABC.zip`: a one-column,
10-point article with IJABC running headers and a single-column `plain`
bibliography. Margins and body font size have not been reduced.

## Current revision: 14 November 2026

The manuscript follows the correction email's requested sections:
Introduction, Related Works, Methodology, Results, Discussion, and Conclusion.
Related Works is developed under four topics: radar representations, continuous
recognition and event localization, temporal convolutions and multiscale context,
and ensemble prediction and event acceptance. Each topic synthesizes prior work
and explains its relationship to the proposed method.
Data characteristics and the experimental protocol are inside Methodology.
All 24 bibliography entries are cited. The rendered manuscript has 15 pages,
including references, within the correction email's 10--15 page range.
The earlier 8--10 page constraint is superseded by that email for this revision.

The three vector figures show the approved pipeline, CNN--TCN architecture,
and results plots. Figure 2 excludes two redundant, small-font footer notes;
its diagram connections and tensor dimensions are unchanged. Training Protocol
uses ordinary prose for annotation flags rather than monospaced field names.
Large dashed section frames have not been restored.
The primary F1 is displayed as 0.83204 in prose and 0.8320 in tables.
Full precision is retained in machine-readable experimental records.
Reported numerical results and the deployed model/policy are unchanged.

## Build and edit

Upload `165_source.zip` to Overleaf and select `main.tex`.
The source archive contains `main.tex`, `format.tex`, `references.bib`, and
the three PDFs in `figures/`. Use pdfLaTeX with BibTeX.
Local verification uses Tectonic 0.17.0 with its BibTeX pass.

## Files to upload to CMT

- Main paper: `165.pdf`.
- Supplementary Material: `165.zip`, containing the runnable method code,
  six frozen checkpoints, configurations, and verification reports.
- `165_source.zip` is the LaTeX editing project, not the runnable supplement.

The main PDF is anonymous and its author metadata is empty. Enter author and
team information only in CMT's corresponding fields, with each author's approval.
Supplementary material must be uploaded through CMT, as the correction email
requires. Upload status and the CMT Authors list cannot be verified from the
local source bundle.

Unpublished organizer-specific references are not fabricated. The hidden test
score remains unavailable; reported metrics use the official validation split.
