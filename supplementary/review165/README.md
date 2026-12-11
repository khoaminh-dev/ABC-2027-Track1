# Revision addendum (Paper 165)

`supplement_review165.pdf` collects the analyses the revised paper cites as
"supplement": resampling-unit sensitivity and paired differences (A1), per-stream
results (A2), selection-adjusted estimate (A3), epoch summaries (A4), conventional
fusion baselines (A5), look-ahead and CPU runtime (A6), gate grid (A7), shortcut
checks and descriptor occlusion (A8), rejected proposals (A9), the out-of-selection
replication with retrained context members (A10), and all 26 retrained ablation runs.

- `code/analysis/`: scripts A1-A10 (inputs: the frozen checkpoints and validation streams)
- `code/ablation/`: cache preparation, training, queue, aggregation and Table 3 builder
- `results/`: JSON outputs of every script
- `tables/`: LaTeX tables and figures included in the PDF

## Integrity

The frozen challenge submission is sealed by `../MANIFEST.sha256` and is unchanged
by this revision (`python verify_package.py` in the package root). The files of this
addendum are listed in `REVIEW165_MANIFEST.sha256`; check them with
`python review165/verify_review165.py`.
