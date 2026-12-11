# Paper 165 revision: ablation runs

Plan and rationale: `reports/research/review_165_revision_plan.md` (WP-B).

| File | Purpose |
|---|---|
| `abl_common.py` | Recipe constants, features/descriptors and CNN-TCN copied from `supplementary/training_steps`, plus the ablation arms and the 26-run priority list |
| `abl_prepare.py` | One-off cache: normalized inputs (`xnorm`, `xmag`), targets, standardized context; checks train RMS and context scaler against the frozen `pipeline.json` |
| `abl_train.py` | One run (arm, seed): 30 epochs, fixed D08 checkpoint selection, per-epoch validation probabilities, resumable |
| `abl_queue.py` | K parallel runs on one machine, `--shard i/n` to split across sessions |
| `abl_aggregate.py` | Per-run summaries, paired deltas to the same-seed control, five-seed context-control test (`ablation_summary.json`) |

Arms: `control`, `context` (5 seeds each), `ctx_shuffled` (10 s block-shuffled
descriptors, matched capacity), `wide_control` (hidden 99, about 346k params),
`ctx_noU` (no profile features), `ctx_past` (past-only descriptors), `ctx_h1`,
`ctx_noxradar`, `ctl_iq4` (I and Q as channels), `ctl_mag` (magnitude).

```bash
python abl_prepare.py --data-root DATA --cache CACHE --workers 10 \
    --reference-pipeline supplementary/checkpoints/best_083204/base_models/pipeline.json
python abl_queue.py --data-root DATA --cache CACHE --out OUT --slots 5 --shard 0/2
python abl_aggregate.py --out OUT --json OUT/ablation_summary.json
```

Deviations from the original training code, applied identically to every new run:
inputs are read from a precomputed normalized cache (elementwise identical values),
DataLoader workers are used (the sampler is seeded per window, so windows are
unchanged), and validation inference uses batch 32 instead of 8 (tiny numerical
differences possible). New runs are compared only with each other, never with the
historical checkpoints trained on a T4.

## Results (2026-12-11)

All 26 runs finished on one Colab L4 (two shards, 5-6 parallel runs, about 44 min
each, no failures). Summaries, histories, configs and logs are in
`reports/research/review165_ablation/runs/`; per-run validation probabilities
(`best_val_probabilities.npz`) are kept out of git and stay on Drive
(`ABC2027/review165_ablation`). `reports/research/review165_ablation/make_table.py`
builds Table 3 of the manuscript from `runs/ablation_summary.json`.

## CMT upload files (red-marked revision + responses, supplement)

One command, from the repository root, rebuilds both upload files from whatever
`paper/abc2027_ieee/main.tex` and `response_letter.tex` are current (rerun it after
every change to the manuscript, e.g. after merging the redrawn figures):

```bash
python scripts/review165/make_red.py
```

Writes `output/submit_cmt/165_revised_manuscript_with_responses.pdf` (red-marked
manuscript, then the response letter) and `output/submit_cmt/165_revision_supplement.pdf`
(copy of `supplementary/review165/supplement_review165.pdf`). Needs perl, pdflatex and
bibtex (MiKTeX) on PATH and Python with `pymupdf`; takes about 20 s. Build files go to
`tmp/review165_red/` (git-ignored), including `png/` renders of a few red pages.

How the red version is made (`make_red.py` docstring has the details):

- `latexdiff-so` 1.4.0 from CTAN, vendored in `vendor/latexdiff/` (GPL-3, see `COPYING`;
  MiKTeX's own `latexdiff.exe` hangs), compares the submitted source
  (`git show cd48e96:paper/abc2027_ieee/main.tex`) with the current one.
- The markup is made layout-neutral instead of patched: deletion blocks and the empty
  begin/end markers are removed, so the source is exactly the new `main.tex` with added
  text in `\DIFadd{...}`; remaining whitespace differences from latexdiff
  (e.g. `neighbo\DIFadd{u}rhood .`) are repaired against the new source; `\DIFadd` starts
  its red colour only inside a paragraph, so no colour node enters the vertical list
  (that is what stranded headings at page bottoms before). No `\newpage` is inserted.
- Tables whose `tabular` body is not in the submitted version are red as a whole
  (currently Tables 1-5). Redrawn figures cannot be coloured; their captions are diffed.

The script refuses to write the upload file unless, compared with a fresh build of the
clean `main.tex`: the page count is equal, References start on the same page and on
page 16 (`--refs-page`), every page has the same characters (so deleted text is
invisible and every page ends with the same lines), every page has its lines at the same
positions, and every character keeps its clean colour or is red. Both upload files get
empty Author/Creator/Producer, no XMP and no `PTEX.*` keys (included-file names), and their
raw and decompressed objects are scanned for the git user name/e-mail, commit authors,
home and repository paths (`Users/<user>`) and any e-mail address outside embedded font
programs (the CM-Super fonts carry their designer's address). Options: `--old-rev`,
`--forbid STRING` (extra string to scan for), `--work`, `--out`, `--latexdiff`.
