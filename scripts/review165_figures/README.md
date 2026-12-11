# Paper 165 revision: Figures 1 and 2 (WP-D1)

Plan: `reports/research/review_165_revision_plan.md` (branch `review165`), WP-D1.

| File | Purpose |
|---|---|
| `paper/abc2027_ieee/figures/fig01_pipeline_ijabc.tex` | Fig. 1: anchor lane and proposal lane, timeline example, legend (TikZ) |
| `paper/abc2027_ieee/figures/fig02_architecture_clean.tex` | Fig. 2: one network on one row, context branch into ⊕ from below, residual-block inset (TikZ) |
| `paper/abc2027_ieee/figures/fig_style.tex` | Shared palette, box/arrow styles and legend macros |
| `build_figures.py` | Compiles both with pdflatex; the PDFs replace `fig01_pipeline_ijabc.pdf` and `fig02_architecture_clean.pdf`; writes 300 dpi previews to `previews/` |
| `verify_figures.py` | Measures the figures as printed in `main.pdf` (or standalone): glyph sizes, text overlaps, text-to-line clearance (≥ 1 mm), box gaps (≥ 2 mm), size; `--previews` writes 100 % and greyscale crops |
| `real_example_panel.py` | Optional real-data panel `figures/fig01b_real_example.pdf` (not referenced by `main.tex`) |

```bash
python scripts/review165_figures/build_figures.py fig01 fig02
python scripts/review165_figures/verify_figures.py paper/abc2027_ieee/main.pdf --previews scripts/review165_figures/previews
python scripts/review165_figures/real_example_panel.py     # needs the main checkout's data (read-only)
```

Both figures are drawn at their printed size: 345 pt wide (the `main.tex` text width), at most
155 pt (Fig. 1) and 100 pt (Fig. 2) tall, and `main.tex` includes them with `width=\linewidth`,
i.e. at scale 1. Text is `\footnotesize` (8 pt), sub- and superscripts 6 pt.

Visual language (both figures): blue = base path, purple = context only, orange = event
acceptance, green = output, grey = input or rejected; solid arrows = shared by all networks,
dashed purple arrows = context networks only. Arrows are orthogonal, enter boxes at the middle of
a side and do not cross. Boxes hold names only; thresholds, formulas and layer sizes are in
Sections 3.3–3.6.

Checked against the code:
- Fig. 2 follows `supplementary/training_steps/03_backbone.py` and `08_context_model.py`:
  `f = fusion(encoder(x))`, `f = f + context_gain * context_encoder(c)`, then `temporal`, `head`.
  The addition sits between radar fusion and the TCN and receives both `f_t` and `γ g(c_t)`.
- Fig. 1: anchor decoder on `p_A = 0.75 p_B + 0.25 p_C`, proposal decoder on `p_C`, gate on the
  member probabilities `p_1^(c), p_2^(c)`, anchors kept unchanged by the fusion, as in
  `supplementary/src/inference.py` (`EF_DECODERS`, `ef_predictions`). All six networks receive `z`;
  the descriptors are computed from the raw signal `x` (§3.4). The timeline strip is a schematic
  example, not data.
- `real_example_panel.py` rebuilds the fused events from the six member probabilities and
  asserts they equal `supplementary/results/validation_rtx3050/validation_5columns.csv` for all
  five validation streams before plotting (members 0–3 base, 4–5 context).

Excerpt shown by the panel: `val_04`, 148–178 s. Fall at 153.00–155.66 s has no anchor
(`p_A` stays below 0.80) and is recovered by a proposal accepted with `u = (0.40, 0.60)`; the next
proposal (155.30–156.92 s) is rejected by the gate (`u_2 = 0`); at 172.56–174.30 s the anchor is
kept and the overlapping proposal is rejected.
