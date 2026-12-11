# Paper 165 revision: Figures 1 and 2 (WP-D1)

Plan: `reports/research/review_165_revision_plan.md` (branch `review165`), WP-D1.

| File | Purpose |
|---|---|
| `paper/abc2027_ieee/figures/fig01_pipeline_ijabc.tex` | Fig. 1, offline pipeline, TikZ |
| `paper/abc2027_ieee/figures/fig02_architecture_clean.tex` | Fig. 2, CNN–TCN + context architecture, TikZ |
| `paper/abc2027_ieee/figures/fig_style.tex` | Shared colours, box and arrow styles |
| `build_figures.py` | Compiles both with pdflatex; the PDFs replace `fig01_pipeline_ijabc.pdf` and `fig02_architecture_clean.pdf` (same names, `main.tex` unchanged); writes 300 dpi previews to `previews/` |
| `real_example_panel.py` | Optional real-data panel `figures/fig01b_real_example.pdf` (not referenced by `main.tex`) |

```bash
python scripts/review165_figures/build_figures.py          # fig01 + fig02
python scripts/review165_figures/real_example_panel.py     # needs the main checkout's data (read-only)
```

Both figures are drawn at the `main.tex` text width (345 pt), so `width=\linewidth` includes them
at scale ≈ 1 and the box text stays 7 pt Computer Modern, the paper's font.

Checked against the code:
- Fig. 2 follows `supplementary/training_steps/03_backbone.py` and `08_context_model.py`:
  `f = fusion(encoder(x))`, `f = f + context_gain * context_encoder(c)`, then `temporal`, `head`.
  The addition sits between radar fusion and the TCN and receives both `f_t` and `γ g(c_t)`.
- Fig. 1: decoders, thresholds, blend weights, gate (`min_j u_j ≥ 0.20` at `p ≥ 0.35`) and
  ranking scores follow `supplementary/src/inference.py` (`EF_DECODERS`, `ef_predictions`).
  The descriptor box receives `x` (profile `U`) and `f` (energy `E`), as in §3.4.
- `real_example_panel.py` rebuilds the fused events from the six member probabilities and
  asserts they equal `supplementary/results/validation_rtx3050/validation_5columns.csv` for all
  five validation streams before plotting (members 0–3 base, 4–5 context).

Excerpt shown by the panel: `val_04`, 148–178 s. Fall at 153.00–155.66 s has no anchor
(`p_A` stays below 0.80) and is recovered by a proposal accepted with `u = (0.40, 0.60)`; the next
proposal (155.30–156.92 s) is rejected by the gate (`u_2 = 0`); at 172.56–174.30 s the anchor is
kept and the overlapping proposal is rejected.
