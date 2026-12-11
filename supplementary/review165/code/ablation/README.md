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
