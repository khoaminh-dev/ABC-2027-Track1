# WP-B ablation results (Paper 165 revision)

26 retrained models (10 arms; control and context with 5 seeds, the other arms with
seeds 2027 and 3407), recipe and code in `scripts/review165/`.

| File | Content |
|---|---|
| `runs/<arm>_s<seed>/` | `summary.json`, `history.csv` (per-epoch metrics), `config.json` |
| `runs/logs/` | training logs |
| `runs/ablation_summary.json` | output of `abl_aggregate.py` |
| `make_table.py` | builds `ablation_rows.tex` (Table 3 rows) and `ablation_numbers.json` |

Main results (selected checkpoint, mean paired difference to the same-seed control):

| Arm | Delta (pp) |
|---|---|
| Context, 5 seeds | +4.49, 95% t-interval [+1.54, +7.44], 5/5 seeds, sign test p = 0.0625 |
| Capacity-matched control | -1.08 |
| Shuffled context | -2.07 |
| Context without U | +6.32 |
| Past-only context | -1.48 |
| Single 1 s horizon | -0.05 |
| No cross-radar terms | +4.45 |
| Magnitude input (control) | +3.63 |
| I/Q as channels (control) | -3.73 |

Seed standard deviation of one configuration: 1.2-1.8 points, so two-seed
differences below about 3 points are unresolved.
