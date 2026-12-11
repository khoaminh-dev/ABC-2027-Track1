"""Summarize the 26 ablation runs (run where the run folders are).

  python abl_aggregate.py --out RUN_DIR --json ablation_summary.json

Per run: development-selected best epoch (fixed D08 rule), F1 at epoch 30,
mean F1 over epochs 11-30, TP/FP at the best epoch, parameters.
Per arm: paired difference to the control of the same seed under all three
summaries. Context vs control over all seeds: mean difference, t interval,
exact sign test.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ARMS = ["control", "context", "wide_control", "ctx_shuffled", "ctx_noU", "ctx_past",
        "ctx_h1", "ctx_noxradar", "ctl_mag", "ctl_iq4"]


def run_summary(d):
    h = pd.read_csv(d / "history.csv")
    cfg = json.loads((d / "config.json").read_text())
    s = json.loads((d / "summary.json").read_text())
    b = s["best"]["epoch"]
    late = h[(h.epoch >= 11) & (h.epoch <= 30)]
    row = h[h.epoch == b].iloc[0]
    return {"best": float(row["mean_event_f1"]), "best_epoch": int(b),
            "tp": int(row["tp@0.3"]), "fp": int(row["fp@0.3"]), "fn": int(row["fn@0.3"]),
            "fa_h": float(row["fa_per_hour@0.3"]),
            "f1_05": float(row["f1@0.5"]),
            "e30": float(h[h.epoch == 30].iloc[0]["mean_event_f1"]),
            "mean_11_30": float(late["mean_event_f1"].mean()),
            "fa_h_11_30": float(late["fa_per_hour@0.3"].mean()),
            "params": int(cfg["parameters"]), "gpu": cfg.get("gpu"),
            "epoch_f1": h["mean_event_f1"].round(5).tolist()}


def sign_test(d):
    d = [x for x in d if x != 0]
    k = sum(x > 0 for x in d)
    return float(stats.binomtest(k, len(d), 0.5).pvalue) if d else float("nan"), k, len(d)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--json", type=Path, required=True)
    a = p.parse_args()
    runs = {}
    for d in sorted(a.out.glob("*_s*")):
        if (d / "summary.json").is_file():
            arm, seed = d.name.rsplit("_s", 1)
            runs[(arm, int(seed))] = run_summary(d)
    res = {"runs": {f"{k[0]}_s{k[1]}": v for k, v in runs.items()}, "arms": {}, "context_vs_control": {}}
    for arm in ARMS:
        seeds = sorted(s for (x, s) in runs if x == arm)
        entry = {"seeds": seeds, "params": runs[(arm, seeds[0])]["params"] if seeds else None}
        for key in ["best", "e30", "mean_11_30", "fa_h", "fa_h_11_30", "f1_05"]:
            entry[key] = {str(s): runs[(arm, s)][key] for s in seeds}
            paired = [runs[(arm, s)][key] - runs[("control", s)][key] for s in seeds if ("control", s) in runs]
            entry[f"delta_{key}"] = float(np.mean(paired)) if paired and arm != "control" else None
        res["arms"][arm] = entry
    seeds = sorted(s for (x, s) in runs if x == "context" and ("control", s) in runs)
    for key in ["best", "e30", "mean_11_30"]:
        d = np.array([runs[("context", s)][key] - runs[("control", s)][key] for s in seeds])
        n = len(d)
        half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
        pval, k, m = sign_test(d.tolist())
        res["context_vs_control"][key] = {"seeds": seeds, "deltas": d.tolist(), "mean": float(d.mean()),
                                          "ci95_t": [float(d.mean() - half), float(d.mean() + half)],
                                          "wins": k, "n": m, "sign_test_p": pval}
    a.json.write_text(json.dumps(res, indent=1))
    print(f"{'arm':14s} {'params':>8s} " + " ".join(f"{s:>16d}" for s in [2027, 3407]) + "   d_best  d_mean11-30  d_e30")
    for arm in ARMS:
        e = res["arms"][arm]
        cells = " ".join(f"{e['best'].get(str(s), float('nan')):.3f}/{e['mean_11_30'].get(str(s), float('nan')):.3f}/{e['e30'].get(str(s), float('nan')):.3f}" for s in [2027, 3407])
        fmt = lambda v: "   --  " if v is None else f"{100 * v:+6.2f}"
        print(f"{arm:14s} {e['params'] or 0:8d} {cells}  {fmt(e['delta_best'])} {fmt(e['delta_mean_11_30'])} {fmt(e['delta_e30'])}")
    for key, v in res["context_vs_control"].items():
        print(f"context-control [{key}] seeds {v['seeds']}: mean {100 * v['mean']:+.2f} pp, "
              f"CI [{100 * v['ci95_t'][0]:+.2f}, {100 * v['ci95_t'][1]:+.2f}], wins {v['wins']}/{v['n']}, sign p={v['sign_test_p']:.3f}")


if __name__ == "__main__":
    main()
