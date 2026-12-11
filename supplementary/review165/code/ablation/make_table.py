"""Build the manuscript ablation table (Table 3) from runs/ablation_summary.json."""
import json
from pathlib import Path
import numpy as np

H = Path(__file__).parent
d = json.loads((H / "runs" / "ablation_summary.json").read_text())
R = d["runs"]
rows = [("control", "Control (no context)"), ("context", "Full context"),
        ("wide_control", "Capacity-matched control"), ("ctx_shuffled", "Shuffled context"),
        ("ctx_noU", "Context, no profile $U$"), ("ctx_past", "Context, past only (causal)"),
        ("ctx_h1", "Context, single $h=1$~s"), ("ctx_noxradar", "Context, no cross-radar"),
        ("ctl_mag", "Control, magnitude input"), ("ctl_iq4", "Control, I and Q as channels")]
out, num = [], {}
for arm, label in rows:
    a = [R[f"{arm}_s{s}"] for s in (2027, 3407)]
    c = [R[f"control_s{s}"] for s in (2027, 3407)]
    db = 100 * np.mean([x["best"] - y["best"] for x, y in zip(a, c)])
    dm = 100 * np.mean([x["mean_11_30"] - y["mean_11_30"] for x, y in zip(a, c)])
    fp = np.mean([x["fp"] for x in a])
    num[arm] = {"s2027": a[0]["best"], "s3407": a[1]["best"], "d_best_pp": db, "d_mean11_30_pp": dm, "mean_fp": fp}
    dd = "---" if arm == "control" else f"${db:+.2f}$"
    dl = "---" if arm == "control" else f"${dm:+.2f}$"
    out.append(f"{label} & {a[0]['params']:,} & {a[0]['best']:.3f} & {a[1]['best']:.3f} & {fp:.1f} & {dd} & {dl}\\\\")
cv = d["context_vs_control"]
b, m = cv["best"], cv["mean_11_30"]
foot = (f"Context $-$ control, 5 seeds & & & & & ${100*b['mean']:+.2f}$ & ${100*m['mean']:+.2f}$\\\\\n"
        f"\\quad 95\\% $t$-interval & & & & & [{100*b['ci95_t'][0]:+.2f}, {100*b['ci95_t'][1]:+.2f}] & [{100*m['ci95_t'][0]:+.2f}, {100*m['ci95_t'][1]:+.2f}]\\\\")
tex = "\n".join(out[:2]) + "\n\\midrule\n" + "\n".join(out[2:]) + "\n\\midrule\n" + foot + "\n"
(H / "ablation_rows.tex").write_text(tex)
num["context_vs_control_5seeds"] = cv
(H / "ablation_numbers.json").write_text(json.dumps(num, indent=1))
print(tex)
for k in ("control", "context"):
    v = [R[f"{k}_s{s}"]["best"] for s in (2027, 3407, 4242, 5151, 6060)]
    print(k, "5-seed mean %.3f sd %.3f" % (np.mean(v), np.std(v, ddof=1)), "mean11-30", np.round([R[f"{k}_s{s}"]["mean_11_30"] for s in (2027, 3407, 4242, 5151, 6060)], 3))
print({k: (round(m['mean']*100,2), m['wins']) for k, m in cv.items()})
