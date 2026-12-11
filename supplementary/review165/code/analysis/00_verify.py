"""Sanity gate for every other script.

1. The nine systems of Tables 1 and 3 rebuilt from the saved member probabilities
   with the frozen event_fusion code are scored with the official evaluate().
2. The item decomposition used by the bootstrap (common.Scorer) gives identical
   TP/FP/FN and mean F1.
3. common.fuse (free gate parameters) reproduces ef_predictions exactly for the
   six locked policies.
4. The final system equals the shipped validation_predictions.csv.
"""
import numpy as np
import pandas as pd

import common as C

members = C.load_members()
fam, cm = C.build_families(members)
durs = C.durations(members)
gt = C.load_gt()
sc = C.Scorer(gt, durs)
systems = C.paper_systems(fam, cm)

PAPER = {  # Table 1 / Table 3 of the submitted manuscript (mean F1, TP/FP/FN @0.3)
    "old__E35": (0.8177, 53, 8, 14), "context__D08": (0.8194, 61, 16, 6), "blend__E35": (0.8238, 52, 4, 15),
    "blend_rescue_dual_moderate": (0.8320, 55, 7, 12), "old_rescue_dual_moderate": (0.8259, 56, 11, 11),
    "old_rescue_none": (0.8118, 61, 19, 6), "old_rescue_single_strong": (0.8118, 61, 19, 6),
    "blend_rescue_none": (0.8102, 60, 17, 7), "blend_rescue_single_strong": (0.8102, 60, 17, 7),
}
rows = {}
ok = True
for k, preds in systems.items():
    off = C.official_report(preds, gt, durs)
    pt = sc.point(sc.items(preds))
    same = (abs(off["ranking_score"]["f1_mean"] - pt["mean_f1"]) < 1e-12 and
            all(off["by_theta"][f"{t:.1f}"][m] == pt[f"{t:.1f}"][m] for t in C.THETAS for m in ("tp", "fp", "fn")))
    paper = PAPER[k]
    match_paper = (round(pt["mean_f1"], 4) == paper[0] and
                   (pt["0.3"]["tp"], pt["0.3"]["fp"], pt["0.3"]["fn"]) == paper[1:])
    ok &= same and match_paper
    rows[k] = {"official_mean_f1": off["ranking_score"]["f1_mean"], "official_fa_per_hour": off["ranking_score"]["false_alarms_per_hour"],
               "decomposed": pt, "decomposition_identical": same, "matches_paper_table": match_paper,
               "n_predictions": len(preds)}
    print(f"{k:30s} {pt['mean_f1']:.5f} {pt['0.3']['tp']}/{pt['0.3']['fp']}/{pt['0.3']['fn']} same={same} paper={match_paper}")

fuse_ok = {}
for p in C.ef.ef_plan():
    mine, _ = C.fuse(fam, cm, anchor=p["anchor"], gate=p["gate"])
    ref = systems[p["id"]]
    key = lambda e: (e["stream_id"], e["t_start"], e["t_end"], round(e["score"], 12))
    fuse_ok[p["id"]] = sorted(map(key, mine)) == sorted(map(key, ref))
    ok &= fuse_ok[p["id"]]
print("fuse reproduces ef_predictions:", fuse_ok)

shipped = pd.read_csv(C.INPUTS.add(C.CKPT / "validation_predictions.csv"))
fin = pd.DataFrame(systems[C.FINAL])[["stream_id", "t_start", "t_end", "score"]]
a = shipped.sort_values(["stream_id", "t_start"]).reset_index(drop=True)
b = fin.sort_values(["stream_id", "t_start"]).reset_index(drop=True)
shipped_ok = len(a) == len(b) and np.allclose(a[["t_start", "t_end"]], b[["t_start", "t_end"]], atol=1e-6) and (a.stream_id == b.stream_id).all()
ok &= shipped_ok
print("final == shipped validation_predictions.csv:", shipped_ok, len(a), len(b))
print("hours", sc.hours, "evaluable falls", sc.n_events)

C.write_json("00_verify.json", {"all_ok": bool(ok), "systems": rows, "fuse_reproduces_ef": fuse_ok,
                                "final_equals_shipped_csv": bool(shipped_ok), "hours": sc.hours,
                                "n_evaluable": sc.n_events, "durations_s": durs}, __file__)
assert ok, "verification failed"
print("ALL OK")
