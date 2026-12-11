"""A8. Shortcut checks at segment joins and in non-fall recordings.

The validation streams are concatenations of source recordings (ADL corpus; fall corpus
with falls, Autre and Empty recordings).  If the models detected recording/mat context or
stitching artefacts instead of falls, predictions and activations would concentrate at
joins and in fall-corpus recordings without falls.  For five systems we report, per
prediction, its status (official matcher, tIoU 0.3), the segment kind at its midpoint and
its distance to the nearest ADL-ADL and ADL-fall join; false positives by segment kind with
an exposure-based expectation; and frame-level activation by region.
"""
import numpy as np
from scipy.stats import binomtest

import common as C

SHOW = ["old__E35", "context__D08", "blend__E35", "blend_rescue_none", "blend_rescue_dual_moderate"]
SHORT = {"old__E35": "Base", "context__D08": "Context", "blend__E35": "Blend", "blend_rescue_none": "Blend+rescue (no gate)",
         "blend_rescue_dual_moderate": "Final"}
NEAR = 2.0  # seconds

members = C.load_members()
fam, cm = C.build_families(members)
durs = C.durations(members)
gt = C.load_gt()
sc = C.Scorer(gt, durs)
comp = C.load_composition()
evdf = C.load_events_df()
systems = C.paper_systems(fam, cm)
J = {sid: C.joins(comp, sid) for sid in C.STREAMS}


def seg_at(sid, t):
    c = comp[(comp.stream_id == sid) & (comp.t_start <= t) & (comp.t_end > t)]
    r = c.iloc[-1]
    return r.kind, r.label


def dist_to(sid, s, e, jtype):
    ds = [0.0 if s <= t <= e else min(abs(s - t), abs(e - t)) for t, kb, ka, _, _ in J[sid] if C.join_type(kb, ka) == jtype]
    return min(ds) if ds else np.inf


# exposure: share of non-event time (excluding +-3 s around any event) within NEAR s of each join type
expo = {"adl-adl": 0, "adl-fall": 0, "total": 0}
kind_hours = {}
for sid in C.STREAMS:
    n = len(fam["old"][sid]); t = np.arange(n) / C.RATE
    near_ev = np.zeros(n, bool)
    for e in evdf[evdf.stream_id == sid].itertuples():
        near_ev[max(0, int((e.t_start - 3) * C.RATE)):int((e.t_end + 3) * C.RATE)] = True
    for jt in ["adl-adl", "adl-fall"]:
        m = np.zeros(n, bool)
        for tj, kb, ka, _, _ in J[sid]:
            if C.join_type(kb, ka) == jt:
                m[max(0, int((tj - NEAR) * C.RATE)):int((tj + NEAR) * C.RATE) + 1] = True
        expo[jt] += int((m & ~near_ev).sum())
    expo["total"] += int((~near_ev).sum())
    lab = np.full(n, "", dtype=object)
    for c in comp[comp.stream_id == sid].itertuples():
        lab[int(c.t_start * C.RATE):int(c.t_end * C.RATE)] = c.kind if c.kind != "other" else f"other:{c.label}"
    for k in set(lab):
        kind_hours[k] = kind_hours.get(k, 0) + float((lab == k).sum()) / C.RATE / 3600
expo_frac = {jt: expo[jt] / expo["total"] for jt in ["adl-adl", "adl-fall"]}

out = {}
for k in SHOW:
    it = sc.items(systems[k])[0.3]
    tp_keys = {(sid, p["t_start"], p["t_end"]) for sid, _, _, p, _ in it["pairs"]}
    fp_keys = {(sid, s, e) for sid, s, e in it["fp"]}
    rows = []
    for p in systems[k]:
        key = (p["stream_id"], p["t_start"], p["t_end"])
        status = "TP" if key in tp_keys else "FP" if key in fp_keys else "ignored"
        kind, label = seg_at(p["stream_id"], 0.5 * (p["t_start"] + p["t_end"]))
        best = max([C.ev.temporal_iou(p["t_start"], p["t_end"], g["t_start"], g["t_end"]) for g in gt
                    if g["stream_id"] == p["stream_id"]] + [0.0])
        rows.append({"stream_id": p["stream_id"], "t_start": p["t_start"], "t_end": p["t_end"], "status": status,
                     "segment_kind": kind, "segment_label": label, "best_tiou_any_event": best,
                     "dist_adl_adl_join_s": dist_to(p["stream_id"], p["t_start"], p["t_end"], "adl-adl"),
                     "dist_adl_fall_join_s": dist_to(p["stream_id"], p["t_start"], p["t_end"], "adl-fall"),
                     "dist_fall_fall_join_s": dist_to(p["stream_id"], p["t_start"], p["t_end"], "fall-fall")})
    fps = [r for r in rows if r["status"] == "FP"]
    by_kind = {}
    for r in fps:
        kk = r["segment_kind"] if r["segment_kind"] != "other" else f"other:{r['segment_label']}"
        by_kind[kk] = by_kind.get(kk, 0) + 1
    near = {}
    for jt, col in [("adl-adl", "dist_adl_adl_join_s"), ("adl-fall", "dist_adl_fall_join_s")]:
        x = sum(r[col] <= NEAR for r in fps)
        near[jt] = {"fp_within_2s": int(x), "n_fp": len(fps), "expected_from_exposure": len(fps) * expo_frac[jt],
                    "binom_p_greater": float(binomtest(int(x), len(fps), expo_frac[jt], alternative="greater").pvalue) if fps else None,
                    "min_dist_s": float(min([r[col] for r in fps], default=np.inf))}
    out[k] = {"n_predictions": len(rows), "n_tp": sum(r["status"] == "TP" for r in rows), "n_fp": len(fps),
              "n_ignored": sum(r["status"] == "ignored" for r in rows),
              "fp_by_segment_kind": by_kind,
              "fp_per_hour_by_kind": {kk: v / kind_hours[kk] for kk, v in by_kind.items()},
              "fp_in_fall_segments_with_tiou_gt_0": sum(r["segment_kind"] == "fall" and r["best_tiou_any_event"] > 0 for r in fps),
              "predictions_in_other_segments": sum(r["segment_kind"] == "other" for r in rows),
              "fp_near_joins": near, "rows": rows}
    print(SHORT[k], {kk: v for kk, v in out[k].items() if kk != "rows"})

# frame-level activation by region (blend = anchor family; context mean)
acc = {}
for sid in C.STREAMS:
    n = len(fam["old"][sid])
    reg = C.frame_regions(sid, n, comp, evdf)
    pa, pc = fam["blend"][sid].astype(np.float64), fam["context"][sid].astype(np.float64)
    for r, m in reg.items():
        a = acc.setdefault(r, np.zeros(5))
        a += [m.sum(), pa[m].sum(), (pa[m] >= 0.3).sum(), pc[m].sum(), (pc[m] >= 0.2).sum()]
regions = {r: {"minutes": a[0] / C.RATE / 60, "mean_p_blend": a[1] / a[0], "frac_p_blend_ge_0.3": a[2] / a[0],
               "mean_p_context": a[3] / a[0], "frac_p_context_ge_0.2": a[4] / a[0]} for r, a in acc.items()}
for r, v in regions.items():
    print(f"{r:38s} {v['minutes']:7.1f} min  pA>=.3 {100*v['frac_p_blend_ge_0.3']:6.3f}%  pC>=.2 {100*v['frac_p_context_ge_0.2']:6.3f}%")
join_counts = {jt: sum(C.join_type(kb, ka) == jt for sid in C.STREAMS for _, kb, ka, _, _ in J[sid])
               for jt in ["adl-adl", "adl-fall", "fall-fall", "other"]}
C.write_json("A8_shortcut_joins.json", {"notes": __doc__, "near_s": NEAR, "join_counts": join_counts,
                                        "exposure_fraction_non_event_time": expo_frac, "kind_hours": kind_hours,
                                        "systems": out, "frame_regions": regions}, __file__)

tex = [r"% A8: generated by A8_shortcut_joins.py",
       r"\begin{table}[!htbp]\centering\footnotesize",
       r"\caption{False positives (tIoU 0.3) by segment kind at the prediction midpoint, and FPs within " + f"{NEAR:.0f}" +
       r"~s of an ADL--ADL or ADL--fall join (expected count from the share of non-event time near such joins in "
       r"parentheses). Fall segments contain margins around the fall; Autre/Empty are fall-corpus recordings without a fall. " +
       f"Joins: {join_counts['adl-adl']} ADL--ADL, {join_counts['adl-fall']} ADL--fall, {join_counts['fall-fall']} fall--fall.}}",
       r"\label{tab:joins}", r"\setlength{\tabcolsep}{3pt}",
       r"\begin{tabular}{lrrrrrr}", r"\toprule",
       r"System & FP & ADL & Fall seg. & Autre/Empty & Near ADL--ADL & Near ADL--fall\\", r"\midrule"]
for k in SHOW:
    o = out[k]; bk = o["fp_by_segment_kind"]
    oth = sum(v for kk, v in bk.items() if kk.startswith("other"))
    na, nf = o["fp_near_joins"]["adl-adl"], o["fp_near_joins"]["adl-fall"]
    tex.append(f"{SHORT[k]} & {o['n_fp']} & {bk.get('adl', 0)} & {bk.get('fall', 0)} & {oth} & "
               f"{na['fp_within_2s']} ({na['expected_from_exposure']:.1f}) & {nf['fp_within_2s']} ({nf['expected_from_exposure']:.1f})\\\\")
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
RL = {"adl_far_away_from_joins": "ADL, away from joins", "adl_far_near_adl_join": r"ADL, $\pm$1~s of ADL--ADL join",
      "near_adl_fall_join_far_from_event": r"$\pm$1~s of ADL--fall join", "other_autre": "Autre (fall corpus, no fall)",
      "other_empty": "Empty (fall corpus, no person)", "fall_margin_far": r"Fall recording, $>$3~s from fall",
      "fall_margin_near": r"Fall recording, $\leq$3~s from fall", "event": "Inside annotated fall"}
tex += [r"\begin{table}[!htbp]\centering\footnotesize",
        r"\caption{Frame-level activation by region (regions other than the last two exclude $\pm$3~s around any annotated fall): "
        r"share of frames with blend probability $\geq0.3$ and context-mean probability $\geq0.2$.}",
        r"\label{tab:regions}", r"\begin{tabular}{lrrr}", r"\toprule", r"Region & Minutes & $p_B\geq0.3$ & $p_C\geq0.2$\\", r"\midrule"]
for r in RL:
    v = regions[r]
    tex.append(f"{RL[r]} & {v['minutes']:.1f} & {100*v['frac_p_blend_ge_0.3']:.2f}\\% & {100*v['frac_p_context_ge_0.2']:.2f}\\%\\\\")
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
C.write_tex("A8_shortcut_joins.tex", "\n".join(tex))
