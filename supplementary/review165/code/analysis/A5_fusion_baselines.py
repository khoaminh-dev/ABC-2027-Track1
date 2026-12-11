"""A5. Conventional fusion baselines on the same six members and the official evaluator.

Every tuned method gets the same budget: 48 configurations evaluated on the
validation split.  Reported per method: the best-of-48 (in-sample, optimistic),
the spread over its 48 configurations, a selection-adjusted value (re-selection of
the best of 48 inside 10,000 block-bootstrap draws, Efron-Harrell optimism and
out-of-bag), the paired difference of its best configuration vs the submitted
system, and whether blend/E35 anchor intervals and their matches survive.

Methods
  M1  mean of 6 members + decoder grid G48
  M1b published blend weights + decoder grid G48 (reference)
  M2  blend + median / Gaussian smoothing (6 smoothers x 8 decoders)
  M3  union of blend/E35 and context/D08 events + temporal NMS (6 tIoU x 8 score floors)
  M4  temporal weighted-box fusion of the six members' own events
      (2 decoders x 4 cluster tIoU x 6 minimum-model support)
  M5  max over the 6 member probabilities + G48
  AP  anchor-preserving: no gate / one strong / dual (fixed, Table 3) and dual
      with the 48-cell gate grid of A7 (equal budget)
G48 = high {0.5,0.65,0.8,0.9} x low {0.2,0.3,0.4} x merge gap {0.2,0.4} s x min dur {0.2,0.6} s.
"""
import itertools

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

import common as C

B = 10_000
members = C.load_members()
fam, cm = C.build_families(members)
durs = C.durations(members)
gt = C.load_gt()
sc = C.Scorer(gt, durs)
systems = C.paper_systems(fam, cm)

G48 = [C.decoder_cfg(h, l, g, m) for h, l, g, m in itertools.product([0.5, 0.65, 0.8, 0.9], [0.2, 0.3, 0.4], [0.2, 0.4], [0.2, 0.6])]
G8 = [C.decoder_cfg(h, l, g, 0.2) for h, l, g in itertools.product([0.65, 0.8], [0.2, 0.3], [0.2, 0.4])]


def dec_family(probs, cfg):
    return [e for sid in C.STREAMS for e in C.decode(probs[sid], sid, cfg)]


def cfg_s(cfg):
    return f"h{cfg['high_threshold']}/l{cfg['low_threshold']}/g{cfg['merge_gap_s']}/m{cfg['min_duration_s']}"


mean6 = {sid: C._average(members[sid], [1 / 6] * 6) for sid in C.STREAMS}
max6 = {sid: np.max(np.stack(members[sid]), 0).astype(np.float32) for sid in C.STREAMS}
methods = {}
methods["M1 mean-of-6 + tuned decoder"] = [(cfg_s(c), dec_family(mean6, c)) for c in G48]
methods["M1b blend + tuned decoder"] = [(cfg_s(c), dec_family(fam["blend"], c)) for c in G48]
smoothers = [("median0.3s", lambda p: median_filter(p, 15, mode="nearest")),
             ("median0.6s", lambda p: median_filter(p, 31, mode="nearest")),
             ("median1.0s", lambda p: median_filter(p, 51, mode="nearest")),
             ("gauss0.1s", lambda p: gaussian_filter1d(p.astype(np.float64), 5, mode="nearest")),
             ("gauss0.2s", lambda p: gaussian_filter1d(p.astype(np.float64), 10, mode="nearest")),
             ("gauss0.4s", lambda p: gaussian_filter1d(p.astype(np.float64), 20, mode="nearest"))]
m2 = []
for sname, fn in smoothers:
    sm = {sid: np.clip(fn(fam["blend"][sid]), 0, 1) for sid in C.STREAMS}
    m2 += [(f"{sname}/{cfg_s(c)}", dec_family(sm, c)) for c in G8]
methods["M2 blend + smoothing"] = m2

A_ev = C.control_predictions(fam, "blend", "E35")
Q_ev = C.control_predictions(fam, "context", "D08")


def nms_union(tau, smin):
    out = []
    for sid in C.STREAMS:
        ev_ = [e for e in A_ev if e["stream_id"] == sid] + [e for e in Q_ev if e["stream_id"] == sid and e["score"] >= smin]
        ev_.sort(key=lambda e: e["score"], reverse=True)
        kept = []
        for e in ev_:
            ok = True
            for k in kept:
                if tau == "any":
                    if C.ev._intervals_overlap(e["t_start"], e["t_end"], k["t_start"], k["t_end"]):
                        ok = False; break
                elif C.ev.temporal_iou(e["t_start"], e["t_end"], k["t_start"], k["t_end"]) > tau:
                    ok = False; break
            if ok:
                kept.append(e)
        out += kept
    return out


methods["M3 union + temporal NMS"] = [(f"tau{t}/smin{s}", nms_union(t, s)) for t in ["any", 0.1, 0.2, 0.3, 0.5, 0.7]
                                      for s in [0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]]

member_events = {d: [[e for sid in C.STREAMS for e in C.decode(members[sid][k], sid, C.DEC[d])] for k in range(6)]
                 for d in ["E35", "D08"]}


def wbf(dname, tau, kmin):
    out = []
    for sid in C.STREAMS:
        evs = [(e, k) for k in range(6) for e in member_events[dname][k] if e["stream_id"] == sid]
        evs.sort(key=lambda x: x[0]["score"], reverse=True)
        clusters = []  # dict(s, e, items)
        for e, k in evs:
            best, bi = -1.0, None
            for ci, c in enumerate(clusters):
                t = C.ev.temporal_iou(e["t_start"], e["t_end"], c["s"], c["e"])
                if t > best:
                    best, bi = t, ci
            if bi is not None and best >= tau:
                c = clusters[bi]
                c["items"].append((e, k))
            else:
                clusters.append({"items": [(e, k)]})
                c = clusters[-1]
            w = np.array([x[0]["score"] for x in c["items"]])
            c["s"] = float(np.sum(w * [x[0]["t_start"] for x in c["items"]]) / w.sum())
            c["e"] = float(np.sum(w * [x[0]["t_end"] for x in c["items"]]) / w.sum())
        for c in clusters:
            nm = len({k for _, k in c["items"]})
            if nm >= kmin and c["e"] > c["s"]:
                sc_ = float(np.mean([x[0]["score"] for x in c["items"]])) * min(nm, 6) / 6
                out.append({"stream_id": sid, "t_start": c["s"], "t_end": c["e"], "score": sc_})
    return out


methods["M4 temporal WBF"] = [(f"{d}/tau{t}/k{k}", wbf(d, t, k)) for d in ["E35", "D08"] for t in [0.1, 0.2, 0.3, 0.5]
                              for k in range(1, 7)]
methods["M5 max fusion + tuned decoder"] = [(cfg_s(c), dec_family(max6, c)) for c in G48]
methods["AP no gate (fixed)"] = [("blend_rescue_none", systems["blend_rescue_none"])]
methods["AP one strong (fixed)"] = [("blend_rescue_single_strong", systems["blend_rescue_single_strong"])]
methods["AP dual, submitted (fixed)"] = [("blend_rescue_dual_moderate", systems["blend_rescue_dual_moderate"])]
methods["AP dual + gate grid"] = [(f"m{cfg['moderate']:.2f}/f{cfg['fraction']:.2f}", p) for cfg, p in C.gate_grid(fam, cm, "blend")]
# Ablation of the gate type: anchor-preserving acceptance, but the gate is a floor on the
# proposal's own score (mean context probability over the interval) instead of dual support.
_ungated, _dec_none = C.fuse(fam, cm, anchor="blend", gate="none")
SMIN = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
methods["AP score-floor gate"] = [(f"smin{s:.2f}", [x for x in _ungated if x["origin"] == "anchor" or x["score"] / 0.49 >= s - 1e-12])
                                  for s in SMIN]
for k, v in methods.items():
    assert len(v) in (1, 8, 48), (k, len(v))

# Are the proposals accepted by the dual gate the same as those passing a 0.5 score floor?
_dual_acc = {(d["stream_id"], d["t_start"]) for d in C.fuse(fam, cm, anchor="blend", gate="dual_moderate")[1] if d["decision"] == "accepted"}
_floor_acc = {(d["stream_id"], d["t_start"]) for d in _dec_none if d["decision"] == "accepted" and d["raw_context_score"] >= 0.5}
gate_equivalence = {"dual_accepted": sorted(_dual_acc), "score_floor_0.5_accepted": sorted(_floor_acc),
                    "identical": _dual_acc == _floor_acc, "only_dual": sorted(_dual_acc - _floor_acc),
                    "only_floor": sorted(_floor_acc - _dual_acc)}
print("gate equivalence", gate_equivalence)

blocks = C.Blocks(durs, 120)
rng = np.random.default_rng(20261211 + 120)
W = C.block_weights(blocks.n, B, rng)
final_items = sc.items(systems[C.FINAL])
final_cv = C.count_vectors(sc, final_items, blocks)
final_draws = C.metrics_from_weights(final_cv, W, blocks.hours)
final_pt = sc.point(final_items)

# anchor bookkeeping (blend/E35 intervals and the falls they match)
anchor_items = sc.items(A_ev)
anchor_keys = {(e["stream_id"], round(e["t_start"], 6), round(e["t_end"], 6)) for e in A_ev}

res = {}
sel_draws = {}
for mname, cands in methods.items():
    its = [sc.items(p) for _, p in cands]
    pts = [sc.point(i) for i in its]
    mf = np.array([p["mean_f1"] for p in pts])
    fa = np.array([p["fa_per_hour"] for p in pts])
    bi = int(np.lexsort((np.arange(len(mf)), fa, -mf))[0])
    best_pt, best_it, best_pred = pts[bi], its[bi], cands[bi][1]
    S = C.stack_counts(sc, its, blocks)
    sel = C.select_in_bootstrap(S, W, blocks.hours)
    sel_draws[mname] = sel
    bd = C.metrics_from_weights(C.count_vectors(sc, best_it, blocks), W, blocks.hours)
    paired = {m: C.summarize_diff(bd[m] - final_draws[m], (best_pt["mean_f1"] if m == "mean_f1" else
                                                         best_pt["fa_per_hour"] if m == "fa_per_hour" else
                                                         best_pt[m[3:]]["f1"]) -
                                  (final_pt["mean_f1"] if m == "mean_f1" else final_pt["fa_per_hour"] if m == "fa_per_hour"
                                   else final_pt[m[3:]]["f1"]))
              for m in ["mean_f1", "f1_0.1", "f1_0.3", "f1_0.5", "fa_per_hour"]}
    keys = {(e["stream_id"], round(e["t_start"], 6), round(e["t_end"], 6)) for e in best_pred}
    anchor_lost = {f"{th:.1f}": int((anchor_items[th]["tp"] & ~best_it[th]["tp"]).sum()) for th in C.THETAS}
    anchor_gained = {f"{th:.1f}": int((~anchor_items[th]["tp"] & best_it[th]["tp"]).sum()) for th in C.THETAS}
    res[mname] = {
        "n_configs": len(cands), "best_config": cands[bi][0], "best": best_pt,
        "configs_mean_f1": {"min": float(mf.min()), "median": float(np.median(mf)), "max": float(mf.max()),
                            "q25": float(np.percentile(mf, 25)), "q75": float(np.percentile(mf, 75))},
        "all_configs": [{"config": c[0], "mean_f1": float(m_), "fa_per_hour": float(f_)} for c, m_, f_ in zip(cands, mf, fa)],
        "selection_adjusted": {"optimism": float(np.nanmean(sel["optimism"])), "corrected_mean_f1": sel["corrected"],
                               "oob_mean_f1": float(np.nanmean(sel["f_oob"])),
                               "oob_ci95": np.nanpercentile(sel["f_oob"], [2.5, 97.5]).tolist()},
        "paired_best_vs_submitted_block120": paired,
        "anchor_intervals_kept_exactly": len(keys & anchor_keys), "anchor_intervals_total": len(anchor_keys),
        "anchor_tp_lost_vs_blend": anchor_lost, "tp_gained_vs_blend": anchor_gained,
    }
    print(f"{mname:32s} best {best_pt['mean_f1']:.4f} ({cands[bi][0]}) {best_pt['0.3']['tp']}/{best_pt['0.3']['fp']}/{best_pt['0.3']['fn']}"
          f" FA/h {best_pt['fa_per_hour']:.2f} F1.5 {best_pt['0.5']['f1']:.3f} | median {np.median(mf):.4f} | corrected {sel['corrected']:.4f}"
          f" OOB {np.nanmean(sel['f_oob']):.4f} | d vs final {100*paired['mean_f1']['point']:+.2f} [{100*paired['mean_f1']['ci95'][0]:+.2f},{100*paired['mean_f1']['ci95'][1]:+.2f}]"
          f" | anchors kept {len(keys & anchor_keys)}/{len(anchor_keys)} lost {anchor_lost}")

ref = sel_draws["AP dual + gate grid"]
for mname in res:
    s = sel_draws[mname]
    d = s["f_oob"] - ref["f_oob"]
    ok = np.isfinite(d)
    res[mname]["selection_adjusted"]["oob_delta_vs_AP_dual_grid"] = C.summarize_diff(d[ok], float(d[ok].mean()))
    res[mname]["selection_adjusted"]["corrected_delta_vs_AP_dual_grid"] = s["corrected"] - ref["corrected"]

C.write_json("A5_fusion_baselines.json", {"notes": __doc__, "B": B, "block_s": 120, "submitted": final_pt, "gate_equivalence": gate_equivalence, "methods": res}, __file__)

short = {"M1 mean-of-6 + tuned decoder": "Mean of 6 + tuned decoder",
         "M1b blend + tuned decoder": "Blend + tuned decoder",
         "M2 blend + smoothing": "Blend + median/Gaussian smoothing",
         "M3 union + temporal NMS": "Union + temporal NMS",
         "M4 temporal WBF": "Temporal weighted-box fusion",
         "M5 max fusion + tuned decoder": "Max fusion + tuned decoder",
         "AP no gate (fixed)": "Anchor-preserving, no gate",
         "AP one strong (fixed)": "Anchor-preserving, one strong",
         "AP dual, submitted (fixed)": "Anchor-preserving, dual (submitted)",
         "AP dual + gate grid": "Anchor-preserving, dual, gate grid",
         "AP score-floor gate": "Anchor-preserving, score-floor gate"}
tex = [r"% A5: generated by A5_fusion_baselines.py",
       r"\begin{table*}[!htbp]\centering\footnotesize",
       r"\caption{Fusion baselines on the same six members and the official evaluator. Tuned methods evaluate 48 "
       r"configurations each on validation; ``Best'' is the in-sample best of 48 (optimistic) and ``Corrected'' re-selects "
       r"the best of 48 inside 10{,}000 block-bootstrap draws (Efron--Harrell optimism). $\Delta$ is the paired "
       r"difference of the best configuration from the submitted system with a 95\% 120-s block interval. "
       r"Anchors: blend/E35 intervals kept unchanged (of " + str(len(anchor_keys)) + r") and blend/E35 matches lost at tIoU 0.3/0.5.}",
       r"\label{tab:fusion_baselines}", r"\setlength{\tabcolsep}{3pt}",
       r"\begin{tabular}{lrrrrrcrcc}", r"\toprule",
       r"Method & $n$ & Best $\meanf$ & $F_{1,0.5}$ & TP/FP/FN & FA/h & Median (range) of $n$ & Corrected & $\Delta$ vs submitted (pp) & Anchors kept / lost\\",
       r"\midrule"]
for mname, r in res.items():
    b = r["best"]; p = r["paired_best_vs_submitted_block120"]["mean_f1"]
    c = r["configs_mean_f1"]
    spread = f"{c['median']:.3f} ({c['min']:.3f}--{c['max']:.3f})" if r["n_configs"] > 1 else "--"
    corr = f"{r['selection_adjusted']['corrected_mean_f1']:.3f}" if r["n_configs"] > 1 else f"{b['mean_f1']:.3f}"
    dd = "--" if mname == "AP dual, submitted (fixed)" else f"{C.fmt_pp(p['point'])} [{C.fmt_pp(p['ci95'][0])}, {C.fmt_pp(p['ci95'][1])}]"
    tex.append(f"{short[mname]} & {r['n_configs']} & {b['mean_f1']:.3f} & {b['0.5']['f1']:.3f} & "
               f"{b['0.3']['tp']}/{b['0.3']['fp']}/{b['0.3']['fn']} & {b['fa_per_hour']:.2f} & {spread} & {corr} & {dd} & "
               f"{r['anchor_intervals_kept_exactly']} / {r['anchor_tp_lost_vs_blend']['0.3']},{r['anchor_tp_lost_vs_blend']['0.5']}\\\\")
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
C.write_tex("A5_fusion_baselines.tex", "\n".join(tex))
