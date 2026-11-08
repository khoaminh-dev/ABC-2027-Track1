EF_REPORTS = {k: REPORTS[k] for k in NATIVE}
EF_PREDICTIONS = {k: PREDICTIONS[k] for k in NATIVE}
EF_DECISIONS, ef_rows, ef_gt_rows, ef_boundaries, ef_status_rows = [], [], [], [], []
context_arrays = [MEMBERS[k] for k in context_ids]
for policy in EF_PLAN:
    name = policy["id"]
    predictions, decisions = ef_predictions(PROBABILITIES, context_arrays, policy)
    report = write_and_score_events(predictions, VAL_GT, VAL_DURATIONS, AUDIT_DIR / (name + ".csv"))
    verified = official_evaluator.validate_predictions(AUDIT_DIR / (name + ".csv"), VAL_DURATIONS)
    EF_REPORTS[name], EF_PREDICTIONS[name] = report, verified
    EF_DECISIONS.extend(decisions)
    # Higher-priority unchanged anchor events must retain their official GT matches.
    anchor_name = policy["anchor"] + "__E35"
    anchor_status, anchor_bounds = ef_gt_status(PREDICTIONS[anchor_name], VAL_GT, VAL_DURATIONS, official_evaluator)
    fused_status, fused_bounds = ef_gt_status(verified, VAL_GT, VAL_DURATIONS, official_evaluator)
    keys = ["stream_id", "tiou", "t_start", "t_end"]
    a = pd.DataFrame(anchor_status)
    f = pd.DataFrame(fused_status)
    joined = f.merge(a.rename(columns={"tp": "anchor_tp"}), on=keys, validate="one_to_one")
    if len(joined) != len(a) or (joined["tp"] < joined["anchor_tp"]).any():
        raise AssertionError("Fusion lost an anchor GT match; inspect score order")
    matched_before = {(r["stream_id"], r["tiou"], r["t_start"], r["t_end"]): (r["pred_start"], r["pred_end"])
                      for r in anchor_bounds}
    matched_after = {(r["stream_id"], r["tiou"], r["t_start"], r["t_end"]): (r["pred_start"], r["pred_end"])
                     for r in fused_bounds}
    if any(matched_after.get(key) != value for key, value in matched_before.items()):
        raise AssertionError("Fusion changed the prediction assigned to an anchor GT")
    audit_json(report, AUDIT_DIR / (name + "_report.json"))
    print(f"{name}: F1={report['ranking_score']['f1_mean']:.5f} | TP/FP/FN={report['primary']['tp']}/{report['primary']['fp']}/{report['primary']['fn']} | anchor preservation PASS")

for name, report in EF_REPORTS.items():
    ef_rows.append({"candidate": name, "kind": "control" if name in NATIVE else "event_fusion", **metric_row(name, report)})
    gt_status, boundaries = ef_gt_status(EF_PREDICTIONS[name], VAL_GT, VAL_DURATIONS, official_evaluator)
    for row in gt_status:
        metadata = event_metadata[(row["stream_id"], round(row["t_start"], 7), round(row["t_end"], 7))]
        ef_gt_rows.append({"candidate": name, **row, **metadata})
    ef_boundaries.extend({"candidate": name, **row} for row in boundaries)
    for sid in sorted(VAL_DURATIONS):
        ground = [g for g in VAL_GT if g["stream_id"] == sid]
        pred = [p for p in EF_PREDICTIONS[name] if p["stream_id"] == sid]
        ignored = [dict(g, t_start=g["t_start"]-official_evaluator.IGNORE_MARGIN_S,
                       t_end=g["t_end"]+official_evaluator.IGNORE_MARGIN_S) for g in ground if g["ignore"]]
        for theta in [.1, .3, .5, .7]:
            result = official_evaluator._match_stream(ground, pred, theta)
            pairs = {i: j for i, j, _ in result["pairs"]}
            for i, p in enumerate(result["predictions"]):
                status = "TP" if i in pairs else "IGNORED" if any(audit_overlap(p, g) for g in ignored) else "FP"
                ef_status_rows.append({"candidate": name, "stream_id": sid, "tiou": theta, "t_start": p["t_start"],
                                       "t_end": p["t_end"], "ranking_score": p["score"], "status": status})
EF_RESULTS = pd.DataFrame(ef_rows)
ranked = sorted(EF_REPORTS, key=lambda name: ef_official_order(EF_REPORTS[name]), reverse=True)
EF_RESULTS["rank"] = EF_RESULTS["candidate"].map({name: i+1 for i, name in enumerate(ranked)})
EF_RESULTS["delta_vs_blend_pp"] = 100 * (EF_RESULTS["mean_event_f1"] - EF_REPORTS["blend__E35"]["ranking_score"]["f1_mean"])
ef_anchors = {p["id"]: p["anchor"] + "__E35" for p in EF_PLAN}
EF_RESULTS["anchor_reference"] = EF_RESULTS.candidate.map(ef_anchors)
EF_RESULTS["delta_vs_anchor_pp"] = [
    100 * (EF_REPORTS[name]["ranking_score"]["f1_mean"] - EF_REPORTS[ef_anchors[name]]["ranking_score"]["f1_mean"])
    if name in ef_anchors else np.nan for name in EF_RESULTS.candidate]
EF_RESULTS = EF_RESULTS.sort_values("rank")
EF_RESULTS.to_csv(AUDIT_DIR / "all_9_candidates.csv", index=False)
EF_GT = pd.DataFrame(ef_gt_rows)
EF_GT.to_csv(AUDIT_DIR / "all_gt_matches.csv", index=False)
pd.DataFrame(ef_boundaries).to_csv(AUDIT_DIR / "matched_boundaries.csv", index=False)
EF_PRED_STATUS = pd.DataFrame(ef_status_rows, columns=["candidate", "stream_id", "tiou", "t_start", "t_end", "ranking_score", "status"])
for name, report in EF_REPORTS.items():
    for theta in [.1, .3, .5, .7]:
        rows = EF_PRED_STATUS.loc[EF_PRED_STATUS.candidate.eq(name) & EF_PRED_STATUS.tiou.eq(theta)]
        expected = report["by_theta"][str(theta)]
        assert int(rows.status.eq("TP").sum()) == expected["tp"]
        assert int(rows.status.eq("FP").sum()) == expected["fp"]
        assert int(rows.status.eq("IGNORED").sum()) == expected["n_ignored_predictions"]
EF_PRED_STATUS.to_csv(AUDIT_DIR / "all_prediction_statuses.csv", index=False)
EF_DECISION_TABLE = pd.DataFrame(EF_DECISIONS, columns=EF_DECISION_COLUMNS)
EF_DECISION_TABLE.to_csv(AUDIT_DIR / "every_context_proposal_decision.csv", index=False)
EF_SELECTED = ranked[0]
print("=== TẤT CẢ CẤU HÌNH, KỂ CẢ KẾT QUẢ ÂM — DEVELOPMENT ===")
display(EF_RESULTS[["rank", "candidate", "mean_event_f1", "delta_vs_blend_pp", "f1@0.5", "tp@0.3", "fp@0.3", "fn@0.3", "fa_per_hour@0.3"]].round(5))
print("Best development candidate:", EF_SELECTED, "| Không đổi baseline gốc; không phải test độc lập.")
