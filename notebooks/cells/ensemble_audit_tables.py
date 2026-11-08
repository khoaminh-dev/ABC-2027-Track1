gt_tables, pred_tables, stream_rows = [], [], []
for candidate, config in CANDIDATES.items():
    family = config["family"]
    gt, pred = audit_event_tables(candidate, PROBABILITIES[family], PREDICTIONS[candidate], VAL_GT,
                                 VAL_DURATIONS, config["decoder"], event_metadata,
                                 [MEMBERS[k] for k in FAMILY_MEMBERS[family]], FAMILY_WEIGHTS[family])
    for theta in [.3, .5]:
        expected = REPORTS[candidate]["by_theta"][str(theta)]
        g, p = gt.loc[gt["tiou"].eq(theta)], pred.loc[pred["tiou"].eq(theta)]
        assert g["tp"].sum() == expected["tp"] and (1 - g["tp"]).sum() == expected["fn"]
        assert p["status"].eq("FP").sum() == expected["fp"]
        assert p["status"].eq("IGNORED").sum() == expected["n_ignored_predictions"]
    gt_tables.append(gt)
    pred_tables.append(pred)
    for sid in sorted(VAL_DURATIONS):
        r = official_evaluator.evaluate([g for g in VAL_GT if g["stream_id"] == sid],
                                       [p for p in PREDICTIONS[candidate] if p["stream_id"] == sid], {sid: VAL_DURATIONS[sid]})
        stream_rows.append({"candidate": candidate, "stream_id": sid, **metric_row(candidate, r)})
GT_AUDIT, PRED_AUDIT = pd.concat(gt_tables, ignore_index=True), pd.concat(pred_tables, ignore_index=True)
GT_AUDIT.to_csv(AUDIT_DIR / "all_evaluable_event_diagnostics.csv", index=False)
PRED_AUDIT.to_csv(AUDIT_DIR / "all_prediction_statuses.csv", index=False)
pd.DataFrame(stream_rows).to_csv(AUDIT_DIR / "per_stream.csv", index=False)
recall = GT_AUDIT.groupby(["candidate", "tiou", "fall_type"], as_index=False).agg(evaluable=("tp", "size"), tp=("tp", "sum"))
recall["fn"] = recall["evaluable"] - recall["tp"]
recall["recall"] = recall["tp"] / recall["evaluable"]
recall.to_csv(AUDIT_DIR / "recall_by_type.csv", index=False)
dataset_recall = GT_AUDIT.groupby(["candidate", "tiou", "dataset"], dropna=False, as_index=False).agg(evaluable=("tp", "size"), tp=("tp", "sum"))
dataset_recall["recall"] = dataset_recall["tp"] / dataset_recall["evaluable"]
dataset_recall.to_csv(AUDIT_DIR / "recall_by_dataset.csv", index=False)
print("=== RECALL TỪNG LOẠI TÉ — KHÔNG PHẢI ACCURACY PHÂN LOẠI ===")
display(recall.loc[recall["candidate"].isin(NATIVE)].round(4))

comparison_pairs = [("old__E35", "context__D08"), ("old__E35", "blend__E35"),
                    ("context__D08", "blend__E35"), ("old__D08", "context__D08"), ("old__E35", "context__E35")]
TRANSITIONS = pd.concat([audit_transitions(GT_AUDIT, before, after) for before, after in comparison_pairs], ignore_index=True)
TRANSITIONS.to_csv(AUDIT_DIR / "gt_transitions.csv", index=False)
summary = TRANSITIONS.groupby(["baseline", "candidate", "tiou", "transition"]).size().rename("events").reset_index()
summary.to_csv(AUDIT_DIR / "transition_counts.csv", index=False)
print("=== GT ĐƯỢC CỨU / BỊ MẤT — MATCH CHÍNH THỨC ===")
display(summary)
common_rows = []
for (before, after, theta), group in TRANSITIONS.groupby(["baseline", "candidate", "tiou"]):
    common = group.loc[group["transition"].eq("kept_TP")]
    for side in ["start", "end"]:
        old = common["baseline_" + side + "_error_s"].abs()
        new = common[side + "_error_s"].abs()
        common_rows.append({"baseline": before, "candidate": after, "tiou": theta, "boundary": side,
                            "common_matched_events": len(common), "baseline_mae_s": old.mean(), "candidate_mae_s": new.mean(),
                            "mean_change_abs_error_s": (new - old).mean(), "improved_events": int((new < old - 1e-7).sum()),
                            "worsened_events": int((new > old + 1e-7).sum())})
common_boundary = pd.DataFrame(common_rows)
common_boundary.to_csv(AUDIT_DIR / "boundary_errors_common_matched_gt.csv", index=False)
print("=== BIÊN TRÊN CÙNG GT ĐỀU MATCH — delta âm là tốt hơn; không phải latency online ===")
display(common_boundary.loc[common_boundary["baseline"].eq("old__E35")].round(4))

# FP correspondence is overlap-based, NOT an official cross-model event identity/matching.
fp_links = []
for after in ["context__D08", "blend__E35"]:
    for theta in [.3, .5]:
        before_fp = PRED_AUDIT.loc[PRED_AUDIT["candidate"].eq("old__E35") & PRED_AUDIT["tiou"].eq(theta) & PRED_AUDIT["status"].eq("FP")]
        after_all = PRED_AUDIT.loc[PRED_AUDIT["candidate"].eq(after) & PRED_AUDIT["tiou"].eq(theta)]
        for original in before_fp.to_dict("records"):
            overlapping = [(audit_iou(original, p), p) for p in after_all.loc[after_all["stream_id"].eq(original["stream_id"])].to_dict("records")]
            best_iou, other = max(overlapping, key=lambda pair: pair[0]) if overlapping else (0., None)
            if best_iou <= 0:
                other = None
            fp_links.append({"baseline": "old__E35", "candidate": after, "tiou": theta,
                             "stream_id": original["stream_id"], "old_pred_index": original["pred_index"],
                             "old_start": original["t_start"], "old_end": original["t_end"], "old_reason": original["reason"],
                             "largest_overlap_tiou": best_iou, "counterpart_status": other["status"] if other else "NO_OVERLAP",
                             "counterpart_start": other["t_start"] if other else np.nan,
                             "counterpart_end": other["t_end"] if other else np.nan})
pd.DataFrame(fp_links).to_csv(AUDIT_DIR / "old_fp_overlap_correspondence_not_one_to_one.csv", index=False)
fp_counts = PRED_AUDIT.loc[PRED_AUDIT["status"].eq("FP")].groupby(["candidate", "tiou", "reason"]).size().rename("events").reset_index()
fp_counts.to_csv(AUDIT_DIR / "fp_geometry_counts.csv", index=False)
fn_counts = GT_AUDIT.loc[GT_AUDIT["tp"].eq(0)].groupby(["candidate", "tiou", "fall_type", "reason"]).size().rename("events").reset_index()
fn_counts.to_csv(AUDIT_DIR / "fn_geometry_counts.csv", index=False)
print("=== FN: TÍN HIỆU XÁC SUẤT VÀ HÌNH HỌC — CHƯA KẾT LUẬN NGUYÊN NHÂN VẬT LÝ ===")
display(fn_counts.loc[fn_counts["candidate"].isin(NATIVE)])
# Hold-one-stream-out is sensitivity only: no new fitting or selection, not cross-validation.
sensitivity = []
for omitted in sorted(VAL_DURATIONS):
    kept = {sid: d for sid, d in VAL_DURATIONS.items() if sid != omitted}
    if not kept:
        continue
    for candidate in NATIVE:
        r = official_evaluator.evaluate([g for g in VAL_GT if g["stream_id"] in kept],
                                       [p for p in PREDICTIONS[candidate] if p["stream_id"] in kept], kept)
        sensitivity.append({"omitted_stream": omitted, "candidate": candidate, "mean_event_f1": r["ranking_score"]["f1_mean"]})
pd.DataFrame(sensitivity).to_csv(AUDIT_DIR / "leave_one_stream_out_sensitivity_not_cv.csv", index=False)
