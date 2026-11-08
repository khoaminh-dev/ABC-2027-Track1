# Every outcome uses official global matching, never a best-IoU shortcut.
EF_RECALL = EF_GT.groupby(["candidate", "tiou", "fall_type"], dropna=False, as_index=False).agg(
    evaluable=("tp", "size"), tp=("tp", "sum"))
EF_RECALL["fn"] = EF_RECALL.evaluable - EF_RECALL.tp
EF_RECALL["recall"] = EF_RECALL.tp / EF_RECALL.evaluable
EF_RECALL.to_csv(AUDIT_DIR / "recall_all_fall_types.csv", index=False)
ef_transitions = []
for candidate in EF_REPORTS:
    anchor = next((p["anchor"] + "__E35" for p in EF_PLAN if p["id"] == candidate), None)
    for before in dict.fromkeys(["blend__E35", "old__E35"] + ([anchor] if anchor else [])):
        if before == candidate:
            continue
        keys = ["stream_id", "event_id", "tiou", "t_start", "t_end"]
        a = EF_GT.loc[EF_GT.candidate.eq(before), keys + ["tp"]].rename(columns={"tp": "before_tp"})
        b = EF_GT.loc[EF_GT.candidate.eq(candidate)]
        j = b.merge(a, on=keys, validate="one_to_one")
        assert len(j) == len(a) == len(b)
        j["baseline"] = before
        j["transition"] = np.select([j.tp.gt(j.before_tp), j.tp.lt(j.before_tp), j.tp.eq(1)],
                                     ["gained_TP", "lost_TP", "kept_TP"], default="still_FN")
        ef_transitions.append(j)
EF_TRANSITIONS = pd.concat(ef_transitions, ignore_index=True)
EF_TRANSITIONS.to_csv(AUDIT_DIR / "all_gt_transitions.csv", index=False)
EF_TRANSITION_COUNTS = EF_TRANSITIONS.groupby(["baseline", "candidate", "tiou", "transition"]).size().rename("events").reset_index()
EF_TRANSITION_COUNTS.to_csv(AUDIT_DIR / "transition_counts.csv", index=False)
EF_DECISION_COUNTS = EF_DECISION_TABLE.groupby(["candidate", "decision"]).size().rename("proposals").reset_index()
EF_DECISION_COUNTS.to_csv(AUDIT_DIR / "proposal_decision_counts.csv", index=False)

# Each retained proposal can be TP, FP or ignored at each threshold. Rejected
# proposals are compared against the predeclared 'none' policy using its FULL
# official matching result, NOT individual overlap with a hand-selected GT.
ef_outcomes = []
def ef_interval_key(candidate, sid, start, end, theta):
    return candidate, sid, round(float(start), 7), round(float(end), 7), theta
status_index = {ef_interval_key(r["candidate"], r["stream_id"], r["t_start"], r["t_end"], r["tiou"]): r["status"]
                for r in EF_PRED_STATUS.to_dict("records")}
for row in EF_DECISIONS:
    policy = next(p for p in EF_PLAN if p["id"] == row["candidate"])
    ungated = policy["anchor"] + "_rescue_none"
    for theta in [.1, .3, .5, .7]:
        def lookup(name):
            return status_index.get(ef_interval_key(name, row["stream_id"], row["t_start"], row["t_end"], theta))
        outcome = lookup(row["candidate"]) if row["decision"] == "accepted" else None
        if row["decision"] == "accepted" and outcome is None:
            raise AssertionError("Accepted proposal missing from official predictions")
        ef_outcomes.append({**row, "tiou": theta, "official_added_status": outcome,
                            "status_in_full_ungated_policy": lookup(ungated) if row["decision"] == "support_gate_failed" else None})
EF_OUTCOMES = pd.DataFrame(ef_outcomes, columns=EF_DECISION_COLUMNS + ["tiou", "official_added_status", "status_in_full_ungated_policy"])
EF_OUTCOMES.to_csv(AUDIT_DIR / "proposal_outcomes_and_ungated_counterfactual.csv", index=False)
EF_ADDED_COUNTS = EF_OUTCOMES.loc[EF_OUTCOMES.decision.eq("accepted")].groupby(
    ["candidate", "tiou", "official_added_status"]).size().rename("events").reset_index()
EF_ADDED_COUNTS.to_csv(AUDIT_DIR / "added_tp_fp_ignored.csv", index=False)
EF_GATE_REJECTS = EF_OUTCOMES.loc[EF_OUTCOMES.decision.eq("support_gate_failed")].groupby(
    ["candidate", "tiou", "status_in_full_ungated_policy"], dropna=False).size().rename("events").reset_index()
EF_GATE_REJECTS.to_csv(AUDIT_DIR / "gate_rejects_under_full_ungated_matching.csv", index=False)

stream_rows, sensitivity = [], []
for name, predictions in EF_PREDICTIONS.items():
    for sid, duration in sorted(VAL_DURATIONS.items()):
        report = official_evaluator.evaluate([g for g in VAL_GT if g["stream_id"] == sid],
            [p for p in predictions if p["stream_id"] == sid], {sid: duration})
        stream_rows.append({"candidate": name, "stream_id": sid, **metric_row(name, report)})
    for omitted in sorted(VAL_DURATIONS):
        remaining = {sid: d for sid, d in VAL_DURATIONS.items() if sid != omitted}
        if not remaining:
            continue
        report = official_evaluator.evaluate([g for g in VAL_GT if g["stream_id"] in remaining],
            [p for p in predictions if p["stream_id"] in remaining], remaining)
        sensitivity.append({"candidate": name, "omitted_stream": omitted, **metric_row(name, report)})
EF_STREAMS, EF_SENSITIVITY = pd.DataFrame(stream_rows), pd.DataFrame(sensitivity)
EF_STREAMS.to_csv(AUDIT_DIR / "per_stream_metrics.csv", index=False)
EF_SENSITIVITY.to_csv(AUDIT_DIR / "leave_one_stream_out_sensitivity_NOT_CV.csv", index=False)
print("=== ĐỀ XUẤT THÊM: TP/FP/IGNORED TẠI tIoU 0.3 — MATCH CHÍNH THỨC ===")
display(EF_ADDED_COUNTS.loc[EF_ADDED_COUNTS.tiou.eq(.3)])
print("=== RECALL BỐN LOẠI TÉ — CONTROL VÀ CẤU HÌNH ĐƯỢC CHỌN ===")
display(EF_RECALL.loc[EF_RECALL.candidate.isin(NATIVE + [EF_SELECTED]) & EF_RECALL.tiou.isin([.3, .5])].round(4))
print("Các bảng đầy đủ đã lưu Drive. Leave-one-stream-out chỉ là độ nhạy trên development, không phải CV độc lập.")
