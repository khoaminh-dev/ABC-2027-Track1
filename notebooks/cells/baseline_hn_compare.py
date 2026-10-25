hn_comparison_rows, hn_stream_rows, hn_recall_rows = [], [], []
hn_paths = [("historical_checkpoint_D08_reference", BASELINE_DIR), ("R0_control", HN_CONTROL_DIR)]
if HN_CANDIDATE_DIR is not None:
    hn_paths.append(("D1_hard_negative", HN_CANDIDATE_DIR))
    hn_r0_manifest = json.loads((HN_CONTROL_DIR / "manifest.json").read_text(encoding="utf-8"))
    hn_d1_manifest = json.loads((HN_CANDIDATE_DIR / "manifest.json").read_text(encoding="utf-8"))
    if hn_r0_manifest["initial_model_sha256"] != hn_d1_manifest["initial_model_sha256"]:
        raise AssertionError("R0/D1 không cùng weights khởi tạo.")
hn_gt_types = events[["stream_id", "t_start", "t_end", "fall_type"]].copy() if "fall_type" in events else None
for name, directory in hn_paths:
    checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["signature"] != fit_signature()[0]:
        raise ValueError("Checkpoint khác data/config.")
    predictions = [event for sid, p in sorted(checkpoint["probabilities"].items())
                   for event in decode_probabilities(p.numpy(), sid, RATE_HZ, HN_DECODER)]
    report = write_and_score_events(predictions, VAL_GT, VAL_DURATIONS, HN_STUDY_DIR / f"{name}_val.csv")
    predictions = official_evaluator.validate_predictions(HN_STUDY_DIR / f"{name}_val.csv", VAL_DURATIONS)
    hn_comparison_rows.append({"epoch": checkpoint["epoch"], **metric_row(name, report)})
    for sid in sorted(VAL_DURATIONS):
        ground = [g for g in VAL_GT if g["stream_id"] == sid]
        pred = [p for p in predictions if p["stream_id"] == sid]
        stream_report = official_evaluator.evaluate(ground, pred, {sid: VAL_DURATIONS[sid]})
        hn_stream_rows.append({"stream_id": sid, **metric_row(name, stream_report)})
        for theta in [0.3, 0.5]:
            matched = official_evaluator._match_stream(ground, pred, theta)
            used = {pair[1] for pair in matched["pairs"]}
            for i, gt in enumerate(matched["scored"]):
                fall_type = gt.get("fall_type", "unknown")
                if hn_gt_types is not None:
                    found = hn_gt_types.loc[hn_gt_types["stream_id"].eq(sid) &
                        np.isclose(hn_gt_types["t_start"], gt["t_start"], rtol=0, atol=1e-7) &
                        np.isclose(hn_gt_types["t_end"], gt["t_end"], rtol=0, atol=1e-7)]
                    if len(found) != 1:
                        raise ValueError("Không ánh xạ duy nhất loại té cho GT.")
                    fall_type = found.iloc[0]["fall_type"]
                hn_recall_rows.append({"source": name, "tiou": theta, "fall_type": fall_type,
                                       "stream_id": sid, "t_start": gt["t_start"], "t_end": gt["t_end"], "tp": int(i in used)})
hn_comparison = pd.DataFrame(hn_comparison_rows)
hn_control_score = float(hn_comparison.loc[hn_comparison["source"].eq("R0_control"), "mean_event_f1"].iloc[0])
hn_comparison["delta_vs_R0_pp"] = 100 * (hn_comparison["mean_event_f1"] - hn_control_score)
hn_recall_detail = pd.DataFrame(hn_recall_rows)
hn_recall = hn_recall_detail.groupby(["source", "tiou", "fall_type"], as_index=False).agg(evaluable=("tp", "size"), tp=("tp", "sum"))
hn_recall["fn"] = hn_recall["evaluable"] - hn_recall["tp"]
hn_recall["recall"] = hn_recall["tp"] / hn_recall["evaluable"]
hn_comparison.to_csv(HN_STUDY_DIR / "comparison.csv", index=False)
pd.DataFrame(hn_stream_rows).to_csv(HN_STUDY_DIR / "by_stream.csv", index=False)
hn_recall.to_csv(HN_STUDY_DIR / "recall_by_type.csv", index=False)
hn_recall_detail.to_csv(HN_STUDY_DIR / "matched_gt.csv", index=False)
display(hn_comparison.round(5))
display(hn_recall.round(4))
display(pd.DataFrame(hn_stream_rows)[["source", "stream_id", "mean_event_f1", "tp@0.3", "fp@0.3", "fn@0.3", "fa_per_hour@0.3"]].round(4))
fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
labels = ["Old + D08", "R0"] + (["D1"] if HN_CANDIDATE_DIR is not None else [])
axes[0].bar(labels, hn_comparison["mean_event_f1"], color=["#64748b", "#2563eb", "#ea580c"][:len(labels)])
axes[0].set(ylabel="Mean event F1", ylim=(0, 1))
axes[1].bar(labels, hn_comparison["fa_per_hour@0.3"], color=["#64748b", "#2563eb", "#ea580c"][:len(labels)])
axes[1].set(ylabel="False alarms / hour at tIoU 0.3")
fig.savefig(HN_STUDY_DIR / "comparison.png", dpi=160)
plt.show()
plt.close(fig)
print("So sánh D1 với R0; historical chỉ là tham chiếu. Một seed, validation development; chưa kết luận độ ổn định hay hiệu năng test.")
print("Artifacts:", HN_STUDY_DIR)
