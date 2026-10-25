ign_results, ign_stream_results, ign_gt_results = [], [], []
ign_initial_hashes = {}
ign_sampling_hashes = {}
for directory in IGN_RUN_DIRS:
    best = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    last = torch.load(directory / "last.pt", map_location="cpu", weights_only=True)
    config = best["fit_config"]
    seed, weight = config["seed"], config["ignored_weight"]
    if best["signature"] != fit_signature()[0] or best["decoder"] != IGN_DECODER:
        raise ValueError("Incompatible best checkpoint.")
    if last["completed_epoch"] != IGN_FIT["epochs"] or last["optimizer_steps"] != IGN_FIT["epochs"] * math.ceil(IGN_FIT["samples_per_epoch"] / IGN_FIT["batch_size"]):
        raise AssertionError("Unequal training budget.")
    signature = [r["sampling_sha256"] for r in last["history"]]
    if seed in ign_initial_hashes:
        assert ign_initial_hashes[seed] == last["initial_model_sha256"]
        assert ign_sampling_hashes[seed] == signature
    else:
        ign_initial_hashes[seed] = last["initial_model_sha256"]
        ign_sampling_hashes[seed] = signature
    pred = [e for sid, p in sorted(best["probabilities"].items()) for e in decode_probabilities(p.numpy(), sid, RATE_HZ, IGN_DECODER)]
    path = directory / "final_val.csv"
    report = write_and_score_events(pred, VAL_GT, VAL_DURATIONS, path)
    if report != best["report"]:
        raise AssertionError("Saved probability/metric mismatch.")
    pred = official_evaluator.validate_predictions(path, VAL_DURATIONS)
    info = {"seed": seed, "ignored_weight": weight, "best_epoch": best["epoch"]}
    ign_results.append({**info, "optimizer_steps": last["optimizer_steps"], **metric_row(directory.name, report)})
    for sid in sorted(VAL_DURATIONS):
        ground = [g for g in VAL_GT if g["stream_id"] == sid]
        predictions = [p for p in pred if p["stream_id"] == sid]
        stream_report = official_evaluator.evaluate(ground, predictions, {sid: VAL_DURATIONS[sid]})
        ign_stream_results.append({**info, "stream_id": sid, **metric_row(directory.name, stream_report)})
        for theta in [0.3, 0.5]:
            match = official_evaluator._match_stream(ground, predictions, theta)
            used = {pair[1] for pair in match["pairs"]}
            for i, g in enumerate(match["scored"]):
                found = events.loc[events["stream_id"].eq(sid) & np.isclose(events["t_start"], g["t_start"], rtol=0, atol=1e-7) &
                                   np.isclose(events["t_end"], g["t_end"], rtol=0, atol=1e-7)]
                if len(found) != 1:
                    raise ValueError("Ambiguous GT type mapping.")
                row = found.iloc[0]
                ign_gt_results.append({**info, "stream_id": sid, "tiou": theta, "t_start": g["t_start"], "t_end": g["t_end"],
                                       "fall_type": row.get("fall_type", "unknown"), "dataset": row.get("dataset", "unknown"), "tp": int(i in used)})
    del best, last
IGN_RESULTS = pd.DataFrame(ign_results)
control = IGN_RESULTS.loc[IGN_RESULTS["ignored_weight"].eq(0)].set_index("seed")
for metric in ["mean_event_f1", "f1@0.5", "fa_per_hour@0.3"]:
    IGN_RESULTS["delta_" + metric] = IGN_RESULTS[metric] - IGN_RESULTS["seed"].map(control[metric])
IGN_RESULTS["delta_mean_f1_pp"] = 100 * IGN_RESULTS["delta_mean_event_f1"]
IGN_RESULTS.to_csv(IGN_STUDY_DIR / "comparison_by_seed.csv", index=False)
pd.DataFrame(ign_stream_results).to_csv(IGN_STUDY_DIR / "comparison_by_stream.csv", index=False)
IGN_GT_MATCHES = pd.DataFrame(ign_gt_results)
IGN_GT_MATCHES.to_csv(IGN_STUDY_DIR / "matched_gt.csv", index=False)
IGN_RECALL = IGN_GT_MATCHES.groupby(["seed", "ignored_weight", "tiou", "fall_type"], as_index=False).agg(evaluable=("tp", "size"), tp=("tp", "sum"))
IGN_RECALL["fn"] = IGN_RECALL["evaluable"] - IGN_RECALL["tp"]
IGN_RECALL["recall"] = IGN_RECALL["tp"] / IGN_RECALL["evaluable"]
IGN_RECALL.to_csv(IGN_STUDY_DIR / "recall_by_type.csv", index=False)
dataset_recall = IGN_GT_MATCHES.groupby(["seed", "ignored_weight", "tiou", "dataset"], as_index=False).agg(evaluable=("tp", "size"), tp=("tp", "sum"))
dataset_recall["recall"] = dataset_recall["tp"] / dataset_recall["evaluable"]
dataset_recall.to_csv(IGN_STUDY_DIR / "recall_by_dataset.csv", index=False)
control_matches = IGN_GT_MATCHES.loc[IGN_GT_MATCHES["ignored_weight"].eq(0)]
keys = ["seed", "tiou", "stream_id", "t_start", "t_end"]
transitions = IGN_GT_MATCHES.merge(control_matches[keys + ["tp"]].rename(columns={"tp": "control_tp"}), on=keys, validate="many_to_one")
transitions["transition"] = np.select([transitions["tp"].eq(1) & transitions["control_tp"].eq(0),
                                       transitions["tp"].eq(0) & transitions["control_tp"].eq(1), transitions["tp"].eq(1)],
                                      ["gained_TP", "lost_TP", "kept_TP"], default="still_FN")
transitions.to_csv(IGN_STUDY_DIR / "gt_transitions_vs_control.csv", index=False)
IGN_AGGREGATE = IGN_RESULTS.groupby("ignored_weight", as_index=False).agg(
    seeds=("seed", "nunique"), mean_event_f1=("mean_event_f1", "mean"), sd_across_seeds=("mean_event_f1", "std"),
    mean_delta_f1_pp=("delta_mean_f1_pp", "mean"), min_delta_f1_pp=("delta_mean_f1_pp", "min"),
    max_delta_f1_pp=("delta_mean_f1_pp", "max"), mean_f1_at_05=("f1@0.5", "mean"),
    mean_fa_per_hour=("fa_per_hour@0.3", "mean"))
IGN_AGGREGATE.to_csv(IGN_STUDY_DIR / "summary_across_seeds.csv", index=False)
print("=== D08 CỐ ĐỊNH — SO VỚI WEIGHT 0 CÙNG SEED ===")
display(IGN_RESULTS[["seed", "ignored_weight", "best_epoch", "mean_event_f1", "delta_mean_f1_pp", "f1@0.5", "tp@0.3", "fp@0.3", "fn@0.3", "fa_per_hour@0.3"]].round(5))
display(IGN_AGGREGATE.round(5))
display(IGN_RECALL.round(4))
fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
for seed, group in IGN_RESULTS.groupby("seed"):
    group = group.sort_values("ignored_weight")
    for ax, metric, title in zip(axes, ["mean_event_f1", "f1@0.5", "fa_per_hour@0.3"],
                                  ["Mean event F1", "F1 at tIoU 0.5", "False alarms / hour"]):
        ax.plot(group["ignored_weight"], group[metric], "o-", label=f"Seed {seed}")
        ax.set(xlabel="Ignored loss weight (train only)", ylabel=title)
        ax.grid(alpha=.2)
axes[0].legend()
fig.savefig(IGN_STUDY_DIR / "comparison.png", dpi=180)
plt.show()
plt.close(fig)
note = """# Train-only ignored-supervision ablation

Validation is development only. No validation frames/labels enter training or RMS fitting.
Ignored exact train intervals are positive with weight 0/.25/.5/1; evaluable has priority.
Padding remains masked. Sampling remains 50% evaluable-centered / 50% uniform at all weights.
Best epoch selected independently using fixed D08. All runs have identical epoch budgets.
summary_across_seeds is a mean across repeated runs, not a new pooled official event score.
Two seeds do not establish statistical significance. No deployment winner is automatically selected.
Check planned_train_ignored_exposure.csv before interpreting a failure to improve.
Low-quality/review labels may have uncertain boundaries; lower weight does not correct their timing.
Raw data, cache, model/checkpoint, optimizer and RNG are stored/referenced on Drive.
Resume by Run all with unchanged configuration; unfinished epoch repeats, completed runs skip training.
"""
(IGN_STUDY_DIR / "README.md").write_text(note, encoding="utf-8")
ign_artifacts = {str(p.relative_to(IGN_STUDY_DIR)): {"bytes": p.stat().st_size, "sha256": ign_file_sha(p)}
                 for p in sorted(IGN_STUDY_DIR.rglob("*")) if p.is_file() and p.name != "artifact_manifest.json" and not p.name.endswith(".pending")}
ign_json_save({"study_contract": ign_contract, "files": ign_artifacts, "all_runs_verified": True}, IGN_STUDY_DIR / "artifact_manifest.json")
print("Lưu Drive:", IGN_STUDY_DIR)
print("Development only; chưa chọn winner hay thay đổi main/baseline.")
