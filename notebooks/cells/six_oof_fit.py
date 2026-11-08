"""Cross-fit and freeze the selector before loading validation probabilities."""
TRAIN_DURATIONS = {sid: cache_manifest["streams"][sid]["frames"] / RATE_HZ for sid in train_ids}
TRAIN_GT = [g for g in gt_records if g["stream_id"] in train_ids]
train_anchor_report = mr_report(mr_rank_anchors(S6_OOF_ANCHORS), TRAIN_GT, TRAIN_DURATIONS, official_evaluator)
rows, crossfit = [], {}
for multiplier in MR_POSITIVE_MULTIPLIERS:
    gain, fp = mr_crossfit(S6_OOF_X, S6_TARGETS, S6_OOF_FOLDS, multiplier)
    crossfit[multiplier] = (gain, fp)
    for penalty in MR_FP_PENALTIES:
        utility = gain - penalty * fp
        all_predictions, _ = mr_apply(S6_OOF_ANCHORS, S6_OOF_RESCUES, utility, float("-inf"))
        all_report = mr_report(all_predictions, TRAIN_GT, TRAIN_DURATIONS, official_evaluator)
        all_gain = {theta: max(0, all_report["by_theta"][theta]["tp"] -
                                  train_anchor_report["by_theta"][theta]["tp"])
                    for theta in ["0.3", "0.5"]}
        required = {theta: math.ceil(MR_RESCUE_RECALL_FRACTION * value)
                    for theta, value in all_gain.items()}
        for threshold in MR_THRESHOLDS:
            predictions, decisions = mr_apply(S6_OOF_ANCHORS, S6_OOF_RESCUES, utility, threshold)
            report = mr_report(predictions, TRAIN_GT, TRAIN_DURATIONS, official_evaluator)
            selected_gain = {theta: report["by_theta"][theta]["tp"] -
                                    train_anchor_report["by_theta"][theta]["tp"] for theta in required}
            safe = all_gain["0.3"] > 0 and all(
                selected_gain[theta] >= required[theta] for theta in required)
            rows.append({"positive_multiplier": multiplier, "fp_penalty": penalty,
                         "utility_threshold": "all" if np.isneginf(threshold) else threshold,
                         "numeric_threshold": threshold, "rescue_recall_constraint_pass": safe,
                         "accepted_rescues": sum(d["decision"] == "accepted" for d in decisions),
                         "all_rescue_gain@0.3": all_gain["0.3"], "all_rescue_gain@0.5": all_gain["0.5"],
                         "selected_gain@0.3": selected_gain["0.3"],
                         "selected_gain@0.5": selected_gain["0.5"], **mr_result_row("train_oof", report)})
S6_GRID = pd.DataFrame(rows)
safe = S6_GRID.loc[S6_GRID.rescue_recall_constraint_pass].copy()
if safe.empty:
    raise RuntimeError("No train-only policy satisfies the locked rescue-recall constraint")
safe["_key"] = list(zip(safe.mean_event_f1, safe["f1@0.5"], -safe["fp@0.3"],
                         safe["selected_gain@0.3"], safe["selected_gain@0.5"],
                         -safe.positive_multiplier, -safe.fp_penalty))
selected_index = max(safe.index, key=lambda i: safe.loc[i, "_key"])
S6_SELECTED = S6_GRID.loc[selected_index].to_dict()
S6_MULTIPLIER = float(S6_SELECTED["positive_multiplier"])
S6_FP_PENALTY = float(S6_SELECTED["fp_penalty"])
S6_THRESHOLD = float(S6_SELECTED["numeric_threshold"])
S6_MODELS = mr_fit_models(S6_OOF_X, S6_TARGETS, np.arange(len(S6_TARGETS)), S6_MULTIPLIER)
S6_GRID.drop(columns=["numeric_threshold"]).to_csv(S6_DIR / "train_oof_policy_grid.csv", index=False)
joblib.dump(S6_MODELS, S6_DIR / "marginal_models.joblib")
ign_json_save({"positive_multiplier": S6_MULTIPLIER, "fp_penalty": S6_FP_PENALTY,
               "utility_threshold": "all" if np.isneginf(S6_THRESHOLD) else S6_THRESHOLD,
               "train_oof_mean_event_f1": float(S6_SELECTED["mean_event_f1"]),
               "rescue_recall_constraint_pass": True}, S6_DIR / "selected_train_policy.json")
reloaded = joblib.load(S6_DIR / "marginal_models.joblib")
for key in ["gain", "fp"]:
    np.testing.assert_array_equal(S6_MODELS[key].predict(S6_OOF_X), reloaded[key].predict(S6_OOF_X))
ign_json_save({"status": "FROZEN", "validation_accessed": False,
               "model_sha256": ign_file_sha(S6_DIR / "marginal_models.joblib"),
               "feature_schema_sha256": ign_file_sha(S6_DIR / "feature_schema.json"),
               "positive_multiplier": S6_MULTIPLIER, "fp_penalty": S6_FP_PENALTY,
               "utility_threshold": "all" if np.isneginf(S6_THRESHOLD) else S6_THRESHOLD},
              S6_DIR / "frozen_selector.json")
print("=== TRAIN-ONLY SIX-MEMBER POLICY ===")
display(S6_GRID.sort_values(["rescue_recall_constraint_pass", "mean_event_f1"], ascending=False)
        .drop(columns=["numeric_threshold"]).head(16).round(5))
print("FROZEN before validation | multiplier", S6_MULTIPLIER,
      "| FP penalty", S6_FP_PENALTY, "| threshold", S6_THRESHOLD)
