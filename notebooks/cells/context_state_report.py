def ctx_score(probabilities, decoder, destination):
    predictions = [e for sid, p in sorted(probabilities.items()) for e in decode_probabilities(p, sid, RATE_HZ, decoder)]
    report = write_and_score_events(predictions, VAL_GT, VAL_DURATIONS, destination)
    return report, official_evaluator.validate_predictions(destination, VAL_DURATIONS)


def ctx_average(items, weights):
    if not items or len(items) != len(weights) or min(weights) < 0 or not np.isclose(sum(weights), 1):
        raise ValueError("Invalid ensemble weights")
    keys = set(items[0])
    if any(set(p) != keys for p in items):
        raise ValueError("Ensemble stream mismatch")
    return {sid: sum(float(w) * p[sid].astype(np.float64) for w, p in zip(weights, items)).astype(np.float32) for sid in sorted(keys)}


def ctx_matches(candidate, predictions):
    rows = []
    for sid in sorted(VAL_DURATIONS):
        ground = [g for g in VAL_GT if g["stream_id"] == sid]
        pred = [p for p in predictions if p["stream_id"] == sid]
        for theta in [.3, .5]:
            match = official_evaluator._match_stream(ground, pred, theta)
            matched = {pair[1] for pair in match["pairs"]}
            for i, g in enumerate(match["scored"]):
                found = events.loc[events["stream_id"].eq(sid) & np.isclose(events["t_start"], g["t_start"], rtol=0, atol=1e-7)
                                   & np.isclose(events["t_end"], g["t_end"], rtol=0, atol=1e-7)]
                if len(found) != 1:
                    raise ValueError("Ambiguous event metadata")
                rows.append({"candidate": candidate, "stream_id": sid, "tiou": theta, "t_start": g["t_start"],
                             "t_end": g["t_end"], "fall_type": found.iloc[0].get("fall_type", "unknown"),
                             "dataset": found.iloc[0].get("dataset", "unknown"), "tp": int(i in matched)})
    return rows


ctx_paired_rows, ctx_pair_matches = [], []
for name, run in CTX_RUNS.items():
    report, predictions = ctx_score(run["probabilities"], CTX_D08, run["directory"] / "paired_d08.csv")
    ctx_paired_rows.append({"seed": run["seed"], "arm": run["arm"], "best_epoch": run["best_epoch"], **metric_row(name, report)})
    ctx_pair_matches.extend(ctx_matches(name, predictions))
CTX_PAIRED = pd.DataFrame(ctx_paired_rows)
controls = CTX_PAIRED.loc[CTX_PAIRED["arm"].eq("control")].set_index("seed")
CTX_PAIRED["delta_f1_pp"] = 100 * (CTX_PAIRED["mean_event_f1"] - CTX_PAIRED["seed"].map(controls["mean_event_f1"]))
CTX_PAIRED.to_csv(CTX_STUDY_DIR / "paired_D08.csv", index=False)
print("=== ĐỐI CHỨNG CÙNG SEED — D08 CỐ ĐỊNH ===")
display(CTX_PAIRED[["seed", "arm", "best_epoch", "mean_event_f1", "delta_f1_pp", "f1@0.5", "tp@0.3", "fp@0.3", "fn@0.3", "fa_per_hour@0.3"]].round(5))
paired_matches = pd.DataFrame(ctx_pair_matches)
paired_matches.to_csv(CTX_STUDY_DIR / "paired_event_matches.csv", index=False)
paired_recall = paired_matches.groupby(["candidate", "tiou", "fall_type"], as_index=False).agg(evaluable=("tp", "size"), tp=("tp", "sum"))
paired_recall["recall"] = paired_recall["tp"] / paired_recall["evaluable"]
paired_recall.to_csv(CTX_STUDY_DIR / "paired_type_recall.csv", index=False)
display(paired_recall.round(4))
ctx_transition_rows = []
for seed in CTX_SEEDS:
    control = paired_matches.loc[paired_matches["candidate"].eq(f"control_s{seed}")]
    context = paired_matches.loc[paired_matches["candidate"].eq(f"context_s{seed}")]
    keys = ["stream_id", "tiou", "t_start", "t_end"]
    delta = context.merge(control[keys + ["tp"]].rename(columns={"tp": "control_tp"}), on=keys, validate="one_to_one")
    delta["seed"] = seed
    delta["transition"] = np.select([delta["tp"].gt(delta["control_tp"]), delta["tp"].lt(delta["control_tp"]), delta["tp"].eq(1)],
                                     ["gained_TP", "lost_TP", "kept_TP"], default="still_FN")
    ctx_transition_rows.append(delta)
transitions = pd.concat(ctx_transition_rows, ignore_index=True)
transitions.to_csv(CTX_STUDY_DIR / "paired_gt_transitions.csv", index=False)
display(transitions.groupby(["seed", "tiou", "transition"]).size().rename("events").reset_index())

CTX_CANDIDATES = {k: {"probabilities": v["probabilities"], "members": v["members"]} for k, v in CTX_RUNS.items()}
for arm in ["control", "context"]:
    runs = [CTX_RUNS[f"{arm}_s{seed}"] for seed in CTX_SEEDS]
    CTX_CANDIDATES[arm + "_mean"] = {
        "probabilities": ctx_average([r["probabilities"] for r in runs], [.5, .5]),
        "members": [{**r["members"][0], "weight": .5} for r in runs],
    }

CTX_OLD_VERIFIED = False
if CTX_OLD_SELECTED.is_dir():
    pipeline = json.loads((CTX_OLD_SELECTED / "pipeline.json").read_text(encoding="utf-8"))
    expected_names = {"s3407_pw1_drop0.15", "s2027_pw1.5_drop0.15", "s3407_pw2_drop0.15", "s2027_pw1_drop0.15"}
    if pipeline["candidate"] != "ensemble_35" or len(pipeline["members"]) != 4 or {m["run_id"] for m in pipeline["members"]} != expected_names:
        raise ValueError("Historical pipeline is not ensemble35")
    for key in ["high_threshold", "low_threshold", "merge_gap_s", "min_duration_s", "score"]:
        if pipeline["decoder"][key] != CTX_E35_DECODER[key]:
            raise ValueError("Historical decoder changed")
    old_members, old_probabilities = [], []
    for member in pipeline["members"]:
        checkpoint_path = (CTX_OLD_SELECTED / member["checkpoint"]).resolve()
        if not checkpoint_path.is_relative_to(CTX_OLD_SELECTED.resolve()) or member["weight"] != .25:
            raise ValueError("Unexpected checkpoint path/weight")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        metadata = {"model": checkpoint["model_config"], "preprocess": checkpoint["preprocess"], "train_rms": checkpoint["train_rms"],
                    "streams": stream_table[["stream_id", "split", "frames"]].sort_values("stream_id").to_dict("records"),
                    "source_sha256": {n: ign_file_sha(DATA_ROOT / n) for n in ["streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]}}
        signature = hashlib.sha256(json.dumps(metadata, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        if signature != checkpoint["signature"] or checkpoint["preprocess"] != pipeline["preprocess"] or checkpoint["epoch"] != member["epoch"]:
            raise ValueError("Historical metadata/epoch mismatch")
        np.testing.assert_allclose(checkpoint["train_rms"], TRAIN_RMS, rtol=1e-12, atol=0)
        # Model configs differ in loss/seed, not preprocessing/window geometry.
        for key in ["rate_hz", "ema_tau_s", "channels", "radar_serials"]:
            if checkpoint["preprocess"][key] != PREPROCESS[key]:
                raise ValueError(f"Historical preprocessing mismatch: {key}")
        MODEL_CONFIG = dict(checkpoint["model_config"])
        if (MODEL_CONFIG["input_frames"], MODEL_CONFIG["core_frames"], MODEL_CONFIG["context_frames_each_side"]) != (400, 200, 100):
            raise ValueError("Historical window geometry mismatch")
        net = ContextFallNet(MODEL_CONFIG).to(DEVICE)
        net.load_state_dict(checkpoint["model_state"], strict=True)
        if state_fingerprint(net) != member["model_sha256"] or checkpoint["model_sha256"] != member["model_sha256"]:
            raise ValueError("Historical weights mismatch")
        dataset = ContextWindowDataset(cache_index, gt_records, "val", TRAIN_RMS)
        with redirect_stdout(io.StringIO()):
            fresh, _ = predict_full_streams(net, DataLoader(dataset, batch_size=8), cache_index, DEVICE)
        for sid, p in fresh.items():
            np.testing.assert_allclose(p, checkpoint["probabilities"][sid].numpy(), atol=2e-6, rtol=1e-5)
        old_probabilities.append(fresh)
        old_members.append({"path": str(checkpoint_path), "weight": .25, "model_sha256": member["model_sha256"]})
        for mapping in list(dataset.features.values()) + list(dataset.targets.values()):
            mapping._mmap.close()
        del net, dataset, checkpoint
        gc.collect()
        torch.cuda.empty_cache()
    old_mean = ctx_average(old_probabilities, [.25] * 4)
    with np.load(CTX_OLD_SELECTED / "validation_probabilities.npz", allow_pickle=False) as saved:
        if set(saved.files) != set(old_mean):
            raise ValueError("Historical streams mismatch")
        for sid, p in old_mean.items():
            np.testing.assert_allclose(p, saved[sid], atol=2e-6, rtol=1e-5)
    report, preds = ctx_score(old_mean, CTX_E35_DECODER, CTX_STUDY_DIR / "old_ensemble_verified.csv")
    if abs(report["ranking_score"]["f1_mean"] - .8177083333333334) > 1e-12 or official_order(report) != official_order(pipeline["report"]):
        raise ValueError("Historical score did not reproduce; do not silently claim .81771")
    old_events = official_evaluator.validate_predictions(CTX_OLD_SELECTED / "validation_predictions.csv", VAL_DURATIONS)
    if len(preds) != len(old_events):
        raise ValueError("Historical event count changed")
    for a, b in zip(preds, old_events):
        if any(a[k] != b[k] for k in ["stream_id", "t_start", "t_end"]):
            raise ValueError("Historical event boundaries changed")
        np.testing.assert_allclose(a["score"], b["score"], atol=2e-6, rtol=1e-5)
    CTX_CANDIDATES["old_ensemble35"] = {"probabilities": old_mean, "members": old_members}
    CTX_OLD_VERIFIED = True
    for fraction in [.25, .50]:
        context = CTX_CANDIDATES["context_mean"]
        CTX_CANDIDATES[f"old_plus_context_{fraction:g}"] = {
            "probabilities": ctx_average(old_probabilities + [CTX_RUNS[f"context_s{s}"]["probabilities"] for s in CTX_SEEDS],
                                         [.25 * (1 - fraction)] * 4 + [.5 * fraction] * 2),
            "members": [{**m, "weight": m["weight"] * (1 - fraction)} for m in old_members]
                       + [{**m, "weight": m["weight"] * fraction} for m in context["members"]],
        }
    print("Ensemble35: fresh inference + evaluator PASS (.81771)")
else:
    print("Không có selected_pipeline cũ: chỉ xếp hạng run mới; .81771 là mốc lịch sử chưa kiểm chứng ở phiên này.")

ctx_final_rows, ctx_reports, ctx_final_matches, ctx_stream_rows = [], {}, [], []
for name, candidate in CTX_CANDIDATES.items():
    for decoder_name, decoder in [("D08", CTX_D08), ("E35", CTX_E35_DECODER)]:
        key = name + "__" + decoder_name
        report, predictions = ctx_score(candidate["probabilities"], decoder, CTX_STUDY_DIR / (key + ".csv"))
        ctx_reports[key] = (report, name, decoder)
        ctx_final_rows.append({"candidate": name, "decoder": decoder_name, **metric_row(key, report)})
        ctx_final_matches.extend(ctx_matches(key, predictions))
        for sid in sorted(VAL_DURATIONS):
            r = official_evaluator.evaluate([g for g in VAL_GT if g["stream_id"] == sid],
                                           [p for p in predictions if p["stream_id"] == sid], {sid: VAL_DURATIONS[sid]})
            ctx_stream_rows.append({"candidate": key, "stream_id": sid, **metric_row(key, r)})
ranking_keys = sorted(ctx_reports, key=lambda k: official_order(ctx_reports[k][0]), reverse=True)
rank = {k: i + 1 for i, k in enumerate(ranking_keys)}
CTX_LEADERBOARD = pd.DataFrame(ctx_final_rows)
CTX_LEADERBOARD["rank"] = CTX_LEADERBOARD["source"].map(rank)
CTX_LEADERBOARD = CTX_LEADERBOARD.sort_values("rank")
CTX_LEADERBOARD.to_csv(CTX_STUDY_DIR / "development_leaderboard.csv", index=False)
pd.DataFrame(ctx_stream_rows).to_csv(CTX_STUDY_DIR / "final_by_stream.csv", index=False)
final_matches = pd.DataFrame(ctx_final_matches)
final_matches.to_csv(CTX_STUDY_DIR / "final_event_matches.csv", index=False)
recall = final_matches.groupby(["candidate", "tiou", "fall_type"], as_index=False).agg(evaluable=("tp", "size"), tp=("tp", "sum"))
recall["recall"] = recall["tp"] / recall["evaluable"]
recall.to_csv(CTX_STUDY_DIR / "final_recall_by_type.csv", index=False)
print("=== DEVELOPMENT — 2 DECODER CHỐT TRƯỚC, KHÔNG PHẢI TEST ===")
display(CTX_LEADERBOARD[["rank", "candidate", "decoder", "mean_event_f1", "f1@0.5", "tp@0.3", "fp@0.3", "fn@0.3", "fa_per_hour@0.3"]].round(5))

ctx_winner = ranking_keys[0]
winner_report, winner_name, winner_decoder = ctx_reports[ctx_winner]
winner = CTX_CANDIDATES[winner_name]
CTX_SELECTED_DIR = CTX_STUDY_DIR / "selected_pipeline"
CTX_SELECTED_DIR.mkdir(exist_ok=True)
export_members = []
for i, member in enumerate(winner["members"]):
    source = Path(member["path"])
    dest = CTX_SELECTED_DIR / f"member_{i:02d}.pt"
    pending = dest.with_suffix(".pending")
    shutil.copyfile(source, pending)
    if ign_file_sha(pending) != ign_file_sha(source):
        raise IOError("Checkpoint export checksum mismatch")
    pending.replace(dest)
    export_members.append({"checkpoint": dest.name, "weight": member["weight"], "model_sha256": member["model_sha256"], "sha256": ign_file_sha(dest)})
np.savez_compressed(CTX_SELECTED_DIR / "validation_probabilities.npz", **winner["probabilities"])
ctx_score(winner["probabilities"], winner_decoder, CTX_SELECTED_DIR / "validation_predictions.csv")
CTX_PIPELINE = {"version": "context_state_bundle_v1", "candidate": ctx_winner, "members": export_members,
                "decoder": winner_decoder, "report": winner_report, "context_spec": CTX_FEATURE_SPEC,
                "context_scaler": CTX_SCALER, "context_names": CTX_NAMES, "train_rms": TRAIN_RMS.tolist(),
                "preprocess": {k: v for k, v in PREPROCESS.items() if k != "cache_dir"},
                "evaluator_sha256": ign_file_sha(DATA_ROOT / "src/abc2027/evaluate.py"),
                "implementation_sha256": CTX_IMPLEMENTATION_SHA256, "old_baseline_verified": CTX_OLD_VERIFIED,
                "development_only": True, "ignore_flagged": True,
                "search": {"training_runs": 4, "epochs_each": CTX_EPOCHS, "final_candidates": len(ctx_reports)}}
ign_json_save(CTX_PIPELINE, CTX_SELECTED_DIR / "pipeline.json")
shutil.copyfile(DATA_ROOT / "src/abc2027/evaluate.py", CTX_SELECTED_DIR / "evaluate.py")
gain = 100 * (winner_report["ranking_score"]["f1_mean"] - .8177083333333334)
print(f"Selected: {ctx_winner} | F1={winner_report['ranking_score']['f1_mean']:.5f} | delta vs historical={gain:+.3f} pp")
print("Dữ liệu này đã dùng chọn checkpoint/decoder nhiều lần; mức tăng chưa chứng minh khả năng tổng quát trên test.")
print("Drive:", CTX_SELECTED_DIR)
