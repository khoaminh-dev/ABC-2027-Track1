IGN_DECODER = {**DECODER_CONFIG, "high_threshold": 0.35, "low_threshold": 0.20,
               "merge_gap_s": 0.20, "min_duration_s": 0.60, "status": "fixed_D08"}
IGN_TRAIN_INDEX = cache_index.loc[cache_index["split"].eq("train")].copy()
IGN_TRAIN_IDS = set(IGN_TRAIN_INDEX["stream_id"])
IGN_VAL_IDS = set(cache_index.loc[cache_index["split"].eq("val"), "stream_id"])
assert not IGN_TRAIN_IDS & IGN_VAL_IDS
IGN_TRAIN_GT = [copy.deepcopy(g) for g in gt_records if g["stream_id"] in IGN_TRAIN_IDS]
if not IGN_TRAIN_GT or not any(g["ignore"] for g in IGN_TRAIN_GT):
    raise ValueError("Missing train ignored labels.")
if len(set(IGN_SEEDS)) != len(IGN_SEEDS) or len(set(IGN_WEIGHTS)) != len(IGN_WEIGHTS) or 0.0 not in IGN_WEIGHTS:
    raise ValueError("Seeds/weights must be unique; include weight 0 control.")
IGN_FIT = {**FIT_CONFIG, "epochs": int(IGN_EPOCHS), "minimum_epochs": int(IGN_EPOCHS),
           "early_stop_patience": int(IGN_EPOCHS) + 1, "selection": "fixed_D08_official_order"}
ign_signature, ign_metadata = fit_signature()
ign_contract = {"version": "train_only_ignored_v1", "tag": IGN_STUDY_TAG,
                "implementation_sha256": IGN_IMPLEMENTATION_SHA256, "data_signature": ign_signature,
                "seeds": IGN_SEEDS, "weights": IGN_WEIGHTS, "fit": IGN_FIT, "decoder": IGN_DECODER,
                "train_ids": sorted(IGN_TRAIN_IDS), "val_ids": sorted(IGN_VAL_IDS)}
ign_study_key = hashlib.sha256(json.dumps(ign_contract, sort_keys=True, allow_nan=False).encode()).hexdigest()
IGN_STUDY_DIR = DATA_ROOT.parent / "training_studies" / ("ignored_supervision_" + ign_study_key[:20])
IGN_STUDY_DIR.mkdir(parents=True, exist_ok=True)
if (IGN_STUDY_DIR / "study.json").exists():
    if json.loads((IGN_STUDY_DIR / "study.json").read_text(encoding="utf-8")) != ign_contract:
        raise ValueError("Study contract mismatch; do not overwrite.")
else:
    ign_json_save(ign_contract, IGN_STUDY_DIR / "study.json")
ign_json_save(ign_metadata, IGN_STUDY_DIR / "data_model_preprocess.json")
np.save(IGN_STUDY_DIR / "train_rms.npy", TRAIN_RMS, allow_pickle=False)
ign_json_save({"python": platform.python_version(), "torch": str(torch.__version__),
               "cuda": torch.version.cuda, "device": str(DEVICE), "setup_artifacts": str(RUN_DIR),
               "cache_drive": str(IGN_CACHE_DRIVE)}, RUN_DIR / "ignored_study_runtime.json")
if "IGN_REPRODUCTION_SOURCE" in globals():
    source_path = IGN_STUDY_DIR / "reproduce_study.py"
    if source_path.exists() and source_path.read_text(encoding="utf-8") != IGN_REPRODUCTION_SOURCE:
        raise ValueError("Saved source differs.")
    source_path.write_text(IGN_REPRODUCTION_SOURCE, encoding="utf-8")

ign_audit_events = []
ign_audit_streams = []
for row in IGN_TRAIN_INDEX.itertuples(index=False):
    records = [g for g in IGN_TRAIN_GT if g["stream_id"] == row.stream_id]
    ignored_mask, overlap = ign_masks(row.stream_id, int(row.frames), records)
    original = np.load(row.target_path, allow_pickle=False)
    np.testing.assert_array_equal(original, frame_targets(int(row.frames), records))
    assert np.all(original[ignored_mask] == -1)
    ign_audit_streams.append({"stream_id": row.stream_id, "frames": int(row.frames),
                             "original_positive_frames": int((original == 1).sum()),
                             "original_negative_frames": int((original == 0).sum()),
                             "additional_ignored_only_positive_frames": int(ignored_mask.sum()),
                             "overlap_evaluable_priority_frames": int(overlap.sum()),
                             "padding_still_masked_frames": int(((original == -1) & ~ignored_mask).sum())})
    for g in records:
        found = events.loc[events["stream_id"].eq(row.stream_id) &
                           np.isclose(events["t_start"], g["t_start"], rtol=0, atol=1e-7) &
                           np.isclose(events["t_end"], g["t_end"], rtol=0, atol=1e-7)]
        if len(found) != 1:
            raise ValueError("Ambiguous metadata join.")
        metadata = found.iloc[0]
        a, b = ign_bounds(g["t_start"], g["t_end"], int(row.frames))
        ign_audit_events.append({"stream_id": row.stream_id, "t_start": g["t_start"], "t_end": g["t_end"],
                                 "duration_s": g["t_end"] - g["t_start"], "effective_ignore": bool(g["ignore"]),
                                 "original_ignore": str(metadata.get("ignore", "")),
                                 "quality": str(metadata.get("quality", "unknown")),
                                 "needs_review": str(metadata.get("needs_review", "unknown")),
                                 "fall_type": str(metadata.get("fall_type", "unknown")),
                                 "dataset": str(metadata.get("dataset", "unknown")),
                                 "overlap_evaluable_frames": int(overlap[a:b].sum()) if g["ignore"] else 0})
ign_event_audit = pd.DataFrame(ign_audit_events)
ign_frame_audit = pd.DataFrame(ign_audit_streams)
ign_event_audit.to_csv(IGN_STUDY_DIR / "train_event_audit.csv", index=False)
ign_frame_audit.to_csv(IGN_STUDY_DIR / "train_frame_audit.csv", index=False)
print("=== TRAIN ONLY — NHÃN ĐƯỢC BỔ SUNG ===")
display(ign_event_audit.groupby(["fall_type", "effective_ignore"]).size().unstack(fill_value=0))
display(ign_event_audit.groupby(["dataset", "effective_ignore", "quality", "needs_review"], dropna=False).size().rename("events").reset_index())
display(ign_frame_audit.sum(numeric_only=True).to_frame("frames"))

ign_exposure_rows, ign_schedule_rows = [], []
for seed in IGN_SEEDS:
    rows, schedule = ign_exposure(IGN_TRAIN_INDEX, IGN_TRAIN_GT, int(seed), IGN_FIT["epochs"], IGN_FIT["samples_per_epoch"])
    ign_exposure_rows.extend(rows)
    ign_schedule_rows.extend(schedule)
IGN_EXPOSURE = pd.DataFrame(ign_exposure_rows).merge(
    ign_event_audit[["stream_id", "t_start", "t_end", "fall_type", "dataset"]],
    on=["stream_id", "t_start", "t_end"], how="left", validate="many_to_one")
IGN_SCHEDULE = pd.DataFrame(ign_schedule_rows)
IGN_EXPOSURE.to_csv(IGN_STUDY_DIR / "planned_train_ignored_exposure.csv", index=False)
IGN_SCHEDULE.to_csv(IGN_STUDY_DIR / "planned_sampling_hashes.csv", index=False)
print("=== ĐỘ PHỦ IGNORED DỰ KIẾN SAU TOÀN BỘ EPOCH — KHÔNG ĐỔI SAMPLING ===")
display(IGN_EXPOSURE.assign(seen=IGN_EXPOSURE["covered_frames"].gt(0)).groupby(["seed", "fall_type"]).agg(
    ignored_events=("seen", "size"), events_seen=("seen", "sum"), mean_frame_coverage=("coverage_fraction", "mean")))

ign_checks = []
base_check = StreamWindowDataset(IGN_TRAIN_INDEX, IGN_TRAIN_GT, "train", TRAIN_RMS, 32, IGN_SEEDS[0])
try:
    base_check.set_epoch(2)
    for weight in IGN_WEIGHTS:
        candidate = IgnoredTrainDataset(IGN_TRAIN_INDEX, IGN_TRAIN_GT, "train", TRAIN_RMS, 32, IGN_SEEDS[0], weight)
        try:
            candidate.set_epoch(2)
            for i in [0, 1, 3, 7]:
                old, new = base_check[i], candidate[i]
                assert (old["stream_id"], old["core_start"]) == (new["stream_id"], new["core_start"]) == ign_sample_location(base_check, i)
                torch.testing.assert_close(old["x"], new["x"], atol=0, rtol=0)
                untouched = ~new["ignored_core"]
                torch.testing.assert_close(old["y"][untouched], new["y"][untouched], atol=0, rtol=0)
                if weight == 0:
                    torch.testing.assert_close(old["y"], new["y"], atol=0, rtol=0)
                    logits = torch.linspace(-2, 2, INPUT_FRAMES).unsqueeze(0)
                    torch.testing.assert_close(masked_core_bce(logits, old["y"].unsqueeze(0)),
                        ignored_core_bce(logits, new["y"].unsqueeze(0), new["loss_weight"].unsqueeze(0)), atol=0, rtol=0)
            ign_checks.append({"test": f"weight {weight:g}: same windows/input, label priority, control loss", "status": "PASS"})
        finally:
            ign_close(candidate)
finally:
    ign_close(base_check)
try:
    IgnoredTrainDataset(cache_index, gt_records, "train", TRAIN_RMS)
except ValueError:
    ign_checks.append({"test": "train dataset rejects validation input", "status": "PASS"})
else:
    raise AssertionError("Validation input was not rejected.")
pd.DataFrame(ign_checks).to_csv(IGN_STUDY_DIR / "contract_tests.csv", index=False)
display(pd.DataFrame(ign_checks))
print(f"Study: {IGN_STUDY_DIR}\n{len(IGN_SEEDS) * len(IGN_WEIGHTS)} runs × {IGN_FIT['epochs']} epochs | D08 cố định")
