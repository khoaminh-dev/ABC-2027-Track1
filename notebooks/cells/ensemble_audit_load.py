required = [STUDY_DIR / "study.json", STUDY_DIR / "development_leaderboard.csv",
            BUNDLE_DIR / "pipeline.json", BUNDLE_DIR / "artifact_manifest.json",
            DATA_ROOT / "streams_events.csv", DATA_ROOT / "src/abc2027/evaluate.py"]
missing = [str(p) for p in required if not p.is_file()]
if missing:
    raise FileNotFoundError(f"Thiếu artifacts, sửa STUDY_DIR nếu đã di chuyển: {missing}")
manifest = json.loads((BUNDLE_DIR / "artifact_manifest.json").read_text(encoding="utf-8"))
for name, digest in manifest["sha256"].items():
    file = audit_child(BUNDLE_DIR, name)
    if not file.is_file() or audit_sha(file) != digest:
        raise IOError(f"Bundle checksum mismatch: {name}")
pipeline = json.loads((BUNDLE_DIR / "pipeline.json").read_text(encoding="utf-8"))
study = json.loads((STUDY_DIR / "study.json").read_text(encoding="utf-8"))
if pipeline["candidate"] != "old_plus_context_0.25__E35" or pipeline["version"] != "context_state_bundle_v1":
    raise ValueError("Notebook audit này dành cho bundle 75% old + 25% context đã chốt; không tự chọn bundle khác")
for name, digest in study["source_sha256"].items():
    if audit_sha(audit_child(DATA_ROOT, name)) != digest:
        raise ValueError(f"Study metadata/evaluator changed: {name}")
if pipeline["evaluator_sha256"] != audit_sha(DATA_ROOT / "src/abc2027/evaluate.py"):
    raise ValueError("Evaluator changed")
spec = importlib.util.spec_from_file_location("audit_official_evaluator", DATA_ROOT / "src/abc2027/evaluate.py")
official_evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official_evaluator)
RATE_HZ = 50.
frames, raw_paths, raw_checks = {}, {}, {}
for path in sorted((DATA_ROOT / "streams/val").glob("stream_*.h5")):
    sid = f"val_{int(path.stem.split('_')[-1]):02d}"
    if sid in frames:
        raise ValueError("Duplicate stream ID")
    with h5py.File(path, "r") as handle:
        shape = handle["cir"].shape
        if len(shape) != 3 or shape[0] != 3 or shape[2] != 368 or np.asarray(handle["radar_serials"]).tolist() != [29171, 29444, 30722]:
            raise ValueError("CIR schema mismatch")
        n = int(shape[1])
        t = np.asarray(handle["t"], dtype=np.float64)
        if n < 1 or t.shape != (n,) or not np.allclose(t, np.arange(n) / 50, atol=1e-5, rtol=0):
            raise ValueError("Timestamp mismatch")
        frames[sid], raw_paths[sid] = n, path
    if VERIFY_VAL_RAW_HASHES:
        raw_checks[sid] = audit_sha(path)
        if raw_checks[sid] != study["raw_sha256"].get(sid):
            raise ValueError(f"Validation CIR changed: {sid}")
    print(f"{sid}: schema/timestamp PASS | raw hash {'PASS' if VERIFY_VAL_RAW_HASHES else 'not checked'}")
if not frames:
    raise ValueError("No validation streams")
VAL_DURATIONS = {sid: n / 50 for sid, n in frames.items()}
VAL_GT = [g for g in official_evaluator.load_ground_truth(DATA_ROOT / "streams_events.csv", ignore_flagged=True) if g["stream_id"] in frames]
events = pd.read_csv(DATA_ROOT / "streams_events.csv")
event_metadata = {}
for row in events.loc[events["stream_id"].isin(frames)].to_dict("records"):
    key = (row["stream_id"], round(float(row["t_start"]), 7), round(float(row["t_end"]), 7))
    if key in event_metadata:
        raise ValueError("Ambiguous event metadata")
    event_metadata[key] = {k: row[k] for k in ["event_id", "fall_type", "dataset"] if k in row}

MEMBERS, old_ids, context_ids, member_rows = {}, [], [], []
for i, member in enumerate(pipeline["members"]):
    path = audit_child(BUNDLE_DIR, member["checkpoint"])
    if audit_sha(path) != member["sha256"]:
        raise ValueError("Member checksum mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    digest = hashlib.sha256()
    for name, tensor in checkpoint["model_state"].items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    if digest.hexdigest() != member["model_sha256"] or checkpoint["model_sha256"] != member["model_sha256"]:
        raise ValueError("Model fingerprint mismatch")
    np.testing.assert_allclose(checkpoint["train_rms"], pipeline["train_rms"], atol=0, rtol=1e-12)
    is_context = bool(checkpoint["model_config"].get("use_context", False))
    if is_context and checkpoint["context_scaler"] != pipeline["context_scaler"]:
        raise ValueError("Context scaler mismatch")
    probabilities = {sid: p.numpy().copy() for sid, p in checkpoint["probabilities"].items()}
    audit_validate_probability(probabilities, frames)
    key = f"member_{i:02d}"
    MEMBERS[key] = probabilities
    (context_ids if is_context else old_ids).append(key)
    if not np.isclose(member["weight"], .125 if is_context else .1875):
        raise ValueError("Expected 75/25 mixture with 4 old and 2 context members")
    member_rows.append({"member": key, "family": "context" if is_context else "old",
                        "epoch": checkpoint["epoch"], "blend_weight": member["weight"], "model_sha256": digest.hexdigest()})
    del checkpoint
if len(old_ids) != 4 or len(context_ids) != 2:
    raise ValueError("Expected 4 old + 2 context models")
FAMILY_MEMBERS = {"old": old_ids, "context": context_ids, "blend": list(MEMBERS)}
FAMILY_WEIGHTS = {"old": [.25] * 4, "context": [.5] * 2, "blend": [m["weight"] for m in pipeline["members"]]}
PROBABILITIES = {name: audit_average([MEMBERS[k] for k in ids], FAMILY_WEIGHTS[name]) for name, ids in FAMILY_MEMBERS.items()}
with np.load(BUNDLE_DIR / "validation_probabilities.npz", allow_pickle=False) as saved:
    if set(saved.files) != set(frames):
        raise ValueError("Saved stream mismatch")
    for sid in frames:
        # Export was freshly re-inferred; tolerate tiny CUDA differences, not different decisions.
        np.testing.assert_allclose(PROBABILITIES["blend"][sid], saved[sid], rtol=1e-5, atol=2e-6)
DECODERS = {
    "D08": {"high_threshold": .35, "low_threshold": .2, "merge_gap_s": .2, "min_duration_s": .6,
            "score": "mean_probability_over_final_interval"},
    "E35": {"high_threshold": .8, "low_threshold": .3, "merge_gap_s": .4, "min_duration_s": .2,
            "score": "mean_probability_over_final_interval"},
}
if any(pipeline["decoder"].get(k) != v for k, v in DECODERS["E35"].items()):
    raise ValueError("Selected decoder mismatch")
NATIVE = ["old__E35", "context__D08", "blend__E35"]
CANDIDATES, REPORTS, PREDICTIONS = {}, {}, {}
metrics = []
historical_names = {"old": "old_ensemble35", "context": "context_mean", "blend": "old_plus_context_0.25"}
leaderboard = pd.read_csv(STUDY_DIR / "development_leaderboard.csv")
for family, p in PROBABILITIES.items():
    for decoder_name, decoder in DECODERS.items():
        candidate = family + "__" + decoder_name
        CANDIDATES[candidate] = {"family": family, "decoder": decoder}
        pred = [e for sid, values in sorted(p.items()) for e in decode_probabilities(values, sid, 50, decoder)]
        report = write_and_score_events(pred, VAL_GT, VAL_DURATIONS, AUDIT_DIR / (candidate + ".csv"))
        PREDICTIONS[candidate] = official_evaluator.validate_predictions(AUDIT_DIR / (candidate + ".csv"), VAL_DURATIONS)
        REPORTS[candidate] = report
        row = metric_row(candidate, report)
        metrics.append(row)
        expected = leaderboard.loc[leaderboard["candidate"].eq(historical_names[family]) & leaderboard["decoder"].eq(decoder_name)]
        if len(expected) != 1:
            raise ValueError("Missing/ambiguous leaderboard candidate")
        for k in ["mean_event_f1", "f1@0.5", "tp@0.3", "fp@0.3", "fn@0.3"]:
            np.testing.assert_allclose(row[k], expected.iloc[0][k], atol=1e-10, rtol=0)
        audit_json(report, AUDIT_DIR / (candidate + "_report.json"))
selected_report = REPORTS["blend__E35"]
for theta in ["0.1", "0.3", "0.5", "0.7"]:
    for k in ["tp", "fp", "fn", "n_ignored_predictions"]:
        assert selected_report["by_theta"][theta][k] == pipeline["report"]["by_theta"][theta][k]
stored = official_evaluator.validate_predictions(BUNDLE_DIR / "validation_predictions.csv", VAL_DURATIONS)
fresh = PREDICTIONS["blend__E35"]
if len(stored) != len(fresh) or any(any(a[k] != b[k] for k in ["stream_id", "t_start", "t_end"]) for a, b in zip(stored, fresh)):
    raise ValueError("Reconstructed event boundaries changed")
METRICS = pd.DataFrame(metrics)
METRICS.to_csv(AUDIT_DIR / "six_fixed_operating_points.csv", index=False)
pd.DataFrame(member_rows).to_csv(AUDIT_DIR / "member_audit.csv", index=False)
audit_json({"bundle_manifest": manifest, "metadata_sha256": study["source_sha256"], "val_raw_sha256": raw_checks,
            "raw_hashes_verified": VERIFY_VAL_RAW_HASHES, "study": str(STUDY_DIR), "bundle": str(BUNDLE_DIR),
            "inference_reexecuted": False, "optimizer_steps": 0}, AUDIT_DIR / "provenance.json")
print("PASS: bundle/weights/probability/CSV/evaluator; 6 cấu hình đã có, không search mới.")
display(METRICS.loc[METRICS["source"].isin(NATIVE)].round(5))
