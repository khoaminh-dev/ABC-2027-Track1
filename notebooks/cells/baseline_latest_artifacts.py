EXPECTED_MEMBERS = {"s3407_pw1_drop0.15", "s2027_pw1.5_drop0.15", "s3407_pw2_drop0.15", "s2027_pw1_drop0.15"}
EXPECTED_SCORE = 0.8177083333333334
EXPECTED_DECODER = {"high_threshold": .8, "low_threshold": .3, "merge_gap_s": .4, "min_duration_s": .2,
                    "score": "mean_probability_over_final_interval"}
if PIPELINE["candidate"] != "ensemble_35" or len(PIPELINE["members"]) != 4:
    raise ValueError("Expected ensemble_35 with four members.")
if {m["run_id"] for m in PIPELINE["members"]} != EXPECTED_MEMBERS:
    raise ValueError("Different ensemble members.")
if any(m["weight"] != .25 for m in PIPELINE["members"]):
    raise ValueError("Expected equal .25 weights.")
if any(PIPELINE["decoder"].get(k) != v for k, v in EXPECTED_DECODER.items()):
    raise ValueError("Different decoder; no automatic tuning allowed.")
if abs(PIPELINE["report"]["ranking_score"]["f1_mean"] - EXPECTED_SCORE) > 1e-12:
    raise ValueError("Pipeline is not the historical 0.81771 winner.")
DECODER = dict(PIPELINE["decoder"])
spec = importlib.util.spec_from_file_location("latest_official_evaluator", DATA_ROOT / "src/abc2027/evaluate.py")
official_evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official_evaluator)
PRED_COLUMNS = ["stream_id", "t_start", "t_end", "score"]
LATEST_CHECKPOINTS = {}
LATEST_SOURCE_HASHES = {str(path): latest_sha(path) for path in required}
stream_rows = []
for split in ["train", "val"]:
    paths = sorted((DATA_ROOT / "streams" / split).glob("stream_*.h5"))
    if not paths:
        raise FileNotFoundError(f"Missing {split} stream headers.")
    for path in paths:
        sid = f"{split}_{int(path.stem.split('_')[-1]):02d}"
        with h5py.File(path, "r") as handle:
            shape = handle["cir"].shape
            if len(shape) != 3 or shape[0] != 3 or shape[2] != 368 or np.asarray(handle["radar_serials"]).reshape(-1).tolist() != [29171, 29444, 30722]:
                raise ValueError(f"Unexpected stream schema: {sid}")
            stream_rows.append({"stream_id": sid, "split": split, "frames": int(shape[1])})
stream_table = pd.DataFrame(stream_rows)
member_rows = []
for member in PIPELINE["members"]:
    path = latest_child(SELECTED_DIR, member["checkpoint"])
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    LATEST_SOURCE_HASHES[str(path)] = latest_sha(path)
    network = FallTemporalNet(checkpoint["model_config"])
    network.load_state_dict(checkpoint["model_state"], strict=True)
    fingerprint = state_fingerprint(network)
    if fingerprint != member["model_sha256"] or fingerprint != checkpoint["model_sha256"] or checkpoint["epoch"] != member["epoch"]:
        raise ValueError("Checkpoint weights/epoch mismatch.")
    count = sum(p.numel() for p in network.parameters())
    if count != 327213:
        raise ValueError("Unexpected parameter count.")
    if checkpoint["preprocess"] != PIPELINE["preprocess"]:
        raise ValueError("Preprocessing mismatch.")
    metadata = {"model": checkpoint["model_config"], "preprocess": checkpoint["preprocess"],
                "train_rms": checkpoint["train_rms"],
                "streams": stream_table.sort_values("stream_id").to_dict("records"),
                "source_sha256": {name: latest_sha(DATA_ROOT / name) for name in ["streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]}}
    signature = hashlib.sha256(json.dumps(metadata, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    if signature != checkpoint["signature"]:
        raise ValueError("Checkpoint data/config signature mismatch.")
    LATEST_CHECKPOINTS[member["run_id"]] = checkpoint
    member_rows.append({"member": member["run_id"], "weight": member["weight"], "epoch": checkpoint["epoch"],
                        "parameters": count, "pos_weight": checkpoint["model_config"]["pos_weight"], "dropout": checkpoint["model_config"]["dropout"]})
    del network
PREPROCESS = dict(PIPELINE["preprocess"])
TRAIN_RMS = np.asarray(next(iter(LATEST_CHECKPOINTS.values()))["train_rms"], dtype=np.float64)
if TRAIN_RMS.shape != (3, 2) or not np.isfinite(TRAIN_RMS).all() or (TRAIN_RMS <= 0).any():
    raise ValueError("Invalid saved train RMS.")
for checkpoint in LATEST_CHECKPOINTS.values():
    np.testing.assert_array_equal(checkpoint["train_rms"], TRAIN_RMS)
MODEL_CONFIG = dict(next(iter(LATEST_CHECKPOINTS.values()))["model_config"])
INPUT_FRAMES, CORE_FRAMES, CONTEXT = (MODEL_CONFIG[k] for k in ["input_frames", "core_frames", "context_frames_each_side"])
assert (INPUT_FRAMES, CORE_FRAMES, CONTEXT) == (400, 200, 100)
RATE_HZ = float(PREPROCESS["rate_hz"])
assert RATE_HZ == float(official_evaluator.RATE_HZ) == 50.
EMA_ALPHA = -np.expm1(-1.0 / (RATE_HZ * PREPROCESS["ema_tau_s"]))
VAL_FRAMES = {r.stream_id: r.frames for r in stream_table.itertuples() if r.split == "val"}
VAL_DURATIONS = {sid: n / RATE_HZ for sid, n in VAL_FRAMES.items()}
VAL_GT = [g for g in official_evaluator.load_ground_truth(DATA_ROOT / "streams_events.csv", ignore_flagged=True) if g["stream_id"] in VAL_FRAMES]
with np.load(SELECTED_DIR / "validation_probabilities.npz", allow_pickle=False) as archive:
    SAVED_VAL_PROBABILITIES = {sid: archive[sid].copy() for sid in archive.files}
if set(SAVED_VAL_PROBABILITIES) != set(VAL_FRAMES):
    raise ValueError("Wrong validation streams.")
for sid, n in VAL_FRAMES.items():
    p = SAVED_VAL_PROBABILITIES[sid]
    if p.shape != (n,) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid saved probabilities.")
    summed = np.zeros(n, dtype=np.float64)
    for member in PIPELINE["members"]:
        values = LATEST_CHECKPOINTS[member["run_id"]]["probabilities"][sid].numpy()
        if values.shape != (n,) or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError("Invalid member probabilities.")
        summed += member["weight"] * values.astype(np.float64)
    np.testing.assert_array_equal(summed.astype(np.float32), p)
saved_predictions = [event for sid, p in sorted(SAVED_VAL_PROBABILITIES.items()) for event in decode_probabilities(p, sid, RATE_HZ, DECODER)]
saved_report = write_and_score_events(saved_predictions, VAL_GT, VAL_DURATIONS, LATEST_DIR / "saved_probability_validation.csv")
if saved_report != PIPELINE["report"]:
    raise AssertionError("Saved probabilities do not reproduce the historical report.")
old_csv = official_evaluator.validate_predictions(SELECTED_DIR / "validation_predictions.csv", VAL_DURATIONS)
new_csv = official_evaluator.validate_predictions(LATEST_DIR / "saved_probability_validation.csv", VAL_DURATIONS)
if old_csv != new_csv:
    raise AssertionError("Saved CSV mismatch.")
display(pd.DataFrame(member_rows))
display(pd.DataFrame([metric_row("saved_ensemble35_verified", saved_report)]).round(5))
latest_json(LATEST_SOURCE_HASHES, LATEST_DIR / "source_hashes.json")
print("Artifacts PASS | chưa inference CIR | optimizer steps: 0")
