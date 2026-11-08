def load_retrained_pipeline(directory, project_dir=None, device=None):
    """Load a trusted new training bundle, without requiring historical scores/weights."""
    global PIPELINE, PREPROCESS, TRAIN_RMS, MODEL_CONFIG, INPUT_FRAMES, CORE_FRAMES, CONTEXT
    global RATE_HZ, EMA_ALPHA, DEVICE, PROJECT_DIR, LATEST_DIR, LATEST_CHECKPOINTS, DECODER
    global LATEST_IMPLEMENTATION_SHA256, LATEST_BATCH_SIZE, PRED_COLUMNS, official_evaluator
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "artifact_manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["sha256"].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or latest_sha(path) != digest:
            raise IOError(f"Bundle checksum mismatch: {name}")
    PIPELINE = json.loads((directory / "pipeline.json").read_text(encoding="utf-8"))
    if PIPELINE["kind"] != "ensemble35_retrained_v1" or len(PIPELINE["members"]) != 4:
        raise ValueError("Unsupported bundle")
    PREPROCESS = PIPELINE["preprocess"]
    if PREPROCESS["rate_hz"] != 50 or PREPROCESS["ema_tau_s"] != 3:
        raise ValueError("Preprocessing mismatch")
    TRAIN_RMS = np.asarray(PIPELINE["train_rms"], dtype=np.float64)
    if TRAIN_RMS.shape != (3, 2) or not np.isfinite(TRAIN_RMS).all() or (TRAIN_RMS <= 0).any():
        raise ValueError("Invalid train RMS")
    DEVICE = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    PROJECT_DIR = Path(project_dir) if project_dir is not None else directory
    LATEST_DIR = directory
    LATEST_IMPLEMENTATION_SHA256 = PIPELINE["implementation_sha256"]
    LATEST_BATCH_SIZE = 8
    PRED_COLUMNS = ["stream_id", "t_start", "t_end", "score"]
    DECODER = PIPELINE["decoder"]
    expected_decoder = {"high_threshold": .8, "low_threshold": .3, "merge_gap_s": .4,
                        "min_duration_s": .2, "score": "mean_probability_over_final_interval"}
    if any(DECODER.get(k) != v for k, v in expected_decoder.items()):
        raise ValueError("Frozen ensemble decoder changed")
    LATEST_CHECKPOINTS = {}
    for member in PIPELINE["members"]:
        path = (directory / member["checkpoint"]).resolve()
        if not path.is_relative_to(directory) or member["weight"] != .25 or member["run_id"] in LATEST_CHECKPOINTS:
            raise ValueError("Invalid member path/weight/ID")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        np.testing.assert_allclose(checkpoint["train_rms"], TRAIN_RMS, rtol=1e-12, atol=0)
        if checkpoint["preprocess"] != PREPROCESS or checkpoint["epoch"] != member["epoch"]:
            raise ValueError("Member preprocessing/epoch mismatch")
        config = checkpoint["model_config"]
        if [config[k] for k in ["input_frames", "core_frames", "context_frames_each_side"]] != [400, 200, 100]:
            raise ValueError("Member window mismatch")
        net = FallTemporalNet(config)
        net.load_state_dict(checkpoint["model_state"], strict=True)
        if state_fingerprint(net) != member["model_sha256"] or checkpoint["model_sha256"] != member["model_sha256"]:
            raise ValueError("Member weights mismatch")
        LATEST_CHECKPOINTS[member["run_id"]] = checkpoint
        del net
    MODEL_CONFIG = dict(next(iter(LATEST_CHECKPOINTS.values()))["model_config"])
    INPUT_FRAMES, CORE_FRAMES, CONTEXT = 400, 200, 100
    RATE_HZ = 50.
    EMA_ALPHA = -np.expm1(-1 / (RATE_HZ * PREPROCESS["ema_tau_s"]))
    spec = importlib.util.spec_from_file_location("retrained_official_evaluator", directory / "evaluate.py")
    official_evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official_evaluator)
    print("Loaded freshly trained ensemble | measured development F1:", PIPELINE["report"]["ranking_score"]["f1_mean"])
    return PIPELINE
