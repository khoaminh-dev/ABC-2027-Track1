"""After freeze, load the immutable six-model development bundle exactly once."""
frozen = json.loads((S6_DIR / "frozen_selector.json").read_text(encoding="utf-8"))
if frozen["status"] != "FROZEN" or frozen["validation_accessed"] is not False or \
        ign_file_sha(S6_DIR / "marginal_models.joblib") != frozen["model_sha256"]:
    raise ValueError("Selector was not frozen")

VAL_DURATIONS = {}
for path in sorted((DATA_ROOT / "streams/val").glob("stream_*.h5")):
    sid = f"val_{int(path.stem.split('_')[-1]):02d}"
    with h5py.File(path, "r") as handle:
        VAL_DURATIONS[sid] = int(handle["cir"].shape[1]) / RATE_HZ
VAL_GT = [g for g in gt_records if g["stream_id"] in VAL_DURATIONS]
anchor_manifest = json.loads((ANCHOR_BUNDLE / "artifact_manifest.json").read_text(encoding="utf-8"))["sha256"]
for name, digest in anchor_manifest.items():
    path = (ANCHOR_BUNDLE / name).resolve()
    if not path.is_relative_to(ANCHOR_BUNDLE.resolve()) or not path.is_file() or ign_file_sha(path) != digest:
        raise IOError("Anchor artifact mismatch: " + name)
policy = json.loads((ANCHOR_BUNDLE / "selected_policy.json").read_text(encoding="utf-8"))
ANCHORS = official_evaluator.validate_predictions(ANCHOR_BUNDLE / "validation_predictions.csv", VAL_DURATIONS)
ANCHOR_REPORT = official_evaluator.evaluate(VAL_GT, ANCHORS, VAL_DURATIONS)
if policy["candidate"] != "blend_rescue_dual_moderate" or ANCHOR_REPORT != policy["report"] or \
        not np.isclose(ANCHOR_REPORT["ranking_score"]["f1_mean"], .8320413436692506):
    raise ValueError("Historical anchor changed")

base = ANCHOR_BUNDLE / "base_models"
base_manifest = json.loads((base / "artifact_manifest.json").read_text(encoding="utf-8"))["sha256"]
pipeline = json.loads((base / "pipeline.json").read_text(encoding="utf-8"))
VAL_MEMBERS = {"old": [], "context": []}
for member in pipeline["members"]:
    path = (base / member["checkpoint"]).resolve()
    relative = path.relative_to(base).as_posix()
    if relative not in base_manifest or ign_file_sha(path) != base_manifest[relative] or \
            ign_file_sha(path) != member["sha256"]:
        raise IOError("Member artifact mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    probabilities = {sid: tensor.numpy().copy() for sid, tensor in checkpoint["probabilities"].items()}
    family = "context" if checkpoint["model_config"].get("use_context", False) else "old"
    VAL_MEMBERS[family].append(probabilities)
VAL_FAMILIES = s6_families(VAL_MEMBERS)
exact_anchor, _ = s6_exact_anchor(VAL_FAMILIES, VAL_MEMBERS, ef_apply_selected)
if len(exact_anchor) != len(ANCHORS):
    raise AssertionError("Six-member anchor event count changed")
for a, b in zip(exact_anchor, ANCHORS):
    if a["stream_id"] != b["stream_id"] or any(
            not np.isclose(float(a[key]), float(b[key]), rtol=0, atol=1e-9)
            for key in ["t_start", "t_end", "score"]):
        raise AssertionError("Six-member anchor replay changed")

descriptor_dir = OOF_SOURCE / "descriptors_full_train"
descriptor_meta = json.loads((descriptor_dir / "preprocessing.json").read_text(encoding="utf-8"))
VAL_DESCRIPTORS = {}
for sid in sorted(VAL_DURATIONS):
    path = descriptor_dir / f"{sid}.npy"
    if ign_file_sha(path) != descriptor_meta["descriptor_hashes"][sid]:
        raise IOError("Descriptor mismatch")
    VAL_DESCRIPTORS[sid] = ctx_standardize(np.load(path, allow_pickle=False), descriptor_meta["scaler"])
VAL_POOL = or_pool({"old": VAL_FAMILIES["old"], "context": VAL_FAMILIES["context"]}, decode_probabilities)
VAL_X, val_names = s6_features(VAL_POOL, VAL_FAMILIES, VAL_MEMBERS, VAL_DESCRIPTORS, or_features)
if val_names != S6_FEATURE_NAMES:
    raise ValueError("Train/deployment feature schema mismatch")
VAL_RESCUE_INDEX = mr_rescue_indices(ANCHORS, VAL_POOL)
VAL_RESCUES = [VAL_POOL[i] for i in VAL_RESCUE_INDEX]
VAL_RESCUE_X = VAL_X[VAL_RESCUE_INDEX]
models = joblib.load(S6_DIR / "marginal_models.joblib")
VAL_GAIN = np.clip(models["gain"].predict(VAL_RESCUE_X), 0, 1)
VAL_FP = np.clip(models["fp"].predict(VAL_RESCUE_X), 0, 1)
VAL_UTILITY = VAL_GAIN - S6_FP_PENALTY * VAL_FP
pd.DataFrame(VAL_RESCUES).assign(predicted_gain=VAL_GAIN, predicted_fp=VAL_FP,
    marginal_utility=VAL_UTILITY).to_csv(S6_DIR / "validation_rescue_frozen_scores.csv", index=False)
print(f"PASS exact anchor 0.83204 | validation pool {len(VAL_POOL)} → {len(VAL_RESCUES)} rescues")
print("Validation probabilities loaded only after train-only selector freeze.")
