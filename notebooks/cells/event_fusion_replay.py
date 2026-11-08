def ef_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def ef_replay(bundle_dir, output_csv):
    """Replay cached validation probabilities; no labels or training.

    This is NOT raw-H5/test inference. For new data call ef_apply_selected after
    obtaining the aligned old/context/blend and two context member probabilities.
    Only run code/checkpoints from your own trusted bundle.
    """
    root, output_csv = Path(bundle_dir).resolve(), Path(output_csv)
    manifest = json.loads((root / "artifact_manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["sha256"].items():
        file = (root / name).resolve()
        if not file.is_relative_to(root) or not file.is_file() or ef_sha(file) != digest:
            raise IOError(f"Checksum mismatch: {name}")
    if output_csv.exists():
        raise FileExistsError(output_csv)
    rule = json.loads((root / "selected_policy.json").read_text(encoding="utf-8"))
    if rule["version"] != "event_fusion_rescue_v1":
        raise ValueError("Unsupported rule version")
    base = json.loads((root / "base_models/pipeline.json").read_text(encoding="utf-8"))
    old, context, all_members = [], [], []
    for member in base["members"]:
        path = (root / "base_models" / member["checkpoint"]).resolve()
        if not path.is_relative_to(root / "base_models") or ef_sha(path) != member["sha256"]:
            raise IOError("Invalid checkpoint path/hash")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        p = {sid: value.numpy().copy() for sid, value in ckpt["probabilities"].items()}
        (context if ckpt["model_config"].get("use_context", False) else old).append(p)
        all_members.append(p)
    if len(old) != 4 or len(context) != 2:
        raise ValueError("Expected four old and two context models")
    def average(members, weights):
        keys = set(members[0])
        if any(set(m) != keys for m in members):
            raise ValueError("Member stream keys mismatch")
        return {sid: sum(w * m[sid].astype(np.float64) for m, w in zip(members, weights)).astype(np.float32) for sid in sorted(keys)}
    families = {"old": average(old, [.25]*4), "context": average(context, [.5]*2),
                "blend": average(all_members, [m["weight"] for m in base["members"]])}
    predictions, decisions = ef_apply_selected(families, context, rule["candidate"])
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(predictions, columns=["stream_id", "t_start", "t_end", "score"]).to_csv(output_csv, index=False)
    return predictions, decisions
