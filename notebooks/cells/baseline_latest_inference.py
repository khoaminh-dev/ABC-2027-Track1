def latest_cache_h5(path):
    path = Path(path)
    raw_hash = latest_sha(path)
    contract = {"raw_sha256": raw_hash, "preprocess": PREPROCESS, "implementation": LATEST_IMPLEMENTATION_SHA256}
    key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    drive_dir = PROJECT_DIR / "feature_caches" / ("baseline_latest_" + key[:24])
    drive_dir.mkdir(parents=True, exist_ok=True)
    runtime = Path("/content") / ("baseline_latest_" + key[:24])
    runtime.mkdir(parents=True, exist_ok=True)
    saved_feature, local_feature = drive_dir / "features.npy", runtime / "features.npy"
    manifest_path = drive_dir / "manifest.json"
    with h5py.File(path, "r") as handle:
        shape = handle["cir"].shape
        if len(shape) != 3 or shape[0] != 3 or shape[2] != 368 or shape[1] < 1:
            raise ValueError("Expected CIR shape (3,T,368).")
        if np.asarray(handle["radar_serials"]).reshape(-1).tolist() != PREPROCESS["radar_serials"]:
            raise ValueError("Radar ordering mismatch.")
        n = int(shape[1])
        if "t" not in handle:
            raise ValueError("Missing time grid.")
        times = np.asarray(handle["t"], dtype=np.float64)
        if times.shape != (n,) or not np.isfinite(times).all() or not np.allclose(times, np.arange(n) / RATE_HZ, atol=2e-4, rtol=0):
            raise ValueError("Expected zero-origin 50Hz time grid.")
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["contract"] != contract or manifest["frames"] != n or not saved_feature.is_file() or latest_sha(saved_feature) != manifest["feature_sha256"]:
                raise IOError("Persistent cache invalid; no silent reuse.")
            if not local_feature.exists() or latest_sha(local_feature) != manifest["feature_sha256"]:
                pending = local_feature.with_suffix(".pending")
                shutil.copyfile(saved_feature, pending)
                if latest_sha(pending) != manifest["feature_sha256"]:
                    raise IOError("Cache copy checksum mismatch.")
                pending.replace(local_feature)
        else:
            needed = n * 3 * 2 * 368 * 4
            if shutil.disk_usage(runtime).free < needed + 512 * 1024**2:
                raise RuntimeError("Insufficient runtime disk.")
            pending = local_feature.with_suffix(".pending")
            mapped = np.lib.format.open_memmap(pending, mode="w+", dtype=np.float32, shape=(n, 3, 2, 368))
            state = previous = None
            for start in range(0, n, PREPROCESS["chunk_frames"]):
                stop = min(n, start + PREPROCESS["chunk_frames"])
                block, state, previous = feature_chunk(handle["cir"][:, start:stop, :], state, previous)
                mapped[start:stop] = block
            mapped.flush()
            del mapped
            pending.replace(local_feature)
            digest = latest_sha(local_feature)
            drive_pending = saved_feature.with_suffix(".pending")
            shutil.copyfile(local_feature, drive_pending)
            if latest_sha(drive_pending) != digest:
                raise IOError("Drive cache copy mismatch.")
            drive_pending.replace(saved_feature)
            manifest = {"contract": contract, "frames": n, "feature_sha256": digest}
            latest_json(manifest, manifest_path)
    return local_feature, n, raw_hash


class LatestInferenceWindows(Dataset):
    def __init__(self, feature_path, frames):
        self.features = np.load(feature_path, mmap_mode="r", allow_pickle=False)
        self.n = int(frames)
        self.scales = np.asarray(TRAIN_RMS, dtype=np.float32)
        if self.features.shape != (self.n, 3, 2, 368):
            raise ValueError("Cache shape mismatch.")

    def __len__(self):
        return math.ceil(self.n / CORE_FRAMES)

    def __getitem__(self, index):
        core_start = int(index) * CORE_FRAMES
        start = core_start - CONTEXT
        left, right = max(0, start), min(self.n, start + INPUT_FRAMES)
        offset = left - start
        x = np.zeros((INPUT_FRAMES, 3, 2, 368), dtype=np.float32)
        x[offset:offset + right - left] = np.arcsinh(self.features[left:right] / self.scales[None, :, :, None])
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite model input.")
        return {"x": torch.from_numpy(np.ascontiguousarray(x.transpose(1, 2, 0, 3))),
                "core_start": core_start, "core_length": min(CORE_FRAMES, self.n - core_start)}

    def close(self):
        self.features._mmap.close()


@torch.inference_mode()
def latest_predict_h5(path):
    feature, n, raw_hash = latest_cache_h5(path)
    dataset = LatestInferenceWindows(feature, n)
    loader = DataLoader(dataset, batch_size=LATEST_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=DEVICE.type == "cuda")
    result = np.zeros(n, dtype=np.float64)
    members = {}
    try:
        for member in PIPELINE["members"]:
            checkpoint = LATEST_CHECKPOINTS[member["run_id"]]
            network = FallTemporalNet(checkpoint["model_config"]).to(DEVICE)
            network.load_state_dict(checkpoint["model_state"], strict=True)
            network.eval()
            values = np.full(n, np.nan, dtype=np.float32)
            coverage = np.zeros(n, dtype=np.uint8)
            try:
                for batch in loader:
                    logits = network(batch["x"].to(DEVICE))
                    if logits.shape != (len(batch["core_start"]), INPUT_FRAMES) or not torch.isfinite(logits).all():
                        raise ValueError("Invalid logits.")
                    core = logits[:, CONTEXT:CONTEXT + CORE_FRAMES].float().sigmoid().cpu().numpy()
                    for i, (start, length) in enumerate(zip(batch["core_start"].tolist(), batch["core_length"].tolist())):
                        if coverage[start:start + length].any():
                            raise AssertionError("Duplicate frame predictions.")
                        values[start:start + length] = core[i, :length]
                        coverage[start:start + length] = 1
                    del logits, core
                if not (coverage == 1).all() or not np.isfinite(values).all():
                    raise AssertionError("Incomplete stream prediction.")
                if state_fingerprint(network) != checkpoint["model_sha256"]:
                    raise AssertionError("Weights changed during inference.")
                members[member["run_id"]] = values
                result += member["weight"] * values.astype(np.float64)
            finally:
                del network
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        dataset.close()
    return result.astype(np.float32), members, raw_hash


print("Inference functions ready | frozen train RMS | no GT argument | no optimizer")
