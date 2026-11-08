@torch.inference_mode()
def latest_predict_folder(bundle, stream_folder, output_csv, batch_size=8):
    """Raw-H5 inference for the complete six-member event-rescue pipeline; no GT input."""
    global EMA_ALPHA
    stream_folder, output_csv = Path(stream_folder), Path(output_csv)
    if batch_size < 1 or output_csv.exists():
        raise ValueError("batch_size must be positive and output CSV must not exist")
    paths = sorted(stream_folder.glob("stream_*.h5"))
    if not paths or stream_folder.name not in {"train", "val", "test"}:
        raise ValueError("Use published streams/train, streams/val or streams/test")
    pipeline, device, rms = bundle["pipeline"], bundle["device"], bundle["rms"]
    networks = bundle["networks"]
    old_indexes = [i for i, (network, _weight) in enumerate(networks) if not network.use_context]
    context_indexes = [i for i, (network, _weight) in enumerate(networks) if network.use_context]
    if len(old_indexes) != 4 or len(context_indexes) != 2:
        raise ValueError("Expected four old and two context members")
    EMA_ALPHA = -np.expm1(-1.0 / (50 * pipeline["preprocess"]["ema_tau_s"]))
    spec = importlib.util.spec_from_file_location("latest_evaluator", bundle["directory"] / "evaluate.py")
    evaluator = importlib.util.module_from_spec(spec); spec.loader.exec_module(evaluator)
    per_member = [dict() for _ in networks]
    durations = {}
    for path in paths:
        suffix = path.stem.removeprefix("stream_")
        if not suffix.isdigit():
            raise ValueError(f"Invalid stream name: {path.name}")
        sid = f"{stream_folder.name}_{int(suffix):02d}"
        with h5py.File(path, "r") as handle, tempfile.TemporaryDirectory(prefix="latest083_") as temporary:
            shape = handle["cir"].shape
            if len(shape) != 3 or shape[0] != 3 or shape[2] != 368 or shape[1] < 1:
                raise ValueError(f"Invalid CIR schema: {sid}")
            n = int(shape[1])
            if np.asarray(handle["radar_serials"]).reshape(-1).tolist() != [29171, 29444, 30722]:
                raise ValueError("Radar order mismatch")
            timestamps = np.asarray(handle["t"], np.float64).reshape(-1)
            if timestamps.shape != (n,) or not np.allclose(timestamps, np.arange(n)/50, rtol=0, atol=1e-5):
                raise ValueError("Expected 50 Hz relative timestamps")
            feature_path = Path(temporary) / "features.npy"
            features = np.lib.format.open_memmap(feature_path, mode="w+", dtype=np.float32, shape=(n, 3, 2, 368))
            bands, energies = np.empty((n, 3, 4), np.float64), np.empty((n, 3, 2, 4), np.float64)
            ema = previous = None
            for start in range(0, n, 4096):
                stop = min(n, start + 4096)
                raw = handle["cir"][:, start:stop]
                block, ema, previous = feature_chunk(raw, ema, previous)
                features[start:stop] = block
                bands[start:stop], energies[start:stop] = ctx_reduce(raw, block, rms)
            descriptors, names = ctx_descriptors(bands, energies, 50, pipeline["context_spec"]["horizons_s"])
            if names != pipeline["context_names"]:
                raise ValueError("Context feature order mismatch")
            descriptors = ctx_standardize(descriptors, pipeline["context_scaler"])
            member_stream = [np.full(n, np.nan, np.float32) for _ in networks]
            coverage = np.zeros(n, np.uint8)
            starts = list(range(0, n, 200))
            for offset in range(0, len(starts), batch_size):
                selected = starts[offset:offset+batch_size]
                xs, cs = [], []
                for core_start in selected:
                    input_start = core_start - 100
                    left, right = max(0, input_start), min(n, input_start + 400)
                    x = np.zeros((400, 3, 2, 368), np.float32)
                    c = np.zeros((400, descriptors.shape[1]), np.float32)
                    x[left-input_start:right-input_start] = np.arcsinh(features[left:right] / rms.astype(np.float32)[None,:,:,None])
                    c[left-input_start:right-input_start] = descriptors[left:right]
                    xs.append(x.transpose(1,2,0,3)); cs.append(c.T)
                x = torch.from_numpy(np.stack(xs)).to(device)
                c = torch.from_numpy(np.stack(cs)).to(device)
                outputs = [network(x, c)[:,100:300].float().sigmoid().cpu().numpy() for network, _ in networks]
                for batch_index, core_start in enumerate(selected):
                    length = min(200, n-core_start)
                    for member_index, values in enumerate(outputs):
                        member_stream[member_index][core_start:core_start+length] = values[batch_index,:length]
                    coverage[core_start:core_start+length] += 1
                del x, c, outputs
            features.flush(); features._mmap.close()
        if not (coverage == 1).all() or any(not np.isfinite(p).all() for p in member_stream):
            raise ValueError("Incomplete inference coverage")
        durations[sid] = n / 50
        for i, probability in enumerate(member_stream):
            per_member[i][sid] = probability
        print(f"{sid}: {n:,} frames | six-member inference PASS")
    def average(indexes, weights):
        return {sid: sum(w*per_member[i][sid].astype(np.float64) for i, w in zip(indexes, weights)).astype(np.float32)
                for sid in sorted(durations)}
    families = {"old": average(old_indexes, [.25]*4), "context": average(context_indexes, [.5]*2),
                "blend": average(range(6), [w for _network, w in networks])}
    context_members = [per_member[i] for i in context_indexes]
    predictions, decisions = ef_apply_selected(families, context_members, pipeline["event_fusion"]["candidate"])
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pending = output_csv.with_suffix(".pending.csv")
    pd.DataFrame(predictions, columns=["stream_id","t_start","t_end","score"]).to_csv(pending, index=False)
    evaluator.validate_predictions(pending, durations); pending.replace(output_csv)
    np.savez_compressed(output_csv.with_suffix(".probabilities.npz"),
                        **{f"{family}__{sid}": p for family, values in families.items() for sid, p in values.items()})
    print("CSV hợp lệ; chưa tự gửi submission:", output_csv)
    return families, context_members, predictions, decisions
