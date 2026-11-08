ctx_cache_contract = {"spec": CTX_FEATURE_SPEC, "code": CTX_IMPLEMENTATION_SHA256,
                      "raw_hashes": IGN_RAW_HASHES, "train_rms": TRAIN_RMS.tolist()}
ctx_cache_key = hashlib.sha256(json.dumps(ctx_cache_contract, sort_keys=True).encode()).hexdigest()[:20]
CTX_CACHE_DRIVE = DATA_ROOT.parent / "feature_caches" / ("context_state_" + ctx_cache_key)
CTX_CACHE_DRIVE.mkdir(parents=True, exist_ok=True)
ctx_manifest_path = CTX_CACHE_DRIVE / "manifest.json"
ctx_manifest = json.loads(ctx_manifest_path.read_text()) if ctx_manifest_path.exists() else {"contract": ctx_cache_contract, "streams": {}}
if ctx_manifest["contract"] != ctx_cache_contract:
    raise ValueError("Context cache contract mismatch")
CTX_PATHS = {}
for row in cache_index.itertuples(index=False):
    sid, n = row.stream_id, int(row.frames)
    with h5py.File(ign_sources[sid], "r") as handle:
        timestamps = np.asarray(handle["t"], np.float64).reshape(-1)
        if timestamps.shape != (n,) or not np.allclose(timestamps, np.arange(n) / RATE_HZ, rtol=0, atol=1e-5):
            raise ValueError(f"Timestamp alignment failed: {sid}")
    destination = CTX_CACHE_DRIVE / f"{sid}.npy"
    local = CACHE_DIR / f"context_{ctx_cache_key}_{sid}.npy"
    saved = ctx_manifest["streams"].get(sid)
    if saved is None:
        bands = np.empty((n, 3, 4), np.float64)
        energies = np.empty((n, 3, 2, 4), np.float64)
        feature_map = np.load(row.feature_path, mmap_mode="r", allow_pickle=False)
        with h5py.File(ign_sources[sid], "r") as handle:
            for start in range(0, n, CHUNK_FRAMES):
                stop = min(n, start + CHUNK_FRAMES)
                bands[start:stop], energies[start:stop] = ctx_reduce(handle["cir"][:, start:stop], feature_map[start:stop], TRAIN_RMS)
        feature_map._mmap.close()
        descriptor, feature_names = ctx_descriptors(bands, energies, RATE_HZ, CTX_FEATURE_SPEC["horizons_s"])
        pending = local.with_suffix(".pending.npy")
        np.save(pending, descriptor, allow_pickle=False)
        pending.replace(local)
        digest = ign_file_sha(local)
        pending = destination.with_suffix(".pending.npy")
        shutil.copyfile(local, pending)
        if ign_file_sha(pending) != digest:
            raise IOError("Context copy checksum mismatch")
        pending.replace(destination)
        saved = {"sha256": digest, "shape": list(descriptor.shape), "names": feature_names}
        ctx_manifest["streams"][sid] = saved
        ign_json_save(ctx_manifest, ctx_manifest_path)
        del descriptor, bands, energies
        mode = "build"
    else:
        if not destination.is_file() or ign_file_sha(destination) != saved["sha256"]:
            raise IOError(f"Corrupt Drive context cache: {destination}")
        if not local.exists() or ign_file_sha(local) != saved["sha256"]:
            pending = local.with_suffix(".pending.npy")
            shutil.copyfile(destination, pending)
            if ign_file_sha(pending) != saved["sha256"]:
                raise IOError("Context runtime checksum mismatch")
            pending.replace(local)
        mode = "reuse"
    CTX_PATHS[sid] = str(local)
    print(f"Context {sid}: {mode}")
CTX_NAMES = next(iter(ctx_manifest["streams"].values()))["names"]
if not all(v["names"] == CTX_NAMES for v in ctx_manifest["streams"].values()):
    raise ValueError("Context column order mismatch")
train_ids = cache_index.loc[cache_index["split"].eq("train"), "stream_id"].tolist()
assert set(train_ids).isdisjoint(cache_index.loc[cache_index["split"].eq("val"), "stream_id"])
CTX_SCALER = ctx_fit_scaler(np.load(CTX_PATHS[sid], allow_pickle=False) for sid in train_ids)
assert CTX_SCALER["train_frames"] == int(cache_index.loc[cache_index["split"].eq("train"), "frames"].sum())
ign_json_save({"scaler": CTX_SCALER, "fit_streams": train_ids, "names": CTX_NAMES}, CTX_CACHE_DRIVE / "train_scaler.json")
print(f"Context: {len(CTX_NAMES)} features/frame | chuẩn hóa chỉ train | offline, có future context")
