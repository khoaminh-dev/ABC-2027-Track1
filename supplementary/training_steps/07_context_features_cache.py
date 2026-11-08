"""Label-free, fixed-time descriptors. No event/segment metadata is accepted."""
import gc


CTX_FEATURE_SPEC = {
    "version": "context_state_v1", "horizons_s": [1, 2, 4], "range_bands": 4,
    "past_interval": "[t-h,t)", "future_interval": "[t,t+h)",
    "edge_policy": "available samples only, explicit coverage fractions",
    "standardization": "population mean/std on train frames only; clip [-8,8]",
    "inputs": "published CIR, continuous EMA residual and frame difference only",
    "causal": False,
}


def ctx_reduce(raw, features, rms):
    """Reduce chunks to raw band means and normalized residual/difference energy."""
    raw = np.asarray(raw, dtype=np.float64)
    f = np.asarray(features, dtype=np.float64)
    if raw.shape != (3, len(f), 368) or f.shape[1:] != (3, 2, 368):
        raise ValueError("Context input shape mismatch")
    scales = np.asarray(rms, dtype=np.float64)
    if scales.shape != (3, 2) or not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Invalid train RMS")
    # 368 = 4 x 92; preserve radar identity, do not permute sensors.
    bands = raw.transpose(1, 0, 2).reshape(-1, 3, 4, 92).mean(-1)
    bands /= scales[None, :, 0, None]
    energy = ((f / scales[None, :, :, None]) ** 2).reshape(-1, 3, 2, 4, 92).mean(-1)
    if not np.isfinite(bands).all() or not np.isfinite(energy).all():
        raise ValueError("Nonfinite CIR/features")
    return bands, energy


def ctx_interval_mean(values, horizon, future=False):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    t = np.arange(n)
    left, right = (t, np.minimum(n, t + horizon)) if future else (np.maximum(0, t - horizon), t)
    prefix = np.concatenate([np.zeros_like(values[:1]), np.cumsum(values, axis=0)], axis=0)
    count = right - left
    shape = (n,) + (1,) * (values.ndim - 1)
    mean = (prefix[right] - prefix[left]) / np.maximum(count, 1).reshape(shape)
    return mean, count / float(horizon)


def ctx_descriptors(raw_bands, energy, rate=50.0, horizons=(1, 2, 4)):
    """Returns (T,D), feature names; independent of labels and source joins."""
    raw_bands, energy = np.asarray(raw_bands, np.float64), np.asarray(energy, np.float64)
    n = len(energy)
    if n < 1 or raw_bands.shape != (n, 3, 4) or energy.shape != (n, 3, 2, 4):
        raise ValueError("Invalid reduced signal shapes")
    if not np.isfinite(raw_bands).all() or not np.isfinite(energy).all() or (energy < 0).any():
        raise ValueError("Invalid signal values")
    columns, names = [], []

    def add(label, values):
        value = np.asarray(values).reshape(n, -1)
        columns.append(value)
        names.extend([f"{label}_{i}" for i in range(value.shape[1])])

    add("instant_log_band_energy", np.log1p(energy))
    proportions = (energy + 1e-8) / (energy + 1e-8).sum(-1, keepdims=True)
    add("range_entropy", -(proportions * np.log(proportions)).sum(-1) / np.log(4))
    motion = energy[:, :, 1].mean(-1)
    add("radar_motion_share", (motion + 1e-8) / (motion + 1e-8).sum(-1, keepdims=True))
    log_motion = np.log1p(motion)
    for seconds in horizons:
        h = int(round(seconds * rate))
        if h < 1:
            raise ValueError("Invalid horizon")
        prefix = f"h{seconds}s"
        past, cp = ctx_interval_mean(motion, h)
        future, cf = ctx_interval_mean(motion, h, True)
        add(prefix + "_past_motion", np.log1p(past))
        add(prefix + "_future_motion", np.log1p(future))
        add(prefix + "_motion_ratio", np.log((future + .01) / (past + .01)) * (cp > 0)[:, None])
        before, _ = ctx_interval_mean(raw_bands, h)
        after, _ = ctx_interval_mean(raw_bands, h, True)
        # Differences rather than absolute static room profiles.
        add(prefix + "_profile_change", np.arcsinh(after - before) * (cp > 0)[:, None, None])
        for is_future, mean, side in [(False, before, "past"), (True, after, "future")]:
            second, _ = ctx_interval_mean(raw_bands ** 2, h, is_future)
            add(prefix + "_" + side + "_profile_variance", np.log1p(np.maximum(0, second - mean ** 2).mean(-1)))
        # Correlations across radars in the available [t-h,t+h) neighborhood.
        mp, _ = ctx_interval_mean(log_motion, h)
        mf, _ = ctx_interval_mean(log_motion, h, True)
        vp, _ = ctx_interval_mean(log_motion ** 2, h)
        vf, _ = ctx_interval_mean(log_motion ** 2, h, True)
        total = np.maximum(cp + cf, 1e-12)[:, None]
        mean = (mp * cp[:, None] + mf * cf[:, None]) / total
        var = np.maximum(0, (vp * cp[:, None] + vf * cf[:, None]) / total - mean ** 2)
        correlations = []
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            pp, _ = ctx_interval_mean(log_motion[:, a] * log_motion[:, b], h)
            pf, _ = ctx_interval_mean(log_motion[:, a] * log_motion[:, b], h, True)
            covariance = (pp * cp + pf * cf) / total[:, 0] - mean[:, a] * mean[:, b]
            denom = np.sqrt(var[:, a] * var[:, b])
            correlations.append(np.clip(covariance / np.maximum(denom, 1e-8), -1, 1))
        add(prefix + "_radar_correlation", np.stack(correlations, axis=1))
        add(prefix + "_coverage", np.stack([cp, cf], axis=1))
    output = np.concatenate(columns, axis=1).astype(np.float32)
    if not np.isfinite(output).all():
        raise ValueError("Invalid context descriptors")
    return output, names


def ctx_fit_scaler(arrays):
    """Caller must supply TRAIN arrays only; no label-dependent fitting."""
    count, mean, m2 = 0, None, None
    for a in arrays:
        a = np.asarray(a, dtype=np.float64)
        if a.ndim != 2 or not len(a) or not np.isfinite(a).all():
            raise ValueError("Invalid scaler input")
        local_mean, local_m2 = a.mean(0), ((a - a.mean(0)) ** 2).sum(0)
        if mean is None:
            count, mean, m2 = len(a), local_mean, local_m2
        else:
            delta = local_mean - mean
            total = count + len(a)
            m2 += local_m2 + delta ** 2 * count * len(a) / total
            mean += delta * len(a) / total
            count = total
    if count == 0:
        raise ValueError("No train data")
    return {"mean": mean.tolist(), "std": np.maximum(np.sqrt(m2 / count), 1e-4).tolist(), "train_frames": count}


def ctx_standardize(values, scaler):
    return np.clip((values - np.asarray(scaler["mean"])) / np.asarray(scaler["std"]), -8, 8).astype(np.float32)

ctx_cache_contract = {"spec": CTX_FEATURE_SPEC, "code": CTX_IMPLEMENTATION_SHA256,
                      "raw_hashes": IGN_RAW_HASHES, "train_rms": TRAIN_RMS.tolist()}
ctx_cache_key = hashlib.sha256(json.dumps(ctx_cache_contract, sort_keys=True).encode()).hexdigest()[:20]
CTX_CACHE_DRIVE = PORTABLE_OUTPUT_ROOT / "feature_caches" / ("context_state_" + ctx_cache_key)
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
