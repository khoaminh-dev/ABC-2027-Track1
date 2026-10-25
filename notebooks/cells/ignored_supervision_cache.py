def ign_file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def ign_json_save(payload, path):
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


IGN_RAW_HASHES = {}
ign_sources = {}
print("Kiểm tra fingerprint dữ liệu nguồn...")
for row in stream_table.itertuples(index=False):
    path = DATA_ROOT / "streams" / row.split / f"stream_{row.stream_id.rsplit('_', 1)[1]}.h5"
    ign_sources[row.stream_id] = path
    IGN_RAW_HASHES[row.stream_id] = ign_file_sha(path)
cache_contract = {"version": "ignored_shared_cache_v1", "preprocess": PREPROCESS,
                  "feature_implementation_sha256": IGN_FEATURE_IMPLEMENTATION_SHA256,
                  "raw_sha256": IGN_RAW_HASHES, "events_sha256": ign_file_sha(DATA_ROOT / "streams_events.csv"),
                  "streams": stream_table[["stream_id", "split", "frames"]].to_dict("records")}
cache_digest = hashlib.sha256(json.dumps(cache_contract, sort_keys=True).encode()).hexdigest()
IGN_CACHE_DRIVE = DATA_ROOT.parent / "feature_caches" / ("ema_delta_" + cache_digest[:20])
IGN_CACHE_DRIVE.mkdir(parents=True, exist_ok=True)
cache_manifest_path = IGN_CACHE_DRIVE / "cache_manifest.json"
if cache_manifest_path.exists():
    cache_manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
    if cache_manifest["contract"] != cache_contract:
        raise ValueError("Cache contract mismatch.")
else:
    cache_manifest = {"contract": cache_contract, "streams": {}}
CACHE_DIR = Path("/content") / ("abc2027_ignored_" + cache_digest[:20])
CACHE_DIR.mkdir(parents=True, exist_ok=True)
required_bytes = int(stream_table["frames"].sum()) * 3 * 2 * 368 * 4
existing_bytes = sum(p.stat().st_size for p in CACHE_DIR.glob("*.npy"))
if shutil.disk_usage(CACHE_DIR).free < max(0, required_bytes - existing_bytes) + 2 * 2**30:
    raise RuntimeError("Không đủ dung lượng cache runtime.")
cache_rows = []
train_sumsq = np.zeros((3, 2), dtype=np.float64)
train_frame_count = 0
for i, row in enumerate(stream_table.sort_values(["split", "stream_id"]).itertuples(index=False), 1):
    sid, n = row.stream_id, int(row.frames)
    local_feature = CACHE_DIR / f"{sid}_features.npy"
    local_target = CACHE_DIR / f"{sid}_targets.npy"
    drive_feature = IGN_CACHE_DRIVE / local_feature.name
    drive_target = IGN_CACHE_DRIVE / local_target.name
    saved = cache_manifest["streams"].get(sid)
    if saved is None:
        partial = local_feature.with_suffix(".partial.npy")
        mapped = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(n, 3, 2, 368))
        sumsq = np.zeros((3, 2), dtype=np.float64)
        ema_state = previous_raw = None
        with h5py.File(ign_sources[sid], "r") as handle:
            for start in range(0, n, CHUNK_FRAMES):
                stop = min(n, start + CHUNK_FRAMES)
                block, ema_state, previous_raw = feature_chunk(handle["cir"][:, start:stop, :], ema_state, previous_raw)
                mapped[start:stop] = block
                sumsq += np.square(block, dtype=np.float64).sum(axis=(0, 3))
        mapped.flush()
        del mapped
        partial.replace(local_feature)
        records = [g for g in gt_records if g["stream_id"] == sid]
        np.save(local_target, frame_targets(n, records), allow_pickle=False)
        saved = {"feature_sha256": ign_file_sha(local_feature), "target_sha256": ign_file_sha(local_target),
                 "sumsq": sumsq.tolist(), "frames": n}
        for source, destination, digest in [(local_feature, drive_feature, saved["feature_sha256"]),
                                             (local_target, drive_target, saved["target_sha256"])]:
            pending = destination.with_name(destination.name + ".pending")
            shutil.copyfile(source, pending)
            if ign_file_sha(pending) != digest:
                raise IOError("Drive cache checksum mismatch.")
            pending.replace(destination)
        cache_manifest["streams"][sid] = saved
        ign_json_save(cache_manifest, cache_manifest_path)
        mode = "build"
    else:
        for source, destination, digest in [(drive_feature, local_feature, saved["feature_sha256"]),
                                             (drive_target, local_target, saved["target_sha256"])]:
            if not source.is_file() or ign_file_sha(source) != digest:
                raise IOError(f"Drive cache missing/corrupt: {source}; không tự ghi đè.")
            if not destination.exists() or ign_file_sha(destination) != digest:
                pending = destination.with_name(destination.name + ".pending")
                shutil.copyfile(source, pending)
                if ign_file_sha(pending) != digest:
                    raise IOError("Runtime cache checksum mismatch.")
                pending.replace(destination)
        mode = "reuse"
    target = np.load(local_target, allow_pickle=False)
    expected = frame_targets(n, [g for g in gt_records if g["stream_id"] == sid])
    np.testing.assert_array_equal(target, expected)
    if row.split == "train":
        train_sumsq += np.asarray(saved["sumsq"], dtype=np.float64)
        train_frame_count += n
    cache_rows.append({"split": row.split, "stream_id": sid, "frames": n,
                       "feature_path": str(local_feature), "target_path": str(local_target)})
    print(f"[{i:02d}/{len(stream_table)}] {sid} | {mode}")
assert train_frame_count == int(stream_table.loc[stream_table["split"].eq("train"), "frames"].sum())
TRAIN_RMS = np.sqrt(train_sumsq / (train_frame_count * 368))
if not np.isfinite(TRAIN_RMS).all() or (TRAIN_RMS <= 0).any():
    raise ValueError("Invalid train RMS.")
cache_index = pd.DataFrame(cache_rows)
PREPROCESS.update(ema_alpha=float(EMA_ALPHA), fit_train_frames=train_frame_count,
                  train_rms=TRAIN_RMS.tolist(), cache_dir=str(CACHE_DIR))
ign_json_save(PREPROCESS, RUN_DIR / "preprocess.json")
cache_index.to_csv(RUN_DIR / "cache_index.csv", index=False)
np.save(RUN_DIR / "train_rms.npy", TRAIN_RMS, allow_pickle=False)
print("RMS: fit train only | cache Drive:", IGN_CACHE_DRIVE)
display(pd.DataFrame(TRAIN_RMS, index=PREPROCESS["radar_serials"], columns=PREPROCESS["channels"]))
