import math
import shutil
import tempfile

from scipy.signal import lfilter

if not all(name in globals() for name in ["DATA_ROOT", "RUN_DIR", "stream_table", "gt_records"]):
    raise RuntimeError("Chạy cell thiết lập trước.")

PREPROCESS = {
    "version": "ema_delta_v1",
    "rate_hz": 50.0,
    "ema_tau_s": 3.0,
    "chunk_frames": 2048,
    "channels": ["ema_residual", "frame_difference"],
    "radar_serials": [29171, 29444, 30722],
    "cache_dtype": "float32",
    "cache_layout": ["time", "radar", "channel", "range_bin"],
    "label_values": {"negative": 0, "positive": 1, "masked": -1},
    "ignore_margin_s": float(official_evaluator.IGNORE_MARGIN_S),
    "positive_overrides_ignore": True,
    "interval_convention": "t_start <= frame_index / rate_hz < t_end",
    "normalization": "asinh(feature / train_rms_per_radar_channel)",
    "normalization_fit_split": "train",
    "state_reset": "stream_start_only",
}
RATE_HZ = PREPROCESS["rate_hz"]
EMA_ALPHA = -np.expm1(-1.0 / (RATE_HZ * PREPROCESS["ema_tau_s"]))
CHUNK_FRAMES = PREPROCESS["chunk_frames"]
CACHE_PARENT = Path("/content")
required_bytes = int(stream_table["frames"].sum()) * 3 * 2 * 368 * 4
free_bytes = shutil.disk_usage(CACHE_PARENT).free
print(f"Cache tín hiệu: khoảng {required_bytes / 2**30:.2f} GiB | Trống: {free_bytes / 2**30:.1f} GiB")
if free_bytes < required_bytes + 4 * 2**30:
    raise RuntimeError("Không đủ dung lượng runtime để tạo cache.")
CACHE_DIR = Path(tempfile.mkdtemp(prefix="abc2027_training_", dir=CACHE_PARENT))

def feature_chunk(raw, ema_state=None, previous_raw=None):
    x = np.asarray(raw, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] != 3 or x.shape[1] == 0 or x.shape[2] != 368:
        raise ValueError(f"Shape chunk không hợp lệ: {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("CIR chứa NaN/Inf.")
    if ema_state is None:
        ema_state = (1.0 - EMA_ALPHA) * x[:, :1, :].astype(np.float64)
    background, next_state = lfilter(
        [EMA_ALPHA], [1.0, -(1.0 - EMA_ALPHA)], x, axis=1, zi=ema_state
    )
    residual = (x - background).astype(np.float32)
    delta = np.empty_like(x)
    delta[:, 0, :] = 0 if previous_raw is None else x[:, 0, :] - previous_raw
    delta[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
    block = np.stack([residual, delta], axis=2).transpose(1, 0, 2, 3)
    if not np.isfinite(block).all():
        raise ValueError("Tín hiệu sau tiền xử lý chứa NaN/Inf.")
    return block, next_state, x[:, -1, :].copy()

def frame_targets(n_frames, records):
    target = np.zeros(n_frames, dtype=np.int8)

    def bounds(start, end):
        left = max(0, min(n_frames, math.ceil(float(start) * RATE_HZ - 1e-7)))
        right = max(0, min(n_frames, math.ceil(float(end) * RATE_HZ - 1e-7)))
        return left, right

    for event in records:
        if event["ignore"]:
            left, right = bounds(
                event["t_start"] - PREPROCESS["ignore_margin_s"],
                event["t_end"] + PREPROCESS["ignore_margin_s"],
            )
            target[left:right] = -1
    for event in records:
        if not event["ignore"]:
            left, right = bounds(event["t_start"], event["t_end"])
            target[left:right] = 1
    return target

train_sumsq = np.zeros((3, 2), dtype=np.float64)
train_frame_count = 0
cache_rows = []
for file_index, row in enumerate(stream_table.sort_values(["split", "stream_id"]).itertuples(index=False), 1):
    sid = row.stream_id
    source_path = DATA_ROOT / "streams" / row.split / f"stream_{sid.rsplit('_', 1)[1]}.h5"
    feature_path = CACHE_DIR / f"{sid}_features.npy"
    target_path = CACHE_DIR / f"{sid}_targets.npy"
    tmp_path = CACHE_DIR / f"{sid}_features.partial.npy"
    n_frames = int(row.frames)
    mapped = np.lib.format.open_memmap(
        tmp_path, mode="w+", dtype=np.float32, shape=(n_frames, 3, 2, 368)
    )
    ema_state = previous_raw = None
    with h5py.File(source_path, "r") as handle:
        cir = handle["cir"]
        if cir.shape != (3, n_frames, 368):
            raise ValueError(f"Shape stream đã thay đổi: {sid}")
        for start in range(0, n_frames, CHUNK_FRAMES):
            end = min(start + CHUNK_FRAMES, n_frames)
            block, ema_state, previous_raw = feature_chunk(
                cir[:, start:end, :], ema_state, previous_raw
            )
            mapped[start:end] = block
            if row.split == "train":
                train_sumsq += np.square(block, dtype=np.float64).sum(axis=(0, 3))
                train_frame_count += end - start
    mapped.flush()
    del mapped
    tmp_path.replace(feature_path)
    records = [event for event in gt_records if event["stream_id"] == sid]
    target = frame_targets(n_frames, records)
    np.save(target_path, target, allow_pickle=False)
    cache_rows.append({
        "split": row.split, "stream_id": sid, "frames": n_frames,
        "feature_path": str(feature_path), "target_path": str(target_path),
        "negative_frames": int(np.count_nonzero(target == 0)),
        "positive_frames": int(np.count_nonzero(target == 1)),
        "masked_frames": int(np.count_nonzero(target == -1)),
        "evaluable_events": sum(not event["ignore"] for event in records),
        "ignored_events": sum(event["ignore"] for event in records),
    })
    print(f"[{file_index:02d}/{len(stream_table)}] {sid}")

if train_frame_count != int(stream_table.loc[stream_table["split"].eq("train"), "frames"].sum()):
    raise RuntimeError("Số frame dùng fit normalization không khớp train.")
TRAIN_RMS = np.sqrt(train_sumsq / (train_frame_count * 368))
if not np.isfinite(TRAIN_RMS).all() or (TRAIN_RMS <= 0).any():
    raise ValueError(f"RMS không hợp lệ: {TRAIN_RMS}")
cache_index = pd.DataFrame(cache_rows)
label_summary = cache_index.groupby("split")[
    ["frames", "negative_frames", "positive_frames", "masked_frames", "evaluable_events", "ignored_events"]
].sum()
for name in ["negative", "positive", "masked"]:
    label_summary[f"{name}_pct"] = 100 * label_summary[f"{name}_frames"] / label_summary["frames"]
scale_table = pd.DataFrame(TRAIN_RMS, index=PREPROCESS["radar_serials"], columns=PREPROCESS["channels"])
scale_table.index.name = "radar"

example_row = cache_index.loc[cache_index["split"].eq("train")].iloc[0]
example_gt = next(event for event in gt_records if event["stream_id"] == example_row["stream_id"] and not event["ignore"])
example_map = np.load(example_row["feature_path"], mmap_mode="r", allow_pickle=False)
example_target = np.load(example_row["target_path"], mmap_mode="r", allow_pickle=False)
window_frames = 400
window_start = max(0, min(len(example_map) - window_frames, int(example_gt["t_start"] * RATE_HZ) - 150))
example_x = np.arcsinh(
    np.asarray(example_map[window_start:window_start + window_frames]) / TRAIN_RMS[None, :, :, None]
).astype(np.float32)
example_y = np.asarray(example_target[window_start:window_start + window_frames])
if example_x.shape != (400, 3, 2, 368) or not np.isfinite(example_x).all():
    raise ValueError("Kiểm tra cửa sổ đầu vào thất bại.")
if not np.any(example_y == 1):
    raise ValueError("Cửa sổ kiểm tra không chứa positive.")
del example_map, example_target

PREPROCESS["ema_alpha"] = float(EMA_ALPHA)
PREPROCESS["fit_train_frames"] = train_frame_count
PREPROCESS["train_rms"] = TRAIN_RMS.tolist()
PREPROCESS["cache_dir"] = str(CACHE_DIR)
config_text = json.dumps(PREPROCESS, ensure_ascii=False, indent=2)
(RUN_DIR / "preprocess.json").write_text(config_text, encoding="utf-8")
(CACHE_DIR / "preprocess.json").write_text(config_text, encoding="utf-8")
cache_index.to_csv(RUN_DIR / "cache_index.csv", index=False)
cache_index.to_csv(CACHE_DIR / "cache_index.csv", index=False)
label_summary.to_csv(RUN_DIR / "frame_label_summary.csv")
scale_table.to_csv(RUN_DIR / "train_rms.csv")
np.save(RUN_DIR / "train_rms.npy", TRAIN_RMS, allow_pickle=False)

print("\n=== NHÃN THEO FRAME ===")
display(label_summary.round(4))
print("\n=== RMS FIT CHỈ TRÊN TRAIN ===")
display(scale_table.map(lambda value: f"{value:.6e}"))
print("\n=== KIỂM TRA ĐẦU VÀO ===")
print(f"X: {example_x.shape}, {example_x.dtype} | y: {example_y.shape}, {example_y.dtype}")
print("X: (time, radar, channel, range_bin). Nhãn: 1 = fall, 0 = ngoài fall, -1 = bỏ khỏi loss.")
print("Masked gồm ignored ±2 giây; positive evaluable được ưu tiên nếu chồng vùng.")
