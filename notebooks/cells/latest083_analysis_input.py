PREPROCESS = PIPELINE["preprocess"]
TRAIN_RMS = np.asarray(PIPELINE["train_rms"], dtype=np.float64)
if TRAIN_RMS.shape != (3, 2) or not np.isfinite(TRAIN_RMS).all() or (TRAIN_RMS <= 0).any():
    raise ValueError("train_rms trong pipeline không hợp lệ")
EMA_ALPHA = -np.expm1(-1.0 / (RATE_HZ * float(PREPROCESS["ema_tau_s"])))


def a83_feature_chunk(raw, ema_state=None, previous_raw=None):
    x = np.asarray(raw, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] != 3 or x.shape[2] != 368 or x.shape[1] == 0:
        raise ValueError(f"Chunk CIR không hợp lệ: {x.shape}")
    if ema_state is None:
        ema_state = (1.0 - EMA_ALPHA) * x[:, :1, :].astype(np.float64)
    background, next_state = lfilter(
        [EMA_ALPHA], [1.0, -(1.0 - EMA_ALPHA)], x, axis=1, zi=ema_state
    )
    residual = (x - background).astype(np.float32)
    difference = np.empty_like(x)
    difference[:, 0, :] = 0 if previous_raw is None else x[:, 0, :] - previous_raw
    difference[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
    block = np.stack([residual, difference], axis=2).transpose(1, 0, 2, 3)
    return block, next_state, x[:, -1, :].copy()


def a83_stream_path(sid):
    split, suffix = sid.split("_")
    return DATA_ROOT / "streams" / split / f"stream_{int(suffix):02d}.h5"


def a83_trace_path(sid):
    return AUDIT_DIR / "traces" / f"{sid}.npz"


def a83_build_trace(sid):
    destination = a83_trace_path(sid)
    if destination.is_file():
        with np.load(destination, allow_pickle=False) as saved:
            return {name: saved[name] for name in saved.files}
    source = a83_stream_path(sid)
    residual_parts, difference_parts, amplitude_parts, centroid_parts = [], [], [], []
    ema_state = previous_raw = None
    with h5py.File(source, "r") as handle:
        cir = handle["cir"]
        n = int(cir.shape[1])
        for start in range(0, n, 4096):
            raw = np.asarray(cir[:, start:min(n, start + 4096)], dtype=np.float32)
            feature, ema_state, previous_raw = a83_feature_chunk(raw, ema_state, previous_raw)
            residual_parts.append(np.sqrt(np.mean(feature[:, :, 0].astype(np.float64) ** 2, axis=-1)) / TRAIN_RMS[:, 0])
            difference_parts.append(np.sqrt(np.mean(feature[:, :, 1].astype(np.float64) ** 2, axis=-1)) / TRAIN_RMS[:, 1])
            magnitude = np.hypot(raw[:, :, :184], raw[:, :, 184:]).astype(np.float64)
            amplitude_parts.append(np.sqrt(np.mean(magnitude ** 2, axis=-1)).T)
            bins = np.arange(184, dtype=np.float64)
            centroid_parts.append(((magnitude * bins[None, None, :]).sum(axis=-1) / (magnitude.sum(axis=-1) + 1e-12)).T)
    trace = {
        "t": np.arange(n, dtype=np.float64) / RATE_HZ,
        "residual_rms": np.concatenate(residual_parts).astype(np.float32),
        "difference_rms": np.concatenate(difference_parts).astype(np.float32),
        "amplitude_rms": np.concatenate(amplitude_parts).astype(np.float32),
        "range_centroid_bin": np.concatenate(centroid_parts).astype(np.float32),
    }
    np.savez_compressed(destination, **trace)
    return trace


def a83_event_meta(row):
    return EVENT_METADATA.get(
        (row.stream_id, round(float(row.t_start), 7), round(float(row.t_end), 7)),
        {"event_id": "unknown", "fall_type": "unknown", "dataset": "unknown"},
    )


# Ưu tiên một Chute04 có activation nhưng sai biên để minh họa cả tín hiệu lẫn xác suất.
example_pool = GT_AUDIT_03.loc[GT_AUDIT_03.fall_type.eq("Chute04")].copy()
if example_pool.empty:
    example_pool = GT_AUDIT_03.copy()
example_pool["illustration_priority"] = (
    example_pool.status.eq("FN").astype(int) * 4
    + example_pool.reason.eq("prediction_overlap_low_tiou").astype(int) * 3
    + example_pool.blend_pmax_gt.clip(0, 1)
)
EXAMPLE = example_pool.sort_values(["illustration_priority", "duration_s"], ascending=[False, True]).iloc[0]
EXAMPLE_TRACE = a83_build_trace(EXAMPLE.stream_id)
n_example = len(EXAMPLE_TRACE["t"])
midpoint = 0.5 * (float(EXAMPLE.t_start) + float(EXAMPLE.t_end))
window_start = max(0.0, min(n_example / RATE_HZ - 8.0, midpoint - 4.0))
window_end = window_start + 8.0
core_start, core_end = window_start + 2.0, window_start + 6.0
a, b = a83_bounds(window_start, window_end, n_example)
t = EXAMPLE_TRACE["t"][a:b]

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True, constrained_layout=True)
colors = ["#0072B2", "#E69F00", "#009E73"]
for radar, (serial, color) in enumerate(zip(RADAR_SERIALS, colors)):
    axes[0].plot(t, EXAMPLE_TRACE["residual_rms"][a:b, radar], color=color, lw=1.2, label=str(serial))
    axes[1].plot(t, EXAMPLE_TRACE["difference_rms"][a:b, radar], color=color, lw=1.2, label=str(serial))
axes[0].set_ylabel("EMA residual\nRMS / train RMS")
axes[1].set_ylabel("Frame difference\nRMS / train RMS")
axes[0].legend(ncol=3, loc="upper right")
axes[2].plot(t, FAMILY_PROBABILITIES["blend"][EXAMPLE.stream_id][a:b], color="#6C5CE7", label="blend 75/25")
axes[2].plot(t, FAMILY_PROBABILITIES["context"][EXAMPLE.stream_id][a:b], color="#D55E00", alpha=.85, label="context mean")
axes[2].set_ylabel("P(fall)")
axes[2].set_ylim(-.03, 1.03)
axes[2].legend(loc="upper right")
axes[3].axvspan(window_start, core_start, color="#DDEAF7", label="context trái")
axes[3].axvspan(core_start, core_end, color="#FFF0C9", label="core giữ/loss")
axes[3].axvspan(core_end, window_end, color="#DDF5F1", label="context phải")
axes[3].set_ylim(0, 1)
axes[3].set_yticks([])
axes[3].set_xlabel("Thời gian trong stream (s)")
axes[3].legend(ncol=3, loc="upper center")
for axis in axes:
    axis.axvspan(float(EXAMPLE.t_start), float(EXAMPLE.t_end), color="#D62728", alpha=.18)
    for prediction in FINAL_PREDICTIONS:
        if prediction["stream_id"] == EXAMPLE.stream_id and min(window_end, prediction["t_end"]) > max(window_start, prediction["t_start"]):
            axis.axvspan(prediction["t_start"], prediction["t_end"], color="#2CA02C", alpha=.12)
    axis.grid(alpha=.18)
fig.suptitle(
    f"Cửa sổ thật 8 s · {EXAMPLE.event_id} · {EXAMPLE.fall_type} · {EXAMPLE.status}/{EXAMPLE.reason}\n"
    "Đỏ: GT, xanh lá: prediction, vàng: 200 frame core được giữ và tính loss",
    fontsize=14,
)
input_figure = AUDIT_DIR / "figures" / "01_real_input_window.png"
fig.savefig(input_figure, dpi=180, bbox_inches="tight")
plt.show()

INPUT_CONTRACT = pd.DataFrame([
    ["batch", "B", "số cửa sổ trong batch"],
    ["radar", 3, "29171, 29444, 30722"],
    ["channel", 2, "EMA residual và frame difference"],
    ["time", 400, "8 s ở 50 Hz"],
    ["signal", 368, "I0…I183, Q0…Q183 = 184 complex bins"],
], columns=["dimension", "size", "meaning"])
WINDOW_CONTRACT = pd.DataFrame([
    ["input", 0, 400, 8.0, "được CNN xử lý"],
    ["left context", 0, 100, 2.0, "không tính loss/không giữ inference"],
    ["core", 100, 300, 4.0, "tính loss và giữ đúng một lần"],
    ["right context", 300, 400, 2.0, "không tính loss/không giữ inference"],
], columns=["region", "frame_start", "frame_end", "seconds", "role"])
INPUT_CONTRACT.to_csv(AUDIT_DIR / "input_tensor_contract.csv", index=False)
WINDOW_CONTRACT.to_csv(AUDIT_DIR / "window_contract.csv", index=False)
print("=== BIỂU DIỄN ĐẦU VÀO ===")
display(INPUT_CONTRACT)
display(WINDOW_CONTRACT)
print("Model tạo 400 logits nhưng loss và full-stream inference chỉ dùng logits[:, 100:300].")
print("Train: 50% cửa sổ quanh event (có jitter) + 50% uniform; ignored ±2 s bị mask khỏi loss.")
print("Validation/test: core grid bước 200 frame; mỗi frame thật được giữ đúng một lần; biên stream zero-pad.")
print("Hình:", input_figure)
