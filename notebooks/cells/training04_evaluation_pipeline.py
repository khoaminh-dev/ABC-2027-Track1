import hashlib
import time
from datetime import datetime, timezone

required = ["official_evaluator", "DATA_ROOT", "RUN_DIR", "stream_table", "cache_index", "model", "val_loader", "DEVICE", "RATE_HZ", "CONTEXT", "CORE_FRAMES", "MODEL_CONFIG"]
if not all(name in globals() for name in required):
    raise RuntimeError("Chạy ba cell trước trong cùng runtime.")
if float(RATE_HZ) != float(official_evaluator.RATE_HZ):
    raise ValueError("Tần số cache khác evaluator.")

EVAL4_DIR = RUN_DIR / ("evaluation_pipeline_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
EVAL4_DIR.mkdir(parents=True, exist_ok=False)
PRED_COLUMNS = ["stream_id", "t_start", "t_end", "score"]
DECODER_CONFIG = {
    "high_threshold": 0.50,
    "low_threshold": 0.30,
    "merge_gap_s": 0.20,
    "min_duration_s": 0.20,
    "score": "mean_probability_over_final_interval",
    "status": "pipeline_default_not_tuned",
}

def decode_probabilities(probability, stream_id, rate_hz, config):
    probability = np.asarray(probability, dtype=np.float64)
    if probability.ndim != 1 or not np.isfinite(probability).all():
        raise ValueError("Probability phải là vector hữu hạn.")
    if np.any((probability < 0) | (probability > 1)):
        raise ValueError("Probability ngoài [0, 1].")
    low, high = float(config["low_threshold"]), float(config["high_threshold"])
    gap_s, min_s = float(config["merge_gap_s"]), float(config["min_duration_s"])
    if not np.isfinite([rate_hz, low, high, gap_s, min_s]).all():
        raise ValueError("Cấu hình decoder không hữu hạn.")
    if rate_hz <= 0 or not 0 < low <= high <= 1 or gap_s < 0 or min_s < 0:
        raise ValueError("Cấu hình decoder không hợp lệ.")
    if config.get("score") != "mean_probability_over_final_interval":
        raise ValueError("Cách tính score không được hỗ trợ.")
    edges = np.diff(np.r_[False, probability >= low, False].astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    gap_frames = int(np.floor(gap_s * rate_hz + 1e-9))
    minimum_frames = max(1, int(np.ceil(min_s * rate_hz - 1e-9)))
    intervals = []
    for start, end in zip(starts, ends):
        start, end = int(start), int(end)
        if probability[start:end].max() < high:
            continue
        if intervals and start - intervals[-1][1] <= gap_frames:
            intervals[-1][1] = end
        else:
            intervals.append([start, end])
    return [{
        "stream_id": str(stream_id),
        "t_start": start / rate_hz,
        "t_end": end / rate_hz,
        "score": float(probability[start:end].mean()),
    } for start, end in intervals if end - start >= minimum_frames]

def write_and_score_events(predictions, ground_truth, durations, destination):
    unexpected = {item["stream_id"] for item in predictions} - set(durations)
    if unexpected:
        raise ValueError(f"Prediction có stream ngoài split: {unexpected}")
    pd.DataFrame(predictions, columns=PRED_COLUMNS).to_csv(destination, index=False)
    validated = official_evaluator.validate_predictions(destination, durations)
    return official_evaluator.evaluate(ground_truth, validated, durations)

def metric_row(name, report):
    main = report["by_theta"]["0.3"]
    return {
        "source": name,
        "mean_event_f1": report["ranking_score"]["f1_mean"],
        **{f"f1@{theta}": report["by_theta"][theta]["f1"] for theta in ["0.1", "0.3", "0.5", "0.7"]},
        "tp@0.3": main["tp"], "fp@0.3": main["fp"], "fn@0.3": main["fn"],
        "fa_per_hour@0.3": main["false_alarms_per_hour"],
        "start_mae_s@0.3": main["start_error_mean_abs"],
        "start_median_abs_s@0.3": main["start_error_median_abs"],
        "end_mae_s@0.3": main["end_error_mean_abs"],
        "ignored_predictions@0.3": main["n_ignored_predictions"],
    }

def run_evaluation_contract_tests(destination):
    strict = {**DECODER_CONFIG, "merge_gap_s": 0.0, "min_duration_s": 0.02}
    probability = np.zeros(500, dtype=np.float32)
    for start, end in [(0, 5), (195, 225), (495, 500)]:
        probability[start:end] = 0.8
    ground = [{"stream_id": "toy", "t_start": a / 50, "t_end": b / 50, "ignore": False}
              for a, b in [(0, 5), (195, 225), (495, 500)]]
    pred = decode_probabilities(probability, "toy", 50.0, strict)
    exact = write_and_score_events(pred, ground, {"toy": 10.0}, destination / "synthetic_exact.csv")
    if any(item["tp"] != 3 or item["fp"] or item["fn"] or item["f1"] != 1.0 for item in exact["by_theta"].values()):
        raise AssertionError("Sai ánh xạ frame/event tại biên stream hoặc biên core.")
    empty = write_and_score_events([], ground, {"toy": 10.0}, destination / "synthetic_empty.csv")
    if empty["primary"]["fn"] != 3 or empty["primary"]["fp"] != 0:
        raise AssertionError("Sai xử lý prediction rỗng.")
    duplicate = write_and_score_events(pred + [pred[1]], ground, {"toy": 10.0}, destination / "synthetic_duplicate.csv")
    if duplicate["primary"]["tp"] != 3 or duplicate["primary"]["fp"] != 1:
        raise AssertionError("Sai one-to-one matching.")
    ignored_gt = [
        {"stream_id": "toy", "t_start": 1.0, "t_end": 2.0, "ignore": False},
        {"stream_id": "toy", "t_start": 3.0, "t_end": 4.0, "ignore": True},
    ]
    ignored_pred = [{"stream_id": "toy", "t_start": a, "t_end": b, "score": 0.9}
                    for a, b in [(1.0, 2.0), (4.5, 5.0), (7.0, 8.0)]]
    ignore_report = write_and_score_events(ignored_pred, ignored_gt, {"toy": 10.0}, destination / "synthetic_ignore.csv")
    for item in ignore_report["by_theta"].values():
        if (item["tp"], item["fp"], item["fn"], item["n_ignored_predictions"]) != (1, 1, 0, 1):
            raise AssertionError("Sai thứ tự match evaluable trước ignore ±2 s.")
    probability = np.zeros(50)
    probability[5:10] = 0.8
    probability[12:15] = 0.8
    probability[25:30] = 0.4
    joined = decode_probabilities(probability, "toy", 50.0, {**strict, "merge_gap_s": 0.04, "min_duration_s": 0.20})
    if len(joined) != 1 or joined[0]["t_start"] != 0.1 or joined[0]["t_end"] != 0.3:
        raise AssertionError("Sai hysteresis/merge/minimum duration.")
    expected_score = float(probability[5:15].mean())
    if not np.isclose(joined[0]["score"], expected_score):
        raise AssertionError("Sai score sau merge.")
    for bad in [np.array([np.nan]), np.array([1.1]), np.zeros((2, 2))]:
        try:
            decode_probabilities(bad, "toy", 50.0, strict)
        except ValueError:
            continue
        raise AssertionError("Decoder không chặn probability lỗi.")
    return pd.DataFrame([
        {"test": "frame-to-time; stream edges; event across core boundary", "status": "PASS"},
        {"test": "empty CSV and one-to-one matching", "status": "PASS"},
        {"test": "evaluable first; ignore ±2 s; false alarm outside", "status": "PASS"},
        {"test": "hysteresis; merge; minimum duration; score", "status": "PASS"},
        {"test": "invalid probabilities rejected", "status": "PASS"},
    ])

@torch.inference_mode()
def predict_full_streams(network, loader, index, device):
    rows = index.loc[index["split"].eq("val")].sort_values("stream_id")
    probabilities = {row.stream_id: np.full(int(row.frames), np.nan, dtype=np.float32) for row in rows.itertuples()}
    coverage = {sid: np.zeros(len(values), dtype=np.uint8) for sid, values in probabilities.items()}
    original_mode = network.training
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    network.eval()
    started = time.perf_counter()
    try:
        for batch_index, batch in enumerate(loader, start=1):
            x = batch["x"].to(device, non_blocking=True)
            logits = network(x)
            if logits.shape != (len(batch["stream_id"]), MODEL_CONFIG["input_frames"]):
                raise ValueError(f"Logits shape sai: {tuple(logits.shape)}")
            if not torch.isfinite(logits).all():
                raise ValueError("Logits chứa NaN/Inf.")
            core = logits[:, CONTEXT:CONTEXT + CORE_FRAMES].float().sigmoid().cpu().numpy()
            for i, sid in enumerate(batch["stream_id"]):
                start, length = int(batch["core_start"][i]), int(batch["core_length"][i])
                if sid not in probabilities or length <= 0 or length > CORE_FRAMES or start < 0 or start + length > len(probabilities[sid]):
                    raise ValueError("Core nằm ngoài stream.")
                if coverage[sid][start:start + length].any():
                    raise ValueError("Một frame được dự đoán nhiều lần.")
                probabilities[sid][start:start + length] = core[i, :length]
                coverage[sid][start:start + length] = 1
            if batch_index == 1 or batch_index % 40 == 0 or batch_index == len(loader):
                print(f"Inference val: {batch_index}/{len(loader)} batches", flush=True)
            del x, logits, core
    finally:
        network.train(original_mode)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    for sid, values in probabilities.items():
        if not np.all(coverage[sid] == 1) or not np.isfinite(values).all():
            raise ValueError(f"Prediction chưa phủ đủ stream: {sid}")
    return probabilities, time.perf_counter() - started

def state_fingerprint(network):
    digest = hashlib.sha256()
    for name, tensor in network.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()

contract_tests = run_evaluation_contract_tests(EVAL4_DIR)
print("=== KIỂM TRA DECODER VÀ EVALUATOR BẰNG DỮ LIỆU TỔNG HỢP ===")
display(contract_tests)

val_rows = stream_table.loc[stream_table["split"].eq("val")]
VAL_DURATIONS = {row.stream_id: int(row.frames) / RATE_HZ for row in val_rows.itertuples()}
VAL_GT = [item for item in official_evaluator.load_ground_truth(DATA_ROOT / "streams_events.csv", ignore_flagged=True)
          if item["stream_id"] in VAL_DURATIONS]
if not VAL_DURATIONS or not VAL_GT:
    raise ValueError("Không tìm thấy validation.")
cache_val_frames = dict(zip(cache_index.loc[cache_index["split"].eq("val"), "stream_id"], cache_index.loc[cache_index["split"].eq("val"), "frames"]))
if cache_val_frames != dict(zip(val_rows["stream_id"], val_rows["frames"])):
    raise ValueError("Cache và metadata validation không khớp.")
baseline_predictions = official_evaluator.validate_predictions(DATA_ROOT / "sample_submission.csv", VAL_DURATIONS)
baseline_report = official_evaluator.evaluate(VAL_GT, baseline_predictions, VAL_DURATIONS)
baseline_matches_readme = abs(baseline_report["ranking_score"]["f1_mean"] - 0.315) < 0.001
print("\n=== SAMPLE SUBMISSION CHÍNH THỨC — VALIDATION ===")
display(pd.DataFrame([metric_row("official_energy_sample", baseline_report)]).round(5))
if not baseline_matches_readme:
    raise RuntimeError("Điểm sample submission không khớp mốc README 0.315; kiểm tra phiên bản dữ liệu/evaluator trước khi tiếp tục.")

model_hash_before = state_fingerprint(model)
VAL_PROBABILITIES, inference_seconds = predict_full_streams(model, val_loader, cache_index, DEVICE)
if state_fingerprint(model) != model_hash_before:
    raise AssertionError("State mô hình đã thay đổi trong inference.")
current_predictions = [event for sid in sorted(VAL_PROBABILITIES)
                       for event in decode_probabilities(VAL_PROBABILITIES[sid], sid, RATE_HZ, DECODER_CONFIG)]
current_report = write_and_score_events(current_predictions, VAL_GT, VAL_DURATIONS, EVAL4_DIR / "current_model_val_predictions.csv")
probability_summary = pd.DataFrame([{
    "stream_id": sid, "frames": len(probability),
    "p_min": float(probability.min()), "p50": float(np.quantile(probability, 0.5)),
    "p95": float(np.quantile(probability, 0.95)), "p_max": float(probability.max()),
    "frames_ge_high": int((probability >= DECODER_CONFIG["high_threshold"]).sum()),
    "events": sum(event["stream_id"] == sid for event in current_predictions),
} for sid, probability in sorted(VAL_PROBABILITIES.items())])
print("\n=== XÁC SUẤT TOÀN BỘ VALIDATION — MÔ HÌNH HIỆN TẠI ===")
display(probability_summary.round(5))
print("\n=== ĐIỂM KIỂM TRA PIPELINE — DECODER CỐ ĐỊNH, CHƯA TUNING ===")
display(pd.DataFrame([metric_row("current_model_pipeline_check", current_report)]).round(5))
print(f"Inference: {inference_seconds:.1f} s | {sum(len(p) for p in VAL_PROBABILITIES.values()):,} frames | optimizer steps trong cell: 0")

for sid, probability in VAL_PROBABILITIES.items():
    np.save(EVAL4_DIR / f"{sid}_probabilities.npy", probability, allow_pickle=False)
contract_tests.to_csv(EVAL4_DIR / "contract_tests.csv", index=False)
probability_summary.to_csv(EVAL4_DIR / "probability_summary.csv", index=False)
pd.DataFrame([metric_row("official_energy_sample", baseline_report), metric_row("current_model_pipeline_check", current_report)]).to_csv(EVAL4_DIR / "metrics.csv", index=False)
evaluation_manifest = {
    "stage": "evaluation_pipeline_check", "optimizer_steps_in_cell": 0,
    "model_state_sha256": model_hash_before, "model_config": MODEL_CONFIG,
    "decoder": DECODER_CONFIG, "rate_hz": float(RATE_HZ),
    "ignore_flagged": True, "prediction_uses_labels_or_composition": False,
    "decode_scope": "full_stream_after_stitching_cores", "interval": "[start, end)",
    "inference_seconds": inference_seconds, "baseline_matches_readme_rounded": bool(baseline_matches_readme),
    "latency_note": "No t_alarm supplied; evaluator latency is predicted-start offset, not measured online alarm latency.",
    "sha256": {name: hashlib.sha256((DATA_ROOT / name).read_bytes()).hexdigest()
               for name in ["src/abc2027/evaluate.py", "sample_submission.csv", "streams_events.csv"]},
}
for name, payload in [("manifest.json", evaluation_manifest), ("official_energy_report.json", baseline_report), ("current_model_report.json", current_report)]:
    (EVAL4_DIR / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
