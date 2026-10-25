from pathlib import Path
from datetime import datetime, timezone
import copy
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
from IPython.display import display

restore_required = [
    "DATA_ROOT", "RUN_DIR", "MODEL_CONFIG", "PREPROCESS", "TRAIN_RMS",
    "cache_index", "model", "val_loader", "DEVICE", "RATE_HZ",
    "official_evaluator", "stream_table", "CONTEXT", "CORE_FRAMES",
]
restore_missing = [name for name in restore_required if name not in globals()]
if restore_missing:
    raise RuntimeError(f"Thiếu trạng thái từ Cell 1–3 trong runtime hiện tại: {restore_missing}")

PRED_COLUMNS = ["stream_id", "t_start", "t_end", "score"]
if float(RATE_HZ) != float(official_evaluator.RATE_HZ):
    raise ValueError("Tần số cache khác evaluator.")
if (int(CONTEXT), int(CORE_FRAMES)) != (
    int(MODEL_CONFIG["context_frames_each_side"]), int(MODEL_CONFIG["core_frames"])
):
    raise ValueError("Context/core hiện tại khác MODEL_CONFIG.")
for column in ["feature_path", "target_path"]:
    if not cache_index[column].map(lambda value: Path(value).is_file()).all():
        raise FileNotFoundError(f"Cache runtime thiếu file ở {column}; cần chạy lại Cell 2.")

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

restore_val_rows = stream_table.loc[stream_table["split"].eq("val")]
VAL_DURATIONS = {row.stream_id: int(row.frames) / RATE_HZ for row in restore_val_rows.itertuples()}
VAL_GT = [
    item for item in official_evaluator.load_ground_truth(DATA_ROOT / "streams_events.csv", ignore_flagged=True)
    if item["stream_id"] in VAL_DURATIONS
]
if not VAL_DURATIONS or not VAL_GT:
    raise ValueError("Không tìm thấy validation.")
restore_cache_val = cache_index.loc[cache_index["split"].eq("val")]
if dict(zip(restore_cache_val["stream_id"], restore_cache_val["frames"])) != dict(
    zip(restore_val_rows["stream_id"], restore_val_rows["frames"])
):
    raise ValueError("Cache và metadata validation không khớp.")

restore_source = Path(
    "/content/drive/MyDrive/ABC2027/training_reports/"
    "20261021T102934_656346Z/baseline_20261021T121809_411669Z"
)
restore_checkpoint = torch.load(restore_source / "best.pt", map_location="cpu", weights_only=True)
if restore_checkpoint["kind"] != "abc2027_baseline_best_v1" or restore_checkpoint["epoch"] != 12:
    raise ValueError("Không phải checkpoint baseline epoch 12 đã ghi nhận.")
if restore_checkpoint["model_config"] != MODEL_CONFIG:
    raise ValueError("MODEL_CONFIG hiện tại khác checkpoint.")
np.testing.assert_allclose(TRAIN_RMS, restore_checkpoint["train_rms"], rtol=1e-10, atol=0)

restore_metadata = {
    "model": MODEL_CONFIG,
    "preprocess": {key: value for key, value in PREPROCESS.items() if key != "cache_dir"},
    "train_rms": np.asarray(TRAIN_RMS).tolist(),
    "streams": cache_index[["stream_id", "split", "frames"]].sort_values("stream_id").to_dict("records"),
    "source_sha256": {
        name: hashlib.sha256((DATA_ROOT / name).read_bytes()).hexdigest()
        for name in ["streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]
    },
}
restore_signature = hashlib.sha256(
    json.dumps(restore_metadata, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
).hexdigest()
if restore_signature != restore_checkpoint["signature"]:
    raise ValueError("Signature dữ liệu/cấu hình/RMS khác lần train; không tiếp tục tự động.")

restore_network = copy.deepcopy(model).to(DEVICE)
restore_network.load_state_dict(restore_checkpoint["model_state"], strict=True)
restore_network.zero_grad(set_to_none=True)
restore_network.eval()
restore_hash = state_fingerprint(restore_network)
if restore_hash != restore_checkpoint["model_sha256"]:
    raise AssertionError("Hash trọng số không khớp checkpoint.")

print("Epoch 12 | config/data/RMS/weights: PASS | kiểm tra lại toàn bộ validation")
with torch.inference_mode():
    restore_probs, restore_seconds = predict_full_streams(
        restore_network, val_loader, cache_index, DEVICE
    )
if state_fingerprint(restore_network) != restore_hash:
    raise AssertionError("Trọng số thay đổi khi inference.")

restore_comparison = []
with np.load(restore_source / "best_val_probabilities.npz", allow_pickle=False) as saved:
    if set(saved.files) != set(restore_probs) or set(saved.files) != set(restore_checkpoint["probabilities"]):
        raise ValueError("Danh sách stream validation không khớp.")
    for sid in sorted(restore_probs):
        old = saved[sid]
        checkpoint_p = restore_checkpoint["probabilities"][sid].cpu().numpy()
        np.testing.assert_array_equal(old, checkpoint_p)
        current = restore_probs[sid]
        np.testing.assert_allclose(current, old, rtol=1e-5, atol=2e-6, equal_nan=False)
        restore_comparison.append({
            "stream_id": sid, "frames": len(current),
            "max_abs_probability_error": float(np.max(np.abs(current - old))),
            "mean_abs_probability_error": float(np.mean(np.abs(current - old))),
        })

restore_d08 = {
    **restore_checkpoint["decoder"],
    "high_threshold": 0.35, "low_threshold": 0.20,
    "merge_gap_s": 0.20, "min_duration_s": 0.60,
    "status": "fixed_D08_from_previous_validation_experiment",
}
restore_dir = RUN_DIR / ("restore_baseline_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
restore_dir.mkdir(parents=True, exist_ok=False)
restore_reports = {}
for label, config in [("checkpoint_decoder", restore_checkpoint["decoder"]), ("D08", restore_d08)]:
    predictions = [
        event for sid in sorted(restore_probs)
        for event in decode_probabilities(restore_probs[sid], sid, RATE_HZ, config)
    ]
    restore_reports[label] = write_and_score_events(
        predictions, VAL_GT, VAL_DURATIONS, restore_dir / f"{label}_predictions.csv"
    )

for theta, expected in restore_checkpoint["report"]["by_theta"].items():
    actual = restore_reports["checkpoint_decoder"]["by_theta"][theta]
    for key in ["tp", "fp", "fn"]:
        if actual[key] != expected[key]:
            raise AssertionError(f"Điểm checkpoint thay đổi tại tIoU={theta}, {key}.")
np.testing.assert_allclose(
    restore_reports["checkpoint_decoder"]["ranking_score"]["f1_mean"],
    restore_checkpoint["report"]["ranking_score"]["f1_mean"], rtol=0, atol=1e-12
)
np.testing.assert_allclose(
    restore_reports["D08"]["ranking_score"]["f1_mean"], 0.75058, rtol=0, atol=5e-6
)
if tuple(restore_reports["D08"]["by_theta"]["0.3"][key] for key in ["tp", "fp", "fn"]) != (55, 21, 12):
    raise AssertionError("TP/FP/FN D08 không khớp 55/21/12.")

restore_probability_table = pd.DataFrame(restore_comparison)
restore_metric_table = pd.DataFrame([
    metric_row(label, report) for label, report in restore_reports.items()
])
restore_probability_table.to_csv(restore_dir / "probability_comparison.csv", index=False)
restore_metric_table.to_csv(restore_dir / "metrics.csv", index=False)
np.savez_compressed(restore_dir / "restored_val_probabilities.npz", **restore_probs)
restore_record = {
    "status": "passed", "checkpoint": str(restore_source / "best.pt"), "epoch": 12,
    "model_sha256": restore_hash, "signature": restore_signature,
    "probability_tolerance": {"rtol": 1e-5, "atol": 2e-6},
    "inference_seconds": restore_seconds, "optimizer_steps": 0,
    "checkpoint_decoder": restore_checkpoint["decoder"], "D08": restore_d08,
    "reports": restore_reports,
}
(restore_dir / "restore_verification.json").write_text(
    json.dumps(restore_record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
)

model = restore_network
BASELINE_DIR = restore_source
AUDIT7_BASELINE_DIR = restore_source
DECODER9_BASELINE_DIR = restore_source
RESTORED_BASELINE_DECODER = copy.deepcopy(restore_checkpoint["decoder"])
RESTORED_D08 = copy.deepcopy(restore_d08)
RESTORED_BASELINE_PROBABILITIES = restore_probs
RESTORED_BASELINE_DIR = restore_source
RESTORE_VERIFIED = restore_record

print("\n=== ĐỐI CHIẾU XÁC SUẤT VỚI LẦN TRAIN TRƯỚC ===")
display(restore_probability_table)
print("\n=== BASELINE EPOCH 12 ĐÃ KHÔI PHỤC ===")
display(restore_metric_table.round(5))
print(f"Kiểm tra: PASS | inference {restore_seconds:.1f} s | optimizer steps: 0")
