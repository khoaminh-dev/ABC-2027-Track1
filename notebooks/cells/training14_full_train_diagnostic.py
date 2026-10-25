from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from IPython.display import display

audit14_required = [
    "RESTORE_VERIFIED", "RESTORED_BASELINE_DIR", "RESTORED_D08",
    "RESTORED_BASELINE_PROBABILITIES", "model", "MODEL_CONFIG", "PREPROCESS",
    "TRAIN_RMS", "StreamWindowDataset", "cache_index", "DATA_ROOT", "RUN_DIR",
    "DEVICE", "RATE_HZ", "INPUT_FRAMES", "CORE_FRAMES", "CONTEXT",
    "official_evaluator", "decode_probabilities", "write_and_score_events",
    "metric_row", "state_fingerprint",
]
audit14_missing = [name for name in audit14_required if name not in globals()]
if audit14_missing:
    raise RuntimeError(f"Cần Cell 13 khôi phục PASS trong phiên hiện tại: {audit14_missing}")
if RESTORE_VERIFIED.get("status") != "passed" or RESTORE_VERIFIED.get("epoch") != 12:
    raise ValueError("Chưa xác minh baseline epoch 12.")
if state_fingerprint(model) != RESTORE_VERIFIED["model_sha256"]:
    raise ValueError("Model đã thay đổi sau khi khôi phục.")
audit14_metadata = {
    "model": MODEL_CONFIG,
    "preprocess": {k: v for k, v in PREPROCESS.items() if k != "cache_dir"},
    "train_rms": np.asarray(TRAIN_RMS).tolist(),
    "streams": cache_index[["stream_id", "split", "frames"]].sort_values("stream_id").to_dict("records"),
    "source_sha256": {
        name: hashlib.sha256((DATA_ROOT / name).read_bytes()).hexdigest()
        for name in ["streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]
    },
}
audit14_signature = hashlib.sha256(
    json.dumps(audit14_metadata, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
).hexdigest()
if audit14_signature != RESTORE_VERIFIED["signature"]:
    raise ValueError("Dữ liệu hoặc cấu hình đã thay đổi sau Cell 13.")
if (INPUT_FRAMES, CORE_FRAMES, CONTEXT) != (400, 200, 100) or float(RATE_HZ) != 50.0:
    raise ValueError("Cần input/core/context/rate của baseline: 400/200/100/50.")
AUDIT14_DECODER = dict(RESTORED_D08)
if tuple(AUDIT14_DECODER[k] for k in ["high_threshold", "low_threshold", "merge_gap_s", "min_duration_s"]) != (0.35, 0.2, 0.2, 0.6):
    raise ValueError("Decoder không phải D08 cố định.")


class Audit14GridDataset(StreamWindowDataset):
    def __init__(self, train_index, scales):
        if train_index.empty or not train_index["split"].eq("train").all():
            raise ValueError("Grid diagnostic chỉ nhận stream train.")
        super().__init__(train_index.assign(split="audit_grid"), [], "audit_grid", scales)

    def close(self):
        for maps in [self.features, self.targets]:
            for mapping in maps.values():
                mapping._mmap.close()
            maps.clear()


@torch.inference_mode()
def audit14_predict_train(network, loader, index, device):
    probabilities = {
        row.stream_id: np.full(int(row.frames), np.nan, dtype=np.float32)
        for row in index.sort_values("stream_id").itertuples()
    }
    coverage = {sid: np.zeros(len(p), dtype=np.uint8) for sid, p in probabilities.items()}
    was_training = network.training
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    network.eval()
    started = time.perf_counter()
    try:
        for batch_index, batch in enumerate(loader, 1):
            if set(batch["sampling"]) != {"grid"}:
                raise AssertionError("Không dùng event/uniform sampler cho full-stream diagnostic.")
            logits = network(batch["x"].to(device, non_blocking=True))
            if logits.shape != (len(batch["stream_id"]), INPUT_FRAMES) or not torch.isfinite(logits).all():
                raise ValueError("Logits sai shape hoặc chứa NaN/Inf.")
            core = logits[:, CONTEXT:CONTEXT + CORE_FRAMES].float().sigmoid().cpu().numpy()
            for i, sid in enumerate(batch["stream_id"]):
                start, length = int(batch["core_start"][i]), int(batch["core_length"][i])
                if sid not in probabilities or not 0 < length <= CORE_FRAMES or start < 0 or start + length > len(probabilities[sid]):
                    raise ValueError("Core nằm ngoài stream.")
                if coverage[sid][start:start + length].any():
                    raise AssertionError("Frame được dự đoán nhiều hơn một lần.")
                probabilities[sid][start:start + length] = core[i, :length]
                coverage[sid][start:start + length] = 1
            if batch_index == 1 or batch_index % 100 == 0 or batch_index == len(loader):
                print(f"Inference train: {batch_index}/{len(loader)} batches", flush=True)
    finally:
        network.train(was_training)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    for sid, values in probabilities.items():
        if not np.all(coverage[sid] == 1) or not np.isfinite(values).all():
            raise AssertionError(f"Chưa phủ đủ mọi frame: {sid}")
    return probabilities, time.perf_counter() - started


def audit14_event_table(evaluator, ground, predictions, probabilities, theta, decoder, rate):
    rows = []
    for sid in sorted(probabilities):
        gs = [g for g in ground if g["stream_id"] == sid]
        ps = [p for p in predictions if p["stream_id"] == sid]
        matching = evaluator._match_stream(gs, ps, theta)
        matched = {gi: (pi, tiou) for pi, gi, tiou in matching["pairs"]}
        for gi, g in enumerate(matching["scored"]):
            overlaps = [evaluator.temporal_iou(g["t_start"], g["t_end"], p["t_start"], p["t_end"]) for p in ps]
            best_iou = max(overlaps, default=0.0)
            if gi in matched:
                status, reason = "TP", "Khớp prediction"
            elif best_iou >= theta:
                status, reason = "FN", "Cạnh tranh prediction trong one-to-one matching"
            elif best_iou > 0:
                status, reason = "FN", "Có prediction nhưng tIoU thấp"
            else:
                status, reason = "FN", "Không có prediction chồng GT"
            start = max(0, int(np.ceil(g["t_start"] * rate - 1e-8)))
            end = min(len(probabilities[sid]), int(np.ceil(g["t_end"] * rate - 1e-8)))
            values = probabilities[sid][start:end]
            if not len(values):
                raise ValueError(f"GT không có frame: {g['gt_id']}")
            pair = matched.get(gi)
            rows.append({
                "split": g["split"], "stream_id": sid, "gt_id": g["gt_id"],
                "event_id": g["event_id"], "fall_type": g["fall_type"], "dataset": g["dataset"],
                "t_start": g["t_start"], "t_end": g["t_end"], "tiou_threshold": theta,
                "status": status, "reason": reason, "best_tiou": best_iou,
                "matched_tiou": pair[1] if pair else np.nan,
                "pred_start": ps[pair[0]]["t_start"] if pair else np.nan,
                "pred_end": ps[pair[0]]["t_end"] if pair else np.nan,
                "p_max": float(values.max()), "p_mean": float(values.mean()),
                "fraction_ge_high": float((values >= decoder["high_threshold"]).mean()),
                "fraction_ge_low": float((values >= decoder["low_threshold"]).mean()),
            })
    return pd.DataFrame(rows)


audit14_train_index = cache_index.loc[cache_index["split"].eq("train")].copy()
audit14_dataset = Audit14GridDataset(audit14_train_index, TRAIN_RMS)
audit14_loader = DataLoader(
    audit14_dataset, batch_size=int(MODEL_CONFIG["batch_size"]), shuffle=False,
    num_workers=0, pin_memory=DEVICE.type == "cuda",
    generator=torch.Generator().manual_seed(2027),
)
print(f"Baseline epoch 12 | D08 cố định | {len(audit14_train_index)} stream train | {len(audit14_dataset):,} cửa sổ grid")
try:
    AUDIT14_TRAIN_PROBABILITIES, audit14_seconds = audit14_predict_train(model, audit14_loader, audit14_train_index, DEVICE)
finally:
    audit14_dataset.close()
if state_fingerprint(model) != RESTORE_VERIFIED["model_sha256"]:
    raise AssertionError("State model đã thay đổi.")

audit14_val_index = cache_index.loc[cache_index["split"].eq("val")]
with np.load(RESTORED_BASELINE_DIR / "best_val_probabilities.npz", allow_pickle=False) as saved:
    if set(saved.files) != set(audit14_val_index["stream_id"]):
        raise ValueError("Thiếu probability validation đã lưu.")
    audit14_val_probs = {sid: saved[sid].copy() for sid in saved.files}
for row in audit14_val_index.itertuples():
    p = audit14_val_probs[row.stream_id]
    if p.shape != (int(row.frames),) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError(f"Probability validation lỗi: {row.stream_id}")
    np.testing.assert_allclose(p, RESTORED_BASELINE_PROBABILITIES[row.stream_id], rtol=1e-5, atol=2e-6, equal_nan=False)

audit14_csv = pd.read_csv(DATA_ROOT / "streams_events.csv")
audit14_gt = official_evaluator.load_ground_truth(DATA_ROOT / "streams_events.csv", ignore_flagged=True)
if len(audit14_csv) != len(audit14_gt) or audit14_csv["event_id"].duplicated().any():
    raise ValueError("Metadata event không khớp evaluator.")
audit14_split_by_id = dict(zip(cache_index["stream_id"], cache_index["split"]))
for i, (g, metadata) in enumerate(zip(audit14_gt, audit14_csv.to_dict("records"))):
    if g["stream_id"] != metadata["stream_id"] or not np.allclose(
        [g["t_start"], g["t_end"]], [metadata["t_start"], metadata["t_end"]], rtol=0, atol=1e-9
    ):
        raise ValueError("Thứ tự event khác metadata.")
    g.update(gt_id=f"gt_{i:04d}", event_id=metadata["event_id"], fall_type=metadata["fall_type"],
             dataset=metadata["dataset"], split=audit14_split_by_id.get(g["stream_id"], "unknown"))

AUDIT14_DIR = RUN_DIR / ("full_train_diagnostic_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
AUDIT14_DIR.mkdir(parents=True, exist_ok=False)
audit14_reports, audit14_event_tables, audit14_stream_rows = {}, [], []
for split, probabilities in [("train", AUDIT14_TRAIN_PROBABILITIES), ("val", audit14_val_probs)]:
    durations = {sid: len(p) / RATE_HZ for sid, p in probabilities.items()}
    ground = [g for g in audit14_gt if g["stream_id"] in durations]
    predictions = [event for sid in sorted(probabilities)
                   for event in decode_probabilities(probabilities[sid], sid, RATE_HZ, AUDIT14_DECODER)]
    path = AUDIT14_DIR / f"{split}_predictions_D08.csv"
    report = write_and_score_events(predictions, ground, durations, path)
    predictions = official_evaluator.validate_predictions(path, durations)
    audit14_reports[split] = report
    for theta in [0.3, 0.5]:
        table = audit14_event_table(official_evaluator, ground, predictions, probabilities, theta, AUDIT14_DECODER, RATE_HZ)
        expected = report["by_theta"][str(theta)]
        if (int(table["status"].eq("TP").sum()), int(table["status"].eq("FN").sum())) != (expected["tp"], expected["fn"]):
            raise AssertionError("Bảng event không khớp evaluator chính thức.")
        audit14_event_tables.append(table)
    for sid in sorted(durations):
        sr = official_evaluator.evaluate(ground, predictions, {sid: durations[sid]})
        audit14_stream_rows.append({"split": split, "stream_id": sid, "hours": durations[sid] / 3600,
                                   **metric_row(sid, sr)})

for theta, expected in RESTORE_VERIFIED["reports"]["D08"]["by_theta"].items():
    actual = audit14_reports["val"]["by_theta"][theta]
    if any(actual[k] != expected[k] for k in ["tp", "fp", "fn", "n_ignored_predictions"]):
        raise AssertionError("Kết quả D08 validation đã thay đổi.")
np.testing.assert_allclose(audit14_reports["val"]["ranking_score"]["f1_mean"], 0.75058, rtol=0, atol=5e-6)

audit14_events = pd.concat(audit14_event_tables, ignore_index=True)
audit14_metrics = pd.DataFrame([
    {"split": split, "scope": "in_sample_diagnostic" if split == "train" else "validation_development",
     **metric_row(split, report)} for split, report in audit14_reports.items()
])
audit14_recall = audit14_events.assign(tp=audit14_events["status"].eq("TP").astype(int)).groupby(
    ["split", "tiou_threshold", "fall_type"], as_index=False
).agg(evaluable=("gt_id", "size"), tp=("tp", "sum"))
audit14_recall["fn"] = audit14_recall["evaluable"] - audit14_recall["tp"]
audit14_recall["recall"] = audit14_recall["tp"] / audit14_recall["evaluable"]
audit14_main = audit14_events.loc[audit14_events["tiou_threshold"].eq(0.3)].copy()
audit14_probability_summary = audit14_main.assign(
    no_high_inside_gt=audit14_main["p_max"].lt(AUDIT14_DECODER["high_threshold"]).astype(int)
).groupby(["split", "fall_type"], as_index=False).agg(
    evaluable=("gt_id", "size"), p_max_p10=("p_max", lambda x: x.quantile(0.1)),
    p_max_median=("p_max", "median"), p_mean_median=("p_mean", "median"),
    fraction_ge_high_median=("fraction_ge_high", "median"),
    no_high_inside_gt=("no_high_inside_gt", "sum"),
)
audit14_fn_reasons = audit14_main.loc[audit14_main["status"].eq("FN")].groupby(
    ["split", "fall_type", "reason"]
).size().rename("events").reset_index()
audit14_chute04 = audit14_main.loc[audit14_main["fall_type"].eq("Chute04")].copy()
audit14_chute04_fn = audit14_chute04.loc[audit14_chute04["status"].eq("FN")].sort_values(["split", "p_max", "gt_id"])

for name, table in {
    "split_metrics": audit14_metrics, "per_stream": pd.DataFrame(audit14_stream_rows),
    "event_audit": audit14_events, "recall_by_type": audit14_recall,
    "probability_by_type": audit14_probability_summary, "fn_reasons": audit14_fn_reasons,
    "chute04_all": audit14_chute04, "chute04_fn": audit14_chute04_fn,
}.items():
    table.to_csv(AUDIT14_DIR / f"{name}.csv", index=False)
np.savez_compressed(AUDIT14_DIR / "train_probabilities.npz", **AUDIT14_TRAIN_PROBABILITIES)

print("\n=== TOÀN BỘ STREAM — TRAIN LÀ IN-SAMPLE, VAL LÀ DEVELOPMENT ===")
display(audit14_metrics.round(5))
print("\n=== RECALL THEO LOẠI TÉ — CÙNG DECODER D08 ===")
display(audit14_recall.round(4))
print("\n=== XÁC SUẤT TRONG GT EVALUABLE — KHÔNG PHẢI SCORE EVENT ===")
display(audit14_probability_summary.round(5))
print("\n=== PHÂN LOẠI HÌNH HỌC FN TẠI tIoU 0.3 ===")
display(audit14_fn_reasons)
print("\n=== CHUTE04 BỊ BỎ SÓT — TỐI ĐA 12 EVENT MỖI SPLIT, P_MAX TĂNG DẦN ===")
display(audit14_chute04_fn.groupby("split", sort=False).head(12)[[
    "split", "gt_id", "stream_id", "dataset", "t_start", "t_end", "reason",
    "best_tiou", "p_max", "p_mean", "fraction_ge_high",
]].round(5))

audit14_colors = {"train": "#2878B5", "val": "#E28E2C"}
audit14_types = sorted(audit14_recall["fall_type"].unique())
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
for ax, theta in zip(axes, [0.3, 0.5]):
    x = np.arange(len(audit14_types))
    for split, shift in [("train", -0.19), ("val", 0.19)]:
        table = audit14_recall.loc[audit14_recall["split"].eq(split) & audit14_recall["tiou_threshold"].eq(theta)].set_index("fall_type").reindex(audit14_types)
        bars = ax.bar(x + shift, table["recall"], width=0.36, color=audit14_colors[split],
                      label="Train (in-sample)" if split == "train" else "Validation")
        for bar, (_, row) in zip(bars, table.iterrows()):
            if pd.notna(row["recall"]):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.025,
                        f"{int(row['tp'])}/{int(row['evaluable'])}", ha="center", fontsize=9)
    ax.set(xticks=x, xticklabels=audit14_types, ylim=(0, 1.15), ylabel="Event recall",
           title=f"Baseline epoch 12 + D08 | tIoU {theta}")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper left", fontsize=9)
fig.savefig(AUDIT14_DIR / "recall_train_vs_val.png", dpi=180)
plt.show()
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
rng14 = np.random.default_rng(202714)
for ax, column, title in zip(axes, ["p_max", "fraction_ge_high"], ["Maximum probability inside Chute04 GT", "Fraction of GT frames with p >= 0.35"]):
    for split_index, split in enumerate(["train", "val"]):
        for status, color, marker in [("TP", "#248A57", "o"), ("FN", "#C94141", "x")]:
            values = audit14_chute04.loc[audit14_chute04["split"].eq(split) & audit14_chute04["status"].eq(status), column]
            ax.scatter(split_index + rng14.uniform(-0.14, 0.14, len(values)), values,
                       color=color, marker=marker, alpha=0.75, label=status if split_index == 0 else None)
    if column == "p_max":
        ax.axhline(0.35, color="gray", linestyle="--", linewidth=1)
    ax.set(xticks=[0, 1], xticklabels=["Train (in-sample)", "Validation"],
           ylim=(-0.04, 1.06), xlim=(-0.4, 1.4), title=title, ylabel=column)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(title="Match at tIoU 0.3")
fig.savefig(AUDIT14_DIR / "chute04_probability_train_vs_val.png", dpi=180)
plt.show()
plt.close(fig)

audit14_manifest = {
    "status": "completed", "checkpoint": RESTORE_VERIFIED["checkpoint"],
    "model_sha256": state_fingerprint(model), "signature": audit14_signature,
    "decoder": AUDIT14_DECODER, "epoch": 12, "optimizer_steps": 0,
    "train_inference_seconds": audit14_seconds, "train_windows": len(audit14_dataset),
    "train_frames": sum(len(p) for p in AUDIT14_TRAIN_PROBABILITIES.values()),
    "coverage": "every train frame exactly once; disjoint cores; padded stream edges",
    "train_scope": "in_sample_diagnostic_not_generalization", "val_scope": "development_validation",
    "val_probabilities": str(RESTORED_BASELINE_DIR / "best_val_probabilities.npz"),
    "reports": audit14_reports,
}
(AUDIT14_DIR / "manifest.json").write_text(json.dumps(audit14_manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
print(f"Train inference: {audit14_seconds:.1f} s | mọi frame phủ đúng một lần | optimizer steps: 0")
print("P_max thấp trong GT không tự chứng minh thiếu tín hiệu; FN được phân loại theo hình học prediction/GT.")
