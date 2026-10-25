import copy
import hashlib
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display

context10_required = [
    "FallTemporalNet", "fit_baseline", "fit_signature", "FIT_CONFIG", "FIT_DECODERS", "MODEL_CONFIG",
    "INPUT_FRAMES", "CORE_FRAMES", "CONTEXT", "model", "state_fingerprint",
    "capture_fit_rng", "restore_fit_rng", "cache_index", "RUN_DIR", "DEVICE",
    "RATE_HZ", "decode_probabilities", "audit7_assert_same", "DECODER9_BASELINE_DIR",
    "decoder9_manifest", "decoder9_summary", "decoder9_hashes", "decoder9_files",
    "decoder9_probs", "decoder9_ground", "decoder9_durations", "decoder9_evaluator",
    "decoder9_baseline", "decoder9_type", "decoder9_matched", "decoder9_row",
]
if not all(name in globals() for name in context10_required):
    raise RuntimeError("Cần các cell training và thí nghiệm decoder trong cùng runtime.")
if DEVICE.type != "cuda":
    raise RuntimeError("Bật GPU Colab trước khi chạy training.")
for context10_column in ["feature_path", "target_path"]:
    if not cache_index[context10_column].map(lambda value: Path(value).is_file()).all():
        raise FileNotFoundError("Cache runtime không còn; cần chạy lại phần chuẩn bị.")
context10_signature0, context10_metadata0 = fit_signature()
audit7_assert_same(context10_metadata0, decoder9_manifest["metadata"], "baseline_training_inputs")
audit7_assert_same(FIT_CONFIG, decoder9_manifest["fit_config"], "training_budget")
audit7_assert_same(FIT_DECODERS, decoder9_manifest["decoders"], "checkpoint_selection_decoders")
if MODEL_CONFIG["temporal_dilations"] != [1, 2, 4, 8, 16] or CORE_FRAMES != 200 or float(RATE_HZ) != 50.0:
    raise ValueError("Baseline architecture hoặc timebase khác thí nghiệm đã chốt.")

CONTEXT10_MODEL_CONFIG = {
    **copy.deepcopy(MODEL_CONFIG),
    "name": "shared_range_encoder_temporal_conv_dilation_x2",
    "temporal_dilations": [2, 4, 8, 16, 32],
    "input_frames": 500,
    "context_frames_each_side": 150,
    "temporal_receptive_field_frames": 253,
}
CONTEXT10_FIT_CONFIG = copy.deepcopy(FIT_CONFIG)
CONTEXT10_SELECTION_DECODERS = copy.deepcopy(FIT_DECODERS)
CONTEXT10_EVAL_DECODERS = {
    "D00": copy.deepcopy(decoder9_baseline),
    "D08": {**copy.deepcopy(decoder9_baseline), "min_duration_s": 0.60},
}
context10_rf = 5 + 4 * sum(CONTEXT10_MODEL_CONFIG["temporal_dilations"])
assert context10_rf == CONTEXT10_MODEL_CONFIG["temporal_receptive_field_frames"]
assert CONTEXT10_MODEL_CONFIG["context_frames_each_side"] >= (context10_rf - 1) // 2
assert CONTEXT10_MODEL_CONFIG["input_frames"] == CORE_FRAMES + 2 * CONTEXT10_MODEL_CONFIG["context_frames_each_side"]


@contextmanager
def context10_runtime(config):
    names = ["MODEL_CONFIG", "INPUT_FRAMES", "CORE_FRAMES", "CONTEXT"]
    previous = {name: globals()[name] for name in names}
    try:
        globals().update(MODEL_CONFIG=copy.deepcopy(config), INPUT_FRAMES=int(config["input_frames"]),
                         CORE_FRAMES=int(config["core_frames"]), CONTEXT=int(config["context_frames_each_side"]))
        yield
    finally:
        globals().update(previous)


def context10_file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def context10_evaluate(probabilities, label, destination):
    if set(probabilities) != set(decoder9_durations):
        raise ValueError("Probability không khớp validation.")
    rows, streams, types, reports = [], [], [], {}
    for key, config in CONTEXT10_EVAL_DECODERS.items():
        predictions = []
        for sid in sorted(probabilities):
            values = np.asarray(probabilities[sid])
            if values.shape != (int(round(decoder9_durations[sid] * RATE_HZ)),):
                raise ValueError(f"Sai độ dài probability: {sid}")
            predictions.extend(decode_probabilities(values, sid, RATE_HZ, config))
        path = Path(destination) / f"{label}_{key}_val_predictions.csv"
        pd.DataFrame(predictions, columns=["stream_id", "t_start", "t_end", "score"]).to_csv(path, index=False)
        validated = decoder9_evaluator.validate_predictions(path, decoder9_durations)
        report = decoder9_evaluator.evaluate(decoder9_ground, validated, decoder9_durations)
        reports[key] = report
        rows.append({"model": label, **decoder9_row(key, report)})
        for sid in sorted(decoder9_durations):
            local = decoder9_evaluator.evaluate(decoder9_ground, validated, {sid: decoder9_durations[sid]})
            streams.append({"model": label, "stream_id": sid, **decoder9_row(key, local)})
        matched = decoder9_matched(decoder9_evaluator, decoder9_ground, validated, decoder9_durations)
        if len(matched) != report["by_theta"]["0.3"]["tp"]:
            raise AssertionError("Số GT match khác TP của evaluator.")
        for fall_type in sorted({decoder9_type[g["gt_id"]] for g in decoder9_ground if not g["ignore"]}):
            ids = {g["gt_id"] for g in decoder9_ground if not g["ignore"] and decoder9_type[g["gt_id"]] == fall_type}
            tp = len(ids & set(matched))
            types.append({"model": label, "candidate": key, "fall_type": fall_type,
                          "evaluable": len(ids), "tp": tp, "fn": len(ids) - tp, "recall_at_0_3": tp / len(ids)})
        (Path(destination) / f"{label}_{key}_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return rows, streams, types, reports


context10_baseline_files = {**decoder9_files, "best.pt": Path(DECODER9_BASELINE_DIR) / "best.pt"}
context10_before_hashes = {name: context10_file_hash(path) for name, path in context10_baseline_files.items()}
for context10_name, context10_digest in decoder9_hashes.items():
    if context10_before_hashes[context10_name] != context10_digest:
        raise ValueError(f"Artifact baseline đã đổi sau thí nghiệm decoder: {context10_name}")
context10_baseline_state = state_fingerprint(model)
context10_baseline_config = copy.deepcopy(MODEL_CONFIG)
context10_rng = capture_fit_rng()
try:
    torch.manual_seed(CONTEXT10_FIT_CONFIG["seed"])
    torch.cuda.manual_seed_all(CONTEXT10_FIT_CONFIG["seed"])
    context10_probe = FallTemporalNet(CONTEXT10_MODEL_CONFIG)
    context10_parameters = sum(p.numel() for p in context10_probe.parameters())
    if context10_parameters != sum(p.numel() for p in model.parameters()):
        raise AssertionError("Thí nghiệm làm thay đổi số tham số.")
    if state_fingerprint(context10_probe) != decoder9_summary["initial_model_sha256"]:
        raise AssertionError("Trọng số khởi tạo không giống baseline; kiểm tra seed/architecture.")
    del context10_probe
finally:
    restore_fit_rng(context10_rng)

context10_resume = globals().get("CONTEXT10_RESUME_FROM", None)
if context10_resume is None:
    CONTEXT10_DIR = Path(RUN_DIR) / ("context10_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    CONTEXT10_DIR.mkdir(parents=True, exist_ok=False)
else:
    context10_resume = Path(context10_resume)
    CONTEXT10_DIR = context10_resume.parent
    if not context10_resume.is_file() or context10_resume.name != "last.pt" or not CONTEXT10_DIR.name.startswith("context10_"):
        raise ValueError("Resume phải trỏ tới last.pt của run context10, không phải baseline.")
if CONTEXT10_DIR.resolve() == Path(DECODER9_BASELINE_DIR).resolve():
    raise ValueError("Không được ghi vào thư mục baseline.")
CONTEXT10_RESUME_FROM = CONTEXT10_DIR / "last.pt"
context10_plan = {
    "experiment": "dilation_x2_same_parameters_from_scratch",
    "model_config": CONTEXT10_MODEL_CONFIG, "fit_config": CONTEXT10_FIT_CONFIG,
    "selection_decoders": CONTEXT10_SELECTION_DECODERS, "final_comparison_decoders": CONTEXT10_EVAL_DECODERS,
    "baseline_directory": str(DECODER9_BASELINE_DIR), "baseline_artifact_sha256": context10_before_hashes,
    "baseline_signature": context10_signature0, "parameters": context10_parameters,
    "training": "Same initial parameter values, seed, core sampling, loss, preprocessing, optimizer and checkpoint-selection rule; train from scratch, not fine-tune.",
    "checkpoint_selection": "Same three predefined threshold pairs as baseline; D08 does not select epochs or early stopping.",
    "changed": "TCN dilation x2; input 400->500 frames and context 100->150 per side to cover receptive field; core remains 200 frames.",
    "receptive_field": "Convolutional path 129->253 frames (2.58->5.06 s). EMA preprocessing also carries past information. Noncausal, not online latency.",
    "comparison_limitations": "Single seed; official validation already used for model/decoder development; not independent test or unbiased generalization estimate.",
    "resume": "Rerunning this cell in the same runtime resumes completed epochs via CONTEXT10_RESUME_FROM; set its saved path after runtime restart and rebuilding dependencies.",
}
context10_plan_path = CONTEXT10_DIR / "experiment_plan.json"
if context10_resume is None:
    context10_plan_path.write_text(json.dumps(context10_plan, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
else:
    audit7_assert_same(json.loads(context10_plan_path.read_text(encoding="utf-8")), context10_plan, "resume_experiment_plan")

print("=== THÍ NGHIỆM NGỮ CẢNH THỜI GIAN ===")
display(pd.DataFrame([
    {"model": "baseline", "dilations": context10_baseline_config["temporal_dilations"], "conv_rf_s": 129 / RATE_HZ,
     "input_s": 400 / RATE_HZ, "context_each_side_s": 100 / RATE_HZ, "core_s": 200 / RATE_HZ, "parameters": context10_parameters},
    {"model": "dilation_x2", "dilations": CONTEXT10_MODEL_CONFIG["temporal_dilations"], "conv_rf_s": context10_rf / RATE_HZ,
     "input_s": 500 / RATE_HZ, "context_each_side_s": 150 / RATE_HZ, "core_s": 200 / RATE_HZ, "parameters": context10_parameters},
]))
print("Training run:", CONTEXT10_DIR, flush=True)
try:
    with context10_runtime(CONTEXT10_MODEL_CONFIG):
        context10_model, context10_history, context10_summary = fit_baseline(
            CONTEXT10_FIT_CONFIG, CONTEXT10_SELECTION_DECODERS, CONTEXT10_DIR, context10_resume)
finally:
    restore_fit_rng(context10_rng)
    if MODEL_CONFIG != context10_baseline_config or state_fingerprint(model) != context10_baseline_state:
        raise AssertionError("Baseline runtime đã bị thay đổi.")
    if any(context10_file_hash(path) != context10_before_hashes[name] for name, path in context10_baseline_files.items()):
        raise AssertionError("Artifact baseline đã bị thay đổi.")

context10_model.abc2027_config = copy.deepcopy(CONTEXT10_MODEL_CONFIG)
if context10_summary["initial_model_sha256"] != decoder9_summary["initial_model_sha256"]:
    raise AssertionError("Khởi tạo training khác baseline.")
with np.load(CONTEXT10_DIR / "best_val_probabilities.npz", allow_pickle=False) as context10_saved:
    context10_probabilities = {sid: context10_saved[sid].copy() for sid in context10_saved.files}
context10_selected_predictions = [p for sid in sorted(context10_probabilities) for p in decode_probabilities(
    context10_probabilities[sid], sid, RATE_HZ, context10_summary["decoder"])]
context10_selected_path = CONTEXT10_DIR / "selected_decoder_recheck.csv"
pd.DataFrame(context10_selected_predictions, columns=["stream_id", "t_start", "t_end", "score"]).to_csv(context10_selected_path, index=False)
context10_selected_validated = decoder9_evaluator.validate_predictions(context10_selected_path, decoder9_durations)
audit7_assert_same(decoder9_evaluator.evaluate(decoder9_ground, context10_selected_validated, decoder9_durations),
                   context10_summary["report"], "new_checkpoint_report")
context10_rows, context10_stream_rows, context10_type_rows = [], [], []
context10_reports = {}
for context10_label, context10_values in [("baseline", decoder9_probs), ("dilation_x2", context10_probabilities)]:
    context10_r, context10_s, context10_t, context10_report = context10_evaluate(context10_values, context10_label, CONTEXT10_DIR)
    context10_rows.extend(context10_r)
    context10_stream_rows.extend(context10_s)
    context10_type_rows.extend(context10_t)
    context10_reports[context10_label] = context10_report
audit7_assert_same(context10_reports["baseline"]["D00"], decoder9_summary["report"], "baseline_reproduction")
context10_comparison = pd.DataFrame(context10_rows)
context10_reference = context10_comparison.loc[context10_comparison["model"].eq("baseline")].set_index("candidate")["mean_event_f1"]
context10_comparison["delta_vs_baseline_same_decoder_pp"] = 100 * (
    context10_comparison["mean_event_f1"] - context10_comparison["candidate"].map(context10_reference))
context10_stream_table = pd.DataFrame(context10_stream_rows)
context10_type_table = pd.DataFrame(context10_type_rows)
for context10_filename, context10_table in [
    ("comparison.csv", context10_comparison), ("comparison_by_stream.csv", context10_stream_table),
    ("recall_by_fall_type.csv", context10_type_table),
]:
    context10_table.to_csv(CONTEXT10_DIR / context10_filename, index=False)
print("\n=== CÙNG DECODER — CHECKPOINT TỐT NHẤT CỦA MỖI MÔ HÌNH ===")
print(f"Baseline epoch {decoder9_summary['best_epoch']} | dilation x2 epoch {context10_summary['best_epoch']} | completed {context10_summary['completed_epoch']} | {context10_summary['stop_reason']}")
display(context10_comparison.round(5))
print("\n=== RECALL THEO LOẠI TÉ — tIoU 0.3 ===")
display(context10_type_table.round(4))
print("\n=== THEO STREAM — DECODER D08 CỐ ĐỊNH ===")
display(context10_stream_table.loc[context10_stream_table["candidate"].eq("D08"),
    ["model", "stream_id", "mean_event_f1", "tp", "fp", "fn", "false_alarms_per_hour"]].round(4))

context10_figure, context10_axes = plt.subplots(1, 3, figsize=(17, 4.5), constrained_layout=True)
context10_baseline_history = pd.read_csv(Path(DECODER9_BASELINE_DIR) / "history.csv")
for context10_label, context10_h in [("Baseline", context10_baseline_history), ("Dilation x2", context10_history)]:
    context10_axes[0].plot(context10_h["epoch"], context10_h["train_loss"], label=context10_label)
    context10_axes[1].plot(context10_h["epoch"], context10_h["mean_event_f1"], label=context10_label)
context10_axes[0].set(xlabel="Epoch", ylabel="Masked BCE", title="Sampled training loss")
context10_axes[1].set(xlabel="Epoch", ylabel="Mean event F1", ylim=(0, 1), title="Same 3-decoder selection rule")
for context10_label in ["baseline", "dilation_x2"]:
    context10_plot = context10_comparison.loc[context10_comparison["model"].eq(context10_label)].set_index("candidate")
    context10_axes[2].plot(["D00", "D08"], context10_plot.loc[["D00", "D08"], "mean_event_f1"], "o-", label=context10_label)
context10_axes[2].set(ylabel="Mean event F1", ylim=(0, 1), title="Best checkpoints / fixed decoders")
for context10_axis in context10_axes:
    context10_axis.legend()
    context10_axis.grid(alpha=0.2)
context10_figure.savefig(CONTEXT10_DIR / "context_comparison.png", dpi=170)
plt.show()
plt.close(context10_figure)
