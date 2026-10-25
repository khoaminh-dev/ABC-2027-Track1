from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

if not all(name in globals() for name in ["DATA_ROOT", "decode_probabilities", "audit7_assert_same"]):
    raise RuntimeError("Cần DATA_ROOT, decode_probabilities và audit7_assert_same từ các cell trước.")
DECODER9_BASELINE_DIR = globals().get("DECODER9_BASELINE_DIR", globals().get("AUDIT7_BASELINE_DIR", globals().get("BASELINE_DIR")))
if DECODER9_BASELINE_DIR is None:
    raise RuntimeError("Đặt DECODER9_BASELINE_DIR tới thư mục baseline đã train.")
DECODER9_BASELINE_DIR = Path(DECODER9_BASELINE_DIR)


def decoder9_candidates(baseline):
    changes = [
        ("D00", "Baseline", {}),
        ("D01", "High 0.25", {"high_threshold": 0.25}),
        ("D02", "High 0.50", {"high_threshold": 0.50}),
        ("D03", "High 0.65", {"high_threshold": 0.65}),
        ("D04", "Low 0.10", {"low_threshold": 0.10}),
        ("D05", "Low 0.30", {"low_threshold": 0.30}),
        ("D06", "Min 0.10 s", {"min_duration_s": 0.10}),
        ("D07", "Min 0.40 s", {"min_duration_s": 0.40}),
        ("D08", "Min 0.60 s", {"min_duration_s": 0.60}),
        ("D09", "Gap 0.00 s", {"merge_gap_s": 0.0}),
        ("D10", "Gap 0.40 s", {"merge_gap_s": 0.40}),
        ("D11", "High 0.50 + low 0.30", {"high_threshold": 0.50, "low_threshold": 0.30}),
        ("D12", "Min 0.40 + gap 0.40 s", {"min_duration_s": 0.40, "merge_gap_s": 0.40}),
    ]
    return [{"candidate": key, "label": label, "decoder": {**baseline, **delta}} for key, label, delta in changes]


def decoder9_rank(report):
    score = report["ranking_score"]
    return (score["f1_mean"], -float(score["start_error_median_abs"] if score["start_error_median_abs"] is not None else math.inf),
            -float(score["false_alarms_per_hour"] if score["false_alarms_per_hour"] is not None else math.inf))


def decoder9_row(key, report):
    main = report["by_theta"]["0.3"]
    return {"candidate": key, "mean_event_f1": report["ranking_score"]["f1_mean"],
            **{f"f1@{theta}": report["by_theta"][theta]["f1"] for theta in ["0.1", "0.3", "0.5", "0.7"]},
            **{key: main[key] for key in ["tp", "fp", "fn", "precision", "recall", "false_alarms_per_hour", "start_error_median_abs", "end_error_mean_abs", "n_ignored_predictions"]}}


def decoder9_matched(evaluator, ground, predictions, durations):
    found = {}
    for sid in sorted(durations):
        gs = [g for g in ground if g["stream_id"] == sid]
        ps = [p for p in predictions if p["stream_id"] == sid]
        result = evaluator._match_stream(gs, ps, 0.3)
        for pi, gi, tiou in result["pairs"]:
            g, p = result["scored"][gi], ps[pi]
            found[g["gt_id"]] = {"tiou": tiou, "pred_start": p["t_start"], "pred_end": p["t_end"]}
    return found


decoder9_files = {name: DECODER9_BASELINE_DIR / name for name in ["manifest.json", "summary.json", "best_val_report.json", "best_val_predictions.csv", "best_val_probabilities.npz"]}
for path in decoder9_files.values():
    if not path.is_file():
        raise FileNotFoundError(path)
decoder9_hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in decoder9_files.items()}
decoder9_manifest = json.loads(decoder9_files["manifest.json"].read_text(encoding="utf-8"))
decoder9_summary = json.loads(decoder9_files["summary.json"].read_text(encoding="utf-8"))
decoder9_saved_report = json.loads(decoder9_files["best_val_report.json"].read_text(encoding="utf-8"))
decoder9_baseline = decoder9_summary["decoder"]
decoder9_expected = {"high_threshold": 0.35, "low_threshold": 0.20, "merge_gap_s": 0.20, "min_duration_s": 0.20, "score": "mean_probability_over_final_interval"}
audit7_assert_same({key: decoder9_baseline[key] for key in decoder9_expected}, decoder9_expected, "baseline_decoder")
for name, digest in decoder9_manifest["metadata"]["source_sha256"].items():
    if hashlib.sha256((Path(DATA_ROOT) / name).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Dữ liệu/evaluator khác baseline: {name}")
decoder9_spec = importlib.util.spec_from_file_location("decoder9_official", Path(DATA_ROOT) / "src/abc2027/evaluate.py")
decoder9_evaluator = importlib.util.module_from_spec(decoder9_spec)
decoder9_spec.loader.exec_module(decoder9_evaluator)
decoder9_rate = float(decoder9_evaluator.RATE_HZ)
decoder9_frames = {r["stream_id"]: int(r["frames"]) for r in decoder9_manifest["metadata"]["streams"] if r["split"] == "val"}
if not decoder9_frames or any(not sid.startswith("val_") or count <= 0 for sid, count in decoder9_frames.items()):
    raise ValueError("Manifest không có validation hợp lệ.")
decoder9_durations = {sid: count / decoder9_rate for sid, count in decoder9_frames.items()}
with np.load(decoder9_files["best_val_probabilities.npz"], allow_pickle=False) as saved:
    if set(saved.files) != set(decoder9_frames):
        raise ValueError("Probability không khớp danh sách validation.")
    decoder9_probs = {sid: saved[sid].copy() for sid in sorted(saved.files)}
for sid, values in decoder9_probs.items():
    if values.shape != (decoder9_frames[sid],) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError(f"Probability không hợp lệ: {sid}")
decoder9_ground = [dict(g, gt_id=f"gt_{i:04d}") for i, g in enumerate(decoder9_evaluator.load_ground_truth(Path(DATA_ROOT) / "streams_events.csv", ignore_flagged=True)) if g["stream_id"] in decoder9_durations]
decoder9_meta = pd.read_csv(Path(DATA_ROOT) / "streams_events.csv")
decoder9_meta["gt_id"] = [f"gt_{i:04d}" for i in range(len(decoder9_meta))]
decoder9_type = decoder9_meta.set_index("gt_id")["fall_type"].to_dict()
decoder9_original_predictions = decoder9_evaluator.validate_predictions(decoder9_files["best_val_predictions.csv"], decoder9_durations)
decoder9_redecoded = [p for sid in sorted(decoder9_probs) for p in decode_probabilities(decoder9_probs[sid], sid, decoder9_rate, decoder9_baseline)]
if len(decoder9_original_predictions) != len(decoder9_redecoded):
    raise AssertionError("Baseline prediction CSV khác probability decode.")
for original, decoded in zip(decoder9_original_predictions, decoder9_redecoded):
    audit7_assert_same({key: original[key] for key in decoded}, decoded, "baseline_prediction")
decoder9_report0 = decoder9_evaluator.evaluate(decoder9_ground, decoder9_original_predictions, decoder9_durations)
audit7_assert_same(decoder9_report0, decoder9_saved_report)
audit7_assert_same(decoder9_report0, decoder9_summary["report"])
decoder9_grid = decoder9_candidates(decoder9_baseline)
if len({json.dumps(c["decoder"], sort_keys=True) for c in decoder9_grid}) != len(decoder9_grid):
    raise AssertionError("Có cấu hình decoder trùng nhau.")
DECODER9_DIR = DECODER9_BASELINE_DIR / ("decoder_experiment_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
DECODER9_DIR.mkdir(parents=True, exist_ok=False)
decoder9_plan = {"candidates": decoder9_grid, "baseline_directory": str(DECODER9_BASELINE_DIR), "best_epoch": decoder9_summary["best_epoch"], "model_sha256": decoder9_summary["best_model_sha256"], "input_sha256": decoder9_hashes,
                 "source_sha256": decoder9_manifest["metadata"]["source_sha256"], "scope": "13 fixed candidates; 10 single-parameter changes, 2 predefined combinations, plus baseline; no adaptive expansion", "selection": "official mean F1, median start error, false alarms per hour; exact ties prefer earlier candidate with D00 first", "ignore_flagged": True,
                 "decoder_semantics": "same decoder as baseline; mean probability score over final interval; no smoothing, time shift, duration cap or metadata-based filtering", "development_only": True, "optimizer_steps": 0, "new_inference": False, "update_baseline_artifacts_or_globals": False,
                 "leave_one_stream_out": "diagnostic decoder selection on other streams, evaluated on held-out stream with FIXED weights already selected using all validation; not independent cross-validation or test performance"}
(DECODER9_DIR / "plan.json").write_text(json.dumps(decoder9_plan, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
decoder9_reports, decoder9_predictions, decoder9_matches = {}, {}, {}
decoder9_rows, decoder9_stream_rows, decoder9_type_rows = [], [], []
print(f"Epoch {decoder9_summary['best_epoch']} | {len(decoder9_grid)} cấu hình chốt trước | giữ nguyên probability và trọng số")
for candidate in decoder9_grid:
    key, config = candidate["candidate"], candidate["decoder"]
    predictions = [p for sid in sorted(decoder9_probs) for p in decode_probabilities(decoder9_probs[sid], sid, decoder9_rate, config)]
    pred_path = DECODER9_DIR / f"{key}_val_predictions.csv"
    pd.DataFrame(predictions, columns=["stream_id", "t_start", "t_end", "score"]).to_csv(pred_path, index=False)
    predictions = decoder9_evaluator.validate_predictions(pred_path, decoder9_durations)
    report = decoder9_evaluator.evaluate(decoder9_ground, predictions, decoder9_durations)
    decoder9_reports[key], decoder9_predictions[key] = report, predictions
    decoder9_matches[key] = decoder9_matched(decoder9_evaluator, decoder9_ground, predictions, decoder9_durations)
    if len(decoder9_matches[key]) != report["by_theta"]["0.3"]["tp"]:
        raise AssertionError("Matched GT khác số TP evaluator.")
    if key == "D00":
        audit7_assert_same(report, decoder9_report0)
    decoder9_rows.append({**decoder9_row(key, report), "label": candidate["label"], **{name: config[name] for name in ["high_threshold", "low_threshold", "merge_gap_s", "min_duration_s"]}})
    for sid in sorted(decoder9_durations):
        per_stream = decoder9_evaluator.evaluate(decoder9_ground, predictions, {sid: decoder9_durations[sid]})
        decoder9_stream_rows.append({"stream_id": sid, **decoder9_row(key, per_stream)})
    for fall_type in sorted({decoder9_type[g["gt_id"]] for g in decoder9_ground if not g["ignore"]}):
        gt_ids = {g["gt_id"] for g in decoder9_ground if not g["ignore"] and decoder9_type[g["gt_id"]] == fall_type}
        tp = len(gt_ids & set(decoder9_matches[key]))
        decoder9_type_rows.append({"candidate": key, "fall_type": fall_type, "evaluable": len(gt_ids), "tp": tp, "fn": len(gt_ids) - tp, "recall_at_0_3": tp / len(gt_ids)})
    (DECODER9_DIR / f"{key}_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{key} | mean F1={report['ranking_score']['f1_mean']:.5f} | TP/FP/FN={report['primary']['tp']}/{report['primary']['fp']}/{report['primary']['fn']}")
decoder9_order = sorted(decoder9_reports, key=lambda key: decoder9_rank(decoder9_reports[key]), reverse=True)
DECODER9_BEST_ID = decoder9_order[0]
decoder9_table = pd.DataFrame(decoder9_rows).set_index("candidate").loc[decoder9_order].reset_index()
decoder9_table.insert(0, "rank", np.arange(1, len(decoder9_table) + 1))
decoder9_table["delta_mean_f1_pp"] = 100 * (decoder9_table["mean_event_f1"] - decoder9_report0["ranking_score"]["f1_mean"])
decoder9_stream_table = pd.DataFrame(decoder9_stream_rows)
decoder9_type_table = pd.DataFrame(decoder9_type_rows)
decoder9_changed = []
for g in decoder9_ground:
    if g["ignore"]:
        continue
    before, after = decoder9_matches["D00"].get(g["gt_id"]), decoder9_matches[DECODER9_BEST_ID].get(g["gt_id"])
    decoder9_changed.append({"gt_id": g["gt_id"], "stream_id": g["stream_id"], "fall_type": decoder9_type[g["gt_id"]], "t_start": g["t_start"], "t_end": g["t_end"],
                             "transition": "kept_TP" if before and after else "lost_TP" if before else "gained_TP" if after else "still_FN",
                             "baseline_tiou": before["tiou"] if before else np.nan, "candidate_tiou": after["tiou"] if after else np.nan})
decoder9_transitions = pd.DataFrame(decoder9_changed, columns=["gt_id", "stream_id", "fall_type", "t_start", "t_end", "transition", "baseline_tiou", "candidate_tiou"])
decoder9_perstream = decoder9_stream_table.loc[decoder9_stream_table["candidate"].eq("D00"), ["stream_id", "mean_event_f1", "tp", "fp", "fn"]].merge(
    decoder9_stream_table.loc[decoder9_stream_table["candidate"].eq(DECODER9_BEST_ID), ["stream_id", "mean_event_f1", "tp", "fp", "fn"]], on="stream_id", suffixes=("_baseline", "_candidate"), validate="one_to_one")
decoder9_perstream["delta_f1_pp"] = 100 * (decoder9_perstream["mean_event_f1_candidate"] - decoder9_perstream["mean_event_f1_baseline"])
decoder9_loso = []
if len(decoder9_durations) > 1:
    for held in sorted(decoder9_durations):
        remaining = {sid: value for sid, value in decoder9_durations.items() if sid != held}
        reduced = {key: decoder9_evaluator.evaluate(decoder9_ground, predictions, remaining) for key, predictions in decoder9_predictions.items()}
        chosen = max(reduced, key=lambda key: decoder9_rank(reduced[key]))
        before = decoder9_stream_table.loc[decoder9_stream_table["candidate"].eq("D00") & decoder9_stream_table["stream_id"].eq(held)].iloc[0]
        after = decoder9_stream_table.loc[decoder9_stream_table["candidate"].eq(chosen) & decoder9_stream_table["stream_id"].eq(held)].iloc[0]
        decoder9_loso.append({"held_stream": held, "selected_on_other_streams": chosen, "selection_mean_f1_other_streams": reduced[chosen]["ranking_score"]["f1_mean"], "held_f1_baseline": before["mean_event_f1"], "held_f1_selected": after["mean_event_f1"], "held_delta_f1_pp": 100 * (after["mean_event_f1"] - before["mean_event_f1"])})
decoder9_loso_table = pd.DataFrame(decoder9_loso, columns=["held_stream", "selected_on_other_streams", "selection_mean_f1_other_streams", "held_f1_baseline", "held_f1_selected", "held_delta_f1_pp"])
for name, table in {"candidate_metrics": decoder9_table, "all_candidate_stream_metrics": decoder9_stream_table, "recall_by_type": decoder9_type_table, "baseline_vs_best_by_stream": decoder9_perstream, "event_transitions_at_0_3": decoder9_transitions, "leave_one_stream_out_diagnostic": decoder9_loso_table}.items():
    table.to_csv(DECODER9_DIR / f"{name}.csv", index=False)
decoder9_best_config = next(c["decoder"] for c in decoder9_grid if c["candidate"] == DECODER9_BEST_ID)
decoder9_result = {"best_candidate": DECODER9_BEST_ID, "decoder": decoder9_best_config, "report": decoder9_reports[DECODER9_BEST_ID], "baseline_report": decoder9_report0,
                   "delta_mean_f1_pp": 100 * (decoder9_reports[DECODER9_BEST_ID]["ranking_score"]["f1_mean"] - decoder9_report0["ranking_score"]["f1_mean"]), "baseline_unchanged": True, "deployment_status": "candidate_only_not_applied", "development_only": True,
                   "best_predictions": str(DECODER9_DIR / f"{DECODER9_BEST_ID}_val_predictions.csv"), "selection_warning": "Repeated validation use; fixed-weight leave-one-stream-out is sensitivity analysis, not unbiased model evaluation."}
(DECODER9_DIR / "best_candidate.json").write_text(json.dumps(decoder9_result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
for name, digest in decoder9_hashes.items():
    if hashlib.sha256(decoder9_files[name].read_bytes()).hexdigest() != digest:
        raise AssertionError(f"Artifact baseline bị thay đổi: {name}")
print("\n=== XẾP HẠNG 13 CẤU HÌNH — pp LÀ ĐIỂM PHẦN TRĂM F1 ===")
display(decoder9_table[["rank", "candidate", "label", "high_threshold", "low_threshold", "merge_gap_s", "min_duration_s", "mean_event_f1", "delta_mean_f1_pp", "f1@0.1", "f1@0.3", "f1@0.5", "tp", "fp", "fn", "n_ignored_predictions"]].round(5))
print(f"\n=== BASELINE D00 → ỨNG VIÊN {DECODER9_BEST_ID}, CHƯA ÁP DỤNG ===")
display(decoder9_table.loc[decoder9_table["candidate"].isin(["D00", DECODER9_BEST_ID]), ["candidate", "mean_event_f1", "precision", "recall", "false_alarms_per_hour", "start_error_median_abs", "end_error_mean_abs", "n_ignored_predictions"]].round(5))
display(decoder9_perstream.round(4))
print("\n=== RECALL THEO LOẠI GT — KHÔNG PHẢI ACCURACY PHÂN LOẠI ===")
display(decoder9_type_table.loc[decoder9_type_table["candidate"].isin(["D00", DECODER9_BEST_ID])].round(4))
print("\n=== EVENT ĐỔI TRẠNG THÁI TẠI tIoU 0.3 ===")
display(decoder9_transitions["transition"].value_counts().rename_axis("transition").reset_index(name="events"))
display(decoder9_transitions.loc[decoder9_transitions["transition"].isin(["gained_TP", "lost_TP"])].round(4))
print("\n=== ĐỘ NHẠY KHI CHỌN DECODER KHÔNG DÙNG MỘT STREAM ===")
display(decoder9_loso_table.round(5))
print("Trọng số đã được chọn bằng toàn bộ val: bảng trên chỉ kiểm tra độ nhạy của decoder, không phải cross-validation độc lập.")

fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
plot_table = decoder9_table.sort_values("rank", ascending=False)
labels = plot_table["candidate"] + " | " + plot_table["label"]
colors = ["slategray" if key == "D00" else "seagreen" if key == DECODER9_BEST_ID else "steelblue" for key in plot_table["candidate"]]
ax.barh(labels, plot_table["mean_event_f1"], color=colors)
ax.axvline(decoder9_report0["ranking_score"]["f1_mean"], color="black", ls="--", lw=1, label="Baseline D00")
for i, value in enumerate(plot_table["mean_event_f1"]):
    ax.text(min(float(value) + 0.01, 0.96), i, f"{value:.4f}", va="center", fontsize=9)
ax.set(xlim=(0, 1.08), xlabel="Mean event F1 tại tIoU 0.1 / 0.3 / 0.5", title="Decoder trên cùng checkpoint — development validation")
ax.legend(loc="lower right")
fig.savefig(DECODER9_DIR / "candidate_comparison.png", dpi=160, bbox_inches="tight")
plt.show()
plt.close(fig)
fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
axes[0].bar(decoder9_perstream["stream_id"], decoder9_perstream["delta_f1_pp"], color=["seagreen" if v >= 0 else "firebrick" for v in decoder9_perstream["delta_f1_pp"]])
axes[0].axhline(0, color="black", lw=0.8)
axes[0].set(title=f"{DECODER9_BEST_ID} − D00 theo stream", ylabel="Thay đổi mean F1 (pp)")
theta_labels = ["0.1", "0.3", "0.5", "0.7"]
for key in dict.fromkeys(["D00", DECODER9_BEST_ID]):
    axes[1].plot([float(t) for t in theta_labels], [decoder9_reports[key]["by_theta"][t]["f1"] for t in theta_labels], marker="o", label=key)
axes[1].set(title="Độ khớp thời gian", xlabel="tIoU", ylabel="Event F1", ylim=(0, 1.02), xticks=[float(t) for t in theta_labels])
axes[1].legend()
fig.savefig(DECODER9_DIR / "stream_and_tiou_comparison.png", dpi=160, bbox_inches="tight")
plt.show()
plt.close(fig)
print("Điểm gộp do evaluator tính từ toàn bộ event, không lấy trung bình F1 từng stream. Không đổi weights, decoder baseline hay file submission gốc.")
