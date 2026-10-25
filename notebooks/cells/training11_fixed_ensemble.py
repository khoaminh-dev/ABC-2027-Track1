from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

if not all(name in globals() for name in ["DATA_ROOT", "decode_probabilities", "audit7_assert_same", "decoder9_row", "decoder9_rank"]):
    raise RuntimeError("Cần DATA_ROOT và các hàm decoder/audit từ những cell trước.")
ensemble11_base = globals().get("ENSEMBLE11_BASELINE_DIR", globals().get("DECODER9_BASELINE_DIR"))
ensemble11_wide = globals().get("ENSEMBLE11_CONTEXT_DIR", globals().get("CONTEXT10_DIR"))
if ensemble11_base is None or ensemble11_wide is None:
    raise RuntimeError("Đặt ENSEMBLE11_BASELINE_DIR và ENSEMBLE11_CONTEXT_DIR tới hai run đã hoàn tất.")
ensemble11_dirs = {"baseline": Path(ensemble11_base), "dilation_x2": Path(ensemble11_wide)}
if ensemble11_dirs["baseline"].resolve() == ensemble11_dirs["dilation_x2"].resolve():
    raise ValueError("Cần hai thư mục checkpoint khác nhau.")
ENSEMBLE11_DECODER = {
    "high_threshold": 0.35, "low_threshold": 0.20, "merge_gap_s": 0.20,
    "min_duration_s": 0.60, "score": "mean_probability_over_final_interval",
}


def ensemble11_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensemble11_load_probabilities(path, frames):
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != set(frames):
            raise ValueError(f"Sai danh sách stream: {path}")
        values = {sid: saved[sid].copy() for sid in sorted(frames)}
    for sid, p in values.items():
        if p.shape != (frames[sid],) or not np.issubdtype(p.dtype, np.floating):
            raise ValueError(f"Sai shape/dtype: {sid}")
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError(f"Probability không hợp lệ: {sid}")
    return values


def ensemble11_average(first, second):
    if set(first) != set(second):
        raise ValueError("Hai mô hình khác stream.")
    result = {}
    for sid in sorted(first):
        a, b = np.asarray(first[sid]), np.asarray(second[sid])
        if a.shape != b.shape or a.ndim != 1:
            raise ValueError(f"Probability lệch frame: {sid}")
        if not np.isfinite(a).all() or not np.isfinite(b).all() or np.any((a < 0) | (a > 1)) or np.any((b < 0) | (b > 1)):
            raise ValueError(f"Probability không hợp lệ: {sid}")
        result[sid] = ((a.astype(np.float64) + b.astype(np.float64)) * 0.5).astype(np.float32)
    return result


def ensemble11_matches(evaluator, ground, predictions, durations, theta):
    found = {}
    for sid in sorted(durations):
        local = evaluator._match_stream([g for g in ground if g["stream_id"] == sid],
                                        [p for p in predictions if p["stream_id"] == sid], theta)
        for pi, gi, tiou in local["pairs"]:
            gt, pred = local["scored"][gi], local["predictions"][pi]
            if gt["gt_id"] in found:
                raise AssertionError("Một GT được match nhiều lần.")
            found[gt["gt_id"]] = {"tiou": float(tiou), "pred_start": pred["t_start"], "pred_end": pred["t_end"]}
    return found


ensemble11_files, ensemble11_hashes, ensemble11_manifests, ensemble11_summaries = {}, {}, {}, {}
for ensemble11_name, ensemble11_dir in ensemble11_dirs.items():
    ensemble11_files[ensemble11_name] = {name: ensemble11_dir / name for name in [
        "manifest.json", "summary.json", "best.pt", "best_val_probabilities.npz", "best_val_predictions.csv", "best_val_report.json"]}
    for ensemble11_path in ensemble11_files[ensemble11_name].values():
        if not ensemble11_path.is_file():
            raise FileNotFoundError(ensemble11_path)
    ensemble11_hashes[ensemble11_name] = {name: ensemble11_hash(path) for name, path in ensemble11_files[ensemble11_name].items()}
    ensemble11_manifests[ensemble11_name] = json.loads((ensemble11_dir / "manifest.json").read_text(encoding="utf-8"))
    ensemble11_summaries[ensemble11_name] = json.loads((ensemble11_dir / "summary.json").read_text(encoding="utf-8"))
    for ensemble11_source, ensemble11_digest in ensemble11_manifests[ensemble11_name]["metadata"]["source_sha256"].items():
        if ensemble11_hash(Path(DATA_ROOT) / ensemble11_source) != ensemble11_digest:
            raise ValueError(f"Dữ liệu/evaluator khác run {ensemble11_name}: {ensemble11_source}")
for ensemble11_field in ["streams", "preprocess", "train_rms", "source_sha256"]:
    audit7_assert_same(ensemble11_manifests["baseline"]["metadata"][ensemble11_field],
                       ensemble11_manifests["dilation_x2"]["metadata"][ensemble11_field], ensemble11_field)
for ensemble11_name, ensemble11_dilations in [("baseline", [1, 2, 4, 8, 16]), ("dilation_x2", [2, 4, 8, 16, 32])]:
    if ensemble11_manifests[ensemble11_name]["metadata"]["model"]["temporal_dilations"] != ensemble11_dilations:
        raise ValueError(f"Sai kiến trúc run {ensemble11_name}.")
ensemble11_spec = importlib.util.spec_from_file_location("ensemble11_official", Path(DATA_ROOT) / "src/abc2027/evaluate.py")
ensemble11_evaluator = importlib.util.module_from_spec(ensemble11_spec)
ensemble11_spec.loader.exec_module(ensemble11_evaluator)
ensemble11_rate = float(ensemble11_evaluator.RATE_HZ)
ensemble11_frames = {r["stream_id"]: int(r["frames"]) for r in ensemble11_manifests["baseline"]["metadata"]["streams"] if r["split"] == "val"}
if not ensemble11_frames or any(not sid.startswith("val_") or n <= 0 for sid, n in ensemble11_frames.items()):
    raise ValueError("Không có validation hợp lệ.")
ensemble11_durations = {sid: n / ensemble11_rate for sid, n in ensemble11_frames.items()}
ensemble11_ground = [dict(g, gt_id=f"gt_{i:04d}") for i, g in enumerate(ensemble11_evaluator.load_ground_truth(
    Path(DATA_ROOT) / "streams_events.csv", ignore_flagged=True)) if g["stream_id"] in ensemble11_durations]
ensemble11_meta = pd.read_csv(Path(DATA_ROOT) / "streams_events.csv")
ensemble11_type = {f"gt_{i:04d}": row["fall_type"] for i, row in ensemble11_meta.iterrows()}
ensemble11_ids = {g["gt_id"] for g in ensemble11_ground if not g["ignore"]}
if not ensemble11_ids:
    raise ValueError("Không có GT evaluable.")
ensemble11_probs = {}
for ensemble11_name in ensemble11_dirs:
    ensemble11_probs[ensemble11_name] = ensemble11_load_probabilities(ensemble11_files[ensemble11_name]["best_val_probabilities.npz"], ensemble11_frames)
    ensemble11_original = ensemble11_evaluator.validate_predictions(ensemble11_files[ensemble11_name]["best_val_predictions.csv"], ensemble11_durations)
    ensemble11_decoded = [p for sid in sorted(ensemble11_frames) for p in decode_probabilities(
        ensemble11_probs[ensemble11_name][sid], sid, ensemble11_rate, ensemble11_summaries[ensemble11_name]["decoder"])]
    if len(ensemble11_original) != len(ensemble11_decoded):
        raise AssertionError("Prediction gốc khác probability decode.")
    for ensemble11_a, ensemble11_b in zip(ensemble11_original, ensemble11_decoded):
        audit7_assert_same({k: ensemble11_a[k] for k in ensemble11_b}, ensemble11_b, "saved_prediction")
    ensemble11_recheck = ensemble11_evaluator.evaluate(ensemble11_ground, ensemble11_original, ensemble11_durations)
    audit7_assert_same(ensemble11_recheck, ensemble11_summaries[ensemble11_name]["report"], "saved_summary")
    audit7_assert_same(ensemble11_recheck, json.loads(ensemble11_files[ensemble11_name]["best_val_report.json"].read_text(encoding="utf-8")), "saved_report")

ENSEMBLE11_DIR = ensemble11_dirs["dilation_x2"] / ("ensemble11_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
ENSEMBLE11_DIR.mkdir(parents=True, exist_ok=False)
ensemble11_plan = {
    "experiment": "one_fixed_probability_average_50_50", "weights": {"baseline": 0.5, "dilation_x2": 0.5},
    "decoder": ENSEMBLE11_DECODER, "input_directories": {k: str(v) for k,v in ensemble11_dirs.items()},
    "input_sha256": ensemble11_hashes, "source_sha256": ensemble11_manifests["baseline"]["metadata"]["source_sha256"],
    "checkpoint_epochs": {k: v["best_epoch"] for k,v in ensemble11_summaries.items()},
    "checkpoint_model_sha256": {k: v["best_model_sha256"] for k,v in ensemble11_summaries.items()},
    "rate_hz": ensemble11_rate, "frames": ensemble11_frames, "ignore_flagged": True,
    "averaging": "Per aligned frame float64 arithmetic mean of saved probabilities, cast float32; not logits, max, union, smoothing or shift.",
    "search": "One predeclared 50/50 blend; fixed D08; no threshold, weight or checkpoint search.",
    "gt_use": "Scoring and diagnostic matching only; no GT-dependent probability or interval selection.",
    "scope": "Development validation previously used for selecting both checkpoints and D08; not independent test.",
    "optimizer_steps": 0, "new_model_inference": False, "baseline_replacement": False,
}
(ENSEMBLE11_DIR / "plan.json").write_text(json.dumps(ensemble11_plan, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
ensemble11_probs["ensemble_50_50"] = ensemble11_average(ensemble11_probs["baseline"], ensemble11_probs["dilation_x2"])
np.savez_compressed(ENSEMBLE11_DIR / "ensemble_val_probabilities.npz", **ensemble11_probs["ensemble_50_50"])
ensemble11_reports, ensemble11_predictions, ensemble11_matchsets = {}, {}, {}
ensemble11_rows, ensemble11_stream_rows, ensemble11_type_rows = [], [], []
for ensemble11_name, ensemble11_p in ensemble11_probs.items():
    ensemble11_events = [p for sid in sorted(ensemble11_p) for p in decode_probabilities(ensemble11_p[sid], sid, ensemble11_rate, ENSEMBLE11_DECODER)]
    ensemble11_csv = ENSEMBLE11_DIR / f"{ensemble11_name}_D08_predictions.csv"
    pd.DataFrame(ensemble11_events, columns=["stream_id", "t_start", "t_end", "score"]).to_csv(ensemble11_csv, index=False)
    ensemble11_validated = ensemble11_evaluator.validate_predictions(ensemble11_csv, ensemble11_durations)
    ensemble11_report = ensemble11_evaluator.evaluate(ensemble11_ground, ensemble11_validated, ensemble11_durations)
    ensemble11_reports[ensemble11_name] = ensemble11_report
    ensemble11_predictions[ensemble11_name] = ensemble11_validated
    ensemble11_rows.append(decoder9_row(ensemble11_name, ensemble11_report))
    (ENSEMBLE11_DIR / f"{ensemble11_name}_D08_report.json").write_text(json.dumps(ensemble11_report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    for ensemble11_sid in sorted(ensemble11_durations):
        ensemble11_local = ensemble11_evaluator.evaluate(ensemble11_ground, ensemble11_validated, {ensemble11_sid: ensemble11_durations[ensemble11_sid]})
        ensemble11_stream_rows.append({"stream_id": ensemble11_sid, **decoder9_row(ensemble11_name, ensemble11_local)})
    for ensemble11_theta in [0.3, 0.5]:
        ensemble11_matches_now = ensemble11_matches(ensemble11_evaluator, ensemble11_ground, ensemble11_validated, ensemble11_durations, ensemble11_theta)
        if len(ensemble11_matches_now) != ensemble11_report["by_theta"][f"{ensemble11_theta:.1f}"]["tp"]:
            raise AssertionError("GT matched không khớp TP evaluator.")
        ensemble11_matchsets[(ensemble11_name, ensemble11_theta)] = ensemble11_matches_now
        for ensemble11_fall in sorted({ensemble11_type[gid] for gid in ensemble11_ids}):
            ensemble11_group = {gid for gid in ensemble11_ids if ensemble11_type[gid] == ensemble11_fall}
            ensemble11_tp = len(ensemble11_group & set(ensemble11_matches_now))
            ensemble11_type_rows.append({"candidate": ensemble11_name, "tiou": ensemble11_theta, "fall_type": ensemble11_fall,
                                         "evaluable": len(ensemble11_group), "tp": ensemble11_tp, "fn": len(ensemble11_group)-ensemble11_tp,
                                         "recall": ensemble11_tp / len(ensemble11_group)})

ensemble11_overlap_rows, ensemble11_transition_rows, ensemble11_event_rows = [], [], []
for ensemble11_theta in [0.3, 0.5]:
    ensemble11_b = set(ensemble11_matchsets[("baseline", ensemble11_theta)])
    ensemble11_w = set(ensemble11_matchsets[("dilation_x2", ensemble11_theta)])
    ensemble11_e = set(ensemble11_matchsets[("ensemble_50_50", ensemble11_theta)])
    for ensemble11_label, ensemble11_set in [
        ("both_single_models", ensemble11_b & ensemble11_w), ("baseline_only", ensemble11_b - ensemble11_w),
        ("dilation_x2_only", ensemble11_w - ensemble11_b), ("neither_single_model", ensemble11_ids - (ensemble11_b | ensemble11_w)),
    ]:
        ensemble11_overlap_rows.append({"tiou": ensemble11_theta, "group": ensemble11_label, "events": len(ensemble11_set)})
    for ensemble11_label, ensemble11_set in [
        ("kept_TP", ensemble11_b & ensemble11_e), ("gained_TP", ensemble11_e - ensemble11_b),
        ("lost_TP", ensemble11_b - ensemble11_e), ("still_FN", ensemble11_ids - (ensemble11_b | ensemble11_e)),
    ]:
        ensemble11_transition_rows.append({"tiou": ensemble11_theta, "transition": ensemble11_label, "events": len(ensemble11_set)})
        for ensemble11_gt in ensemble11_ground:
            if ensemble11_gt["gt_id"] not in ensemble11_set:
                continue
            ensemble11_gid = ensemble11_gt["gt_id"]
            ensemble11_item = {"tiou": ensemble11_theta, "gt_id": ensemble11_gid, "stream_id": ensemble11_gt["stream_id"],
                               "fall_type": ensemble11_type[ensemble11_gid], "t_start": ensemble11_gt["t_start"], "t_end": ensemble11_gt["t_end"],
                               "transition": ensemble11_label}
            for ensemble11_model in ensemble11_probs:
                ensemble11_match = ensemble11_matchsets[(ensemble11_model, ensemble11_theta)].get(ensemble11_gid)
                ensemble11_item[f"{ensemble11_model}_matched"] = ensemble11_match is not None
                ensemble11_item[f"{ensemble11_model}_matched_tiou"] = ensemble11_match["tiou"] if ensemble11_match else np.nan
            ensemble11_event_rows.append(ensemble11_item)
ensemble11_metrics = pd.DataFrame(ensemble11_rows)
ensemble11_metrics["delta_vs_baseline_pp"] = 100 * (ensemble11_metrics["mean_event_f1"] - ensemble11_reports["baseline"]["ranking_score"]["f1_mean"])
ensemble11_streams = pd.DataFrame(ensemble11_stream_rows)
ensemble11_types = pd.DataFrame(ensemble11_type_rows)
ensemble11_overlap = pd.DataFrame(ensemble11_overlap_rows)
ensemble11_transitions = pd.DataFrame(ensemble11_transition_rows)
ensemble11_events_table = pd.DataFrame(ensemble11_event_rows)
for ensemble11_theta in [0.3, 0.5]:
    assert ensemble11_overlap.loc[ensemble11_overlap["tiou"].eq(ensemble11_theta), "events"].sum() == len(ensemble11_ids)
    assert ensemble11_transitions.loc[ensemble11_transitions["tiou"].eq(ensemble11_theta), "events"].sum() == len(ensemble11_ids)
for ensemble11_filename, ensemble11_table in [
    ("metrics", ensemble11_metrics), ("streams", ensemble11_streams), ("type_recall", ensemble11_types),
    ("single_model_overlap", ensemble11_overlap), ("ensemble_transitions", ensemble11_transitions), ("event_matches", ensemble11_events_table),
]:
    ensemble11_table.to_csv(ENSEMBLE11_DIR / f"{ensemble11_filename}.csv", index=False)
for ensemble11_name in ensemble11_dirs:
    if any(ensemble11_hash(path) != ensemble11_hashes[ensemble11_name][name] for name, path in ensemble11_files[ensemble11_name].items()):
        raise AssertionError("Artifact đầu vào đã thay đổi.")
ensemble11_decision = {
    "ensemble_better_than_baseline_official_order": decoder9_rank(ensemble11_reports["ensemble_50_50"]) > decoder9_rank(ensemble11_reports["baseline"]),
    "ensemble_better_than_both_singles_official_order": all(decoder9_rank(ensemble11_reports["ensemble_50_50"]) > decoder9_rank(ensemble11_reports[k]) for k in ensemble11_dirs),
    "delta_mean_f1_pp": float(ensemble11_metrics.loc[ensemble11_metrics["candidate"].eq("ensemble_50_50"), "delta_vs_baseline_pp"].iloc[0]),
    "status": "development_comparison_only_not_deployed", "input_artifacts_unchanged": True,
    "warning": "Matched-GT union is a diagnostic set, not a detector, score or guaranteed ensemble upper bound. Averaging can gain or lose matches and changes calibration/boundaries.",
}
(ENSEMBLE11_DIR / "comparison_summary.json").write_text(json.dumps(ensemble11_decision, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
print("=== ENSEMBLE 50/50 — D08 CỐ ĐỊNH ===")
print("Checkpoint epochs:", ensemble11_plan["checkpoint_epochs"], "| đối chiếu artifacts: PASS")
display(ensemble11_metrics.round(5))
print("\n=== CÁC GT HAI MÔ HÌNH MATCH ĐƯỢC — KHÔNG PHẢI ĐIỂM ENSEMBLE ===")
display(ensemble11_overlap.pivot(index="group", columns="tiou", values="events"))
print("\n=== BASELINE → ENSEMBLE: GIỮ / THÊM / MẤT MATCH ===")
display(ensemble11_transitions.pivot(index="transition", columns="tiou", values="events"))
print("\n=== RECALL THEO LOẠI TÉ ===")
display(ensemble11_types.round(4))
print("\n=== THEO STREAM ===")
display(ensemble11_streams[["candidate", "stream_id", "mean_event_f1", "tp", "fp", "fn", "false_alarms_per_hour"]].round(4))
print("\n=== GT ĐỔI TRẠNG THÁI GIỮA BASELINE VÀ ENSEMBLE ===")
display(ensemble11_events_table.loc[ensemble11_events_table["transition"].isin(["gained_TP", "lost_TP"])].round(4))
ensemble11_fig, ensemble11_axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
for ensemble11_name in ensemble11_probs:
    ensemble11_axes[0].plot([0.1, 0.3, 0.5, 0.7], [ensemble11_reports[ensemble11_name]["by_theta"][str(t)]["f1"] for t in [0.1, 0.3, 0.5, 0.7]], "o-", label=ensemble11_name)
ensemble11_axes[0].set(xlabel="tIoU", ylabel="Event F1", ylim=(0, 1), title="Same fixed D08 / development validation")
ensemble11_axes[0].legend(fontsize=9)
ensemble11_categories = ["kept_TP", "gained_TP", "lost_TP", "still_FN"]
ensemble11_x = np.arange(len(ensemble11_categories))
for ensemble11_i, ensemble11_theta in enumerate([0.3, 0.5]):
    ensemble11_counts = ensemble11_transitions.loc[ensemble11_transitions["tiou"].eq(ensemble11_theta)].set_index("transition").loc[ensemble11_categories, "events"]
    ensemble11_bars = ensemble11_axes[1].bar(ensemble11_x + (ensemble11_i - 0.5)*0.36, ensemble11_counts, width=0.36, label=f"tIoU {ensemble11_theta}")
    ensemble11_axes[1].bar_label(ensemble11_bars, padding=2)
ensemble11_axes[1].set(xticks=ensemble11_x, xticklabels=ensemble11_categories, ylabel="GT events", title="Baseline to ensemble: event transitions")
ensemble11_axes[1].margins(y=0.15)
ensemble11_axes[1].legend()
for ensemble11_ax in ensemble11_axes:
    ensemble11_ax.grid(axis="y", alpha=0.2)
ensemble11_fig.savefig(ENSEMBLE11_DIR / "ensemble_comparison.png", dpi=170)
plt.show()
plt.close(ensemble11_fig)
