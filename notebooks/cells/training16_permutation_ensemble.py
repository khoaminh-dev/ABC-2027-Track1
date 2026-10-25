from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

import math
import torch

DATA_ROOT = Path(globals().get("DATA_ROOT", "/content/drive/MyDrive/ABC2027/data_abc"))
if not DATA_ROOT.is_dir():
    from google.colab import drive
    drive.mount("/content/drive")
if not DATA_ROOT.is_dir():
    raise FileNotFoundError(DATA_ROOT)
ensemble16_base = globals().get("ENSEMBLE16_BASELINE_DIR", globals().get(
    "RESTORED_BASELINE_DIR",
    "/content/drive/MyDrive/ABC2027/training_reports/20261021T102934_656346Z/baseline_20261021T121809_411669Z"))
ensemble16_wide = globals().get("ENSEMBLE16_PERMUTATION_DIR", globals().get(
    "PERM15_DIR",
    "/content/drive/MyDrive/ABC2027/training_reports/20261022T122027_592395Z/radar_permutation15_20261022T122429_492667Z"))
ensemble16_dirs = {"baseline": Path(ensemble16_base), "radar_permutation": Path(ensemble16_wide)}
if ensemble16_dirs["baseline"].resolve() == ensemble16_dirs["radar_permutation"].resolve():
    raise ValueError("Cần hai thư mục checkpoint khác nhau.")
ENSEMBLE16_DECODER = {
    "high_threshold": 0.35, "low_threshold": 0.20, "merge_gap_s": 0.20,
    "min_duration_s": 0.60, "score": "mean_probability_over_final_interval",
}



def ensemble16_assert_same(actual, expected, label):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise AssertionError(f"{label}: keys khác nhau")
        for key in expected:
            ensemble16_assert_same(actual[key], expected[key], f"{label}.{key}")
    elif isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            raise AssertionError(f"{label}: độ dài khác nhau")
        for i, (a, b) in enumerate(zip(actual, expected)):
            ensemble16_assert_same(a, b, f"{label}[{i}]")
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8, err_msg=label)
    elif actual != expected:
        raise AssertionError(f"{label}: giá trị khác nhau")


def ensemble16_rank(report):
    score = report["ranking_score"]
    return (score["f1_mean"],
            -float(score["start_error_median_abs"] if score["start_error_median_abs"] is not None else math.inf),
            -float(score["false_alarms_per_hour"] if score["false_alarms_per_hour"] is not None else math.inf))


def ensemble16_row(name, report):
    main = report["by_theta"]["0.3"]
    return {"candidate": name, "mean_event_f1": report["ranking_score"]["f1_mean"],
            **{f"f1@{t}": report["by_theta"][t]["f1"] for t in ["0.1", "0.3", "0.5", "0.7"]},
            **{key: main[key] for key in [
                "tp", "fp", "fn", "precision", "recall", "false_alarms_per_hour",
                "start_error_median_abs", "end_error_mean_abs", "n_ignored_predictions"]}}


def ensemble16_decode(probability, stream_id, rate_hz, config):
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


def ensemble16_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensemble16_load_probabilities(path, frames):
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


def ensemble16_average(first, second):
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


def ensemble16_matches(evaluator, ground, predictions, durations, theta):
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


ensemble16_files, ensemble16_hashes, ensemble16_manifests, ensemble16_summaries = {}, {}, {}, {}
for ensemble16_name, ensemble16_dir in ensemble16_dirs.items():
    ensemble16_files[ensemble16_name] = {name: ensemble16_dir / name for name in [
        "manifest.json", "summary.json", "best.pt", "best_val_probabilities.npz", "best_val_predictions.csv", "best_val_report.json"]}
    for ensemble16_path in ensemble16_files[ensemble16_name].values():
        if not ensemble16_path.is_file():
            raise FileNotFoundError(ensemble16_path)
    ensemble16_hashes[ensemble16_name] = {name: ensemble16_hash(path) for name, path in ensemble16_files[ensemble16_name].items()}
    ensemble16_manifests[ensemble16_name] = json.loads((ensemble16_dir / "manifest.json").read_text(encoding="utf-8"))
    ensemble16_summaries[ensemble16_name] = json.loads((ensemble16_dir / "summary.json").read_text(encoding="utf-8"))
    for ensemble16_source, ensemble16_digest in ensemble16_manifests[ensemble16_name]["metadata"]["source_sha256"].items():
        if ensemble16_hash(Path(DATA_ROOT) / ensemble16_source) != ensemble16_digest:
            raise ValueError(f"Dữ liệu/evaluator khác run {ensemble16_name}: {ensemble16_source}")
for ensemble16_field in ["model", "streams", "preprocess", "train_rms", "source_sha256"]:
    ensemble16_assert_same(ensemble16_manifests["baseline"]["metadata"][ensemble16_field],
                       ensemble16_manifests["radar_permutation"]["metadata"][ensemble16_field], ensemble16_field)
if ensemble16_summaries["baseline"]["best_epoch"] != 12:
    raise ValueError("Cần baseline tham chiếu epoch 12.")
if ensemble16_manifests["radar_permutation"]["metadata"].get("augmentation", {}).get("name") != "uniform_radar_axis_permutation_v1":
    raise ValueError("Run thứ hai không phải radar permutation đã thiết kế.")
for name, manifest in ensemble16_manifests.items():
    encoded = json.dumps(manifest["metadata"], sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if hashlib.sha256(encoded).hexdigest() != manifest["signature"]:
        raise ValueError(f"Manifest signature không khớp: {name}")
ensemble16_spec = importlib.util.spec_from_file_location("ensemble16_official", Path(DATA_ROOT) / "src/abc2027/evaluate.py")
ensemble16_evaluator = importlib.util.module_from_spec(ensemble16_spec)
ensemble16_spec.loader.exec_module(ensemble16_evaluator)
ensemble16_rate = float(ensemble16_evaluator.RATE_HZ)
ensemble16_frames = {r["stream_id"]: int(r["frames"]) for r in ensemble16_manifests["baseline"]["metadata"]["streams"] if r["split"] == "val"}
if not ensemble16_frames or any(not sid.startswith("val_") or n <= 0 for sid, n in ensemble16_frames.items()):
    raise ValueError("Không có validation hợp lệ.")
ensemble16_durations = {sid: n / ensemble16_rate for sid, n in ensemble16_frames.items()}
ensemble16_all_ground = ensemble16_evaluator.load_ground_truth(
    Path(DATA_ROOT) / "streams_events.csv", ignore_flagged=True)
ensemble16_meta = pd.read_csv(Path(DATA_ROOT) / "streams_events.csv")
if len(ensemble16_all_ground) != len(ensemble16_meta):
    raise ValueError("Số dòng metadata khác evaluator.")
ensemble16_ground, ensemble16_type = [], {}
for i, (g, row) in enumerate(zip(ensemble16_all_ground, ensemble16_meta.to_dict("records"))):
    if g["stream_id"] != row["stream_id"] or not np.allclose(
        [g["t_start"], g["t_end"]], [row["t_start"], row["t_end"]], rtol=0, atol=1e-9
    ):
        raise ValueError("Thứ tự metadata GT không khớp evaluator.")
    if g["stream_id"] in ensemble16_durations:
        gid = f"gt_{i:04d}"
        ensemble16_ground.append(dict(g, gt_id=gid))
        ensemble16_type[gid] = row["fall_type"]
ensemble16_ids = {g["gt_id"] for g in ensemble16_ground if not g["ignore"]}
if not ensemble16_ids:
    raise ValueError("Không có GT evaluable.")
ensemble16_probs = {}
for ensemble16_name in ensemble16_dirs:
    ensemble16_probs[ensemble16_name] = ensemble16_load_probabilities(ensemble16_files[ensemble16_name]["best_val_probabilities.npz"], ensemble16_frames)
    checkpoint = torch.load(ensemble16_files[ensemble16_name]["best.pt"], map_location="cpu", weights_only=True)
    expected_kind = "abc2027_baseline_best_v1" if ensemble16_name == "baseline" else "abc2027_radar_permutation_best_v1"
    summary = ensemble16_summaries[ensemble16_name]
    manifest = ensemble16_manifests[ensemble16_name]
    if checkpoint.get("kind") != expected_kind or checkpoint["epoch"] != summary["best_epoch"]:
        raise ValueError(f"Sai checkpoint/epoch: {ensemble16_name}")
    if checkpoint["signature"] != manifest["signature"]:
        raise ValueError(f"Checkpoint signature khác manifest: {ensemble16_name}")
    ensemble16_assert_same(checkpoint["decoder"], summary["decoder"], "checkpoint_decoder")
    ensemble16_assert_same(checkpoint["report"], summary["report"], "checkpoint_report")
    digest = hashlib.sha256()
    for key, tensor in checkpoint["model_state"].items():
        digest.update(key.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    if digest.hexdigest() != checkpoint["model_sha256"] or digest.hexdigest() != summary["best_model_sha256"]:
        raise ValueError(f"Fingerprint weights không khớp: {ensemble16_name}")
    if set(checkpoint["probabilities"]) != set(ensemble16_frames):
        raise ValueError("Checkpoint thiếu probability stream.")
    for sid in ensemble16_frames:
        np.testing.assert_array_equal(
            ensemble16_probs[ensemble16_name][sid], checkpoint["probabilities"][sid].cpu().numpy(),
            err_msg=f"NPZ khác checkpoint: {ensemble16_name}/{sid}")
    del checkpoint
    ensemble16_original = ensemble16_evaluator.validate_predictions(ensemble16_files[ensemble16_name]["best_val_predictions.csv"], ensemble16_durations)
    ensemble16_decoded = [p for sid in sorted(ensemble16_frames) for p in ensemble16_decode(
        ensemble16_probs[ensemble16_name][sid], sid, ensemble16_rate, ensemble16_summaries[ensemble16_name]["decoder"])]
    if len(ensemble16_original) != len(ensemble16_decoded):
        raise AssertionError("Prediction gốc khác probability decode.")
    for ensemble16_a, ensemble16_b in zip(ensemble16_original, ensemble16_decoded):
        ensemble16_assert_same({k: ensemble16_a[k] for k in ensemble16_b}, ensemble16_b, "saved_prediction")
    ensemble16_recheck = ensemble16_evaluator.evaluate(ensemble16_ground, ensemble16_original, ensemble16_durations)
    ensemble16_assert_same(ensemble16_recheck, ensemble16_summaries[ensemble16_name]["report"], "saved_summary")
    ensemble16_assert_same(ensemble16_recheck, json.loads(ensemble16_files[ensemble16_name]["best_val_report.json"].read_text(encoding="utf-8")), "saved_report")

ENSEMBLE16_DIR = ensemble16_dirs["radar_permutation"] / ("ensemble16_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
ENSEMBLE16_DIR.mkdir(parents=True, exist_ok=False)
ensemble16_plan = {
    "experiment": "baseline_permutation_one_fixed_probability_average_50_50", "weights": {"baseline": 0.5, "radar_permutation": 0.5},
    "decoder": ENSEMBLE16_DECODER, "input_directories": {k: str(v) for k,v in ensemble16_dirs.items()},
    "input_sha256": ensemble16_hashes, "source_sha256": ensemble16_manifests["baseline"]["metadata"]["source_sha256"],
    "checkpoint_epochs": {k: v["best_epoch"] for k,v in ensemble16_summaries.items()},
    "checkpoint_model_sha256": {k: v["best_model_sha256"] for k,v in ensemble16_summaries.items()},
    "rate_hz": ensemble16_rate, "frames": ensemble16_frames, "ignore_flagged": True,
    "averaging": "Per aligned frame float64 arithmetic mean of saved probabilities, cast float32; not logits, max, union, smoothing or shift.",
    "search": "One predeclared 50/50 blend; fixed D08; no threshold, weight or checkpoint search.",
    "gt_use": "Scoring and diagnostic matching only; no GT-dependent probability or interval selection.",
    "scope": "Development validation previously used for selecting both checkpoints and D08; not independent test.",
    "optimizer_steps": 0, "new_model_inference": False, "baseline_replacement": False,
}
(ENSEMBLE16_DIR / "plan.json").write_text(json.dumps(ensemble16_plan, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
ensemble16_probs["ensemble_50_50"] = ensemble16_average(ensemble16_probs["baseline"], ensemble16_probs["radar_permutation"])
np.savez_compressed(ENSEMBLE16_DIR / "ensemble_val_probabilities.npz", **ensemble16_probs["ensemble_50_50"])
ensemble16_reports, ensemble16_predictions, ensemble16_matchsets = {}, {}, {}
ensemble16_rows, ensemble16_stream_rows, ensemble16_type_rows = [], [], []
for ensemble16_name, ensemble16_p in ensemble16_probs.items():
    ensemble16_events = [p for sid in sorted(ensemble16_p) for p in ensemble16_decode(ensemble16_p[sid], sid, ensemble16_rate, ENSEMBLE16_DECODER)]
    ensemble16_csv = ENSEMBLE16_DIR / f"{ensemble16_name}_D08_predictions.csv"
    pd.DataFrame(ensemble16_events, columns=["stream_id", "t_start", "t_end", "score"]).to_csv(ensemble16_csv, index=False)
    ensemble16_validated = ensemble16_evaluator.validate_predictions(ensemble16_csv, ensemble16_durations)
    ensemble16_report = ensemble16_evaluator.evaluate(ensemble16_ground, ensemble16_validated, ensemble16_durations)
    ensemble16_reports[ensemble16_name] = ensemble16_report
    ensemble16_predictions[ensemble16_name] = ensemble16_validated
    ensemble16_rows.append(ensemble16_row(ensemble16_name, ensemble16_report))
    (ENSEMBLE16_DIR / f"{ensemble16_name}_D08_report.json").write_text(json.dumps(ensemble16_report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    for ensemble16_sid in sorted(ensemble16_durations):
        ensemble16_local = ensemble16_evaluator.evaluate(ensemble16_ground, ensemble16_validated, {ensemble16_sid: ensemble16_durations[ensemble16_sid]})
        ensemble16_stream_rows.append({"stream_id": ensemble16_sid, **ensemble16_row(ensemble16_name, ensemble16_local)})
    for ensemble16_theta in [0.3, 0.5]:
        ensemble16_matches_now = ensemble16_matches(ensemble16_evaluator, ensemble16_ground, ensemble16_validated, ensemble16_durations, ensemble16_theta)
        if len(ensemble16_matches_now) != ensemble16_report["by_theta"][f"{ensemble16_theta:.1f}"]["tp"]:
            raise AssertionError("GT matched không khớp TP evaluator.")
        ensemble16_matchsets[(ensemble16_name, ensemble16_theta)] = ensemble16_matches_now
        for ensemble16_fall in sorted({ensemble16_type[gid] for gid in ensemble16_ids}):
            ensemble16_group = {gid for gid in ensemble16_ids if ensemble16_type[gid] == ensemble16_fall}
            ensemble16_tp = len(ensemble16_group & set(ensemble16_matches_now))
            ensemble16_type_rows.append({"candidate": ensemble16_name, "tiou": ensemble16_theta, "fall_type": ensemble16_fall,
                                         "evaluable": len(ensemble16_group), "tp": ensemble16_tp, "fn": len(ensemble16_group)-ensemble16_tp,
                                         "recall": ensemble16_tp / len(ensemble16_group)})

ensemble16_overlap_rows, ensemble16_transition_rows, ensemble16_event_rows = [], [], []
for ensemble16_theta in [0.3, 0.5]:
    ensemble16_b = set(ensemble16_matchsets[("baseline", ensemble16_theta)])
    ensemble16_w = set(ensemble16_matchsets[("radar_permutation", ensemble16_theta)])
    ensemble16_e = set(ensemble16_matchsets[("ensemble_50_50", ensemble16_theta)])
    for ensemble16_label, ensemble16_set in [
        ("both_single_models", ensemble16_b & ensemble16_w), ("baseline_only", ensemble16_b - ensemble16_w),
        ("radar_permutation_only", ensemble16_w - ensemble16_b), ("neither_single_model", ensemble16_ids - (ensemble16_b | ensemble16_w)),
    ]:
        ensemble16_overlap_rows.append({"tiou": ensemble16_theta, "group": ensemble16_label, "events": len(ensemble16_set)})
    for ensemble16_label, ensemble16_set in [
        ("kept_TP", ensemble16_b & ensemble16_e), ("gained_TP", ensemble16_e - ensemble16_b),
        ("lost_TP", ensemble16_b - ensemble16_e), ("still_FN", ensemble16_ids - (ensemble16_b | ensemble16_e)),
    ]:
        ensemble16_transition_rows.append({"tiou": ensemble16_theta, "transition": ensemble16_label, "events": len(ensemble16_set)})
        for ensemble16_gt in ensemble16_ground:
            if ensemble16_gt["gt_id"] not in ensemble16_set:
                continue
            ensemble16_gid = ensemble16_gt["gt_id"]
            ensemble16_item = {"tiou": ensemble16_theta, "gt_id": ensemble16_gid, "stream_id": ensemble16_gt["stream_id"],
                               "fall_type": ensemble16_type[ensemble16_gid], "t_start": ensemble16_gt["t_start"], "t_end": ensemble16_gt["t_end"],
                               "transition": ensemble16_label}
            for ensemble16_model in ensemble16_probs:
                ensemble16_match = ensemble16_matchsets[(ensemble16_model, ensemble16_theta)].get(ensemble16_gid)
                ensemble16_item[f"{ensemble16_model}_matched"] = ensemble16_match is not None
                ensemble16_item[f"{ensemble16_model}_matched_tiou"] = ensemble16_match["tiou"] if ensemble16_match else np.nan
            ensemble16_event_rows.append(ensemble16_item)
ensemble16_metrics = pd.DataFrame(ensemble16_rows)
ensemble16_metrics["delta_vs_baseline_pp"] = 100 * (ensemble16_metrics["mean_event_f1"] - ensemble16_reports["baseline"]["ranking_score"]["f1_mean"])
ensemble16_streams = pd.DataFrame(ensemble16_stream_rows)
ensemble16_types = pd.DataFrame(ensemble16_type_rows)
ensemble16_overlap = pd.DataFrame(ensemble16_overlap_rows)
ensemble16_transitions = pd.DataFrame(ensemble16_transition_rows)
ensemble16_events_table = pd.DataFrame(ensemble16_event_rows)
for ensemble16_theta in [0.3, 0.5]:
    assert ensemble16_overlap.loc[ensemble16_overlap["tiou"].eq(ensemble16_theta), "events"].sum() == len(ensemble16_ids)
    assert ensemble16_transitions.loc[ensemble16_transitions["tiou"].eq(ensemble16_theta), "events"].sum() == len(ensemble16_ids)
for ensemble16_filename, ensemble16_table in [
    ("metrics", ensemble16_metrics), ("streams", ensemble16_streams), ("type_recall", ensemble16_types),
    ("single_model_overlap", ensemble16_overlap), ("ensemble_transitions", ensemble16_transitions), ("event_matches", ensemble16_events_table),
]:
    ensemble16_table.to_csv(ENSEMBLE16_DIR / f"{ensemble16_filename}.csv", index=False)
for ensemble16_name in ensemble16_dirs:
    if any(ensemble16_hash(path) != ensemble16_hashes[ensemble16_name][name] for name, path in ensemble16_files[ensemble16_name].items()):
        raise AssertionError("Artifact đầu vào đã thay đổi.")
ensemble16_decision = {
    "ensemble_better_than_baseline_official_order": ensemble16_rank(ensemble16_reports["ensemble_50_50"]) > ensemble16_rank(ensemble16_reports["baseline"]),
    "ensemble_better_than_both_singles_official_order": all(ensemble16_rank(ensemble16_reports["ensemble_50_50"]) > ensemble16_rank(ensemble16_reports[k]) for k in ensemble16_dirs),
    "delta_mean_f1_pp": float(ensemble16_metrics.loc[ensemble16_metrics["candidate"].eq("ensemble_50_50"), "delta_vs_baseline_pp"].iloc[0]),
    "status": "development_comparison_only_not_deployed", "input_artifacts_unchanged": True,
    "warning": "Matched-GT union is a diagnostic set, not a detector, score or guaranteed ensemble upper bound. Averaging can gain or lose matches and changes calibration/boundaries.",
}
(ENSEMBLE16_DIR / "comparison_summary.json").write_text(json.dumps(ensemble16_decision, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
print("=== BASELINE + RADAR PERMUTATION 50/50 — D08 CỐ ĐỊNH ===")
print("Checkpoint epochs:", ensemble16_plan["checkpoint_epochs"], "| đối chiếu artifacts: PASS | optimizer steps: 0")
display(ensemble16_metrics.round(5))
print("\n=== CÁC GT HAI MÔ HÌNH MATCH ĐƯỢC — KHÔNG PHẢI ĐIỂM ENSEMBLE ===")
display(ensemble16_overlap.pivot(index="group", columns="tiou", values="events"))
print("\n=== BASELINE → ENSEMBLE: GIỮ / THÊM / MẤT MATCH ===")
display(ensemble16_transitions.pivot(index="transition", columns="tiou", values="events"))
print("\n=== RECALL THEO LOẠI TÉ ===")
display(ensemble16_types.round(4))
print("\n=== THEO STREAM ===")
display(ensemble16_streams[["candidate", "stream_id", "mean_event_f1", "tp", "fp", "fn", "false_alarms_per_hour"]].round(4))
print("\n=== GT ĐỔI TRẠNG THÁI GIỮA BASELINE VÀ ENSEMBLE ===")
display(ensemble16_events_table.loc[ensemble16_events_table["transition"].isin(["gained_TP", "lost_TP"])].round(4))
ensemble16_fig, ensemble16_axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
for ensemble16_name in ensemble16_probs:
    ensemble16_axes[0].plot([0.1, 0.3, 0.5, 0.7], [ensemble16_reports[ensemble16_name]["by_theta"][str(t)]["f1"] for t in [0.1, 0.3, 0.5, 0.7]], "o-", label=ensemble16_name)
ensemble16_axes[0].set(xlabel="tIoU", ylabel="Event F1", ylim=(0, 1), title="Same fixed D08 / development validation")
ensemble16_axes[0].legend(fontsize=9)
ensemble16_categories = ["kept_TP", "gained_TP", "lost_TP", "still_FN"]
ensemble16_x = np.arange(len(ensemble16_categories))
for ensemble16_i, ensemble16_theta in enumerate([0.3, 0.5]):
    ensemble16_counts = ensemble16_transitions.loc[ensemble16_transitions["tiou"].eq(ensemble16_theta)].set_index("transition").loc[ensemble16_categories, "events"]
    ensemble16_bars = ensemble16_axes[1].bar(ensemble16_x + (ensemble16_i - 0.5)*0.36, ensemble16_counts, width=0.36, label=f"tIoU {ensemble16_theta}")
    ensemble16_axes[1].bar_label(ensemble16_bars, padding=2)
ensemble16_axes[1].set(xticks=ensemble16_x, xticklabels=ensemble16_categories, ylabel="GT events", title="Baseline to ensemble: event transitions")
ensemble16_axes[1].margins(y=0.15)
ensemble16_axes[1].legend()
for ensemble16_ax in ensemble16_axes:
    ensemble16_ax.grid(axis="y", alpha=0.2)
ensemble16_fig.savefig(ENSEMBLE16_DIR / "ensemble_comparison.png", dpi=170)
plt.show()
plt.close(ensemble16_fig)
