from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import platform

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from google.colab import drive
from scipy.signal import lfilter

if not Path("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")

PROJECT_DIR = Path("/content/drive/MyDrive/ABC2027")
DATA_ROOT = PROJECT_DIR / "data_abc"
TRAINING_NOTEBOOK = "notebooks/baselines/04_latest_083204_train.ipynb"
RATE_HZ = 50
RADAR_SERIALS = [29171, 29444, 30722]
REQUIRED_DATA = ["streams_events.csv", "streams_composition.csv"]
missing = [name for name in REQUIRED_DATA if not (DATA_ROOT / name).is_file()]
if missing:
    raise FileNotFoundError(f"Thiếu dữ liệu: {missing}")


def a83_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def a83_json(value, path):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def a83_bounds(start, end, n):
    left = max(0, min(n, math.ceil(float(start) * RATE_HZ - 1e-7)))
    right = max(0, min(n, math.ceil(float(end) * RATE_HZ - 1e-7)))
    return left, right


def a83_iou(a, b):
    intersection = max(0.0, min(float(a["t_end"]), float(b["t_end"])) - max(float(a["t_start"]), float(b["t_start"])))
    union = max(float(a["t_end"]), float(b["t_end"])) - min(float(a["t_start"]), float(b["t_start"]))
    return intersection / union if union > 0 else 0.0


def a83_overlap(a, b):
    return min(float(a["t_end"]), float(b["t_end"])) > max(float(a["t_start"]), float(b["t_start"]))


def a83_find_completed_run():
    candidates = []
    for completion_path in sorted((PROJECT_DIR / "training_studies").glob("latest_event_rescue_*/completion.json")):
        try:
            completion = json.loads(completion_path.read_text(encoding="utf-8"))
            run_dir = completion_path.parent
            bundle = run_dir / "selected_pipeline"
            pipeline_path = bundle / "pipeline.json"
            if completion.get("status") != "COMPLETE" or not pipeline_path.is_file():
                continue
            pipeline = json.loads(pipeline_path.read_text(encoding="utf-8"))
            if pipeline.get("candidate") != "latest_blend_rescue_dual_moderate":
                continue
            members = pipeline.get("members", [])
            if len(members) != 6 or sum(m.get("family") == "old" for m in members) != 4 or sum(m.get("family") == "context" for m in members) != 2:
                continue
            score = float(completion["actual_development_mean_event_f1"])
            candidates.append((score, completion_path.stat().st_mtime_ns, run_dir, bundle, completion, pipeline))
        except (KeyError, ValueError, OSError, json.JSONDecodeError):
            continue
    if not candidates:
        raise FileNotFoundError(
            "Không tìm thấy run COMPLETE của notebooks/baselines/04_latest_083204_train.ipynb. "
            "Hãy Run all notebook baseline tốt nhất trước hoặc chép selected_pipeline lên Drive."
        )
    # Đây là chọn artifact đã hoàn tất để audit, không phải sweep/tune mô hình mới.
    return max(candidates, key=lambda row: (row[0], row[1]))


BEST_SCORE, _, SOURCE_RUN, BUNDLE, COMPLETION, PIPELINE = a83_find_completed_run()
required_bundle = [
    "pipeline.json", "evaluate.py", "validation_family_probabilities.npz",
    "validation_predictions.csv", "artifact_manifest.json",
]
missing_bundle = [name for name in required_bundle if not (BUNDLE / name).is_file()]
if missing_bundle:
    raise FileNotFoundError(f"Bundle baseline tốt nhất thiếu: {missing_bundle}")

manifest = json.loads((BUNDLE / "artifact_manifest.json").read_text(encoding="utf-8"))
for name, digest in manifest.get("sha256", {}).items():
    path = (BUNDLE / name).resolve()
    if not path.is_relative_to(BUNDLE.resolve()) or not path.is_file() or a83_sha(path) != digest:
        raise IOError(f"Artifact baseline thay đổi hoặc thiếu: {name}")

spec = importlib.util.spec_from_file_location("a83_evaluator", BUNDLE / "evaluate.py")
official_evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official_evaluator)

stream_rows = []
for split in ["train", "val"]:
    for path in sorted((DATA_ROOT / "streams" / split).glob("stream_*.h5")):
        sid = f"{split}_{int(path.stem.split('_')[-1]):02d}"
        with h5py.File(path, "r") as handle:
            shape = tuple(handle["cir"].shape)
            serials = np.asarray(handle["radar_serials"]).reshape(-1).tolist()
            if len(shape) != 3 or shape[0] != 3 or shape[2] != 368 or serials != RADAR_SERIALS:
                raise ValueError(f"Schema H5 không hợp lệ: {sid}, {shape}, {serials}")
            stream_rows.append({"split": split, "stream_id": sid, "frames": int(shape[1]), "duration_s": shape[1] / RATE_HZ})
STREAMS = pd.DataFrame(stream_rows)
VAL_DURATIONS = dict(STREAMS.loc[STREAMS.split.eq("val"), ["stream_id", "duration_s"]].to_numpy())
VAL_FRAMES = dict(STREAMS.loc[STREAMS.split.eq("val"), ["stream_id", "frames"]].to_numpy())
VAL_GT = [
    item for item in official_evaluator.load_ground_truth(DATA_ROOT / "streams_events.csv", ignore_flagged=True)
    if item["stream_id"] in VAL_DURATIONS
]
EVENTS_RAW = pd.read_csv(DATA_ROOT / "streams_events.csv")
COMPOSITION = pd.read_csv(DATA_ROOT / "streams_composition.csv")


def a83_event_id(row, fallback):
    for key in ["event_id", "gt_id", "id"]:
        value = row.get(key)
        if value is not None and not pd.isna(value):
            return str(value)
    return f"event_{fallback:04d}"


EVENT_METADATA = {}
for index, row in EVENTS_RAW.iterrows():
    key = (str(row.stream_id), round(float(row.t_start), 7), round(float(row.t_end), 7))
    EVENT_METADATA[key] = {
        "event_id": a83_event_id(row, index),
        "fall_type": str(row.get("fall_type", row.get("label", "unknown"))),
        "dataset": str(row.get("dataset", "unknown")),
        "ignore": bool(row.get("ignore", row.get("ignore_flag", False))),
    }

with np.load(BUNDLE / "validation_family_probabilities.npz", allow_pickle=False) as saved:
    FAMILY_PROBABILITIES = {"old": {}, "context": {}, "blend": {}}
    for name in saved.files:
        family, sid = name.split("__", 1)
        FAMILY_PROBABILITIES[family][sid] = saved[name].astype(np.float32)
for family, mapping in FAMILY_PROBABILITIES.items():
    if set(mapping) != set(VAL_FRAMES):
        raise ValueError(f"Thiếu stream probability: {family}")
    for sid, probability in mapping.items():
        if probability.shape != (int(VAL_FRAMES[sid]),) or not np.isfinite(probability).all():
            raise ValueError(f"Probability không hợp lệ: {family}/{sid}")

FINAL_PREDICTIONS = official_evaluator.validate_predictions(BUNDLE / "validation_predictions.csv", VAL_DURATIONS)
FINAL_REPORT = official_evaluator.evaluate(VAL_GT, FINAL_PREDICTIONS, VAL_DURATIONS)
if not np.isclose(FINAL_REPORT["ranking_score"]["f1_mean"], BEST_SCORE, rtol=0, atol=1e-12):
    raise AssertionError("Điểm evaluator không khớp completion.json")


def a83_match_tables(theta=0.3):
    gt_rows, prediction_rows = [], []
    for sid in sorted(VAL_DURATIONS):
        ground = [g for g in VAL_GT if g["stream_id"] == sid]
        predictions = [p for p in FINAL_PREDICTIONS if p["stream_id"] == sid]
        match = official_evaluator._match_stream(ground, predictions, theta)
        by_gt = {j: (i, tiou) for i, j, tiou in match["pairs"]}
        by_pred = {i: (j, tiou) for i, j, tiou in match["pairs"]}
        ignored = [
            dict(g, t_start=g["t_start"] - official_evaluator.IGNORE_MARGIN_S,
                 t_end=g["t_end"] + official_evaluator.IGNORE_MARGIN_S)
            for g in ground if g["ignore"]
        ]
        for j, gt in enumerate(match["scored"]):
            key = (sid, round(float(gt["t_start"]), 7), round(float(gt["t_end"]), 7))
            meta = EVENT_METADATA.get(key, {"event_id": f"{sid}_{j}", "fall_type": "unknown", "dataset": "unknown"})
            overlaps = [a83_iou(gt, p) for p in predictions]
            best_iou = max(overlaps, default=0.0)
            found = j in by_gt
            prediction = predictions[by_gt[j][0]] if found else None
            a, b = a83_bounds(gt["t_start"], gt["t_end"], int(VAL_FRAMES[sid]))
            blend = FAMILY_PROBABILITIES["blend"][sid][a:b]
            context = FAMILY_PROBABILITIES["context"][sid][a:b]
            if found:
                reason = "official_match"
            elif best_iou >= theta:
                reason = "eligible_but_matching_competition"
            elif best_iou > 0:
                reason = "prediction_overlap_low_tiou"
            elif max(float(blend.max()), float(context.max())) < 0.35:
                reason = "no_overlap_low_probability"
            else:
                reason = "no_overlap_despite_activation"
            gt_rows.append({
                "stream_id": sid, **meta, "theta": theta,
                "t_start": float(gt["t_start"]), "t_end": float(gt["t_end"]),
                "duration_s": float(gt["t_end"] - gt["t_start"]),
                "status": "TP" if found else "FN", "reason": reason,
                "best_tiou": best_iou, "matched_tiou": by_gt[j][1] if found else np.nan,
                "pred_start": prediction["t_start"] if found else np.nan,
                "pred_end": prediction["t_end"] if found else np.nan,
                "start_error_s": prediction["t_start"] - gt["t_start"] if found else np.nan,
                "end_error_s": prediction["t_end"] - gt["t_end"] if found else np.nan,
                "blend_pmax_gt": float(blend.max()), "context_pmax_gt": float(context.max()),
            })
        fp_count = ignored_count = 0
        for i, prediction in enumerate(match["predictions"]):
            overlaps = [a83_iou(prediction, gt) for gt in match["scored"]]
            best_iou = max(overlaps, default=0.0)
            if i in by_pred:
                status, reason = "TP", "official_match"
            elif any(a83_overlap(prediction, zone) for zone in ignored):
                status, reason = "IGNORED", "overlap_ignore_zone"
                ignored_count += 1
            else:
                status = "FP"
                fp_count += 1
                reason = "competition_or_duplicate" if best_iou >= theta else "overlap_low_tiou" if best_iou > 0 else "no_evaluable_overlap"
            prediction_rows.append({
                "stream_id": sid, "pred_index": i, "theta": theta,
                "t_start": float(prediction["t_start"]), "t_end": float(prediction["t_end"]),
                "duration_s": float(prediction["t_end"] - prediction["t_start"]),
                "score": float(prediction["score"]), "status": status, "reason": reason,
                "best_evaluable_tiou": best_iou,
            })
        if fp_count != match["false_positive"] or ignored_count != match["ignored_predictions"]:
            raise AssertionError("Phân loại prediction khác evaluator")
    return pd.DataFrame(gt_rows), pd.DataFrame(prediction_rows)


GT_AUDIT_03, PRED_AUDIT_03 = a83_match_tables(0.3)
GT_AUDIT_05, PRED_AUDIT_05 = a83_match_tables(0.5)

RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
AUDIT_DIR = PROJECT_DIR / "audit_reports" / "latest083_input_signal_error" / RUN_ID
AUDIT_DIR.mkdir(parents=True, exist_ok=False)
(AUDIT_DIR / "figures").mkdir()
(AUDIT_DIR / "cases").mkdir()
(AUDIT_DIR / "traces").mkdir()

PROTOCOL = {
    "version": "latest083_input_signal_error_v1",
    "source_training_notebook": TRAINING_NOTEBOOK,
    "source_run": str(SOURCE_RUN),
    "source_bundle": str(BUNDLE),
    "development_mean_event_f1": BEST_SCORE,
    "purpose": "Read-only analysis of input, signal, radar contribution proxies, architecture and errors.",
    "new_training": False,
    "new_threshold_search": False,
    "validation_used_for_analysis_only": True,
    "composition_used_for_audit_only": True,
    "claims": "Descriptive evidence is separated from hypotheses; radar energy is not causal importance.",
    "created_utc": datetime.now(timezone.utc).isoformat(),
}
a83_json(PROTOCOL, AUDIT_DIR / "protocol.json")
GT_AUDIT_03.to_csv(AUDIT_DIR / "gt_audit_tiou03.csv", index=False)
GT_AUDIT_05.to_csv(AUDIT_DIR / "gt_audit_tiou05.csv", index=False)
PRED_AUDIT_03.to_csv(AUDIT_DIR / "prediction_audit_tiou03.csv", index=False)
PRED_AUDIT_05.to_csv(AUDIT_DIR / "prediction_audit_tiou05.csv", index=False)

print("=== NGUỒN BASELINE TỐT NHẤT ===")
print("Notebook recipe:", TRAINING_NOTEBOOK)
print("Run:", SOURCE_RUN)
print("Bundle:", BUNDLE)
main_metric = FINAL_REPORT["by_theta"]["0.3"]
print(f"Development mean event F1: {BEST_SCORE:.8f} | TP/FP/FN @0.3 = "
      f"{main_metric['tp']}/{main_metric['fp']}/{main_metric['fn']}")
print("Audit output:", AUDIT_DIR)
display(pd.DataFrame([{
    "input": "[B, 3, 2, 400, 368]", "rate_hz": RATE_HZ,
    "window_s": 8, "core_s": 4, "left_context_s": 2, "right_context_s": 2,
    "members": 6, "base_members": 4, "context_members": 2,
}]))
