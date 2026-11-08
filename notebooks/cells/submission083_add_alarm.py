# Standalone final cell: existing CSV -> five columns. No GPU/model/inference needed.
from pathlib import Path
import csv
import hashlib
import importlib.util
import json


def alarm_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def export_five_columns(source, evaluator_path, evaluator_sha256):
    source, evaluator_path = Path(source), Path(evaluator_path)
    completion = json.loads((source.parent / "completion.json").read_text(encoding="utf-8"))
    if completion.get("status") != "COMPLETE" or not completion.get("all_five_streams_processed"):
        raise ValueError("Source run did not finish all five streams")
    if alarm_sha(source) != completion["submission_sha256"]:
        raise ValueError("Original CSV no longer matches completion checksum")
    durations = completion["duration_seconds"]
    if set(durations) != {f"test_{i:02d}" for i in range(5)}:
        raise ValueError("Expected five official test stream durations")
    if alarm_sha(evaluator_path) != evaluator_sha256:
        raise ValueError("Official evaluator checksum mismatch")
    spec = importlib.util.spec_from_file_location("official_five_column_validator", evaluator_path)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    old_records = evaluator.validate_predictions(source, durations)
    fields = ["stream_id", "t_start", "t_end", "score"]
    with source.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != fields:
            raise ValueError("Expected the original four-column CSV; no alarm times will be overwritten")
        rows = list(reader)
    if len(rows) != completion["prediction_count"]:
        raise ValueError("Prediction count mismatch")
    destination = source.parent / "submission_5columns"
    destination.mkdir(exist_ok=True)
    output = destination / "test_submission.csv"
    pending = destination / "test_submission.pending.csv"
    with pending.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields + ["t_alarm"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "t_alarm": row["t_start"]})
    checked = evaluator.validate_predictions(pending, durations)
    # Preserve every event, original decimal text, score and row order.
    with pending.open(encoding="utf-8", newline="") as handle:
        reread = list(csv.DictReader(handle))
    if len(checked) != len(old_records) or any(
        {k: row[k] for k in fields} != old or row["t_alarm"] != old["t_start"]
        for row, old in zip(reread, rows)
    ):
        raise AssertionError("Conversion changed original event data")
    if any(new["t_alarm"] != old["t_start"] for new, old in zip(checked, old_records)):
        raise AssertionError("Alarm is not the offline start-time convention")
    if output.exists() and alarm_sha(output) != alarm_sha(pending):
        raise FileExistsError("A different five-column CSV exists; refusing to overwrite")
    pending.replace(output)
    verification = {"status": "PASS", "source_csv": str(source), "source_sha256": alarm_sha(source),
                    "submission_sha256": alarm_sha(output), "columns": fields + ["t_alarm"],
                    "prediction_count": len(checked), "original_event_fields_unchanged": True,
                    "all_five_streams_processed": True, "duration_seconds": durations,
                    "alarm_semantics": "t_alarm=t_start; offline convention, not measured online alarm time",
                    "official_validator_sha256": evaluator_sha256, "optimizer_steps": 0, "inference_rerun": False}
    (destination / "format_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    (destination / "SUBMISSION_NOTES.txt").write_text(
        "Submit this directory's test_submission.csv (five columns), not the original four-column CSV.\n"
        "t_alarm equals t_start: offline convention matching the evaluator's missing-alarm fallback; not measured online latency.\n"
        "Original events, bounds, scores and row order are unchanged. No retraining or inference rerun.\n"
        "The form also requires declarations of no original LIARA source recordings and independent test-stream processing.\n"
        "Review the original run declarations before submitting. No automatic submission.\n", encoding="utf-8")
    return output, verification


if "google.colab" in __import__("sys").modules or __name__ == "__main__":
    from google.colab import drive
    if not Path("/content/drive/MyDrive").is_dir():
        drive.mount("/content/drive")
    # If run alone after restart, use the exact completed run observed in notebook output.
    ORIGINAL_CSV = Path(globals().get("SUBMISSION",
        "/content/drive/MyDrive/ABC2027/submissions/official_test_v1_best083204/9833300483e361bb/"
        "test_ab70f9c6bcc05767/test_submission.csv"))
    ORIGINAL_BUNDLE = Path(globals().get("BUNDLE_ROOT",
        "/content/drive/MyDrive/ABC2027/event_fusion_experiments/20261026T044204_246985Z/selected_event_pipeline"))
    original_manifest = json.loads((ORIGINAL_CSV.parent.parent / "source_artifact_manifest.json").read_text(encoding="utf-8"))
    FINAL_SUBMISSION_5COL, FORMAT_VERIFICATION = export_five_columns(
        ORIGINAL_CSV, ORIGINAL_BUNDLE / "evaluate.py", original_manifest["sha256"]["evaluate.py"])
    print("PASS — 5 columns:", ",".join(FORMAT_VERIFICATION["columns"]))
    print("Events:", FORMAT_VERIFICATION["prediction_count"], "| original events unchanged | inference rerun: NO")
    print("NỘP FILE NÀY:", FINAL_SUBMISSION_5COL)
    print("t_alarm = t_start: quy ước offline, không phải thời điểm cảnh báo online đo thực tế.")
    from IPython.display import FileLink, display
    display(FileLink(str(FINAL_SUBMISSION_5COL)))
