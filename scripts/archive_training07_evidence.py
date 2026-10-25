import base64
import copy
import csv
import io
import json
import math
from pathlib import Path
import struct
import sys
from collections import Counter
from contextlib import redirect_stdout

from archive_cell03_images import apply_text_changes, sha
from archive_cell04_evidence import preserved_copy

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports/training/2026-10-21"
TEMP = Path("C:/Users/admin/AppData/Local/Temp")
IMAGES = [
    ("f6e352c2-3348-4722-9b6c-02f9f15e21e2", "overview", "Per-stream counts and F1 versus tIoU"),
    ("74d27e68-52c1-46eb-8547-e90f8aabe05a", "case01", "Case 01: val_01 pred_0037"),
    ("30cee414-040a-4938-853c-3fe34a7ab4e2", "case03", "Case 03: val_00 gt_0387"),
    ("e3598ba4-ed2c-42c8-b8c4-41a294b9973a", "case06", "Case 06: val_02 gt_0429"),
    ("7e74df2f-d730-4952-a0be-6801e7d0d889", "case04", "Case 04: val_02 gt_0444"),
]


def as_csv(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().replace("\r\n", "\n")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    transcript = ARCHIVE / "error_audit_colab_output.txt"
    raw = transcript.read_text(encoding="utf-8")
    lines = raw.splitlines()
    tables = []
    for i, line in enumerate(lines):
        if line.startswith("row_index\t"):
            j = i + 1
            while j < len(lines) and lines[j] and lines[j].split("\t")[0].isdigit():
                j += 1
            tables.append(list(csv.DictReader(lines[i:j], delimiter="\t")))
    metrics, streams, categories, boundaries, fn = tables
    assert len(fn) == 12 and sum(int(r["fn"]) for r in streams) == 12
    assert sum(int(r["tp"]) for r in streams) == 55
    assert sum(int(r["fp"]) for r in streams) == 28
    assert sum(int(r["ignored_predictions"]) for r in streams) == 15
    assert math.isclose(sum(float(r["f1"]) for r in metrics[:3]) / 3, 0.72)
    for r in metrics:
        assert int(r["tp"]) + int(r["fn"]) == 67
        assert int(r["tp"]) + int(r["fp"]) == 83
    event_path = ROOT / "data/streams_events.csv"
    with event_path.open(encoding="utf-8", newline="") as handle:
        events = list(csv.DictReader(handle))

    def is_evaluable(row):
        truth = lambda value: str(value).strip().lower() in {"1", "true", "yes"}
        return not truth(row["ignore"]) and row["quality"].strip().lower() != "low" and not truth(row["needs_review"])

    evaluable = [r for r in events if r["stream_id"].startswith("val_") and is_evaluable(r)]
    assert len(evaluable) == 67
    mapped = []
    for row in fn:
        event = events[int(row["gt_id"].split("_")[1])]
        assert row["stream_id"] == event["stream_id"] and is_evaluable(event)
        assert abs(float(row["t_start"]) - float(event["t_start"])) < 1e-8
        assert abs(float(row["t_end"]) - float(event["t_end"])) < 1e-8
        mapped.append({**row, **{key: event[key] for key in ["event_id", "fall_type", "dataset", "quality", "needs_review", "source_path"]}})
    type_counts = Counter(r["fall_type"] for r in evaluable)
    missed_types = Counter(r["fall_type"] for r in mapped)
    type_rows = [{"fall_type": key, "evaluable": n, "tp": n - missed_types[key], "fn": missed_types[key], "recall_at_0_3": (n - missed_types[key]) / n} for key, n in sorted(type_counts.items())]
    assert missed_types["Chute04"] == 8 and type_counts["Chute04"] == 14
    group_rows = []
    for dataset, fall_type in sorted({(r["dataset"], r["fall_type"]) for r in evaluable}):
        total = sum(r["dataset"] == dataset and r["fall_type"] == fall_type for r in evaluable)
        missed = sum(r["dataset"] == dataset and r["fall_type"] == fall_type for r in mapped)
        group_rows.append(dict(dataset=dataset, fall_type=fall_type, evaluable=total, tp=total - missed, fn=missed, recall_at_0_3=(total - missed) / total))
    nb_path = ROOT / "notebooks/02_Training_Colab.ipynb"
    old = nb_path.read_text(encoding="utf-8")
    nb = json.loads(old)
    before = copy.deepcopy(nb)
    cell = next(c for c in nb["cells"] if c.get("id") == "training-error-audit")
    assert "".join(cell["source"]) == (ROOT / "notebooks/cells/training07_error_audit.py").read_text(encoding="utf-8")
    outputs = [{"output_type": "stream", "name": "stdout", "text": raw.splitlines(True)}]
    image_records = []
    for identifier, label, caption in IMAGES:
        source = TEMP / f"codex-clipboard-{identifier}.png"
        dest = ARCHIVE / f"error_audit_{label}_original.png"
        image_bytes = preserved_copy(source, dest)
        assert image_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        width, height = struct.unpack(">II", image_bytes[16:24])
        encoded = base64.b64encode(image_bytes).decode("ascii")
        outputs.append({"output_type": "display_data", "data": {"image/png": [encoded[i:i + 1000] for i in range(0, len(encoded), 1000)], "text/plain": ["Original user-supplied Colab image. " + caption]}, "metadata": {"image/png": {"width": width, "height": height}}})
        image_records.append(dict(source=str(source), archived_path=dest.relative_to(ROOT).as_posix(), sha256=sha(image_bytes), width=width, height=height, caption=caption))
        assert sha(base64.b64decode("".join(outputs[-1]["data"]["image/png"]))) == sha(image_bytes)
    assert not cell["outputs"] or cell["outputs"] == outputs, "Existing output differs; do not overwrite."
    cell["outputs"] = outputs
    provenance = dict(source="user_message_tables_and_five_original_pngs", recorded_date="2026-10-21", timezone="Asia/Saigon", execution_count=None, execution_time=None,
                      text_path=transcript.relative_to(ROOT).as_posix(), text_sha256=sha(transcript.read_bytes()), text_format="Transcribed from user message; displayed values retained, explicit row_index header added, whitespace normalized; not original stdout bytes or CSV exports.",
                      images=image_records, image_capture_complete=False, missing_images=["boundary_errors", "case02", "case05"], original_csv_npz_checkpoint_settings_received=False,
                      source_code_sha256=sha("".join(cell["source"]).encode("utf-8")), local_metadata_sha256=sha(event_path.read_bytes()), metadata_join="Displayed FN gt_id checked against zero-based local CSV row, stream_id, t_start, t_end and evaluable flags; denominator is all 67 evaluable val events.",
                      subgroup_recall="Derived from complete displayed FN list and local metadata; not per-type classification precision or new inference.", output_reconstruction="Transcribed text then five original images in user attachment order; no missing plots recreated.")
    cell.setdefault("metadata", {})["abc2027_evidence"] = provenance
    assert nb["cells"][:6] == before["cells"][:6] and len(nb["cells"]) == len(before["cells"]) == 7
    assert all(a["source"] == b["source"] for a, b in zip(before["cells"], nb["cells"]))
    derived = {"error_audit_displayed_metrics.csv": as_csv(metrics), "error_audit_displayed_streams.csv": as_csv(streams), "error_audit_displayed_categories.csv": as_csv(categories), "error_audit_displayed_boundaries.csv": as_csv(boundaries), "error_audit_displayed_fn.csv": as_csv(fn), "error_audit_fn_metadata.csv": as_csv(mapped), "error_audit_recall_by_type.csv": as_csv(type_rows), "error_audit_recall_by_location_type.csv": as_csv(group_rows), "error_audit_capture_manifest.json": json.dumps(provenance, ensure_ascii=False, indent=2) + "\n"}
    additions = []
    for name, content in derived.items():
        path = ARCHIVE / name
        if path.exists():
            assert path.read_text(encoding="utf-8") == content
        else:
            assert "--verify-only" not in sys.argv, f"Missing {name}"
            additions.append(f"*** Add File: {path.as_posix()}\n" + "".join("+" + line + "\n" for line in content.splitlines()))
    out = io.StringIO()
    with redirect_stdout(out):
        apply_text_changes([(nb_path, old, json.dumps(nb, ensure_ascii=False, indent=1) + "\n")])
    patch = out.getvalue()
    if additions:
        assert patch.endswith("*** End Patch\n")
        patch = patch[:-len("*** End Patch\n")] + "".join(additions) + "*** End Patch\n"
    if "--patch-info" in sys.argv:
        print(json.dumps(dict(chars=len(patch), chunks=math.ceil(len(patch) / 20000))))
    elif "--chunk" in sys.argv:
        part = int(sys.argv[sys.argv.index("--chunk") + 1])
        print(patch[part * 20000:(part + 1) * 20000], end="")
    elif "--emit-patch" in sys.argv:
        print(patch, end="")
    else:
        assert not patch
        print("PASS: all displayed tables, five byte-identical images, metadata joins and derived recalls archived; seven cell sources and prior outputs preserved.")
        print(json.dumps(type_rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
