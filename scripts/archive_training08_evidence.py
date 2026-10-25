import base64
import copy
import csv
import io
import json
import math
from pathlib import Path
import struct
import sys
from contextlib import redirect_stdout

from archive_cell03_images import apply_text_changes, sha
from archive_cell04_evidence import preserved_copy
from archive_training07_evidence import as_csv

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports/training/2026-10-21"
TEMP = Path("C:/Users/admin/AppData/Local/Temp")
IMAGES = [
    ("621e119f-7d88-45ac-acce-516ff2de1aa1", "01", "gt_0387"),
    ("975b24db-ea4b-4b82-a731-b0b8b99104a9", "01", "gt_0387"),
    ("fa9ed3dd-cf6b-45bc-8432-4c7bd5350ed2", "02", "gt_0378"),
    ("c61f4592-91e4-4b55-986a-d1f7eb9c56b6", "02", "gt_0378"),
    ("ab588472-8b36-4ff2-b877-96c95360d459", "04", "gt_0454"),
    ("3b98d4eb-6d28-472e-a51e-26352c00556b", "05", "gt_0042"),
    ("7d9e472f-98c3-4b1d-a3c3-dd405e4014c7", "06", "gt_0015"),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    transcript = ARCHIVE / "chute04_signal_colab_output.txt"
    raw = transcript.read_text(encoding="utf-8")
    lines = raw.splitlines()
    tables = []
    for i, line in enumerate(lines):
        if line.startswith("row_index\t"):
            j = i + 1
            while j < len(lines) and lines[j] and lines[j].split("\t")[0].isdigit():
                j += 1
            parsed = list(csv.DictReader(lines[i:j], delimiter="\t"))
            assert all(None not in r and None not in r.values() for r in parsed)
            tables.append(parsed)
    recall, selection, checks, signal, segments = tables
    assert [len(t) for t in tables] == [4, 6, 6, 18, 11]
    assert sum(int(r["tp"]) for r in recall) == 55 and sum(int(r["fn"]) for r in recall) == 12
    assert all(r["timestamp_ok"] == r["target_matches"] == "True" and float(r["cache_delta_max_abs_error"]) == 0 for r in checks)
    assert all(round((float(r["window_end_s"]) - float(r["window_start_s"])) * 50) == int(r["frames"]) for r in checks)
    with (ROOT / "data/streams_events.csv").open(encoding="utf-8", newline="") as handle:
        events = list(csv.DictReader(handle))
    with (ROOT / "data/streams_composition.csv").open(encoding="utf-8", newline="") as handle:
        composition = {r["segment_id"]: r for r in csv.DictReader(handle)}
    mapped = []
    for row in selection:
        event = events[int(row["gt_id"].split("_")[1])]
        assert all(row[key] == event[key] for key in ["stream_id", "dataset"])
        assert all(abs(float(row[key]) - float(event[key])) < 1e-8 for key in ["t_start", "t_end"])
        assert event["fall_type"] == "Chute04"
        assert event["ignore"] == "false" and event["needs_review"] == "false" and event["quality"] != "low"
        mapped.append({**row, **{key: event[key] for key in ["event_id", "fall_type", "source_path"]}})
    for row in segments:
        original = composition[row["segment_id"]]
        assert all(row[key] == original[key] for key in ["kind", "label"])
        assert all(abs(float(row[key]) - float(original[key])) < 1e-8 for key in ["t_start", "t_end", "source_t0", "source_t1"])
    onset_rows = []
    for row in selection:
        source = next(s for s in segments if s["case_id"] == row["case_id"] and s["kind"] == "fall" and s["label"] == "Chute04")
        onset_rows.append(dict(case_id=row["case_id"], gt_id=row["gt_id"], segment_id=source["segment_id"], gt_onset_minus_source_segment_start_s=round(float(row["t_start"]) - float(source["t_start"]), 4), gt_duration_s=round(float(row["t_end"]) - float(row["t_start"]), 4)))
    nb_path = ROOT / "notebooks/02_Training_Colab.ipynb"
    old = nb_path.read_text(encoding="utf-8")
    nb = json.loads(old)
    before = copy.deepcopy(nb)
    cell = next(c for c in nb["cells"] if c.get("id") == "training-chute04-signal-audit")
    assert "".join(cell["source"]) == (ROOT / "notebooks/cells/training08_chute04_signal_audit.py").read_text(encoding="utf-8")
    outputs = [{"output_type": "stream", "name": "stdout", "text": raw.splitlines(True)}]
    images, seen = [], {}
    for i, (identifier, case, gt_id) in enumerate(IMAGES, 1):
        source = TEMP / f"codex-clipboard-{identifier}.png"
        dest = ARCHIVE / f"chute04_signal_attachment_{i:02d}_case{case}_original.png"
        data = preserved_copy(source, dest)
        digest = sha(data)
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        width, height = struct.unpack(">II", data[16:24])
        record = dict(attachment_index=i, case_id=case, gt_id=gt_id, original_path=str(source), archived_path=dest.relative_to(ROOT).as_posix(), sha256=digest, width=width, height=height, duplicate_of_attachment=seen.get(digest))
        if digest not in seen:
            seen[digest] = i
            encoded = base64.b64encode(data).decode("ascii")
            outputs.append({"output_type": "display_data", "data": {"image/png": [encoded[j:j + 1000] for j in range(0, len(encoded), 1000)], "text/plain": [f"Original user-supplied Cell 8 image: case {case}, {gt_id}."]}, "metadata": {"image/png": {"width": width, "height": height}}})
            assert sha(base64.b64decode("".join(outputs[-1]["data"]["image/png"]))) == digest
        images.append(record)
    assert len(seen) == 5
    assert images[1]["duplicate_of_attachment"] == 1 and images[3]["duplicate_of_attachment"] == 3
    assert not cell["outputs"] or cell["outputs"] == outputs, "Existing cell output differs."
    cell["outputs"] = outputs
    provenance = dict(source="user_message_tables_and_seven_original_png_attachments", recorded_date="2026-10-21", timezone="Asia/Saigon", execution_count=None, execution_time=None,
                      text_path=transcript.relative_to(ROOT).as_posix(), text_sha256=sha(transcript.read_bytes()), text_format="User-message transcription with row_index headings and normalized whitespace; displayed rounding and truncated selection text retained, not original stdout/CSV bytes.",
                      images=images, unique_image_count=5, image_capture_complete=False, missing_images=["case03_gt_0444"], all_original_attachments_preserved=True, notebook_duplicate_handling="Byte-identical repeat attachments archived separately; each unique image embedded once.", original_csv_npz_settings_received=False,
                      source_code_sha256=sha("".join(cell["source"]).encode("utf-8")), local_metadata_sha256={name: sha((ROOT / "data" / name).read_bytes()) for name in ["streams_events.csv", "streams_composition.csv"]}, metadata_check="Selected GT IDs, stream, intervals, evaluable flags and source segment times match local metadata.",
                      runtime_results="User-supplied output, not new local CIR analysis or inference.", output_reconstruction="Transcribed tables followed by five unique original images; missing figure not recreated.")
    cell.setdefault("metadata", {})["abc2027_evidence"] = provenance
    assert len(nb["cells"]) == len(before["cells"]) == 8 and nb["cells"][:7] == before["cells"][:7]
    assert all(a["source"] == b["source"] for a, b in zip(before["cells"], nb["cells"]))
    derived = {f"chute04_signal_displayed_{name}.csv": as_csv(table) for name, table in zip(["recall", "selection", "checks", "statistics", "segments"], tables)}
    derived.update({"chute04_signal_selected_metadata.csv": as_csv(mapped), "chute04_signal_segment_offsets.csv": as_csv(onset_rows), "chute04_signal_capture_manifest.json": json.dumps(provenance, ensure_ascii=False, indent=2) + "\n"})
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
        print(json.dumps(dict(chars=len(patch), chunks=math.ceil(len(patch) / 50000))))
    elif "--chunk" in sys.argv:
        part = int(sys.argv[sys.argv.index("--chunk") + 1])
        print(patch[part * 50000:(part + 1) * 50000], end="")
    elif "--emit-patch" in sys.argv:
        print(patch, end="")
    else:
        assert not patch
        print("PASS: five tables, 7 original attachments / 5 unique images, local metadata checks and provenance archived; prior seven cells and all source code preserved. Missing: case03 image.")
        print(json.dumps(onset_rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
