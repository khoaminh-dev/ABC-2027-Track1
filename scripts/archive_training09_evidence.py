import base64
import copy
import csv
import io
import json
import math
from pathlib import Path
import re
import struct
import sys
from contextlib import redirect_stdout
from archive_cell03_images import apply_text_changes, sha
from archive_cell04_evidence import preserved_copy
from archive_training07_evidence import as_csv

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports/training/2026-10-21"
TEMP = Path("C:/Users/admin/AppData/Local/Temp")
IMAGES = [("9695ad52-fa57-47e0-a915-117d5ad1ded8", "candidates"), ("c0552f98-cc14-478e-937b-b5b2fb703fd7", "stream_tiou")]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    path = ARCHIVE / "decoder_experiment_colab_output.txt"
    raw = path.read_text(encoding="utf-8")
    tables, lines = [], raw.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("row_index\t"):
            j = i + 1
            while j < len(lines) and lines[j] and lines[j].split("\t")[0].isdigit():
                j += 1
            rows = list(csv.DictReader(lines[i:j], delimiter="\t"))
            assert all(None not in r and None not in r.values() for r in rows)
            tables.append(rows)
    candidates, comparison, streams, recall, transitions, sensitivity = tables
    assert [len(t) for t in tables] == [13, 2, 5, 8, 2, 5]
    keyed = {r["candidate"]: r for r in candidates}
    assert candidates[0]["candidate"] == "D08"
    for key, f1, tp, fp, fn in re.findall(r"^(D\d+) \| mean F1=([\d.]+) \| TP/FP/FN=(\d+)/(\d+)/(\d+)$", raw, re.MULTILINE):
        assert all(keyed[key][field] == value for field, value in [("mean_event_f1", f1), ("tp", tp), ("fp", fp), ("fn", fn)])
    for row in candidates:
        assert int(row["tp"]) + int(row["fn"]) == 67
        assert abs(sum(float(row[f"f1@{theta}"]) for theta in ["0.1", "0.3", "0.5"]) / 3 - float(row["mean_event_f1"])) < 1e-5
    assert [sum(int(r[k]) for r in streams) for k in ["tp_baseline", "fp_baseline", "fn_baseline", "tp_candidate", "fp_candidate", "fn_candidate"]] == [55, 28, 12, 55, 21, 12]
    assert all(r["selected_on_other_streams"] == "D08" for r in sensitivity)
    assert {r["transition"]: int(r["events"]) for r in transitions} == {"kept_TP": 55, "still_FN": 12}
    baseline_evidence = {r['tiou']: r for r in csv.DictReader((ARCHIVE / 'error_audit_displayed_metrics.csv').read_text(encoding='utf-8').splitlines())}
    derived_counts = []
    for key in ["D00", "D08"]:
        row = keyed[key]
        total = int(row["tp"]) + int(row["fp"]) + int(row["n_ignored_predictions"])
        for theta in ["0.1", "0.3", "0.5"]:
            if key == "D00":
                evidence = baseline_evidence[theta]
                tp, fp, ignored = int(evidence['tp']), int(evidence['fp']), int(evidence['n_ignored_predictions'])
                assert tp + fp + ignored == total
                assert abs(float(evidence['f1']) - float(row[f'f1@{theta}'])) < 1e-5
                method = "direct prior user-displayed Cell 7 counts: error_audit_displayed_metrics.csv"
            elif theta == "0.3":
                tp, fp, ignored = int(row["tp"]), int(row["fp"]), int(row["n_ignored_predictions"])
                method = "direct user-displayed counts"
            else:
                f1 = float(row[f"f1@{theta}"])
                solutions = [(tp, fp, total - tp - fp) for tp in range(68) for fp in range(total - tp + 1) if abs(2 * tp / (67 + tp + fp) - f1) < 0.0000051]
                assert len(solutions) == 1, (key, theta, solutions)
                tp, fp, ignored = solutions[0]
                method = "unique integer solution from rounded displayed F1, 67 GT and total predictions; not original JSON"
            derived_counts.append(dict(candidate=key, tiou=theta, tp=tp, fp=fp, fn=67 - tp, ignored=ignored, total_predictions=total, method=method))
    assert next(r for r in derived_counts if r["candidate"] == "D08" and r["tiou"] == "0.1")["tp"] == 58
    nb_path = ROOT / "notebooks/02_Training_Colab.ipynb"
    old = nb_path.read_text(encoding="utf-8")
    nb = json.loads(old)
    before = copy.deepcopy(nb)
    cell = next(c for c in nb["cells"] if c.get("id") == "training-decoder-experiment")
    assert "".join(cell["source"]) == (ROOT / "notebooks/cells/training09_decoder_experiment.py").read_text(encoding="utf-8")
    outputs = [{"output_type": "stream", "name": "stdout", "text": raw.splitlines(True)}]
    records = []
    for identifier, label in IMAGES:
        source = TEMP / f"codex-clipboard-{identifier}.png"
        dest = ARCHIVE / f"decoder_experiment_{label}_original.png"
        data = preserved_copy(source, dest)
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        width, height = struct.unpack(">II", data[16:24])
        encoded = base64.b64encode(data).decode("ascii")
        outputs.append({"output_type": "display_data", "data": {"image/png": [encoded[j:j + 1000] for j in range(0, len(encoded), 1000)], "text/plain": [f"Original user-supplied decoder experiment: {label}"]}, "metadata": {"image/png": {"width": width, "height": height}}})
        assert sha(base64.b64decode("".join(outputs[-1]["data"]["image/png"]))) == sha(data)
        records.append(dict(original_path=str(source), archived_path=dest.relative_to(ROOT).as_posix(), sha256=sha(data), width=width, height=height))
    assert not cell["outputs"] or cell["outputs"] == outputs
    cell["outputs"] = outputs
    provenance = dict(source="user_message_tables_and_two_original_pngs", recorded_date="2026-10-21", execution_count=None, execution_time=None, timezone="Asia/Saigon", text_path=path.relative_to(ROOT).as_posix(), text_sha256=sha(path.read_bytes()), text_format="User-message transcription; displayed rounding preserved, row_index headings added, whitespace normalized; not original stdout or CSV bytes.", images=records, image_capture_complete=True, original_csv_npz_json_received=False, source_code_sha256=sha("".join(cell["source"]).encode("utf-8")), inferred_counts="Separate CSV marks unique integer derivation from displayed rounded F1; not received JSON counts.", deployment_status="candidate_only_not_applied", new_training_or_inference=False)
    cell.setdefault("metadata", {})["abc2027_evidence"] = provenance
    assert len(nb["cells"]) == len(before["cells"]) == 9 and nb["cells"][:8] == before["cells"][:8]
    assert all(a["source"] == b["source"] for a, b in zip(before["cells"], nb["cells"]))
    derived = {f"decoder_experiment_displayed_{name}.csv": as_csv(table) for name, table in zip(["candidates", "comparison", "streams", "recall", "transitions", "sensitivity"], tables)}
    derived.update({"decoder_experiment_derived_counts.csv": as_csv(derived_counts), "decoder_experiment_capture_manifest.json": json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", "decoder_experiment_displayed_changed_events.csv": "gt_id,stream_id,fall_type,t_start,t_end,transition,baseline_tiou,candidate_tiou\n"})
    additions = []
    for name, content in derived.items():
        dest = ARCHIVE / name
        if dest.exists():
            assert dest.read_text(encoding="utf-8") == content
        else:
            assert "--verify-only" not in sys.argv
            additions.append(f"*** Add File: {dest.as_posix()}\n" + "".join("+" + line + "\n" for line in content.splitlines()))
    capture = io.StringIO()
    with redirect_stdout(capture):
        apply_text_changes([(nb_path, old, json.dumps(nb, ensure_ascii=False, indent=1) + "\n")])
    patch = capture.getvalue()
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
        print("PASS: displayed 13 candidates, tables, empty event-change table and 2 byte-identical images archived; all sources and previous eight cell outputs preserved; inferred tIoU counts marked separately. Baseline unchanged.")
        print(json.dumps(derived_counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
