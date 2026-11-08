"""Five-column conversion: official validator, unchanged events/metrics, no inference."""
import ast
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tmp/training08_testdeps"))


def main():
    src = (ROOT / "notebooks/cells/submission083_add_alarm.py").read_text(encoding="utf-8")
    ns = {"__name__": "alarm_test"}
    exec(src, ns)
    evaluator_path = ROOT / "data/src/abc2027/evaluate.py"
    spec = importlib.util.spec_from_file_location("official_alarm_test", evaluator_path)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    with tempfile.TemporaryDirectory(prefix="alarm_format_test_") as tmp:
        root = Path(tmp)
        source = root / "test_submission.csv"
        source.write_text("stream_id,t_start,t_end,score\ntest_00,1.2000,2.8000,0.123456789012345\n"
                          "test_04,4.00,5.50,0.980000000000001\n", encoding="utf-8")
        original_bytes = source.read_bytes()
        durations = {f"test_{i:02d}": 10.0 for i in range(5)}
        completion = {"status": "COMPLETE", "all_five_streams_processed": True,
                      "duration_seconds": durations, "submission_sha256": ns["alarm_sha"](source),
                      "prediction_count": 2}
        (root/"completion.json").write_text(json.dumps(completion), encoding="utf-8")
        output, verification = ns["export_five_columns"](source, evaluator_path, ns["alarm_sha"](evaluator_path))
        assert source.read_bytes() == original_bytes
        with output.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == ["stream_id", "t_start", "t_end", "score", "t_alarm"]
            rows = list(reader)
        assert len(rows) == 2 and rows[0]["t_alarm"] == "1.2000" and rows[1]["score"] == "0.980000000000001"
        old = evaluator.validate_predictions(source, durations)
        new = evaluator.validate_predictions(output, durations)
        ground = [{"stream_id": p["stream_id"], "t_start": p["t_start"], "t_end": p["t_end"], "ignore": False} for p in old]
        assert evaluator.evaluate(ground, old, durations) == evaluator.evaluate(ground, new, durations)
        assert ns["export_five_columns"](source, evaluator_path, ns["alarm_sha"](evaluator_path))[1] == verification
        try:
            ns["export_five_columns"](source, evaluator_path, "bad-hash")
        except ValueError:
            pass
        else:
            raise AssertionError("Bad evaluator hash accepted")
        # No detections is also a valid CSV; coverage lives in completion, not fake rows.
        empty = root/"empty"
        empty.mkdir()
        (empty/"test_submission.csv").write_text("stream_id,t_start,t_end,score\n", encoding="utf-8")
        completion.update(prediction_count=0, submission_sha256=ns["alarm_sha"](empty/"test_submission.csv"))
        (empty/"completion.json").write_text(json.dumps(completion), encoding="utf-8")
        p, _ = ns["export_five_columns"](empty/"test_submission.csv", evaluator_path, ns["alarm_sha"](evaluator_path))
        assert evaluator.validate_predictions(p, durations) == []
    from build_submission083 import sources, DESTINATION
    nb = json.loads(DESTINATION.read_text(encoding="utf-8"))
    actual = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert actual == sources()
    for source in actual:
        ast.parse(source)
    assert [c["execution_count"] for c in nb["cells"] if c["cell_type"] == "code"] == [1,2,3,4,5,None]
    assert "0.83204134" in json.dumps(nb["cells"])
    print("PASS: five columns, unchanged original CSV/decimal values/event order, official validator")
    print("PASS: official metrics including latency identical; empty CSV; repeat-safe; bad hash rejected")
    print("PASS: six-cell source parity; five executed cells/results preserved; only last cell unexecuted")
    print("NOT RUN: actual conversion on Google Drive; user must run final cell")


if __name__ == "__main__":
    main()
