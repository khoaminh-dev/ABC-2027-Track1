import ast
import copy
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "notebooks/cells/training09_decoder_experiment.py"
SOURCE = SOURCE_PATH.read_text(encoding="utf-8")


def definitions(path, ns, names):
    body = [n for n in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        import h5py
    except ImportError:
        sys.modules["h5py"] = types.ModuleType("h5py")
    try:
        import IPython.display
    except ImportError:
        fake = types.ModuleType("IPython")
        fake.get_ipython = lambda: None
        fake.version_info = (9, 0, 0)
        fake.display = types.ModuleType("IPython.display")
        fake.display.display = lambda value: None
        sys.modules["IPython"] = fake
        sys.modules["IPython.display"] = fake.display
    plt.show = lambda: None
    spec = importlib.util.spec_from_file_location("test9_evaluator", ROOT / "data/src/abc2027/evaluate.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    helpers = dict(np=np)
    definitions(ROOT / "notebooks/cells/training04_evaluation_pipeline.py", helpers, {"decode_probabilities"})
    definitions(ROOT / "notebooks/cells/training07_error_audit.py", helpers, {"audit7_assert_same"})
    definitions(SOURCE_PATH, helpers, {"decoder9_candidates", "decoder9_rank"})
    helpers["math"] = __import__("math")
    decoder = dict(high_threshold=0.35, low_threshold=0.2, merge_gap_s=0.2, min_duration_s=0.2, score="mean_probability_over_final_interval", status="predefined_three_candidates")
    grid = helpers["decoder9_candidates"](decoder)
    assert len(grid) == 13 and grid[0]["decoder"] == decoder
    assert sum(sum(c["decoder"][k] != decoder[k] for k in decoder) == 1 for c in grid) == 10
    for high, low, gap, minimum in [(c["decoder"]["high_threshold"], c["decoder"]["low_threshold"], c["decoder"]["merge_gap_s"], c["decoder"]["min_duration_s"]) for c in grid]:
        assert 0 < low <= high <= 1 and gap >= 0 and minimum >= 0
    with tempfile.TemporaryDirectory(prefix="abc2027_decoder9_") as folder:
        root = Path(folder)
        data, baseline = root / "data", root / "baseline"
        (data / "src/abc2027").mkdir(parents=True)
        baseline.mkdir()
        shutil.copy2(ROOT / "data/src/abc2027/evaluate.py", data / "src/abc2027/evaluate.py")
        events = []
        durations = {f"val_{i:02d}": 20.0 + i for i in range(5)}
        for i, sid in enumerate(durations):
            for j, (a, b, ignored) in enumerate([(2, 3.5, False), (7, 8.5, False), (13, 14, True)]):
                events.append(dict(stream_id=sid, t_start=a, t_end=b, ignore=ignored, quality="normal", needs_review=False, fall_type="Chute04" if j == 1 else "Chute01"))
        pd.DataFrame(events).to_csv(data / "streams_events.csv", index=False)
        (data / "streams_composition.csv").write_text("stream_id,kind\n", encoding="utf-8")
        ground = evaluator.load_ground_truth(data / "streams_events.csv", True)
        counts = {sid: round(duration * 50) for sid, duration in durations.items()}
        signals = {sid: np.full(n, 0.01, dtype=np.float32) for sid, n in counts.items()}
        for i, sid in enumerate(signals):
            p = signals[sid]
            p[100:175] = 0.8
            p[350:425] = 0.3 if i == 0 else 0.9
            p[385:395] = 0.01
            p[500:515] = 0.4
            p[650:700] = 0.8
            p[910:914] = 0.9
        manifest = {"metadata": {"streams": [dict(stream_id=sid, frames=n, split="val") for sid, n in counts.items()], "source_sha256": {name: hashlib.sha256((data / name).read_bytes()).hexdigest() for name in ["streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]}}}
        (baseline / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        def prepare(probabilities):
            predictions = [p for sid in sorted(probabilities) for p in helpers["decode_probabilities"](probabilities[sid], sid, 50, decoder)]
            pd.DataFrame(predictions, columns=["stream_id", "t_start", "t_end", "score"]).to_csv(baseline / "best_val_predictions.csv", index=False)
            valid = evaluator.validate_predictions(baseline / "best_val_predictions.csv", durations)
            report = evaluator.evaluate(ground, valid, durations)
            np.savez_compressed(baseline / "best_val_probabilities.npz", **probabilities)
            summary = dict(decoder=decoder, report=report, best_epoch=12, best_model_sha256="synthetic_only")
            (baseline / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            (baseline / "best_val_report.json").write_text(json.dumps(report), encoding="utf-8")
            return report

        initial_report = prepare(signals)
        protected = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in baseline.iterdir() if p.is_file()}
        original_config = copy.deepcopy(decoder)
        sentinel = object()
        ns = dict(DATA_ROOT=data, BASELINE_DIR=baseline, decode_probabilities=helpers["decode_probabilities"], audit7_assert_same=helpers["audit7_assert_same"], DECODER_CONFIG=decoder, model=sentinel)
        with redirect_stdout(io.StringIO()):
            exec(compile(SOURCE, str(SOURCE_PATH), "exec"), ns)
        assert decoder == original_config and ns["model"] is sentinel and ns["DECODER_CONFIG"] is decoder
        assert protected == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in baseline.iterdir() if p.is_file()}
        assert len(ns["decoder9_table"]) == 13 and len(ns["decoder9_stream_table"]) == 65
        assert len(ns["decoder9_loso_table"]) == 5
        best = ns["DECODER9_BEST_ID"]
        assert ns["decoder9_reports"][best]["ranking_score"]["f1_mean"] >= initial_report["ranking_score"]["f1_mean"]
        for key, report in ns["decoder9_reports"].items():
            sub = ns["decoder9_stream_table"].loc[ns["decoder9_stream_table"]["candidate"].eq(key)]
            for metric in ["tp", "fp", "fn", "n_ignored_predictions"]:
                assert int(sub[metric].sum()) == report["primary"][metric]
        transitions = ns["decoder9_transitions"]["transition"]
        assert transitions.eq("gained_TP").sum() - transitions.eq("lost_TP").sum() == ns["decoder9_reports"][best]["primary"]["tp"] - initial_report["primary"]["tp"]
        assert ns["decoder9_type_table"].groupby("candidate")["evaluable"].sum().eq(10).all()
        for row in ns["decoder9_loso_table"].to_dict("records"):
            remaining = {sid: duration for sid, duration in durations.items() if sid != row["held_stream"]}
            reports = {key: evaluator.evaluate(ground, preds, remaining) for key, preds in ns["decoder9_predictions"].items()}
            assert row["selected_on_other_streams"] == max(reports, key=lambda key: ns["decoder9_rank"](reports[key]))
        out = ns["DECODER9_DIR"]
        assert len(list(out.glob("D*_val_predictions.csv"))) == 13
        assert len(list(out.glob("D*_report.json"))) == 13
        assert len(list(out.glob("*.png"))) == 2
        assert json.loads((out / "best_candidate.json").read_text(encoding="utf-8"))["deployment_status"] == "candidate_only_not_applied"
        keep = ROOT / "tmp/training09_verification"
        keep.mkdir(parents=True, exist_ok=True)
        for image_path in out.glob("*.png"):
            shutil.copy2(image_path, keep / image_path.name)
        zero = {sid: np.zeros_like(p) for sid, p in signals.items()}
        prepare(zero)
        ns_empty = dict(DATA_ROOT=data, BASELINE_DIR=baseline, decode_probabilities=helpers["decode_probabilities"], audit7_assert_same=helpers["audit7_assert_same"])
        with redirect_stdout(io.StringIO()):
            exec(compile(SOURCE, str(SOURCE_PATH), "exec"), ns_empty)
        assert ns_empty["DECODER9_BEST_ID"] == "D00"
        assert ns_empty["decoder9_transitions"]["transition"].eq("still_FN").all()
        assert ns_empty["decoder9_table"]["mean_event_f1"].eq(0).all()
        assert ns_empty["decoder9_loso_table"]["selected_on_other_streams"].eq("D00").all()
        zero["val_00"][0] = np.nan
        np.savez_compressed(baseline / "best_val_probabilities.npz", **zero)
        try:
            with redirect_stdout(io.StringIO()):
                exec(compile(SOURCE, str(SOURCE_PATH), "exec"), dict(DATA_ROOT=data, BASELINE_DIR=baseline, decode_probabilities=helpers["decode_probabilities"], audit7_assert_same=helpers["audit7_assert_same"]))
        except ValueError as error:
            assert "Probability" in str(error)
        else:
            raise AssertionError("Invalid probability accepted")
    notebook = json.loads((ROOT / "notebooks/02_Training_Colab.ipynb").read_text(encoding="utf-8"))
    assert len(notebook["cells"]) == 9 and all(c["outputs"] for c in notebook["cells"][:8])
    assert not notebook["cells"][8]["outputs"] and "".join(notebook["cells"][8]["source"]) == SOURCE
    assert not any(line.lstrip().startswith("#") for line in SOURCE.splitlines())
    print("PASS: fixed 13 candidates; full synthetic execution and zero-prediction execution; baseline/report agreement; official totals, subgroup denominators and gained/lost accounting; leave-one-stream-out selection excluding held stream; stable baseline-first ties; invalid probability rejection; saved outputs; model/config/files unchanged; prior eight cells preserved.")


if __name__ == "__main__":
    main()
