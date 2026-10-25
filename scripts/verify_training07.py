import ast
import copy
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
from contextlib import redirect_stdout

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "notebooks/cells/training07_error_audit.py"
SOURCE = SOURCE_PATH.read_text(encoding="utf-8")


def definitions(path, namespace, names=None):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and (names is None or node.name in names)]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)


def ground(sid, start, end, ignore=False):
    return dict(stream_id=sid, t_start=start, t_end=end, ignore=ignore)


def prediction(sid, start, end, score=0.8):
    return dict(stream_id=sid, t_start=start, t_end=end, score=score, t_alarm=None)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        import h5py
    except ImportError:
        sys.modules["h5py"] = types.ModuleType("h5py")
    try:
        import IPython.display
    except ImportError:
        ipython = types.ModuleType("IPython")
        ipython.get_ipython = lambda: None
        ipython.version_info = (9, 0, 0)
        ipython.display = types.ModuleType("IPython.display")
        ipython.display.display = lambda value: None
        sys.modules["IPython"] = ipython
        sys.modules["IPython.display"] = ipython.display
    spec = importlib.util.spec_from_file_location("audit7_test_evaluator", ROOT / "data/src/abc2027/evaluate.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    ns = dict(np=np, pd=pd, AUDIT7_CONFIG={"theta": 0.3, "max_cases": 6})
    definitions(SOURCE_PATH, ns)
    definitions(ROOT / "notebooks/cells/training04_evaluation_pipeline.py", ns, {"decode_probabilities"})
    decoder = dict(high_threshold=0.35, low_threshold=0.2, merge_gap_s=0.2, min_duration_s=0.2, score="mean_probability_over_final_interval")
    sid, durations = "val_00", {"val_00": 40.0}
    probs = {sid: np.full(2000, 0.1, dtype=np.float32)}

    def check(gs, ps):
        gs = [dict(g, gt_id=f"g{i}") for i, g in enumerate(gs)]
        ps = [dict(p, pred_id=f"p{i}") for i, p in enumerate(ps)]
        saved = copy.deepcopy((gs, ps))
        gtab, ptab, pairs, streams = ns["audit7_tables"](evaluator, gs, ps, durations, probs, decoder, 50.0)
        main = evaluator.evaluate(gs, ps, durations)["primary"]
        assert (gtab["status"].eq("FN").sum(), ptab["status"].eq("FP").sum(), len(pairs), ptab["status"].eq("IGNORED").sum()) == (main["fn"], main["fp"], main["tp"], main["n_ignored_predictions"])
        assert len(gtab) == sum(not g["ignore"] for g in gs)
        assert len(ptab) == len(ps)
        assert (gs, ps) == saved
        cases = ns["audit7_choose_cases"](gtab, ptab, pairs)
        assert len(cases) <= 6 and not cases.duplicated(["kind", "item_id"]).any()
        return gtab, ptab, pairs

    gs = [ground(sid, 2, 4), ground(sid, 5, 6, True), ground(sid, 15, 17), ground(sid, 22, 24)]
    ps = [prediction(sid, 2, 4, 0.9), prediction(sid, 2.5, 3.9, 0.8), prediction(sid, 7, 7.5), prediction(sid, 8, 9), prediction(sid, 16.9, 17.5)]
    gtab, ptab, pairs = check(gs, ps)
    assert ptab.loc[0, "status"] == "TP"
    assert ptab.loc[1, "status"] == "IGNORED"
    assert ptab.loc[2, "status"] == "IGNORED"
    assert ptab.loc[3, "status"] == "FP"
    assert ptab.loc[4, "reason"] == "Chồng GT nhưng tIoU thấp"
    assert gtab.loc[1, "reason"] == "Có prediction nhưng tIoU thấp"
    assert gtab.loc[2, "reason"] == "Không có prediction chồng GT"
    gtab, ptab, pairs = check([ground(sid, 2, 4)], [prediction(sid, 2, 4), prediction(sid, 2.1, 3.9)])
    assert ptab.loc[0, "status"] == "TP" and ptab.loc[1, "reason"] == "Cạnh tranh GT đã được ghép"
    gtab, ptab, pairs = check([ground(sid, 2, 4), ground(sid, 5, 7)], [prediction(sid, 2, 7)])
    assert gtab.loc[1, "reason"] == "Cạnh tranh prediction đã được ghép"
    gtab, ptab, pairs = check([ground(sid, 10, 12)], [prediction(sid, 9.5, 12.5)])
    assert pairs.iloc[0]["start_error_s"] == -0.5 and pairs.iloc[0]["end_error_s"] == 0.5 and pairs.iloc[0]["duration_error_s"] == 1.0
    check(gs, [])
    check([], ps)
    check([], [])
    rng = np.random.default_rng(2027)
    for _ in range(100):
        gs = [ground(sid, float(a), float(a + d), bool(rng.random() < 0.25)) for a, d in zip(rng.uniform(0, 30, 10), rng.uniform(0.2, 5, 10))]
        ps = [prediction(sid, float(a), float(a + d), float(s)) for a, d, s in zip(rng.uniform(0, 30, 18), rng.uniform(0.2, 5, 18), rng.choice([0.4, 0.6, 0.8], 18))]
        check(gs, ps)
    try:
        ns["audit7_assert_same"]({"f1": 0.8}, {"f1": 0.7})
    except AssertionError:
        pass
    else:
        raise AssertionError("Report mismatch not rejected")

    real_frames = dict(zip([f"val_{i:02d}" for i in range(5)], [88189, 88421, 88084, 88526, 15570]))
    real_durations = {key: value / 50 for key, value in real_frames.items()}
    real_ground = [dict(g, gt_id=f"g{i}") for i, g in enumerate(evaluator.load_ground_truth(ROOT / "data/streams_events.csv", True)) if g["stream_id"] in real_frames]
    real_pred = [dict(p, pred_id=f"p{i}") for i, p in enumerate(evaluator.validate_predictions(ROOT / "data/sample_submission.csv", real_durations))]
    dummy_probs = {key: np.zeros(value, dtype=np.float32) for key, value in real_frames.items()}
    real_gt_table, real_pred_table, real_pairs, real_streams = ns["audit7_tables"](evaluator, real_ground, real_pred, real_durations, dummy_probs, decoder, 50.0)
    assert (len(real_pairs), real_pred_table["status"].eq("FP").sum(), real_gt_table["status"].eq("FN").sum(), real_pred_table["status"].eq("IGNORED").sum()) == (34, 100, 33, 6)

    with tempfile.TemporaryDirectory(prefix="abc2027_audit7_") as folder:
        root = Path(folder)
        data = root / "data"
        (data / "src/abc2027").mkdir(parents=True)
        shutil.copy2(ROOT / "data/src/abc2027/evaluate.py", data / "src/abc2027/evaluate.py")
        with (data / "streams_events.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["stream_id", "t_start", "t_end", "ignore", "quality", "needs_review"])
            writer.writeheader()
            for g in [ground(sid, 2, 4), ground(sid, 8, 9, True), ground(sid, 15, 17), ground(sid, 22, 24)]:
                writer.writerow({**g, "quality": "normal", "needs_review": False})
        (data / "streams_composition.csv").write_text("stream_id,kind\nval_00,adl\n", encoding="utf-8")
        baseline = root / "baseline"
        baseline.mkdir()
        input_probs = {sid: np.full(2000, 0.05, dtype=np.float32)}
        for a, b, p in [(2, 4, 0.8), (7, 7.5, 0.7), (12, 13, 0.9), (16.9, 17.5, 0.65)]:
            input_probs[sid][round(a * 50):round(b * 50)] = p
        predicted = ns["decode_probabilities"](input_probs[sid], sid, 50.0, decoder)
        pd.DataFrame(predicted).to_csv(baseline / "best_val_predictions.csv", index=False)
        valid = evaluator.validate_predictions(baseline / "best_val_predictions.csv", durations)
        report = evaluator.evaluate(evaluator.load_ground_truth(data / "streams_events.csv", True), valid, durations)
        np.savez_compressed(baseline / "best_val_probabilities.npz", **input_probs)
        manifest = {"metadata": {"source_sha256": {name: hashlib.sha256((data / name).read_bytes()).hexdigest() for name in ["streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]}, "streams": [dict(stream_id=sid, split="val", frames=2000)]}}
        summary = {"best_epoch": 12, "best_model_sha256": "synthetic_only", "report": report, "decoder": decoder}
        for name, value in [("manifest.json", manifest), ("summary.json", summary), ("best_val_report.json", report)]:
            (baseline / name).write_text(json.dumps(value), encoding="utf-8")
        original_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in baseline.iterdir() if p.is_file()}
        run_ns = dict(DATA_ROOT=data, BASELINE_DIR=baseline, decode_probabilities=ns["decode_probabilities"])
        plt.show = lambda: None
        with redirect_stdout(io.StringIO()):
            exec(compile(SOURCE, str(SOURCE_PATH), "exec"), run_ns)
        out = run_ns["AUDIT7_DIR"]
        assert len(list(out.glob("*.csv"))) == 10
        assert len(list(out.glob("*.png"))) >= 5
        settings = json.loads((out / "settings.json").read_text(encoding="utf-8"))
        assert settings["optimizer_steps"] == 0 and not settings["new_inference"]
        assert original_hashes == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in baseline.iterdir() if p.is_file()}
        keep = ROOT / "tmp/training07_verification"
        keep.mkdir(parents=True, exist_ok=True)
        for filename in ["case_01.png", "boundary_errors.png", "stream_and_tiou.png"]:
            shutil.copy2(out / filename, keep / filename)
        pd.DataFrame(columns=["stream_id", "t_start", "t_end", "score"]).to_csv(baseline / "best_val_predictions.csv", index=False)
        np.savez_compressed(baseline / "best_val_probabilities.npz", **{sid: np.zeros(2000, dtype=np.float32)})
        empty_report = evaluator.evaluate(evaluator.load_ground_truth(data / "streams_events.csv", True), [], durations)
        empty_summary = {**summary, "report": empty_report}
        for name, value in [("summary.json", empty_summary), ("best_val_report.json", empty_report)]:
            (baseline / name).write_text(json.dumps(value), encoding="utf-8")
        empty_ns = dict(DATA_ROOT=data, BASELINE_DIR=baseline, decode_probabilities=ns["decode_probabilities"])
        with redirect_stdout(io.StringIO()):
            exec(compile(SOURCE, str(SOURCE_PATH), "exec"), empty_ns)
        assert empty_ns["audit7_pairs"].empty and empty_ns["audit7_pred"].empty
        corrupt = input_probs[sid].copy()
        corrupt[0] = np.nan
        np.savez_compressed(baseline / "best_val_probabilities.npz", **{sid: corrupt})
        try:
            with redirect_stdout(io.StringIO()):
                exec(compile(SOURCE, str(SOURCE_PATH), "exec"), dict(DATA_ROOT=data, BASELINE_DIR=baseline, decode_probabilities=ns["decode_probabilities"]))
        except ValueError as error:
            assert "Probability" in str(error)
        else:
            raise AssertionError("Nonfinite probability accepted")
    notebook = json.loads((ROOT / "notebooks/02_Training_Colab.ipynb").read_text(encoding="utf-8"))
    assert len(notebook["cells"]) == 7
    assert "".join(notebook["cells"][6]["source"]) == SOURCE
    assert all(cell["outputs"] for cell in notebook["cells"][:6])
    assert notebook["cells"][6]["outputs"] == []
    assert not any(line.lstrip().startswith("#") for line in SOURCE.splitlines())
    print("PASS: official matching, ignore precedence and margin edges, ties, competition, boundary signs, empty inputs, 100 randomized cases, official sample 34 TP / 100 FP / 33 FN / 6 ignored, report mismatch rejection, full synthetic and zero-prediction cell executions, saved artifacts, nonfinite rejection, unchanged baseline files, notebook synchronization.")


if __name__ == "__main__":
    main()
