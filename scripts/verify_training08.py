import ast
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tmp/training08_testdeps"))
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import lfilter

SOURCE_PATH = ROOT / "notebooks/cells/training08_chute04_signal_audit.py"
SOURCE = SOURCE_PATH.read_text(encoding="utf-8")


def load_defs(path, ns, names=None):
    nodes = [n for n in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef) and (names is None or n.name in names)]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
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
    spec = importlib.util.spec_from_file_location("verify8_evaluator", ROOT / "data/src/abc2027/evaluate.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    ns = dict(np=np, pd=pd, math=math, lfilter=lfilter, RATE_HZ=50.0, EMA_ALPHA=-np.expm1(-1 / 150), PREPROCESS={"ignore_margin_s": 2.0}, AUDIT7_CONFIG={"theta": 0.3})
    load_defs(ROOT / "notebooks/cells/training02_prepare_cache.py", ns)
    load_defs(ROOT / "notebooks/cells/training04_evaluation_pipeline.py", ns, {"decode_probabilities"})
    load_defs(ROOT / "notebooks/cells/training07_error_audit.py", ns, {"audit7_tables"})
    decoder = dict(high_threshold=0.35, low_threshold=0.2, merge_gap_s=0.2, min_duration_s=0.2, score="mean_probability_over_final_interval")
    serials = [29171, 29444, 30722]
    with tempfile.TemporaryDirectory(prefix="abc2027_audit8_") as folder:
        temp = Path(folder)
        data, baseline, cache, audit7 = [temp / name for name in ["data", "baseline", "cache", "audit7"]]
        for path in [baseline, cache, audit7, data / "src/abc2027", data / "streams/train", data / "streams/val"]:
            path.mkdir(parents=True)
        shutil.copy2(ROOT / "data/src/abc2027/evaluate.py", data / "src/abc2027/evaluate.py")
        event_specs = [("train_00", 6, 8, "Dataset 1", False), ("train_01", 7, 9, "Dataset 2", False),
                       ("val_00", 5, 7, "Dataset 1", False), ("val_00", 14, 16, "Dataset 1", False),
                       ("val_00", 24, 26, "Dataset 1", False), ("val_01", 6, 8, "Dataset 2", False),
                       ("val_01", 20, 22, "Dataset 2", False), ("val_00", 32, 33, "Dataset 1", True)]
        rows = []
        compositions = []
        for i, (sid, a, b, dataset, ignored) in enumerate(event_specs):
            event_id, source = f"{sid}_{i:04d}", f"falls/{dataset}/Chute04_{i}.json"
            rows.append(dict(stream_id=sid, event_id=event_id, t_start=a, t_end=b, fall_type="Chute04", ignore=ignored, quality="normal", needs_review=False, source_path=source, dataset=dataset))
            compositions.append(dict(stream_id=sid, segment_id=event_id, kind="fall", path=source, label="Chute04", dataset=dataset, t_start=a - 2, t_end=b + 4, source_t0=0.0, source_t1=b - a + 6))
        pd.DataFrame(rows).to_csv(data / "streams_events.csv", index=False)
        pd.DataFrame(compositions).to_csv(data / "streams_composition.csv", index=False)
        ground = [dict(g, gt_id=f"gt_{i:04d}") for i, g in enumerate(evaluator.load_ground_truth(data / "streams_events.csv", True))]
        rng = np.random.default_rng(2027)
        index, train_blocks = [], []
        all_features = {}
        for sid, count in [("train_00", 900), ("train_01", 1000), ("val_00", 2000), ("val_01", 2000)]:
            split = sid.split("_")[0]
            raw = rng.normal(0.001, 0.0001, size=(3, count, 368)).astype(np.float32)
            raw[:, 300:310] = raw[:, 299:300]
            features, _, _ = ns["feature_chunk"](raw)
            target = ns["frame_targets"](count, [g for g in ground if g["stream_id"] == sid])
            source = data / "streams" / split / f"stream_{sid.split('_')[1]}.h5"
            with h5py.File(source, "w") as f:
                f.create_dataset("cir", data=raw)
                f.create_dataset("t", data=np.arange(count) / 50)
                f.create_dataset("radar_serials", data=serials)
            fp, tp = cache / f"{sid}_features.npy", cache / f"{sid}_targets.npy"
            np.save(fp, features)
            np.save(tp, target)
            index.append(dict(stream_id=sid, split=split, frames=count, feature_path=str(fp), target_path=str(tp)))
            all_features[sid] = features
            if split == "train":
                train_blocks.append(features)
        scales = np.sqrt(np.square(np.concatenate(train_blocks).astype(np.float64)).mean(axis=(0, 3)))
        probabilities = {sid: np.full(2000, 0.001, dtype=np.float32) for sid in ["val_00", "val_01"]}
        for sid, a, b in [("val_00", 15.8, 18.8), ("val_00", 24.1, 26.1), ("val_01", 20, 22)]:
            probabilities[sid][round(a * 50):round(b * 50)] = 0.85
        predicted = [p for sid in sorted(probabilities) for p in ns["decode_probabilities"](probabilities[sid], sid, 50, decoder)]
        pd.DataFrame(predicted).to_csv(baseline / "best_val_predictions.csv", index=False)
        durations = {sid: 40.0 for sid in probabilities}
        valid = [dict(p, pred_id=f"pred_{i:04d}") for i, p in enumerate(evaluator.validate_predictions(baseline / "best_val_predictions.csv", durations))]
        val_ground = [g for g in ground if g["stream_id"].startswith("val_")]
        gt_table, _, _, _ = ns["audit7_tables"](evaluator, val_ground, valid, durations, probabilities, decoder, 50)
        gt_table.to_csv(audit7 / "ground_truth_audit.csv", index=False)
        report = evaluator.evaluate(val_ground, valid, durations)
        np.savez_compressed(baseline / "best_val_probabilities.npz", **probabilities)
        hashes = {name: hashlib.sha256((data / name).read_bytes()).hexdigest() for name in ["streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]}
        preprocess = dict(channels=["ema_residual", "frame_difference"], state_reset="stream_start_only", rate_hz=50.0, radar_serials=serials, ema_tau_s=3)
        manifest = {"metadata": {"train_rms": scales.tolist(), "source_sha256": hashes, "preprocess": preprocess, "streams": [{k: r[k] for k in ["stream_id", "split", "frames"]} for r in index]}}
        summary = dict(best_epoch=12, best_model_sha256="synthetic_only", decoder=decoder, report=report)
        for name, value in [("manifest.json", manifest), ("summary.json", summary), ("best_val_report.json", report)]:
            (baseline / name).write_text(json.dumps(value), encoding="utf-8")
        settings = dict(baseline_directory=str(baseline), artifact_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in baseline.iterdir()}, source_sha256=hashes, best_epoch=12, model_sha256="synthetic_only", decoder=decoder)
        (audit7 / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
        protected = [p for folder in [data, baseline, cache, audit7] for p in folder.rglob("*") if p.is_file()]
        before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
        run = dict(DATA_ROOT=data, cache_index=pd.DataFrame(index), AUDIT7_DIR=audit7)
        with redirect_stdout(io.StringIO()):
            exec(compile(SOURCE, str(SOURCE_PATH), "exec"), run)
        assert len(run["audit8_selection"]) == 6
        assert run["audit8_selection"]["split"].value_counts().to_dict() == {"val": 4, "train": 2}
        assert not run["audit8_selection"]["gt_id"].duplicated().any()
        assert run["audit8_checks"]["cache_delta_max_abs_error"].max() == 0
        assert run["audit8_checks"]["target_matches"].all()
        assert run["audit8_recall"].iloc[0]["tp"] == 2 and run["audit8_recall"].iloc[0]["fn"] == 3
        out = run["AUDIT8_DIR"]
        assert len(list(out.glob("*.png"))) == 6 and len(list(out.glob("*.npz"))) == 6
        assert len(list(out.glob("*.csv"))) == 6 and (out / "settings.json").is_file()
        for w in run["audit8_windows"]:
            case = w["case"]
            with np.load(out / f"case_{case['case_id']}_{case['gt_id']}.npz") as saved:
                assert np.array_equal(saved["raw"], w["raw"])
                assert np.array_equal(saved["cached_features"], w["features"])
                assert len(saved["probability"]) == (0 if case["split"] == "train" else len(saved["time_s"]))
        assert before == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
        keep = ROOT / "tmp/training08_verification"
        keep.mkdir(parents=True, exist_ok=True)
        for number in [0, 4]:
            case = run["audit8_windows"][number]["case"]
            shutil.copy2(out / f"case_{case['case_id']}_{case['gt_id']}.png", keep / ("val_example.png" if number == 0 else "train_example.png"))
        case = run["audit8_windows"][0]["case"]
        row = run["audit8_cache"][case["stream_id"]]
        reader = lambda: run["audit8_read_window"](case, row, data, scales, ground, 50.0, 2.0, serials)
        fp = Path(row["feature_path"])
        good_features = np.load(fp)
        bad_features = good_features.copy()
        bad_features[round(case["t_start"] * 50), 0, 1, 0] += 1
        np.save(fp, bad_features)
        try:
            reader()
        except AssertionError:
            pass
        else:
            raise AssertionError("Corrupt delta cache accepted")
        np.save(fp, good_features)
        tp = Path(row["target_path"])
        good_targets = np.load(tp)
        bad_targets = good_targets.copy()
        bad_targets[round(case["t_start"] * 50)] = 0
        np.save(tp, bad_targets)
        try:
            reader()
        except AssertionError:
            pass
        else:
            raise AssertionError("Corrupt target cache accepted")
        np.save(tp, good_targets)
        h5 = data / "streams" / case["split"] / f"stream_{case['stream_id'].split('_')[1]}.h5"
        frame = round(case["t_start"] * 50)
        with h5py.File(h5, "r+") as f:
            f["t"][frame] += 0.02
        try:
            reader()
        except ValueError:
            pass
        else:
            raise AssertionError("Shifted timestamp accepted")
        with h5py.File(h5, "r+") as f:
            f["t"][frame] = frame / 50
        run["AUDIT8_CONFIG"].update(pre_s=100, post_s=100)
        full = reader()
        assert full["checks"]["frames"] == row["frames"]
        assert full["checks"]["window_start_s"] == 0
        assert full["checks"]["cache_delta_max_abs_error"] == 0
    notebook = json.loads((ROOT / "notebooks/02_Training_Colab.ipynb").read_text(encoding="utf-8"))
    assert len(notebook["cells"]) == 8
    assert all(c["outputs"] for c in notebook["cells"][:7])
    assert not notebook["cells"][7]["outputs"]
    assert "".join(notebook["cells"][7]["source"]) == SOURCE
    assert not any(line.lstrip().startswith("#") for line in SOURCE.splitlines())
    print("PASS: full cell with real synthetic HDF5 and continuous EMA cache; deterministic 4 val + 2 train selection; official matching and metadata; timestamp/raw-delta/target alignment; saved arrays/figures/tables; unchanged inputs; corrupted cache/target/timestamps rejected; clipped stream edges; notebook sources and previous outputs preserved.")


if __name__ == "__main__":
    main()
