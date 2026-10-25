"""End-to-end synthetic fixture for the frozen ensemble notebook."""
import ast
import copy
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import platform
import random
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tmp/training08_testdeps"))
sys.path.insert(0, str(ROOT / "scripts"))
import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from scipy.signal import lfilter
from build_baseline_latest import sources, definitions, read
from verify_training06 import load_definitions


def main():
    torch.set_num_threads(2)
    code = sources()
    nb = json.loads((ROOT / "notebooks/baselines/02_ensemble_08177_restore.ipynb").read_text(encoding="utf-8"))
    assert ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"] == code
    for source in code:
        ast.parse(source)
    protected = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT / "notebooks/experiments/01_cnn_tcn_sweep.ipynb", ROOT / "notebooks/baselines/01_historical_072_train.ipynb", ROOT / "notebooks/experiments/02_ignored_supervision.ipynb"]}
    with tempfile.TemporaryDirectory(prefix="abc_latest_") as tmp:
        root = Path(tmp)
        data = root / "data"
        selected = root / "old_study/selected_pipeline"
        selected.mkdir(parents=True)
        output = root / "result"
        output.mkdir()
        runtime = root / "runtime"
        runtime.mkdir()
        (data / "src/abc2027").mkdir(parents=True)
        shutil.copyfile(ROOT / "data/src/abc2027/evaluate.py", data / "src/abc2027/evaluate.py")
        pd.DataFrame([{"stream_id": sid, "event_id": sid + "_event", "t_start": 2., "t_end": 5.,
                       "fall_type": "Chute04", "ignore": False, "quality": "normal", "needs_review": False,
                       "dataset": "Dataset 1"} for sid in ["train_00", "val_00"]]).to_csv(data / "streams_events.csv", index=False)
        (data / "streams_composition.csv").write_text("synthetic\n", encoding="utf-8")
        rows = []
        for split, n in [("train", 401), ("val", 437)]:
            directory = data / "streams" / split
            directory.mkdir(parents=True)
            raw = np.random.default_rng(3).normal(scale=.01, size=(3, n, 368)).astype(np.float32)
            with h5py.File(directory / "stream_00.h5", "w") as handle:
                handle["cir"] = raw
                handle["t"] = np.arange(n) / 50
                handle["radar_serials"] = [29171, 29444, 30722]
            rows.append({"stream_id": split + "_00", "split": split, "frames": n})
        ns = dict(Path=Path, datetime=datetime, timezone=timezone, hashlib=hashlib, importlib=importlib,
                  json=json, platform=platform, random=random, re=re, h5py=h5py, np=np, pd=pd, torch=torch,
                  nn=nn, math=math, time=time, Dataset=Dataset, DataLoader=DataLoader, lfilter=lfilter,
                  DATA_ROOT=data, PROJECT_DIR=root, SELECTED_DIR=selected, LATEST_DIR=output,
                  DEVICE=torch.device("cpu"), LATEST_BATCH_SIZE=8, LATEST_IMPLEMENTATION_SHA256="synthetic",
                  display=lambda value: None, PRED_COLUMNS=["stream_id", "t_start", "t_end", "score"])
        load_definitions(ROOT / "notebooks/cells/baseline_latest_setup.py", ns)
        load_definitions(ROOT / "notebooks/cells/training03_model_smoke.py", ns, True)
        load_definitions(ROOT / "notebooks/cells/training02_prepare_cache.py", ns)
        load_definitions(ROOT / "notebooks/cells/training04_evaluation_pipeline.py", ns, True)
        spec = importlib.util.spec_from_file_location("fixture_evaluator", data / "src/abc2027/evaluate.py")
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
        ns["official_evaluator"] = evaluator
        pre = {"rate_hz": 50., "ema_tau_s": 3., "chunk_frames": 128, "radar_serials": [29171, 29444, 30722]}
        ns.update(PREPROCESS=pre, TRAIN_RMS=np.ones((3, 2)), RATE_HZ=50., EMA_ALPHA=-np.expm1(-1 / 150))
        feature, _, _ = ns["feature_chunk"](raw)
        feature_path = root / "reference_features.npy"
        target_path = root / "reference_targets.npy"
        np.save(feature_path, feature)
        np.save(target_path, np.zeros(len(feature), dtype=np.int8))
        index = pd.DataFrame([dict(stream_id="val_00", split="val", frames=len(feature), feature_path=str(feature_path), target_path=str(target_path))])
        ds = ns["StreamWindowDataset"](index, [], "val", ns["TRAIN_RMS"])
        loader = DataLoader(ds, batch_size=8)
        members = []
        summed = np.zeros(len(feature), dtype=np.float64)
        names = ["s3407_pw1_drop0.15", "s2027_pw1.5_drop0.15", "s3407_pw2_drop0.15", "s2027_pw1_drop0.15"]
        for i, name in enumerate(names):
            config = {**ns["MODEL_CONFIG"], "pos_weight": [1., 1.5, 2., 1.][i]}
            torch.manual_seed(i)
            net = ns["FallTemporalNet"](config)
            with torch.no_grad():
                net.head[-1].bias.fill_(5.)
                p, _ = ns["predict_full_streams"](net, loader, index, torch.device("cpu"))
            model_hash = ns["state_fingerprint"](net)
            metadata = {"model": config, "preprocess": pre, "train_rms": ns["TRAIN_RMS"].tolist(),
                        "streams": sorted(rows, key=lambda r: r["stream_id"]),
                        "source_sha256": {n: ns["latest_sha"](data / n) for n in ["streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]}}
            signature = hashlib.sha256(json.dumps(metadata, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
            checkpoint = {"model_config": config, "model_state": net.state_dict(), "model_sha256": model_hash,
                          "epoch": i + 1, "preprocess": pre, "train_rms": ns["TRAIN_RMS"].tolist(),
                          "probabilities": {sid: torch.from_numpy(v) for sid, v in p.items()}, "signature": signature}
            torch.save(checkpoint, selected / (name + ".pt"))
            members.append({"run_id": name, "weight": .25, "epoch": i + 1, "checkpoint": name + ".pt", "model_sha256": model_hash})
            summed += .25 * p["val_00"].astype(np.float64)
        for mapping in [*ds.features.values(), *ds.targets.values()]:
            mapping._mmap.close()
        decoder = {"high_threshold": .8, "low_threshold": .3, "merge_gap_s": .4, "min_duration_s": .2,
                   "score": "mean_probability_over_final_interval", "status": "synthetic"}
        probability = summed.astype(np.float32)
        np.savez_compressed(selected / "validation_probabilities.npz", val_00=probability)
        pred = ns["decode_probabilities"](probability, "val_00", 50., decoder)
        gt = [g for g in evaluator.load_ground_truth(data / "streams_events.csv", ignore_flagged=True) if g["stream_id"] == "val_00"]
        report = ns["write_and_score_events"](pred, gt, {"val_00": len(feature) / 50}, selected / "validation_predictions.csv")
        pipeline = {"candidate": "ensemble_35", "members": members, "preprocess": pre, "decoder": decoder, "report": report}
        ns["latest_json"](pipeline, selected / "pipeline.json")
        ns["PIPELINE"] = pipeline
        ns["required"] = [selected / n for n in ["pipeline.json", "validation_probabilities.npz", "validation_predictions.csv"]]
        ns["required"] += [data / n for n in ["streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]]
        fixture_code = code[1].replace("EXPECTED_SCORE = 0.8177083333333334", f"EXPECTED_SCORE = {report['ranking_score']['f1_mean']!r}")
        with redirect_stdout(io.StringIO()):
            exec(fixture_code, ns)
            exec(code[2].replace('Path("/content")', f'Path({str(runtime)!r})'), ns)
            exec(code[3], ns)
            fixture_bundle = ast.literal_eval(ast.parse(code[0]).body[0].value)
            ns["LATEST_NOTEBOOK_SOURCES"] = fixture_bundle
            exec(code[4], ns)
            csv = ns["latest_predict_folder"](data / "streams/val", "test")
        assert ns["LATEST_VERIFIED"]
        np.testing.assert_array_equal(ns["FRESH_VAL_PROBABILITIES"]["val_00"], probability)
        assert ns["FRESH_REPORT"] == report
        assert set(pd.read_csv(csv)["stream_id"]) == {"test_00"}
        saved_nb = json.loads((output / "RESTORE_BASELINE_LATEST.ipynb").read_text(encoding="utf-8"))
        for c in saved_nb["cells"]:
            if c["cell_type"] == "code":
                ast.parse(''.join(c["source"]))
        assert (output / "artifact_manifest.json").exists()
        for m in members:
            assert ns["latest_sha"](selected / m["checkpoint"]) == ns["latest_sha"](output / "selected_pipeline" / m["checkpoint"])
        old_pipeline = copy.deepcopy(ns["PIPELINE"])
        ns["PIPELINE"]["decoder"]["high_threshold"] = .35
        try:
            with redirect_stdout(io.StringIO()):
                exec(fixture_code, ns)
        except ValueError:
            pass
        else:
            raise AssertionError("Wrong decoder accepted")
        ns["PIPELINE"] = old_pipeline
        for p in (root / "feature_caches").glob("*/features.npy"):
            p.write_bytes(b"corrupt")
        try:
            ns["latest_predict_h5"](data / "streams/val/stream_00.h5")
        except IOError:
            pass
        else:
            raise AssertionError("Corrupt cache accepted")
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == h for p, h in protected.items())
    print("PASS: notebook syntax/source parity; main, baseline and ignored notebook unchanged")
    print("PASS: real 327213-parameter model x4; frozen train RMS; official evaluator; signature/weight guards")
    print("PASS: raw CIR/chunked EMA/cache -> original window inference parity, including stream edges")
    print("PASS: exact synthetic member/ensemble probabilities, CSV intervals and evaluator report")
    print("PASS: Drive-style export and restore notebook compile; unlabeled test-folder CSV; cache reuse")
    print("PASS: decoder mismatch and corrupt persistent cache rejected")
    print("Not tested: actual historical checkpoint on Drive, real GPU parity or the 0.81771 score")


if __name__ == "__main__":
    main()
