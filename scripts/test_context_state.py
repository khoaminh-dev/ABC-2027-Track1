"""Synthetic CPU contracts, actual architecture and official evaluator; no claimed GPU score."""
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
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tmp/training08_testdeps"))
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from build_context_state import sources, read, trainer_source, inference_library, DESTINATION
from verify_training06 import load_definitions


def rejects(fn, error=ValueError):
    try:
        fn()
    except error:
        return
    raise AssertionError("Expected failure")


def close(ds):
    for m in list(ds.features.values()) + list(ds.targets.values()):
        m._mmap.close()


def test_features(ns):
    rng = np.random.default_rng(3)
    n = 850
    raw = rng.normal(size=(3, n, 368)).astype(np.float32)
    feature, _, _ = ns["feature_chunk"](raw)
    b, e = ns["ctx_reduce"](raw, feature, np.ones((3, 2)))
    d, names = ns["ctx_descriptors"](b, e)
    assert d.shape == (n, 129) and len(names) == 129 and np.isfinite(d).all()
    b2, e2 = b.copy(), e.copy()
    b2[700:] += 200
    e2[700:] *= 200
    changed, _ = ns["ctx_descriptors"](b2, e2)
    np.testing.assert_array_equal(d[:500], changed[:500])
    assert not np.allclose(d[650:], changed[650:])
    # Direct half-open window arithmetic, including first and last frame.
    v = np.arange(17, dtype=np.float64)[:, None]
    for future in [False, True]:
        actual, coverage = ns["ctx_interval_mean"](v, 5, future)
        for t in range(len(v)):
            segment = v[t:min(len(v), t+5)] if future else v[max(0, t-5):t]
            np.testing.assert_allclose(actual[t], segment.mean(0) if len(segment) else 0)
            assert coverage[t] == len(segment) / 5
    constant, _ = ns["ctx_descriptors"](np.ones((n, 3, 4)), np.zeros((n, 3, 2, 4)))
    assert np.isfinite(constant).all()
    change_cols = [i for i, name in enumerate(names) if "profile_change" in name or "profile_variance" in name]
    assert np.max(np.abs(constant[:, change_cols])) == 0
    scaler = ns["ctx_fit_scaler"]([d[:300], d[300:500]])
    np.testing.assert_allclose(scaler["mean"], d[:500].astype(np.float64).mean(0), atol=1e-12)
    assert scaler["train_frames"] == 500
    assert scaler == ns["ctx_fit_scaler"]([changed[:300], changed[300:500]])
    assert np.max(np.abs(ns["ctx_standardize"](d * 1e9, scaler))) <= 8
    rejects(lambda: ns["ctx_descriptors"](b, -e))
    print("PASS feature windows/locality/edge handling, finite flat signals, train-only scaler math")


def main():
    torch.set_num_threads(2)
    code = sources()
    nb = json.loads(DESTINATION.read_text(encoding="utf-8"))
    assert ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"] == code
    for source in code:
        ast.parse(source)
    ast.parse(inference_library())
    originals = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / "notebooks").rglob("*.ipynb") if p != DESTINATION}
    # Verify backup bootstrap is stable across multiple runtime restorations.
    boot = {}
    exec(compile(ast.Module(body=ast.parse(code[0]).body[:3], type_ignores=[]), "bootstrap", "exec"), boot)
    source = boot["CTX_REPRODUCTION_SOURCE"]
    ast.parse(source)
    boot2 = {}
    exec(compile(ast.Module(body=ast.parse(source).body[:3], type_ignores=[]), "bootstrap", "exec"), boot2)
    assert source == boot2["CTX_REPRODUCTION_SOURCE"]
    spec = importlib.util.spec_from_file_location("official", ROOT / "data/src/abc2027/evaluate.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    with tempfile.TemporaryDirectory(prefix="abc_ctx_test_") as tmp:
        root = Path(tmp)
        data, runtime, session = root / "data", root / "runtime", root / "session"
        runtime.mkdir()
        session.mkdir()
        (data / "src/abc2027").mkdir(parents=True)
        for name in ["streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]:
            shutil.copyfile(ROOT / "data" / name, data / name)
        rows, ground = [], []
        for split, n in [("train", 1050), ("val", 437)]:
            sid = split + "_00"
            directory = data / "streams" / split
            directory.mkdir(parents=True)
            raw = np.random.default_rng(10).normal(0, .01, (3, n, 368)).astype(np.float32)
            raw[:, 120:180] *= 3
            with h5py.File(directory / "stream_00.h5", "w") as handle:
                handle["cir"] = raw
                handle["t"] = np.arange(n) / 50
                handle["radar_serials"] = [29171, 29444, 30722]
            rows.append({"stream_id": sid, "split": split, "frames": n})
            ground.extend([{"stream_id": sid, "t_start": 2.4, "t_end": 3.6, "ignore": False},
                           {"stream_id": sid, "t_start": 6., "t_end": 6.6, "ignore": True}])
        ns = dict(Path=Path, np=np, pd=pd, torch=torch, nn=nn, F=F, Dataset=Dataset, DataLoader=DataLoader,
                  math=math, copy=copy, hashlib=hashlib, json=json, platform=platform, h5py=h5py, tempfile=tempfile,
                  importlib=importlib, plt=plt, DATA_ROOT=data, RUN_DIR=session, DEVICE=torch.device("cpu"), SEED=2027,
                  stream_table=pd.DataFrame(rows), gt_records=ground, official_evaluator=evaluator,
                  PRED_COLUMNS=["stream_id", "t_start", "t_end", "score"],
                  display=lambda x: None, CTX_IMPLEMENTATION_SHA256="synthetic_v1", CTX_SEEDS=[2027, 3407], CTX_EPOCHS=2,
                  CTX_CODE_BUNDLE=boot["CTX_CODE_BUNDLE"], CTX_REPRODUCTION_SOURCE=source,
                  CTX_OLD_SELECTED=root / "absent", CTX_INFERENCE_LIBRARY=inference_library())
        with redirect_stdout(io.StringIO()):
            exec(code[1].replace('Path("/content")', f'Path({str(runtime)!r})'), ns)
            exec(code[2], ns)
        context_hashes = {sid: ns["ign_file_sha"](path) for sid, path in ns["CTX_PATHS"].items()}
        with redirect_stdout(io.StringIO()):
            exec(code[2], ns)
        assert context_hashes == {sid: ns["ign_file_sha"](path) for sid, path in ns["CTX_PATHS"].items()}
        assert ns["CTX_SCALER"]["train_frames"] == 1050
        test_features(ns)
        load_definitions(ROOT / "notebooks/cells/training03_model_smoke.py", ns, True)
        exec(read("context_state_model.py"), ns)
        load_definitions(ROOT / "notebooks/cells/training04_evaluation_pipeline.py", ns, True)
        prediction = code[4][code[4].rindex("@torch.inference_mode()"):]
        exec(prediction, ns)
        assert evaluator.RATE_HZ == 50
        contract = ns["run_evaluation_contract_tests"](session)
        assert contract["status"].eq("PASS").all()
        cfg = dict(ns["MODEL_CONFIG"])
        torch.manual_seed(21)
        original = ns["BaseFallTemporalNet"](cfg)
        torch.manual_seed(21)
        control = ns["ContextFallNet"]({**cfg, "use_context": False})
        assert ns["state_fingerprint"](original) == ns["state_fingerprint"](control)
        assert sum(p.numel() for p in original.parameters()) == 327213
        x, context = torch.randn(1, 3, 2, 40, 368), torch.randn(1, 129, 40)
        original.eval(); control.eval()
        torch.testing.assert_close(original(x), control(x, context), atol=0, rtol=0)
        fused = ns["ContextFallNet"]({**cfg, "use_context": True, "context_features": 129})
        fused(x, context).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in fused.parameters())
        assert any(p.grad.abs().sum() > 0 for p in fused.context_encoder.parameters())
        print("PASS real baseline equivalence (327213 params), context forward/backward gradients")
        base_ds = ns["BaseStreamWindowDataset"](ns["cache_index"], ground, "train", ns["TRAIN_RMS"], 8, 7)
        new_ds = ns["ContextWindowDataset"](ns["cache_index"], ground, "train", ns["TRAIN_RMS"], 8, 7)
        for epoch in [0, 1]:
            base_ds.set_epoch(epoch); new_ds.set_epoch(epoch)
            for i in range(8):
                a, b = base_ds[i], new_ds[i]
                assert a["core_start"] == b["core_start"] and a["stream_id"] == b["stream_id"]
                torch.testing.assert_close(a["x"], b["x"], atol=0, rtol=0)
                torch.testing.assert_close(a["y"], b["y"], atol=0, rtol=0)
                assert b["context"].shape == (129, 400)
        edge = new_ds._window("train_00", -100, 200, "grid")
        assert (edge["context"][:, :100] == 0).all()
        close(base_ds); close(new_ds)
        logits = torch.zeros(1, 400, requires_grad=True)
        target = torch.zeros(1, 200, dtype=torch.long)
        target[:, 50:80] = -1
        ns["masked_core_bce"](logits, target).backward()
        assert (logits.grad[:, :100] == 0).all() and (logits.grad[:, 150:180] == 0).all() and (logits.grad[:, 300:] == 0).all()
        print("PASS sampler/targets unchanged, edge alignment and ignored loss mask")
        # Small actual CNN/TCN, not a mocked training loop; runs in seconds on CPU.
        ns["CTX_BASE_MODEL_CONFIG"].update(range_channels=[2, 3, 4], hidden_channels=8, temporal_dilations=[1], pooled_range_bins=2)
        ns.update(model=None, val_loader=None, VAL_DURATIONS={"val_00": 437/50}, VAL_GT=[g for g in ground if g["stream_id"] == "val_00"],
                  PRED_COLUMNS=["stream_id", "t_start", "t_end", "score"],
                  events=pd.DataFrame([{**g, "fall_type": "Chute04", "dataset": "synthetic"} for g in ground]))
        exec(trainer_source(), ns)
        ns["FIT_CONFIG"].update(samples_per_epoch=4, batch_size=2, warmup_epochs=1)
        with redirect_stdout(io.StringIO()):
            exec(read("context_state_train.py"), ns)
            exec(read("context_state_report.py"), ns)
            exec(read("context_state_inference.py"), ns)
        assert len(ns["CTX_RUNS"]) == 4 and len(ns["CTX_LEADERBOARD"]) == 12
        reference = torch.load(ns["CTX_RUNS"]["context_s3407"]["directory"] / "last.pt", weights_only=True)
        ns["MODEL_CONFIG"] = ns["CTX_MODEL_CONFIGS"]["context"]
        interrupted = root / "interrupted"
        interrupted.mkdir()
        original_save = ns["atomic_torch_save"]
        def interrupt(payload, path):
            original_save(payload, path)
            if Path(path).name == "last.pt" and payload["completed_epoch"] == 1:
                raise KeyboardInterrupt()
        ns["atomic_torch_save"] = interrupt
        with redirect_stdout(io.StringIO()):
            rejects(lambda: ns["fit_context"](reference["fit_config"], [ns["CTX_D08"]], interrupted), KeyboardInterrupt)
        ns["atomic_torch_save"] = original_save
        with redirect_stdout(io.StringIO()):
            ns["fit_context"](reference["fit_config"], [ns["CTX_D08"]], interrupted, interrupted / "last.pt")
        resumed = torch.load(interrupted / "last.pt", weights_only=True)
        for k in reference["model_state"]:
            torch.testing.assert_close(reference["model_state"][k], resumed["model_state"][k], atol=0, rtol=0)
        assert [r["train_loss"] for r in reference["history"]] == [r["train_loss"] for r in resumed["history"]]
        with redirect_stdout(io.StringIO()):
            ns["fit_context"](reference["fit_config"], [ns["CTX_D08"]], interrupted, interrupted / "last.pt")
            rejects(lambda: ns["fit_context"]({**reference["fit_config"], "seed": 9}, [ns["CTX_D08"]], interrupted, interrupted / "last.pt"))
        assert torch.load(interrupted / "last.pt", weights_only=True)["optimizer_steps"] == 4
        print("PASS four paired CPU runs, official metrics/reports/export, exact interrupted resume, completed skip")
        # Load the standalone exported module in a fresh namespace, not training globals.
        bundle_dir = ns["CTX_SELECTED_DIR"]
        spec = importlib.util.spec_from_file_location("exported_context", bundle_dir / "context_inference.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        bundle = module.ctx_load_bundle(bundle_dir, "cpu")
        with redirect_stdout(io.StringIO()):
            probabilities = module.ctx_predict_folder(bundle, data / "streams/val", root / "inference.csv", batch_size=2)
        with np.load(bundle_dir / "validation_probabilities.npz") as saved:
            np.testing.assert_allclose(saved["val_00"], probabilities["val_00"], atol=2e-6, rtol=1e-5)
        evaluator.validate_predictions(root / "inference.csv", {"val_00": 437/50})
        rejects(lambda: module.ctx_predict_folder(bundle, data / "streams/val", root / "inference.csv"), FileExistsError)
        (bundle_dir / "member_00.pt").write_bytes(b"corrupt")
        rejects(lambda: module.ctx_load_bundle(bundle_dir, "cpu"), IOError)
        print("PASS standalone restore + unlabeled H5 inference matches training probabilities; corruption rejected")
        first_cache = ns["CTX_CACHE_DRIVE"] / "train_00.npy"
        first_cache.write_bytes(b"corrupt")
        with redirect_stdout(io.StringIO()):
            rejects(lambda: exec(code[2], ns), IOError)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == h for p, h in originals.items())
    print("PASS notebook/source parity, stable Run-all backup, original notebooks preserved, context cache reuse/corruption")
    print("NOT TESTED: real GPU convergence, Drive transport, improvement over .81771, real historical artifacts")


if __name__ == "__main__":
    main()
