"""Synthetic CPU tests; never train on the real development data."""
import ast
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import platform
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tmp/training08_testdeps"))
sys.path.insert(0, str(ROOT / "scripts"))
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
from build_ignored_supervision import sources, trainer_source, read
from verify_training06 import load_definitions, ToyFitNet


def fails(fn, error=ValueError):
    try:
        fn()
    except error:
        return
    raise AssertionError("Expected rejection")


def test_cache(code):
    with tempfile.TemporaryDirectory(prefix="abc_ignored_cache_") as tmp:
        root = Path(tmp)
        data = root / "data"
        runtime = root / "runtime"
        runtime.mkdir()
        records, rows, raw_by_id = [], [], {}
        for split, n, scale in [("train", 4100, 1.), ("val", 423, 50.)]:
            directory = data / "streams" / split
            directory.mkdir(parents=True)
            sid = split + "_00"
            raw = (np.random.default_rng(12).normal(size=(3, n, 368)) * scale).astype(np.float32)
            raw_by_id[sid] = raw
            with h5py.File(directory / "stream_00.h5", "w") as handle:
                handle["cir"] = raw
            rows.append({"stream_id": sid, "split": split, "frames": n})
            records.append({"stream_id": sid, "t_start": 2., "t_end": 3., "ignore": split == "val"})
        (data / "streams_events.csv").write_text("synthetic", encoding="utf-8")
        ns = dict(DATA_ROOT=data, RUN_DIR=root, stream_table=pd.DataFrame(rows), gt_records=records,
                  Path=Path, hashlib=hashlib, json=json, np=np, pd=pd, h5py=h5py,
                  official_evaluator=type("Evaluator", (), {"IGNORE_MARGIN_S": 2.})(), display=lambda value: None)
        cache_source = code.replace('Path("/content")', f'Path({str(runtime)!r})')
        with redirect_stdout(io.StringIO()):
            exec(cache_source, ns)
        rms = ns["TRAIN_RMS"].copy()
        expected, _, _ = ns["feature_chunk"](raw_by_id["train_00"])
        np.testing.assert_allclose(rms, np.sqrt(np.square(expected, dtype=np.float64).sum(axis=(0, 3)) / (4100 * 368)), atol=1e-12, rtol=1e-12)
        cached = np.load(ns["CACHE_DIR"] / "train_00_features.npy")
        np.testing.assert_array_equal(cached, expected)
        before = ns["ign_file_sha"](ns["IGN_CACHE_DRIVE"] / "train_00_features.npy")
        with redirect_stdout(io.StringIO()):
            exec(cache_source, ns)
        np.testing.assert_array_equal(rms, ns["TRAIN_RMS"])
        assert before == ns["ign_file_sha"](ns["IGN_CACHE_DRIVE"] / "train_00_features.npy")
        (ns["IGN_CACHE_DRIVE"] / "val_00_targets.npy").write_bytes(b"corrupt")
        with redirect_stdout(io.StringIO()):
            fails(lambda: exec(cache_source, ns), IOError)


def main():
    torch.set_num_threads(2)
    nb = json.loads((ROOT / "notebooks/experiments/02_ignored_supervision.ipynb").read_text(encoding="utf-8"))
    code = sources()
    assert ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"] == code
    for source in code:
        ast.parse(source)
    test_cache(code[1])
    spec = importlib.util.spec_from_file_location("official", ROOT / "data/src/abc2027/evaluate.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    originals = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT / "notebooks/experiments/01_cnn_tcn_sweep.ipynb", ROOT / "notebooks/baselines/01_historical_072_train.ipynb", ROOT / "notebooks/analysis/02_fall_error_analysis.ipynb"]}
    with tempfile.TemporaryDirectory(prefix="abc_ignored_") as tmp:
        run = Path(tmp)
        data = run / "data"
        data.mkdir()
        (data / "src/abc2027").mkdir(parents=True)
        for name in ["streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]:
            (data / name).write_bytes((ROOT / "data" / name).read_bytes())
        ns = dict(torch=torch, nn=nn, F=F, Dataset=Dataset, DataLoader=DataLoader, np=np, pd=pd, Path=Path, math=math,
                  json=json, hashlib=hashlib, platform=platform, plt=plt, TRAIN_RMS=np.ones((3, 2)),
                  RUN_DIR=run, DATA_ROOT=data, DEVICE=torch.device("cpu"), SEED=2027, RATE_HZ=50.,
                  PREPROCESS={"version": "synthetic", "cache_dir": str(run), "ignore_margin_s": 2.},
                  official_evaluator=evaluator, display=lambda value: None,
                  PRED_COLUMNS=["stream_id", "t_start", "t_end", "score"], IGN_IMPLEMENTATION_SHA256="synthetic_v1",
                  IGN_RAW_HASHES={"synthetic": "test"}, IGN_SEEDS=[2027, 3407], IGN_WEIGHTS=[0., .25, .5, 1.],
                  IGN_EPOCHS=2, IGN_STUDY_TAG="synthetic", IGN_CACHE_DRIVE=run)
        load_definitions(ROOT / "notebooks/cells/training02_prepare_cache.py", ns)
        load_definitions(ROOT / "notebooks/cells/training03_model_smoke.py", ns, True)
        load_definitions(ROOT / "notebooks/cells/training04_evaluation_pipeline.py", ns, True)
        load_definitions(ROOT / "notebooks/cells/ignored_supervision_cache.py", ns)
        rows, ground = [], []
        for sid, frames in [("train_00", 1700), ("train_01", 1750), ("val_00", 615), ("val_01", 237)]:
            ranges = [(450, 530, False), (750, 850, True), (500, 550, True)] if sid.startswith("train") else [(100, 160, False), (190, 220, True)]
            records = [{"stream_id": sid, "t_start": a / 50, "t_end": b / 50, "ignore": ignored} for a, b, ignored in ranges]
            ground.extend(records)
            x = np.zeros((frames, 3, 2, 368), dtype=np.float32)
            for a, b, _ in ranges:
                x[a:b, :, 0, 0] = 2
            y = ns["frame_targets"](frames, records)
            fx, fy = run / f"{sid}_x.npy", run / f"{sid}_y.npy"
            np.save(fx, x)
            np.save(fy, y)
            rows.append(dict(split=sid.split("_")[0], stream_id=sid, frames=frames, feature_path=str(fx), target_path=str(fy)))
        index = pd.DataFrame(rows)
        ns.update(cache_index=index, gt_records=ground,
                  events=pd.DataFrame([{**g, "fall_type": "Chute04", "dataset": "Dataset 1", "quality": "low" if g["ignore"] else "normal", "needs_review": False} for g in ground]),
                  VAL_DURATIONS={r["stream_id"]: r["frames"] / 50 for r in rows if r["split"] == "val"},
                  VAL_GT=[g for g in ground if g["stream_id"].startswith("val_")])
        ns["FallTemporalNet"] = ToyFitNet
        ns["model"] = None
        val_ds = ns["StreamWindowDataset"](index, ground, "val", ns["TRAIN_RMS"])
        ns["val_loader"] = DataLoader(val_ds, batch_size=8)
        exec(read("ignored_supervision_common.py"), ns)
        exec(trainer_source(), ns)
        ns["FIT_CONFIG"].update(samples_per_epoch=16, batch_size=8, warmup_epochs=1,
                                learning_rate=.005, minimum_learning_rate=.0005)
        with redirect_stdout(io.StringIO()):
            exec(read("ignored_supervision_prepare.py"), ns)
        train_index, train_gt = ns["IGN_TRAIN_INDEX"], ns["IGN_TRAIN_GT"]
        cls = ns["IgnoredTrainDataset"]
        fails(lambda: cls(index, ground, "train", ns["TRAIN_RMS"]))
        fails(lambda: cls(train_index, ground, "train", ns["TRAIN_RMS"]))
        fails(lambda: cls(train_index, train_gt, "val", ns["TRAIN_RMS"]))
        fails(lambda: cls(train_index, train_gt, "train", ns["TRAIN_RMS"], ignored_weight=-1))
        mask, overlap = ns["ign_masks"]("train_00", 1700, [g for g in train_gt if g["stream_id"] == "train_00"])
        assert mask[750:850].all() and not mask[500:530].any() and overlap[500:530].all()
        assert not mask[650:750].any() and not mask[850:950].any()
        original = ns["StreamWindowDataset"](train_index, train_gt, "train", ns["TRAIN_RMS"], 64, 2027)
        opened = [original]
        ignored_seen = 0
        try:
            for weight in [0., .25, .5, 1.]:
                ds = cls(train_index, train_gt, "train", ns["TRAIN_RMS"], 64, 2027, weight)
                opened.append(ds)
                for epoch in [0, 1]:
                    ds.set_epoch(epoch)
                    original.set_epoch(epoch)
                    for i in range(64):
                        a, b = original[i], ds[i]
                        assert (a["stream_id"], a["core_start"]) == (b["stream_id"], b["core_start"]) == ns["ign_sample_location"](original, i)
                        torch.testing.assert_close(a["x"], b["x"], atol=0, rtol=0)
                        if weight == 0:
                            torch.testing.assert_close(a["y"], b["y"], atol=0, rtol=0)
                        else:
                            m = b["ignored_core"]
                            ignored_seen += int(m.sum())
                            assert torch.all(b["y"][m] == 1) and torch.all(b["loss_weight"][m] == weight)
                            torch.testing.assert_close(a["y"][~m], b["y"][~m], atol=0, rtol=0)
            assert ignored_seen > 0
        finally:
            for ds in opened:
                ns["ign_close"](ds)
        logits = torch.zeros((1, 400), requires_grad=True)
        target = torch.zeros((1, 200), dtype=torch.long)
        target[:, 20:40] = 1
        target[:, 60:80] = -1
        weights = (target >= 0).float()
        weights[:, 20:40] = .25
        loss = ns["ignored_core_bce"](logits, target, weights)
        assert abs(loss.item() - math.log(2)) < 1e-6
        loss.backward()
        assert (logits.grad[:, :100] == 0).all() and (logits.grad[:, 160:180] == 0).all()
        assert math.isclose(abs(logits.grad[0, 125].item() / logits.grad[0, 110].item()), .25)
        ns["plt"].show = lambda: None
        with redirect_stdout(io.StringIO()):
            exec(read("ignored_supervision_run.py"), ns)
            exec(read("ignored_supervision_report.py"), ns)
        assert len(ns["IGN_RESULTS"]) == 8
        assert ns["IGN_RESULTS"]["optimizer_steps"].eq(4).all()
        assert ns["IGN_AGGREGATE"]["seeds"].eq(2).all()
        complete = ns["IGN_RUN_DIRS"][-1]
        reference = torch.load(complete / "last.pt", weights_only=True)
        with redirect_stdout(io.StringIO()):
            ns["ign_run_one"](3407, 1.)
        repeated = torch.load(complete / "last.pt", weights_only=True)
        assert repeated["optimizer_steps"] == reference["optimizer_steps"]
        interrupted = run / "interrupted"
        interrupted.mkdir()
        save = ns["atomic_torch_save"]
        def interrupt(payload, path):
            save(payload, path)
            if Path(path).name == "last.pt" and payload["completed_epoch"] == 1:
                raise KeyboardInterrupt()
        ns["atomic_torch_save"] = interrupt
        with redirect_stdout(io.StringIO()):
            fails(lambda: ns["fit_ignored"](reference["fit_config"], [ns["IGN_DECODER"]], interrupted), KeyboardInterrupt)
        ns["atomic_torch_save"] = save
        with redirect_stdout(io.StringIO()):
            ns["fit_ignored"](reference["fit_config"], [ns["IGN_DECODER"]], interrupted, interrupted / "last.pt")
        resumed = torch.load(interrupted / "last.pt", weights_only=True)
        for key in reference["model_state"]:
            torch.testing.assert_close(reference["model_state"][key], resumed["model_state"][key], atol=0, rtol=0)
        assert [r["train_loss"] for r in reference["history"]] == [r["train_loss"] for r in resumed["history"]]
        with redirect_stdout(io.StringIO()):
            fails(lambda: ns["fit_ignored"]({**reference["fit_config"], "ignored_weight": .5}, [ns["IGN_DECODER"]], interrupted, interrupted / "last.pt"))
        assert (ns["IGN_STUDY_DIR"] / "artifact_manifest.json").is_file()
        ns["ign_close"](val_ds)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in originals.items())
    print("PASS: notebook source parity, seven cells compile, existing notebooks unchanged")
    print("PASS: durable cache build/reuse/checksum rejection; chunked features; RMS uses train only")
    print("PASS: train-only index/GT guards; exact intervals; evaluable precedence; padding masked")
    print("PASS: same sampling for all weights, schedule hash, ignored exposure, weight-zero loss parity")
    print("PASS: weighted gradients; eight synthetic runs; fixed D08; equal update counts")
    print("PASS: best checkpoint re-inference; official reports; type/dataset/stream comparisons")
    print("PASS: completed run skips training; CPU interruption/resume exact weights/loss; changed weight rejected")
    print("Not tested: real GPU convergence, Google Drive transport, score improvement")


if __name__ == "__main__":
    main()
