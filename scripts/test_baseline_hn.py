"""CPU synthetic integration tests for D1; no real training claims."""
import ast
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tmp/training08_testdeps"))
sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from append_baseline_hn import new_sources, trainer_source
from verify_training06 import load_definitions, ToyFitNet


def main():
    torch.set_num_threads(2)
    nb = json.loads((ROOT / "notebooks/baselines/01_historical_072_train.ipynb").read_text(encoding="utf-8"))
    generated = ["".join(c["source"]) for c in nb["cells"] if c.get("id", "").startswith("baseline-hn-code-")]
    assert generated == new_sources()
    for source in generated:
        ast.parse(source)
    spec = importlib.util.spec_from_file_location("official", ROOT / "data/src/abc2027/evaluate.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    with tempfile.TemporaryDirectory(prefix="abc_hn_") as temp:
        run = Path(temp)
        rows, ground = [], []
        for sid, frames in [("train_00", 1600), ("train_01", 1650), ("val_00", 615), ("val_01", 237)]:
            x = np.zeros((frames, 3, 2, 368), dtype=np.float32)
            y = np.zeros(frames, dtype=np.int8)
            start, end = (450, 530) if sid.startswith("train") else (180, 225)
            x[start:end, :, 0, 0] = 2
            x[:, :, 1, 0] = np.arange(frames)[:, None] / frames * 0.1
            y[start:end] = 1
            y[30:60] = -1
            fx, fy = run / f"{sid}_x.npy", run / f"{sid}_y.npy"
            np.save(fx, x)
            np.save(fy, y)
            rows.append({"split": sid.split("_")[0], "stream_id": sid, "frames": frames,
                         "feature_path": str(fx), "target_path": str(fy)})
            ground.append({"stream_id": sid, "t_start": start / 50, "t_end": end / 50, "ignore": False})
        index = pd.DataFrame(rows)
        ns = dict(torch=torch, nn=nn, F=F, Dataset=Dataset, np=np, pd=pd, Path=Path, math=math,
                  json=json, hashlib=hashlib, cache_index=index, gt_records=ground, TRAIN_RMS=np.ones((3, 2)),
                  RUN_DIR=run, DATA_ROOT=ROOT / "data", DEVICE=torch.device("cpu"), SEED=2027, RATE_HZ=50.,
                  PREPROCESS={"version": "synthetic_test", "cache_dir": str(run)}, official_evaluator=evaluator,
                  display=lambda value: None, PRED_COLUMNS=["stream_id", "t_start", "t_end", "score"])
        load_definitions(ROOT / "notebooks/cells/training03_model_smoke.py", ns, True)
        load_definitions(ROOT / "notebooks/cells/training04_evaluation_pipeline.py", ns, True)
        ns["FallTemporalNet"] = ToyFitNet
        ns["model"] = ToyFitNet(ns["MODEL_CONFIG"])
        original_hash = ns["state_fingerprint"](ns["model"])
        ns["VAL_DURATIONS"] = {r["stream_id"]: r["frames"] / 50 for r in rows if r["split"] == "val"}
        ns["VAL_GT"] = [g for g in ground if g["stream_id"].startswith("val_")]
        prefix = (ROOT / "notebooks/cells/training06_baseline_fit.py").read_text(encoding="utf-8").split("if BASELINE_RESUME_FROM is None:")[0]
        exec(compile(prefix, "<original trainer>", "exec"), ns)
        exec(compile((ROOT / "notebooks/cells/baseline_hn_common.py").read_text(encoding="utf-8"), "<hn common>", "exec"), ns)
        exec(compile(trainer_source(), "<hn trainer>", "exec"), ns)
        ns["FIT_CONFIG"].update(epochs=3, samples_per_epoch=16, minimum_epochs=3, warmup_epochs=1,
                                learning_rate=.005, minimum_learning_rate=.0005)
        ns["HN_STUDY_DIR"] = run
        val_ds = ns["StreamWindowDataset"](index, ground, "val", ns["TRAIN_RMS"])
        ns["val_loader"] = DataLoader(val_ds, batch_size=8)

        synthetic_p = {r["stream_id"]: np.zeros(r["frames"], np.float32) for r in rows if r["split"] == "train"}
        for p in synthetic_p.values():
            p[450:530] = .95
            p[570:610] = .9
            p[800:840] = .8
            p[900:940] = .7
            p[1300:1340] = .85
        pool, audit = ns["hn_build_pool"](synthetic_p, index[index.split == "train"], ns["HN_MINING"])
        assert len(pool) == 4
        assert audit.clean_candidates.tolist() == [3, 3]
        assert audit.selected_windows.tolist() == [2, 2]
        empty, _ = ns["hn_build_pool"]({sid: np.zeros_like(p) for sid, p in synthetic_p.items()}, index[index.split == "train"], ns["HN_MINING"])
        assert empty == []
        try:
            ns["hn_build_pool"](synthetic_p, index, ns["HN_MINING"])
        except ValueError:
            pass
        else:
            raise AssertionError("Val mining not rejected")

        base_ds = ns["StreamWindowDataset"](index, ground, "train", ns["TRAIN_RMS"], samples_per_epoch=16)
        control_ds = ns["HardNegativeDataset"](index, ground, "train", ns["TRAIN_RMS"], samples_per_epoch=16)
        candidate_ds = ns["HardNegativeDataset"](index, ground, "train", ns["TRAIN_RMS"], samples_per_epoch=16, hard_pool=pool)
        for epoch in [0, 1]:
            for ds in [base_ds, control_ds, candidate_ds]:
                ds.set_epoch(epoch)
            kinds = []
            for i in range(16):
                a, b, c = base_ds[i], control_ds[i], candidate_ds[i]
                assert a["stream_id"] == b["stream_id"] and a["core_start"] == b["core_start"]
                torch.testing.assert_close(a["x"], b["x"], rtol=0, atol=0)
                if i % 2 == 0:
                    assert a["core_start"] == c["core_start"] and a["stream_id"] == c["stream_id"]
                kinds.append(c["sampling"])
            assert kinds.count("event") == 8 and kinds.count("hard_negative") == 4 and kinds.count("uniform") == 4
        small = ns["HardNegativeDataset"](index, ground, "train", ns["TRAIN_RMS"], samples_per_epoch=64, hard_pool=pool[:1])
        assert small.hard_slots == 4
        assert sum(small[i]["sampling"] == "hard_negative" for i in range(64)) == 4
        for bad in [[{"stream_id": "val_00", "core_start": 100}], [{"stream_id": "train_00", "core_start": 400}]]:
            try:
                ns["HardNegativeDataset"](index, ground, "train", ns["TRAIN_RMS"], samples_per_epoch=16, hard_pool=bad)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid pool not rejected")
        rng_before = ns["capture_fit_rng"]()
        train_p = ns["hn_predict_train"](ns["model"])
        rng_after = ns["capture_fit_rng"]()
        assert rng_before["python"] == rng_after["python"]
        assert rng_before["numpy"] == rng_after["numpy"]
        torch.testing.assert_close(rng_before["torch_cpu"], rng_after["torch_cpu"], rtol=0, atol=0)
        assert set(train_p) == {"train_00", "train_01"}
        assert all(np.isfinite(p).all() for p in train_p.values())
        assert ns["state_fingerprint"](ns["model"]) == original_hash
        with redirect_stdout(io.StringIO()):
            control = ns["hn_run"]("R0_control", [])
            ns["HN_CONTROL_DIR"] = control
            predictor = ns["hn_predict_train"]
            ns["hn_predict_train"] = lambda network: synthetic_p
            exec(compile(generated[1], "<mining cell fresh>", "exec"), ns)
            ns["hn_predict_train"] = lambda network: (_ for _ in ()).throw(AssertionError("Pool must reuse saved artifact"))
            exec(compile(generated[1], "<mining cell reuse>", "exec"), ns)
            ns["hn_predict_train"] = predictor
            assert ns["HN_POOL"] == pool
            exec(compile(generated[2], "<candidate training cell>", "exec"), ns)
            candidate = ns["HN_CANDIDATE_DIR"]
            ns["hn_run"]("D1_hard_negative", pool)
        last = torch.load(candidate / "last.pt", weights_only=True)
        control_last = torch.load(control / "last.pt", weights_only=True)
        assert last["initial_model_sha256"] == control_last["initial_model_sha256"]
        assert last["optimizer_steps"] == 6
        assert all(r["event_windows"] == 8 and r["hard_windows"] == 4 and r["uniform_windows"] == 4 for r in last["history"])
        assert len(last["decoder_history"]) == 3
        interrupted = run / "interrupted"
        interrupted.mkdir()
        save = ns["atomic_torch_save"]
        def interrupt(payload, path):
            save(payload, path)
            if Path(path).name == "last.pt" and payload["completed_epoch"] == 1:
                raise KeyboardInterrupt()
        ns["atomic_torch_save"] = interrupt
        try:
            with redirect_stdout(io.StringIO()):
                ns["fit_hn_experiment"](last["fit_config"], [ns["HN_DECODER"]], interrupted, pool=pool)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("Expected interruption")
        ns["atomic_torch_save"] = save
        with redirect_stdout(io.StringIO()):
            ns["fit_hn_experiment"](last["fit_config"], [ns["HN_DECODER"]], interrupted, interrupted / "last.pt", pool=pool)
        resumed = torch.load(interrupted / "last.pt", weights_only=True)
        for key in last["model_state"]:
            torch.testing.assert_close(last["model_state"][key], resumed["model_state"][key], rtol=0, atol=0)
        assert [r["train_loss"] for r in last["history"]] == [r["train_loss"] for r in resumed["history"]]
        try:
            ns["fit_hn_experiment"](last["fit_config"], [ns["HN_DECODER"]], candidate, candidate / "last.pt", pool=pool[:1])
        except ValueError:
            pass
        else:
            raise AssertionError("Changed pool not rejected")
        ns.update(BASELINE_DIR=control, HN_CONTROL_DIR=control, HN_CANDIDATE_DIR=candidate,
                  events=pd.DataFrame([{**g, "fall_type": "Chute04"} for g in ground]))
        ns["plt"].show = lambda: None
        with redirect_stdout(io.StringIO()):
            exec(compile(generated[3], "<comparison cell>", "exec"), ns)
        assert len(ns["hn_comparison"]) == 3
        assert ns["hn_recall"].evaluable.eq(2).all()
        assert (run / "comparison.csv").exists()
        assert ns["state_fingerprint"](ns["model"]) == original_hash
        for ds in [val_ds, base_ds, control_ds, candidate_ds, small]:
            ns["hn_close"](ds)
    print("PASS: appended notebook code/source parity and syntax")
    print("PASS: train-only mining, positive/ignored context exclusion, de-duplication, empty pool")
    print("PASS: R0 exact sampling parity; D1 unchanged event windows; small-pool repeat cap")
    print("PASS: complete train-grid inference; weights and RNG guarded")
    print("PASS: R0/D1 synthetic training, fresh same initialization, one fixed decoder, verified artifacts")
    print("PASS: interruption/resume exact CPU weights/loss; finished run skip; changed pool rejection")
    print("PASS: per-stream/type reports; original baseline model unchanged")
    print("Not run: real CIR training or GPU score evaluation")


if __name__ == "__main__":
    main()
