import ast
import copy
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import time
import types
from contextlib import ExitStack, redirect_stdout
from itertools import permutations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parents[2]
source = (ROOT / "notebooks/cells/training15_radar_permutation.py").read_text(encoding="utf-8")
tree = ast.parse(source)
notebook = json.loads((ROOT / "notebooks/02_Training_Colab.ipynb").read_text(encoding="utf-8"))
cell = next(c for c in notebook["cells"] if c.get("metadata", {}).get("id") == "training15_radar_permutation")
assert "".join(cell["source"]) == source
assert len(notebook["cells"]) == 16
if importlib.util.find_spec("h5py") is None:
    def unsupported_hdf5(*args, **kwargs):
        raise RuntimeError("This test does not exercise HDF5 IO.")
    stub = types.ModuleType("h5py")
    stub.File = unsupported_hdf5
    sys.modules["h5py"] = stub
spec = importlib.util.spec_from_file_location("perm15_test_evaluator", ROOT / "data/src/abc2027/evaluate.py")
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)
namespace = {
    "np": np, "pd": pd, "torch": torch, "Dataset": Dataset, "Path": Path,
    "time": time, "hashlib": hashlib, "copy": copy, "random": random,
    "json": json, "math": math, "io": io, "redirect_stdout": redirect_stdout,
    "INPUT_FRAMES": 400, "CORE_FRAMES": 200, "CONTEXT": 100, "RATE_HZ": 50.0,
    "DEVICE": torch.device("cpu"), "official_evaluator": evaluator,
    "DATA_ROOT": ROOT / "data", "PREPROCESS": {"version": "synthetic_test"},
    "PRED_COLUMNS": ["stream_id", "t_start", "t_end", "score"],
    "PERM15_ORDERS": list(permutations(range(3))),
}
model_tree = ast.parse((ROOT / "notebooks/cells/training03_model_smoke.py").read_text(encoding="utf-8"))
namespace["MODEL_CONFIG"] = ast.literal_eval(next(
    n.value for n in model_tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MODEL_CONFIG" for t in n.targets)
))
dataset_node = next(n for n in model_tree.body if isinstance(n, ast.ClassDef) and n.name == "StreamWindowDataset")
exec(compile(ast.Module(body=[dataset_node], type_ignores=[]), "original_dataset", "exec"), namespace)
restore_tree = ast.parse((ROOT / "notebooks/cells/training13_restore_baseline.py").read_text(encoding="utf-8"))
exec(compile(ast.Module(body=[n for n in restore_tree.body if isinstance(n, ast.FunctionDef)], type_ignores=[]), "restore_helpers", "exec"), namespace)
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))], type_ignores=[]), "perm15_helpers", "exec"), namespace)
namespace["PERM15_AUGMENTATION"] = {"name": "uniform_radar_axis_permutation_v1", "seed_namespace": 1501}


class ToyNetwork(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weights = torch.nn.Parameter(torch.randn(3) * 0.01)
        self.bias = torch.nn.Parameter(torch.zeros(()))
        self.dropout = torch.nn.Dropout(0.15)

    def forward(self, x):
        return (self.dropout(x[:, :, 0, :, 0]) * self.weights[None, :, None]).sum(dim=1) + self.bias


namespace["FallTemporalNet"] = ToyNetwork


def loss_fn(logits, targets):
    values = torch.nn.functional.binary_cross_entropy_with_logits(
        logits[:, 100:300], targets.clamp_min(0).float(), reduction="none"
    )
    valid = targets >= 0
    return (values * valid).sum() / valid.sum().clamp_min(1)


namespace["masked_core_bce"] = loss_fn
with tempfile.TemporaryDirectory(prefix="abc_perm15_test_") as directory, ExitStack() as cleanup:
    root = Path(directory)
    rows = []
    for split, frames in [("train", 800), ("val", 410)]:
        x = np.empty((frames, 3, 2, 368), dtype=np.float32)
        for radar in range(3):
            for channel in range(2):
                x[:, radar, channel, :] = radar * 2 + channel + np.linspace(0, 1, frames)[:, None]
        y = np.zeros(frames, dtype=np.int8)
        start, end = (200, 300) if split == "train" else (100, 200)
        y[start:end] = 1
        y[350:360] = -1
        fp, yp = root / f"{split}_features.npy", root / f"{split}_targets.npy"
        np.save(fp, x, allow_pickle=False)
        np.save(yp, y, allow_pickle=False)
        rows.append({"stream_id": f"{split}_00", "split": split, "frames": frames,
                     "feature_path": str(fp), "target_path": str(yp)})
    index = pd.DataFrame(rows)
    original_index = index.copy(deep=True)
    scales = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
    ground = [{"stream_id": "train_00", "t_start": 4.0, "t_end": 6.0, "ignore": False},
              {"stream_id": "val_00", "t_start": 2.0, "t_end": 4.0, "ignore": False}]
    base = namespace["StreamWindowDataset"](index, ground, "train", scales, samples_per_epoch=128)
    augmented = namespace["Permutation15Dataset"](index, ground, "train", scales, samples_per_epoch=128)
    val = namespace["Permutation15Dataset"](index, ground, "val", scales)
    for ds in [base, augmented, val]:
        cleanup.callback(lambda ds=ds: [m._mmap.close() for m in list(ds.features.values()) + list(ds.targets.values())])
    seen = set()
    epoch_orders = []
    for epoch in [0, 1]:
        base.set_epoch(epoch)
        augmented.set_epoch(epoch)
        orders = []
        for i in range(24):
            rng_before = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
            a, b = base[i], augmented[i]
            order = b["radar_permutation"]
            seen.add(tuple(order.tolist()))
            orders.append(tuple(order.tolist()))
            torch.testing.assert_close(b["x"], a["x"].index_select(0, order), rtol=0, atol=0)
            torch.testing.assert_close(b["y"], a["y"], rtol=0, atol=0)
            torch.testing.assert_close(b["x"], augmented[i]["x"], rtol=0, atol=0)
            for key in ["stream_id", "core_start", "core_length", "sampling"]:
                assert a[key] == b[key]
            assert random.getstate() == rng_before[0] and torch.equal(torch.get_rng_state(), rng_before[2])
            np.testing.assert_array_equal(np.random.get_state()[1], rng_before[1][1])
        epoch_orders.append(orders)
    assert len(seen) == 6 and epoch_orders[0] != epoch_orders[1]
    assert "radar_permutation" not in val[0]
    pd.testing.assert_frame_equal(index, original_index)
    print("PASS: all six permutations; normalized radar/channels/time move together; labels/windows unchanged")
    print("PASS: deterministic per epoch/index; global RNG unchanged; validation not augmented")

    namespace.update(cache_index=index, gt_records=ground, TRAIN_RMS=scales,
                     VAL_GT=[ground[1]], VAL_DURATIONS={"val_00": 410 / 50})
    signature, _ = namespace["perm15_base_signature"]()
    namespace["PERM15_BASELINE_MANIFEST"] = {"signature": signature}
    namespace["RESTORE_VERIFIED"] = {"signature": signature}
    torch.manual_seed(2027)
    initial = ToyNetwork(namespace["MODEL_CONFIG"])
    namespace["PERM15_BASELINE_SUMMARY"] = {"initial_model_sha256": namespace["state_fingerprint"](initial)}
    config = {
        "seed": 2027, "epochs": 2, "samples_per_epoch": 4, "batch_size": 2,
        "learning_rate": 0.0003, "minimum_learning_rate": 0.00003, "warmup_epochs": 2,
        "weight_decay": 0.0001, "gradient_clip_norm": 5.0, "minimum_epochs": 1,
        "early_stop_patience": 10, "early_stop_min_delta": 0.0001,
        "num_workers": 0, "progress_every_batches": 2,
    }
    decoders = [{"high_threshold": h, "low_threshold": l, "merge_gap_s": 0.2,
                 "min_duration_s": 0.2, "score": "mean_probability_over_final_interval"}
                for h, l in [(0.35, 0.2), (0.5, 0.3), (0.65, 0.4)]]
    full, partial = root / "full", root / "partial"
    full.mkdir()
    partial.mkdir()
    with redirect_stdout(io.StringIO()):
        network, history, summary = namespace["perm15_fit"](config, decoders, full)
    assert summary["optimizer_steps"] == 4 and summary["completed_epoch"] == 2
    assert all(sum(c.values()) == 4 for c in history["permutation_counts"])
    full_last = torch.load(full / "last.pt", map_location="cpu", weights_only=True)
    real_save = namespace["perm15_atomic_save"]

    def interrupt_after_epoch1(payload, path):
        real_save(payload, path)
        if Path(path).name == "last.pt" and payload["completed_epoch"] == 1:
            raise KeyboardInterrupt("Synthetic interruption after saved epoch 1")

    namespace["perm15_atomic_save"] = interrupt_after_epoch1
    try:
        with redirect_stdout(io.StringIO()):
            namespace["perm15_fit"](config, decoders, partial)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("Expected synthetic interruption")
    namespace["perm15_atomic_save"] = real_save
    with redirect_stdout(io.StringIO()):
        resumed, resumed_history, resumed_summary = namespace["perm15_fit"](config, decoders, partial, partial / "last.pt")
    resumed_last = torch.load(partial / "last.pt", map_location="cpu", weights_only=True)
    for name in full_last["model_state"]:
        torch.testing.assert_close(full_last["model_state"][name], resumed_last["model_state"][name], rtol=0, atol=0)
    assert history["train_loss"].tolist() == resumed_history["train_loss"].tolist()
    assert history["permutation_counts"].tolist() == resumed_history["permutation_counts"].tolist()
    assert summary["best_epoch"] == resumed_summary["best_epoch"]
    assert summary["report"] == resumed_summary["report"]
    assert namespace["state_fingerprint"](network) == namespace["state_fingerprint"](resumed)
    with redirect_stdout(io.StringIO()):
        completed_network, completed_history, completed_summary = namespace["perm15_fit"](config, decoders, partial, partial / "last.pt")
    assert completed_summary["optimizer_steps"] == resumed_summary["optimizer_steps"] == 4
    assert len(completed_history) == len(resumed_history) == 2
    assert namespace["state_fingerprint"](completed_network) == namespace["state_fingerprint"](resumed)
    print("PASS: two-epoch CPU training, counts, best/last artifacts and weights_only loading")
    print("PASS: interrupted/resumed training exactly matches uninterrupted CPU toy run")
    print("PASS: reloading a completed run performs zero additional optimizer steps")
    namespace["PERM15_AUGMENTATION"]["seed_namespace"] += 1
    try:
        with redirect_stdout(io.StringIO()):
            namespace["perm15_fit"](config, decoders, partial, partial / "last.pt")
    except ValueError as error:
        assert "Config" in str(error)
    else:
        raise AssertionError("Must reject augmentation-config mismatch on resume")
    print("PASS: incompatible resume rejected; production checkpoint/GPU not run locally")
