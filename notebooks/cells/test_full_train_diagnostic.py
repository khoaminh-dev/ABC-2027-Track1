import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import types
from contextlib import ExitStack

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


ROOT = Path(__file__).resolve().parents[2]
source = (ROOT / "notebooks/cells/training14_full_train_diagnostic.py").read_text(encoding="utf-8")
tree = ast.parse(source)
notebook = json.loads((ROOT / "notebooks/02_Training_Colab.ipynb").read_text(encoding="utf-8"))
audit_cell = next(c for c in notebook["cells"] if c.get("metadata", {}).get("id") == "training14_full_train_diagnostic")
assert "".join(audit_cell["source"]) == source
namespace = {
    "np": np, "pd": pd, "torch": torch, "Dataset": Dataset, "Path": Path,
    "time": time, "hashlib": hashlib, "INPUT_FRAMES": 400, "CORE_FRAMES": 200,
    "CONTEXT": 100, "RATE_HZ": 50.0,
}
model_tree = ast.parse((ROOT / "notebooks/cells/training03_model_smoke.py").read_text(encoding="utf-8"))
dataset_node = next(n for n in model_tree.body if isinstance(n, ast.ClassDef) and n.name == "StreamWindowDataset")
exec(compile(ast.Module(body=[dataset_node], type_ignores=[]), "original_dataset", "exec"), namespace)
nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
exec(compile(ast.Module(body=nodes, type_ignores=[]), "audit14_helpers", "exec"), namespace)


class ToyNetwork(torch.nn.Module):
    def forward(self, x):
        return x[:, 0, 0, :, 0]


with tempfile.TemporaryDirectory(prefix="abc_train_audit_test_") as directory, ExitStack() as cleanup:
    rows = []
    for i, frames in enumerate([405, 200]):
        feature_path = Path(directory) / f"train_{i:02d}_features.npy"
        target_path = Path(directory) / f"train_{i:02d}_targets.npy"
        x = np.zeros((frames, 3, 2, 368), dtype=np.float32)
        x[:, 0, 0, 0] = np.linspace(-2, 2, frames)
        np.save(feature_path, x, allow_pickle=False)
        np.save(target_path, np.zeros(frames, dtype=np.int8), allow_pickle=False)
        rows.append({"stream_id": f"train_{i:02d}", "split": "train", "frames": frames,
                     "feature_path": str(feature_path), "target_path": str(target_path)})
    index = pd.DataFrame(rows)
    original_index = index.copy(deep=True)
    scales = np.ones((3, 2), dtype=np.float32)
    grid = namespace["Audit14GridDataset"](index, scales)
    cleanup.callback(grid.close)
    assert len(grid) == 4
    assert grid.grid == [("train_00", 0, 200), ("train_00", 200, 200), ("train_00", 400, 5), ("train_01", 0, 200)]
    reference = namespace["StreamWindowDataset"](index.assign(split="val"), [], "val", scales)
    cleanup.callback(lambda: [m._mmap.close() for m in list(reference.features.values()) + list(reference.targets.values())])
    for i in range(len(grid)):
        current, expected = grid[i], reference[i]
        assert current["sampling"] == "grid"
        for key in ["x", "y"]:
            torch.testing.assert_close(current[key], expected[key], rtol=0, atol=0)
        assert current["core_start"] == expected["core_start"]
    loader = DataLoader(grid, batch_size=2, shuffle=False, generator=torch.Generator().manual_seed(2027))
    network = ToyNetwork()
    rng_before = torch.get_rng_state().clone()
    probabilities, _ = namespace["audit14_predict_train"](network, loader, index, torch.device("cpu"))
    assert network.training and torch.equal(rng_before, torch.get_rng_state())
    for row in rows:
        raw = np.load(row["feature_path"])[:, 0, 0, 0]
        expected = torch.from_numpy(np.arcsinh(raw)).sigmoid().numpy()
        np.testing.assert_allclose(probabilities[row["stream_id"]], expected, rtol=1e-6, atol=1e-7)
    pd.testing.assert_frame_equal(index, original_index)
    print("PASS: full grid, tail core, padding, normalization, unchanged index, RNG/mode")
    for bad_batches in [[grid[0], grid[0]], [grid[0]]]:
        batches = [{k: torch.stack([sample[k]]) if torch.is_tensor(sample[k]) else [sample[k]]
                    for k in sample} for sample in bad_batches]
        try:
            namespace["audit14_predict_train"](network, batches, index, torch.device("cpu"))
        except AssertionError:
            pass
        else:
            raise AssertionError("Must reject repeated or missing frame coverage")
    grid.close()
    for mapping in list(reference.features.values()) + list(reference.targets.values()):
        mapping._mmap.close()
    print("PASS: rejects duplicate and missing frame coverage")

if importlib.util.find_spec("h5py") is None:
    def unsupported_hdf5(*args, **kwargs):
        raise RuntimeError("This test does not exercise HDF5 IO.")
    stub = types.ModuleType("h5py")
    stub.File = unsupported_hdf5
    sys.modules["h5py"] = stub
spec = importlib.util.spec_from_file_location("audit14_test_evaluator", ROOT / "data/src/abc2027/evaluate.py")
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)
ground = []
for i, (start, end, ignored) in enumerate([(1, 2, False), (1, 2, False), (4, 5, False), (7, 8, False), (10, 11, True)]):
    ground.append({"stream_id": "train_00", "t_start": start, "t_end": end, "ignore": ignored,
                   "gt_id": f"gt_{i:04d}", "event_id": str(i), "fall_type": "Chute04", "dataset": "Dataset 1", "split": "train"})
predictions = [{"stream_id": "train_00", "t_start": a, "t_end": b, "score": score, "t_alarm": None}
               for a, b, score in [(1, 2, 0.9), (4.9, 5.1, 0.8), (11.5, 12, 0.7)]]
probabilities = {"train_00": np.full(700, 0.1, dtype=np.float32)}
probabilities["train_00"][50:100] = 0.9
decoder = {"high_threshold": 0.35, "low_threshold": 0.2}
for theta in [0.3, 0.5]:
    table = namespace["audit14_event_table"](evaluator, ground, predictions, probabilities, theta, decoder, 50.0)
    report = evaluator.evaluate(ground, predictions, {"train_00": 14.0})["by_theta"][str(theta)]
    assert len(table) == 4 and table["status"].eq("TP").sum() == report["tp"] == 1
    assert table["status"].eq("FN").sum() == report["fn"] == 3
    assert table["reason"].nunique() == 4 and report["n_ignored_predictions"] == 1
    np.testing.assert_allclose(table.iloc[0]["p_mean"], 0.9, atol=1e-6)
    assert table.iloc[0]["fraction_ge_high"] == 1
print("PASS: official one-to-one matching, ignored GT, FN categories, GT probabilities")
print("PASS: source/notebook syntax and consistency; no GPU/real-checkpoint test performed")
