import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import sys
import types

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
source = (ROOT / "notebooks/cells/training13_restore_baseline.py").read_text(encoding="utf-8")
original = (ROOT / "notebooks/cells/training04_evaluation_pipeline.py").read_text(encoding="utf-8")
tree = ast.parse(source)
old_tree = ast.parse(original)
helpers = ["decode_probabilities", "write_and_score_events", "metric_row", "predict_full_streams", "state_fingerprint"]
for name in helpers:
    new_def = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    old_def = next(node for node in old_tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    assert ast.dump(new_def) == ast.dump(old_def), name
notebook = json.loads((ROOT / "notebooks/02_Training_Colab.ipynb").read_text(encoding="utf-8"))
restore_cell = next(c for c in notebook["cells"] if c.get("metadata", {}).get("id") == "training13_restore_baseline")
assert "".join(restore_cell["source"]) == source

if importlib.util.find_spec("h5py") is None:
    def unsupported_hdf5(*args, **kwargs):
        raise RuntimeError("This test does not exercise HDF5 IO.")
    hdf5_stub = types.ModuleType("h5py")
    hdf5_stub.File = unsupported_hdf5
    sys.modules["h5py"] = hdf5_stub
    print("HDF5 IO excluded: h5py is unavailable on this test host")

spec = importlib.util.spec_from_file_location("restore_test_evaluator", ROOT / "data/src/abc2027/evaluate.py")
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)
config = {"input_frames": 400, "context_frames_each_side": 100, "core_frames": 200}
rows = pd.DataFrame([{"stream_id": "val_00", "frames": 88189, "split": "val"}])
index = rows.assign(feature_path=str(ROOT / "data/README.md"), target_path=str(ROOT / "data/README.md"))
namespace = {
    "DATA_ROOT": ROOT / "data", "RUN_DIR": ROOT / "tmp",
    "MODEL_CONFIG": config, "PREPROCESS": {}, "TRAIN_RMS": np.ones((3, 2)),
    "cache_index": index, "model": torch.nn.Identity(), "val_loader": [],
    "DEVICE": torch.device("cpu"), "RATE_HZ": 50.0,
    "official_evaluator": evaluator, "stream_table": rows,
    "CONTEXT": 100, "CORE_FRAMES": 200,
}
assert all(name not in namespace for name in helpers + ["VAL_GT", "VAL_DURATIONS"])
prefix = source[:source.index("restore_source = Path(")]
prefix_tree = ast.parse(prefix)
prefix_tree.body = [node for node in prefix_tree.body if not (
    isinstance(node, ast.ImportFrom) and node.module == "IPython.display"
)]
namespace["display"] = lambda *args: None
exec(compile(prefix_tree, "restore_prefix", "exec"), namespace)
assert all(name in namespace for name in helpers + ["VAL_GT", "VAL_DURATIONS"])
assert namespace["VAL_GT"] and namespace["VAL_DURATIONS"]["val_00"] == 88189 / 50
print("PASS: restore initializes all seven missing names without Cell 4")

test_node = next(node for node in old_tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_evaluation_contract_tests")
exec(compile(ast.Module(body=[test_node], type_ignores=[]), "contract_test", "exec"), namespace)
namespace["DECODER_CONFIG"] = {
    "high_threshold": 0.5, "low_threshold": 0.3,
    "merge_gap_s": 0.2, "min_duration_s": 0.2,
    "score": "mean_probability_over_final_interval",
}
with tempfile.TemporaryDirectory(prefix="abc_restore_tests_") as directory:
    result = namespace["run_evaluation_contract_tests"](Path(directory))
    assert result["status"].eq("PASS").all()
print("PASS: all five original decoder/evaluator contract tests")

toy_index = pd.DataFrame([{"stream_id": "val_00", "split": "val", "frames": 5}])
toy_batch = {"x": torch.zeros((1, 400)), "stream_id": ["val_00"], "core_start": [0], "core_length": [5]}
network = torch.nn.Identity()
before_rng = torch.get_rng_state().clone()
probabilities, _ = namespace["predict_full_streams"](network, [toy_batch], toy_index, torch.device("cpu"))
np.testing.assert_array_equal(probabilities["val_00"], np.full(5, 0.5, dtype=np.float32))
assert network.training and torch.equal(before_rng, torch.get_rng_state())
print("PASS: inference coverage, core extraction, training mode and RNG preservation")
print("PASS: notebook/source match and helper AST identical to Cell 4")
