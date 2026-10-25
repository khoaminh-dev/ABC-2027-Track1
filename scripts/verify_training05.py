import ast
from contextlib import redirect_stdout
import hashlib
import io
import json
import math
from pathlib import Path
import random
import shutil
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "notebooks/cells/training05_tiny_overfit.py").read_text(encoding="utf-8")


class ToyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.1))
        self.bias = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x):
        return x[:, 0, 0, :, 0] * self.weight + self.bias


class BrokenNet(ToyNet):
    def forward(self, x):
        return super().forward(x) * float("nan")


def check_preserved(ns, before_hash, torch_state, python_state, numpy_state):
    assert ns["state_fingerprint"](ns["model"]) == before_hash
    assert ns["model"].training
    assert all(parameter.grad is None for parameter in ns["model"].parameters())
    torch.testing.assert_close(torch.get_rng_state(), torch_state)
    assert random.getstate() == python_state
    after = np.random.get_state()
    assert after[0] == numpy_state[0] and after[2:] == numpy_state[2:]
    np.testing.assert_array_equal(after[1], numpy_state[1])


def main():
    torch.set_num_threads(2)
    ast.parse(SOURCE)
    assert not any(line.lstrip().startswith("#") for line in SOURCE.splitlines())
    notebook = json.loads((ROOT / "notebooks/02_Training_Colab.ipynb").read_text(encoding="utf-8"))
    assert len(notebook["cells"]) >= 5
    for i, cell in enumerate(notebook["cells"]):
        ast.parse("".join(cell["source"]))
        if i < 4:
            assert cell["outputs"]
    assert "".join(notebook["cells"][4]["source"]).rstrip() == SOURCE.rstrip()
    with tempfile.TemporaryDirectory(prefix="abc2027_training05_verify_") as folder:
        run_dir = Path(folder)
        rows, ground = [], []
        for i in range(4):
            sid = f"train_{i:02d}"
            x = np.zeros((1600, 3, 2, 368), dtype=np.float32)
            x[:, 0, 0, 0] = -2.0
            x[700:780, 0, 0, 0] = 2.0
            y = np.zeros(1600, dtype=np.int8)
            y[700:780] = 1
            y[650:660] = -1
            np.save(run_dir / f"{sid}_x.npy", x)
            np.save(run_dir / f"{sid}_y.npy", y)
            rows.append({"split": "train", "stream_id": sid, "frames": 1600,
                         "feature_path": str(run_dir / f"{sid}_x.npy"), "target_path": str(run_dir / f"{sid}_y.npy")})
            ground.append({"stream_id": sid, "t_start": 14.0, "t_end": 15.6, "ignore": False})
        rows.append({"split": "val", "stream_id": "val_00", "frames": 1600,
                     "feature_path": "must_not_read_val_x.npy", "target_path": "must_not_read_val_y.npy"})
        ground.append({"stream_id": "val_00", "t_start": 14.0, "t_end": 15.6, "ignore": False})
        ns = dict(torch=torch, nn=nn, F=F, Dataset=Dataset, np=np, pd=pd, Path=Path, math=math, json=json, hashlib=hashlib,
                  cache_index=pd.DataFrame(rows), gt_records=ground, TRAIN_RMS=np.ones((3, 2)),
                  RUN_DIR=run_dir, DEVICE=torch.device("cpu"), SEED=2027, RATE_HZ=50.0, display=lambda value: None)
        cell3 = ast.parse((ROOT / "notebooks/cells/training03_model_smoke.py").read_text(encoding="utf-8"))
        nodes = [node for node in cell3.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) or
                 isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in {"MODEL_CONFIG", "INPUT_FRAMES", "CORE_FRAMES", "CONTEXT"} for t in node.targets)]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "<cell3 definitions>", "exec"), ns)
        cell4 = ast.parse((ROOT / "notebooks/cells/training04_evaluation_pipeline.py").read_text(encoding="utf-8"))
        fingerprint = next(n for n in cell4.body if isinstance(n, ast.FunctionDef) and n.name == "state_fingerprint")
        exec(compile(ast.Module(body=[fingerprint], type_ignores=[]), "<fingerprint>", "exec"), ns)
        ns["model"] = ToyNet().train()
        prefix, suffix = SOURCE.split("tiny_windows, tiny_history, tiny_measurements, tiny_before, tiny_after, tiny_labels, tiny_summary =", 1)
        exec(compile(prefix, "<cell5 definitions>", "exec"), ns)
        ns["TINY_CONFIG"].update(max_steps=120, evaluate_every=10, minimum_steps=20,
                                 learning_rate=0.05, target_loss=0.12, target_frame_f1=0.98)
        x1, y1, w1 = ns["select_tiny_windows"](ns["TINY_CONFIG"])
        x2, y2, w2 = ns["select_tiny_windows"](ns["TINY_CONFIG"])
        pd.testing.assert_frame_equal(w1, w2)
        torch.testing.assert_close(x1, x2)
        torch.testing.assert_close(y1, y2)
        assert x1.shape == (8, 3, 2, 400, 368) and y1.shape == (8, 200)
        assert set(w1["stream_id"]) <= {f"train_{i:02d}" for i in range(4)}
        assert w1["kind"].value_counts().to_dict() == {"fall": 4, "background": 4}
        assert (y1[:4] == 1).sum() == 320 and (y1[:4] == -1).sum() == 40
        assert torch.all(y1[4:] == 0)
        for sid, group in w1.groupby("stream_id"):
            starts = sorted(group["core_start_frame"].tolist())
            assert all(b - a >= 400 for a, b in zip(starts, starts[1:]))
        del x1, x2, y1, y2
        before_hash = ns["state_fingerprint"](ns["model"])
        torch_state, python_state, numpy_state = torch.get_rng_state().clone(), random.getstate(), np.random.get_state()
        with redirect_stdout(io.StringIO()):
            exec(compile("tiny_windows, tiny_history, tiny_measurements, tiny_before, tiny_after, tiny_labels, tiny_summary =" + suffix,
                         "<cell5 toy-model execution>", "exec"), ns)
        summary = ns["tiny_summary"]
        assert summary["final"]["loss"] < summary["initial"]["loss"] * 0.25
        assert summary["final"]["frame_f1"] > 0.98
        assert summary["status"] == "memorization_targets_met"
        assert summary["optimizer_steps_on_copy"] < ns["TINY_CONFIG"]["max_steps"]
        check_preserved(ns, before_hash, torch_state, python_state, numpy_state)
        checkpoint = torch.load(ns["TINY_DIR"] / "diagnostic_only_model.pt", weights_only=True)
        assert checkpoint["summary"]["checkpoint_use"] == "diagnostic_only_do_not_resume_as_main_training"
        assert checkpoint["summary"]["optimizer_steps_on_original"] == 0
        with np.load(ns["TINY_DIR"] / "before_after_probabilities.npz") as archive:
            np.testing.assert_array_equal(archive["labels"], ns["tiny_labels"])
        plot_dir = ROOT / "tmp/training05_verification"
        plot_dir.mkdir(parents=True, exist_ok=True)
        for filename in ["learning_curves.png", "training_windows_before_after.png"]:
            assert (ns["TINY_DIR"] / filename).stat().st_size > 10000
            shutil.copy2(ns["TINY_DIR"] / filename, plot_dir / filename)
        ns["model"] = ns["FallTemporalNet"](ns["MODEL_CONFIG"]).train()
        before_hash = ns["state_fingerprint"](ns["model"])
        torch_state, python_state, numpy_state = torch.get_rng_state().clone(), random.getstate(), np.random.get_state()
        actual_dir = run_dir / "actual_architecture"
        actual_dir.mkdir()
        with redirect_stdout(io.StringIO()):
            result = ns["run_tiny_overfit"]({**ns["TINY_CONFIG"], "max_steps": 3, "evaluate_every": 1,
                                             "learning_rate": 0.001, "target_loss": 0.0}, actual_dir)
        assert result[-1]["optimizer_steps_on_copy"] == 3
        assert np.isfinite(result[-1]["final"]["loss"])
        check_preserved(ns, before_hash, torch_state, python_state, numpy_state)
        ns["model"] = BrokenNet().train()
        before_hash = ns["state_fingerprint"](ns["model"])
        torch_state, python_state, numpy_state = torch.get_rng_state().clone(), random.getstate(), np.random.get_state()
        failure_dir = run_dir / "failure"
        failure_dir.mkdir()
        try:
            with redirect_stdout(io.StringIO()):
                ns["run_tiny_overfit"](ns["TINY_CONFIG"], failure_dir)
        except ValueError:
            pass
        else:
            raise AssertionError("Nonfinite output was accepted")
        check_preserved(ns, before_hash, torch_state, python_state, numpy_state)
    print("PASS: notebook/source parity, prior outputs retained, no code comments")
    print("PASS: deterministic 4-fall/4-background selection; train-only; disjoint inputs; masks retained")
    print("PASS: toy-model full cell learns synthetic labels and early-stops; plots and reports written")
    print("PASS: actual 327213-parameter architecture executes 3 Adam updates on synthetic CPU data")
    print("PASS: base model, its mode/gradients, and Python/NumPy/Torch RNG preserved, including failure")
    print("PASS: diagnostic checkpoint/array round-trip; no validation accessed")
    print("Not tested: convergence on real CIR or T4; synthetic plots are layout checks, not user results")


if __name__ == "__main__":
    main()
