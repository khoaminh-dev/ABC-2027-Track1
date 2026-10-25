import ast
from contextlib import redirect_stdout
import copy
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
SOURCE = (ROOT / "notebooks/cells/training06_baseline_fit.py").read_text(encoding="utf-8")


class ToyFitNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv1d(2, 8, 3, padding=1), nn.GELU(),
                                    nn.Dropout(0.15), nn.Conv1d(8, 1, 1))

    def forward(self, x):
        return self.layers(x[:, 0, :, :, 0]).squeeze(1)


def load_definitions(path, ns, include_assignments=False):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    keep = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) or
            include_assignments and isinstance(node, ast.Assign) and
            any(isinstance(t, ast.Name) and t.id in {"MODEL_CONFIG", "INPUT_FRAMES", "CORE_FRAMES", "CONTEXT", "DECODER_CONFIG"} for t in node.targets)]
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)


def main():
    torch.set_num_threads(2)
    ast.parse(SOURCE)
    assert not any(line.lstrip().startswith("#") for line in SOURCE.splitlines())
    nb = json.loads((ROOT / "notebooks/02_Training_Colab.ipynb").read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 6
    assert "".join(nb["cells"][5]["source"]).rstrip() == SOURCE.rstrip()
    assert all(cell["outputs"] for cell in nb["cells"][:5])
    try:
        import h5py
    except ImportError:
        sys.modules["h5py"] = types.ModuleType("h5py")
    spec = importlib.util.spec_from_file_location("official_evaluator", ROOT / "data/src/abc2027/evaluate.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    with tempfile.TemporaryDirectory(prefix="abc2027_training06_verify_") as folder:
        run = Path(folder)
        rows, ground = [], []
        for sid, frames in [("train_00", 1200), ("train_01", 1250), ("val_00", 615), ("val_01", 237)]:
            x = np.zeros((frames, 3, 2, 368), dtype=np.float32)
            y = np.zeros(frames, dtype=np.int8)
            start, end = (450, 530) if sid.startswith("train") else (180, 225)
            x[start:end, :, 0, 0] = 2
            x[:, :, 1, 0] = np.arange(frames)[:, None] / frames * 0.1
            y[start:end] = 1
            y[30:60] = -1
            feature, target = run / f"{sid}_x.npy", run / f"{sid}_y.npy"
            np.save(feature, x)
            np.save(target, y)
            rows.append({"split": sid.split("_")[0], "stream_id": sid, "frames": frames,
                         "feature_path": str(feature), "target_path": str(target)})
            ground.append({"stream_id": sid, "t_start": start / 50, "t_end": end / 50, "ignore": False})
        index = pd.DataFrame(rows)
        ns = dict(torch=torch, nn=nn, F=F, Dataset=Dataset, np=np, pd=pd, Path=Path, math=math,
                  json=json, hashlib=hashlib, cache_index=index, gt_records=ground,
                  TRAIN_RMS=np.ones((3, 2)), RUN_DIR=run, DATA_ROOT=ROOT / "data",
                  DEVICE=torch.device("cpu"), SEED=2027, RATE_HZ=50.0,
                  PREPROCESS={"version": "synthetic_verification", "cache_dir": str(run)},
                  official_evaluator=evaluator, display=lambda value: None,
                  PRED_COLUMNS=["stream_id", "t_start", "t_end", "score"])
        load_definitions(ROOT / "notebooks/cells/training03_model_smoke.py", ns, True)
        load_definitions(ROOT / "notebooks/cells/training04_evaluation_pipeline.py", ns, True)
        ns["FallTemporalNet"] = ToyFitNet
        ns["VAL_DURATIONS"] = {row["stream_id"]: row["frames"] / 50 for row in rows if row["split"] == "val"}
        ns["VAL_GT"] = [item for item in ground if item["stream_id"].startswith("val_")]
        prefix, suffix = SOURCE.split("if BASELINE_RESUME_FROM is None:", 1)
        exec(compile(prefix, "<training06 definitions>", "exec"), ns)
        config = {**ns["FIT_CONFIG"], "epochs": 4, "samples_per_epoch": 16,
                  "minimum_epochs": 4, "warmup_epochs": 1, "learning_rate": 0.005,
                  "minimum_learning_rate": 0.0005}
        ns["FIT_CONFIG"] = config
        ns["plt"].show = lambda: None
        with redirect_stdout(io.StringIO()):
            exec(compile("if BASELINE_RESUME_FROM is None:" + suffix, "<training06 full synthetic cell>", "exec"), ns)
        uninterrupted_hash = ns["state_fingerprint"](ns["model"])
        original_summary = ns["baseline_summary"]
        assert original_summary["completed_epoch"] == 4
        assert original_summary["optimizer_steps"] == 8
        assert ns["baseline_history"]["event_windows"].eq(8).all()
        assert ns["baseline_history"]["uniform_windows"].eq(8).all()
        checkpoint = torch.load(ns["BASELINE_DIR"] / "last.pt", weights_only=True, map_location="cpu")
        best = torch.load(ns["BASELINE_DIR"] / "best.pt", weights_only=True, map_location="cpu")
        assert best["model_sha256"] == uninterrupted_hash
        assert ns["baseline_history"].iloc[-1]["optimizer_steps"] == 8
        assert len(checkpoint["decoder_history"]) == 4 * 3
        assert ns["fit_learning_rate"](1, config) == config["learning_rate"]
        assert math.isclose(ns["fit_learning_rate"](4, config), config["minimum_learning_rate"])
        for record in checkpoint["history"]:
            assert record["mean_event_f1"] >= record["fixed_decoder_mean_f1"] - 1e-12
            assert record["positive_frames_sampled"] + record["negative_frames_sampled"] + record["masked_frames_sampled"] == 16 * 200
        interrupted_dir = run / "interrupted"
        interrupted_dir.mkdir()
        real_save = ns["atomic_torch_save"]

        def interrupt_after_epoch_one(payload, path):
            real_save(payload, path)
            if Path(path).name == "last.pt" and payload["completed_epoch"] == 1:
                raise KeyboardInterrupt("Synthetic interruption after completed epoch")

        ns["atomic_torch_save"] = interrupt_after_epoch_one
        try:
            with redirect_stdout(io.StringIO()):
                ns["fit_baseline"](config, ns["FIT_DECODERS"], interrupted_dir)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("Expected interruption")
        ns["atomic_torch_save"] = real_save
        with redirect_stdout(io.StringIO()):
            resumed_model, resumed_history, resumed_summary = ns["fit_baseline"](config, ns["FIT_DECODERS"], interrupted_dir, interrupted_dir / "last.pt")
        assert ns["state_fingerprint"](resumed_model) == uninterrupted_hash
        assert resumed_summary["best_epoch"] == original_summary["best_epoch"]
        resumed_checkpoint = torch.load(interrupted_dir / "last.pt", weights_only=True, map_location="cpu")
        assert ns["state_fingerprint"](resumed_model) == resumed_checkpoint["best"]["model_sha256"]
        for key in checkpoint["model_state"]:
            torch.testing.assert_close(checkpoint["model_state"][key], resumed_checkpoint["model_state"][key], rtol=0, atol=0)
        fields = ["train_loss", "mean_event_f1", "fixed_decoder_mean_f1", "learning_rate", "optimizer_steps"]
        pd.testing.assert_frame_equal(ns["baseline_history"][fields], resumed_history[fields])
        rejected = False
        try:
            with redirect_stdout(io.StringIO()):
                ns["fit_baseline"]({**config, "learning_rate": 0.02}, ns["FIT_DECODERS"], interrupted_dir, interrupted_dir / "last.pt")
        except ValueError:
            rejected = True
        assert rejected
        early_dir = run / "early"
        early_dir.mkdir()
        early_config = {**config, "minimum_epochs": 2, "early_stop_patience": 1, "early_stop_min_delta": 2.0}
        with redirect_stdout(io.StringIO()):
            _, _, early = ns["fit_baseline"](early_config, ns["FIT_DECODERS"], early_dir)
            _, _, early_resumed = ns["fit_baseline"](early_config, ns["FIT_DECODERS"], early_dir, early_dir / "last.pt")
        assert early["completed_epoch"] == early_resumed["completed_epoch"] == 2
        assert early["stop_reason"] == "early_stopping"
        plot_dir = ROOT / "tmp/training06_verification"
        plot_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ns["BASELINE_DIR"] / "training_curves.png", plot_dir / "training_curves.png")
    print("PASS: notebook/source parity, previous captures retained, no code comments")
    print("PASS: complete synthetic training, all-val inference, 3 decoder candidates and official ranking")
    print("PASS: sampled counts, masked frame accounting, dropout training, learning-rate endpoints")
    print("PASS: best/last checkpoints, predictions, probabilities, reports and learning plot")
    print("PASS: interrupt/resume reproduces exact CPU model states, losses, scores and optimizer steps")
    print("PASS: incompatible resume rejected; early-stopped run resumes without extra training")
    print("Not tested: real CIR convergence, CUDA training speed or challenge performance")


if __name__ == "__main__":
    main()
