import ast
import copy
import hashlib
import importlib.util
import io
import json
import math
from contextlib import redirect_stdout
from pathlib import Path
import random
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
from torch.utils.data import Dataset, DataLoader

from verify_training06 import load_definitions, ToyFitNet

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "notebooks/cells/training10_temporal_context.py").read_text(encoding="utf-8")


def main():
    torch.set_num_threads(2)
    sys.stdout.reconfigure(encoding="utf-8")
    tree = ast.parse(SOURCE)
    assert not any(line.lstrip().startswith("#") for line in SOURCE.splitlines())
    nb = json.loads((ROOT / "notebooks/02_Training_Colab.ipynb").read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 10
    assert "".join(nb["cells"][-1]["source"]) == SOURCE
    assert all(c["outputs"] for c in nb["cells"][:9])
    try:
        import h5py
    except ImportError:
        sys.modules["h5py"] = types.ModuleType("h5py")
    spec = importlib.util.spec_from_file_location("eval10_test", ROOT / "data/src/abc2027/evaluate.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    with tempfile.TemporaryDirectory(prefix="abc2027_training10_") as folder:
        run = Path(folder)
        rows, ground = [], []
        for sid, frames in [("train_00", 900), ("val_00", 437), ("val_01", 235)]:
            x = np.zeros((frames, 3, 2, 368), dtype=np.float32)
            x[:, :, 0, 0] = np.linspace(0, 0.1, frames)[:, None]
            x[180:230, :, 1, :8] = 1.5
            y = np.zeros(frames, dtype=np.int8)
            y[180:230] = 1
            y[50:80] = -1
            feature, target = run / f"{sid}_x.npy", run / f"{sid}_y.npy"
            np.save(feature, x)
            np.save(target, y)
            rows.append(dict(stream_id=sid, split=sid.split("_")[0], frames=frames,
                             feature_path=str(feature), target_path=str(target)))
            ground.append(dict(stream_id=sid, t_start=3.6, t_end=4.6, ignore=False, gt_id=f"g{len(ground)}"))
        index = pd.DataFrame(rows)
        ns = dict(torch=torch, nn=nn, F=F, Dataset=Dataset, DataLoader=DataLoader,
                  np=np, pd=pd, Path=Path, math=math, json=json, hashlib=hashlib,
                  cache_index=index, gt_records=ground, TRAIN_RMS=np.ones((3, 2)),
                  RUN_DIR=run, DATA_ROOT=ROOT / "data", DEVICE=torch.device("cpu"),
                  SEED=2027, RATE_HZ=50.0, PREPROCESS={"version": "synthetic", "cache_dir": str(run)},
                  official_evaluator=evaluator, display=lambda value: None,
                  PRED_COLUMNS=["stream_id", "t_start", "t_end", "score"])
        load_definitions(ROOT / "notebooks/cells/training03_model_smoke.py", ns, True)
        load_definitions(ROOT / "notebooks/cells/training04_evaluation_pipeline.py", ns, True)
        real_net = ns["FallTemporalNet"]
        original_config = copy.deepcopy(ns["MODEL_CONFIG"])
        wide_config = {**original_config, "temporal_dilations": [2, 4, 8, 16, 32],
                       "input_frames": 500, "context_frames_each_side": 150, "temporal_receptive_field_frames": 253}
        torch.manual_seed(2027)
        base_net = real_net(original_config)
        torch.manual_seed(2027)
        wide_net = real_net(wide_config)
        assert ns["state_fingerprint"](base_net) == ns["state_fingerprint"](wide_net)
        assert sum(p.numel() for p in wide_net.parameters()) == 327213
        assert [b.layers[1].dilation[0] for b in wide_net.temporal] == [2, 4, 8, 16, 32]
        tensor = torch.randn(1, 3, 2, 500, 368)
        logits = wide_net(tensor)
        assert logits.shape == (1, 500)
        loss = F.binary_cross_entropy_with_logits(logits[:, 150:350], torch.zeros(1, 200))
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in wide_net.parameters() if p.grad is not None)
        wide_net.eval()
        with torch.no_grad():
            whole = wide_net(tensor)[:, 150:350]
            cropped = wide_net(tensor[:, :, :, 24:476])[:, 126:326]
        torch.testing.assert_close(whole, cropped, rtol=1e-4, atol=1e-5)
        del base_net, wide_net, tensor, logits, loss
        ns["FallTemporalNet"] = ToyFitNet
        ns["VAL_DURATIONS"] = {r["stream_id"]: r["frames"] / 50 for r in rows if r["split"] == "val"}
        ns["VAL_GT"] = [g for g in ground if g["stream_id"].startswith("val_")]
        src6 = (ROOT / "notebooks/cells/training06_baseline_fit.py").read_text(encoding="utf-8")
        exec(compile(src6.split("if BASELINE_RESUME_FROM is None:")[0], "<fit definitions>", "exec"), ns)
        ns["FIT_CONFIG"].update(epochs=2, samples_per_epoch=8, minimum_epochs=2, warmup_epochs=1)
        baseline = run / "baseline"
        baseline.mkdir()
        with redirect_stdout(io.StringIO()):
            ns["model"], _, baseline_summary = ns["fit_baseline"](ns["FIT_CONFIG"], ns["FIT_DECODERS"], baseline)
        load_definitions(ROOT / "notebooks/cells/training07_error_audit.py", ns)
        load_definitions(ROOT / "notebooks/cells/training09_decoder_experiment.py", ns)
        files = {name: baseline / name for name in ["manifest.json", "summary.json", "best_val_report.json", "best_val_predictions.csv", "best_val_probabilities.npz"]}
        with np.load(files["best_val_probabilities.npz"]) as saved:
            probs = {sid: saved[sid].copy() for sid in saved.files}
        ns.update(DECODER9_BASELINE_DIR=baseline, decoder9_manifest=json.loads(files["manifest.json"].read_text()),
                  decoder9_summary=baseline_summary, decoder9_hashes={k: hashlib.sha256(p.read_bytes()).hexdigest() for k,p in files.items()},
                  decoder9_files=files, decoder9_probs=probs, decoder9_ground=ns["VAL_GT"],
                  decoder9_durations=ns["VAL_DURATIONS"], decoder9_evaluator=evaluator,
                  decoder9_baseline=baseline_summary["decoder"], decoder9_type={g["gt_id"]: "Chute04" for g in ns["VAL_GT"]})
        gpu_checks = [node for node in tree.body if isinstance(node, ast.If) and ast.unparse(node.test) == "DEVICE.type != 'cuda'"]
        assert len(gpu_checks) == 1
        tree.body.remove(gpu_checks[0])
        tree.body = [node for node in tree.body if not (isinstance(node, ast.ImportFrom) and node.module == "IPython.display")]
        executable = compile(tree, "<cell10 CPU synthetic integration, GPU guard bypassed>", "exec")
        plt.show = lambda: None
        baseline_hash = ns["state_fingerprint"](ns["model"])
        rng_before = torch.get_rng_state().clone()
        with redirect_stdout(io.StringIO()):
            exec(executable, ns)
        assert ns["MODEL_CONFIG"] == original_config
        assert (ns["INPUT_FRAMES"], ns["CORE_FRAMES"], ns["CONTEXT"]) == (400, 200, 100)
        assert ns["state_fingerprint"](ns["model"]) == baseline_hash
        assert torch.equal(torch.get_rng_state(), rng_before)
        assert ns["context10_summary"]["completed_epoch"] == 2
        assert ns["context10_summary"]["optimizer_steps"] == 2
        assert len(ns["context10_comparison"]) == 4
        assert len(ns["context10_type_table"]) == 4
        assert len(ns["context10_stream_table"]) == 8
        full_hash = ns["state_fingerprint"](ns["context10_model"])
        full_last = torch.load(ns["CONTEXT10_DIR"] / "last.pt", weights_only=True)
        with redirect_stdout(io.StringIO()):
            exec(executable, ns)
        assert ns["state_fingerprint"](ns["context10_model"]) == full_hash
        assert ns["context10_summary"]["optimizer_steps"] == 2
        original_dataset = ns["StreamWindowDataset"](index, ground, "train", ns["TRAIN_RMS"], samples_per_epoch=8)
        baseline_samples = [original_dataset[i] for i in range(8)]
        with ns["context10_runtime"](wide_config):
            wide_dataset = ns["StreamWindowDataset"](index, ground, "train", ns["TRAIN_RMS"], samples_per_epoch=8)
            wide_samples = [wide_dataset[i] for i in range(8)]
            for b, w in zip(baseline_samples, wide_samples):
                assert b["core_start"] == w["core_start"] and b["sampling"] == w["sampling"]
                torch.testing.assert_close(b["y"], w["y"], rtol=0, atol=0)
                torch.testing.assert_close(b["x"], w["x"][:, :, 50:450], rtol=0, atol=0)
        try:
            with ns["context10_runtime"](wide_config):
                raise KeyboardInterrupt("context restoration test")
        except KeyboardInterrupt:
            pass
        assert ns["MODEL_CONFIG"] == original_config
        for ds in [original_dataset, wide_dataset]:
            for mapping in list(ds.features.values()) + list(ds.targets.values()):
                mapping._mmap.close()
        ns["CONTEXT10_RESUME_FROM"] = None
        real_save = ns["atomic_torch_save"]
        def interrupted_save(payload, path):
            real_save(payload, path)
            if Path(path).name == "last.pt" and payload["completed_epoch"] == 1:
                raise KeyboardInterrupt("synthetic interruption")
        ns["atomic_torch_save"] = interrupted_save
        try:
            with redirect_stdout(io.StringIO()):
                exec(executable, ns)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("Expected interrupt")
        assert ns["MODEL_CONFIG"] == original_config
        assert ns["state_fingerprint"](ns["model"]) == baseline_hash
        assert torch.equal(torch.get_rng_state(), rng_before)
        ns["atomic_torch_save"] = real_save
        with redirect_stdout(io.StringIO()):
            exec(executable, ns)
        assert ns["state_fingerprint"](ns["context10_model"]) == full_hash
        resumed_last = torch.load(ns["CONTEXT10_DIR"] / "last.pt", weights_only=True)
        for k in full_last["model_state"]:
            torch.testing.assert_close(full_last["model_state"][k], resumed_last["model_state"][k], rtol=0, atol=0)
        ns["CONTEXT10_RESUME_FROM"] = baseline / "last.pt"
        try:
            with redirect_stdout(io.StringIO()):
                exec(executable, ns)
        except ValueError as err:
            assert "Resume" in str(err)
        else:
            raise AssertionError("Baseline resume must be rejected")
        render = ROOT / "tmp/training10_verification"
        render.mkdir(parents=True, exist_ok=True)
        # The last rejected attempt changes CONTEXT10_DIR only, so use the last successful summary.
        shutil.copy2(Path(ns["context10_summary"]["run_directory"]) / "context_comparison.png", render / "context_comparison.png")
    print("PASS: notebook parity; nine prior evidence cells preserved; no notebook code comments")
    print("PASS: real architecture 327213 parameters; identical initialization; 500-frame forward/backward; sufficient context crop")
    print("PASS: identical train core selection/targets/central features; context restored after exception")
    print("PASS: complete synthetic training/evaluation with unchanged 3-decoder selection and fixed D00/D08 comparisons")
    print("PASS: baseline files/model/config/RNG unchanged; completed rerun adds no training; baseline resume rejected")
    print("PASS: interrupted run resumes to identical CPU state; final reports/tables/figure saved")
    print("Not tested: CUDA execution, real-data convergence, score improvement or runtime estimate")


if __name__ == "__main__":
    main()
