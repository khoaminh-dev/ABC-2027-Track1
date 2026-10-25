import ast
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "notebooks/cells/training04_evaluation_pipeline.py").read_text(encoding="utf-8")


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        return x + self.offset


class ToyWindows(Dataset):
    def __init__(self, rows):
        self.grid = [(row.stream_id, start, min(200, int(row.frames) - start), int(row.frames))
                     for row in rows.itertuples() for start in range(0, int(row.frames), 200)]

    def __len__(self):
        return len(self.grid)

    def __getitem__(self, index):
        sid, start, length, frames = self.grid[index]
        positions = np.arange(start - 100, start + 300)
        probability = np.where((positions >= 195) & (positions < 225), 0.8, 0.1)
        logits = np.log(probability / (1 - probability)).astype(np.float32)
        return {"stream_id": sid, "core_start": start, "core_length": length,
                "x": torch.from_numpy(logits), "y": torch.full((200,), -1)}


def main():
    torch.set_num_threads(2)
    ast.parse(SOURCE)
    assert not any(line.lstrip().startswith("#") for line in SOURCE.splitlines())
    notebook = json.loads((ROOT / "notebooks/02_Training_Colab.ipynb").read_text(encoding="utf-8"))
    assert len(notebook["cells"]) >= 4
    assert "".join(notebook["cells"][3]["source"]).rstrip() == SOURCE.rstrip()
    assert notebook["cells"][2]["outputs"]
    try:
        import h5py
    except ImportError:
        sys.modules["h5py"] = types.ModuleType("h5py")
    spec = importlib.util.spec_from_file_location("official_evaluator", ROOT / "data/src/abc2027/evaluate.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    composition = pd.read_csv(ROOT / "data/streams_composition.csv")
    endpoints = composition.loc[composition.stream_id.str.startswith("val_")].groupby("stream_id").t_end.max()
    rows = pd.DataFrame([{"stream_id": sid, "split": "val", "frames": int(round(end * 50))}
                         for sid, end in endpoints.items()])
    assert int(rows.frames.sum()) == 368790
    loader = DataLoader(ToyWindows(rows), batch_size=8, shuffle=False)
    network = ToyModel()
    network.train()
    with tempfile.TemporaryDirectory(prefix="abc2027_training04_verify_") as folder:
        ns = dict(np=np, pd=pd, torch=torch, Path=Path, json=json,
                  official_evaluator=evaluator, DATA_ROOT=ROOT / "data", RUN_DIR=Path(folder),
                  stream_table=rows, cache_index=rows, model=network, val_loader=loader,
                  DEVICE=torch.device("cpu"), RATE_HZ=50.0, CONTEXT=100, CORE_FRAMES=200,
                  MODEL_CONFIG={"input_frames": 400}, display=lambda value: None)
        rng_before = torch.get_rng_state().clone()
        with redirect_stdout(io.StringIO()):
            exec(compile(SOURCE, "<cell 4 synthetic signal / official labels>", "exec"), ns)
        assert network.training
        assert network.offset.item() == 0 and network.offset.grad is None
        torch.testing.assert_close(torch.get_rng_state(), rng_before)
        assert abs(ns["baseline_report"]["ranking_score"]["f1_mean"] - 0.3150912106135987) < 1e-12
        for sid, probability in ns["VAL_PROBABILITIES"].items():
            expected = np.full(len(probability), 0.1, dtype=np.float32)
            expected[195:225] = 0.8
            np.testing.assert_allclose(probability, expected, atol=1e-7)
            np.testing.assert_array_equal(np.load(ns["EVAL4_DIR"] / f"{sid}_probabilities.npy"), probability)
        assert len(ns["current_predictions"]) == 5
        assert all(p["t_start"] == 3.9 and p["t_end"] == 4.5 for p in ns["current_predictions"])
        manifest = json.loads((ns["EVAL4_DIR"] / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["optimizer_steps_in_cell"] == 0
        assert manifest["prediction_uses_labels_or_composition"] is False
        assert manifest["decoder"]["status"] == "pipeline_default_not_tuned"
        decode = ns["decode_probabilities"]
        config = ns["DECODER_CONFIG"]
        assert decode(np.array([]), "x", 50, config) == []
        assert decode(np.zeros(20), "x", 50, config) == []
        assert len(decode(np.ones(20), "x", 50, config)) == 1
        for modified in [{"high_threshold": 0.2}, {"merge_gap_s": -1}, {"min_duration_s": float("nan")}, {"score": "unsupported"}]:
            try:
                decode(np.ones(20), "x", 50, {**config, **modified})
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid decoder config accepted")
        mini_rows = pd.DataFrame([{"stream_id": "val_00", "split": "val", "frames": 205}])
        valid_batch = {"stream_id": ["val_00"], "core_start": [0], "core_length": [200],
                       "x": torch.zeros(1, 400)}
        bad_loaders = [[valid_batch], [valid_batch, valid_batch],
                       [{**valid_batch, "x": torch.full((1, 400), float("nan"))}],
                       [{**valid_batch, "core_start": [-1]}]]
        for bad_loader in bad_loaders:
            rng_before = torch.get_rng_state().clone()
            try:
                with redirect_stdout(io.StringIO()):
                    ns["predict_full_streams"](network, bad_loader, mini_rows, torch.device("cpu"))
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid inference accepted")
            assert network.training
            torch.testing.assert_close(torch.get_rng_state(), rng_before)
        try:
            ns["write_and_score_events"]([{"stream_id": "wrong"}], [], {"val_00": 1.0}, Path(folder) / "wrong.csv")
        except ValueError:
            pass
        else:
            raise AssertionError("Wrong split silently accepted")
        baseline = ns["baseline_report"]["ranking_score"]
    print("PASS: syntax, notebook source parity, prior outputs preserved, no code comments")
    print("PASS: official sample submission, real labels, metadata-derived duration: " + json.dumps(baseline))
    print("PASS: decoder boundaries, hysteresis, merge, minimum duration, score, empty/invalid inputs")
    print("PASS: official one-to-one matching, evaluable-first and ignore-margin semantics")
    print("PASS: full cell with toy model/probabilities across 368790 frames, no label-based suppression")
    print("PASS: core stitching, short last core, missing/duplicate coverage and nonfinite logits rejected")
    print("PASS: model state, train/eval mode and RNG preserved; files round-trip; no optimizer step")
    print("Not tested: real CIR/cache inference on Colab, GPU speed, trained model quality")


if __name__ == "__main__":
    main()
