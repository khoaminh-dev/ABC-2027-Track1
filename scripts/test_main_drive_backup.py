"""Test Drive snapshot/restore with temporary local fixtures, not user Drive."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
from unittest.mock import patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from append_main_drive_backup import backup_source


def main():
    with tempfile.TemporaryDirectory(prefix="abc_drive_backup_") as temp:
        drive_root = Path(temp) / "drive/MyDrive"
        project = drive_root / "ABC2027"
        study = project / "training_studies/test"
        selected = study / "selected_pipeline"
        selected.mkdir(parents=True)
        (study / "decoder_ensemble_search").mkdir()
        pd.DataFrame([{"candidate": "ensemble_test", "mean_event_f1": .81771}]).to_csv(study / "decoder_ensemble_search/leaderboard.csv", index=False)
        pipeline = {"candidate": "ensemble_test", "members": [{"checkpoint": "model.pt", "weight": 1.0}],
                    "decoder": {"high_threshold": .35}, "report": {"ranking_score": {"f1_mean": .81771}}}
        (selected / "pipeline.json").write_text(json.dumps(pipeline), encoding="utf-8")
        (selected / "model.pt").write_bytes(b"synthetic checkpoint")
        np.savez_compressed(selected / "validation_probabilities.npz", val_00=np.zeros(10))
        pd.DataFrame(columns=["stream_id", "t_start", "t_end", "score"]).to_csv(selected / "validation_predictions.csv", index=False)
        run = project / "training_reports/run"
        run.mkdir(parents=True)
        (run / "config.json").write_text('{}', encoding="utf-8")
        data = project / "data_abc"
        for name in ["README.md", "streams_events.csv", "streams_composition.csv", "sample_submission.csv", "src/abc2027/evaluate.py"]:
            path = data / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture\n", encoding="utf-8")
        cache = Path(temp) / "runtime_cache"
        cache.mkdir()
        fx, fy = cache / "x.npy", cache / "y.npy"
        np.save(fx, np.ones((10, 3, 2, 368), dtype=np.float32))
        np.save(fy, np.zeros(10, dtype=np.int8))
        index = pd.DataFrame([{"stream_id": "train_00", "split": "train", "frames": 10,
                              "feature_path": str(fx), "target_path": str(fy)}])
        fake = types.ModuleType("google.colab")
        fake.drive = types.SimpleNamespace(mount=lambda path: None)
        fake._message = types.SimpleNamespace(blocking_request=lambda *a, **kw: {"ipynb": {"cells": [], "nbformat": 4, "nbformat_minor": 5, "metadata": {}}})
        source = backup_source().replace("/content/drive/MyDrive", drive_root.as_posix())
        ns = {"STUDY_DIR": study, "RUN_DIR": run, "DATA_ROOT": data,
              "PREPROCESS": {"cache_dir": str(cache)}, "TRAIN_RMS": np.ones((3, 2)), "cache_index": index,
              "get_ipython": lambda: types.SimpleNamespace(history_manager=types.SimpleNamespace(input_hist_raw=["print('fixture')"]))}
        originals = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in project.rglob("*") if p.is_file()}
        fake_ipython = types.ModuleType("IPython")
        fake_display = types.ModuleType("IPython.display")
        fake_display.display = lambda value: None
        with patch.dict(sys.modules, {"google.colab": fake, "IPython": fake_ipython, "IPython.display": fake_display}):
            with redirect_stdout(io.StringIO()):
                exec(compile(source, "<Drive backup cell>", "exec"), ns)
            backup = ns["SAVE_DRIVE_DIR"]
            manifest = json.loads((backup / "backup_manifest.json").read_text(encoding="utf-8"))
            assert manifest["status"] == "completed" and manifest["cache_saved"]
            assert manifest["full_notebook_saved"] and manifest["mean_event_f1"] == .81771
            for record in manifest["files"]:
                path = backup / record["path"]
                assert path.stat().st_size == record["bytes"]
                assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
            cache_drive = pd.read_csv(backup / "cache_index_drive.csv")
            for field in ["feature_path", "target_path"]:
                dest = Path(cache_drive.iloc[0][field])
                assert dest.is_relative_to(backup) and dest.is_file()
            restore = json.loads((backup / "RESTORE_RESULTS.ipynb").read_text(encoding="utf-8"))
            restore_source = "".join(restore["cells"][1]["source"])
            restored = {}
            with redirect_stdout(io.StringIO()):
                exec(compile(restore_source, "<restore cell>", "exec"), restored)
            assert restored["pipeline"] == pipeline and len(restored["VAL_PROBABILITIES"]["val_00"]) == 10
            assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in originals.items())
            copied_ckpt = restored["FINAL_DIR"] / "model.pt"
            original = copied_ckpt.read_bytes()
            copied_ckpt.write_bytes(b"x" * len(original))
            try:
                with redirect_stdout(io.StringIO()):
                    exec(compile(restore_source, "<corrupt restore>", "exec"), {})
            except IOError:
                pass
            else:
                raise AssertionError("Corrupt checkpoint accepted")
            copied_ckpt.write_bytes(original)
            fake._message.blocking_request = lambda *a, **kw: None
            with redirect_stdout(io.StringIO()):
                exec(compile(source, "<notebook capture unavailable>", "exec"), ns)
            second = ns["SAVE_DRIVE_DIR"]
            assert second != backup
            manifest2 = json.loads((second / "backup_manifest.json").read_text(encoding="utf-8"))
            assert manifest2["status"] == "completed_with_warnings" and not manifest2["full_notebook_saved"]
    print("PASS: complete snapshot copies/cache remapping/SHA-256 and source preservation")
    print("PASS: generated restore notebook loads metrics/probabilities without training or search")
    print("PASS: corrupted artifact rejected; notebook-capture failure explicitly reported")
    print("Not tested: actual Colab frontend, Drive quota or remote upload speed")


if __name__ == "__main__":
    main()
