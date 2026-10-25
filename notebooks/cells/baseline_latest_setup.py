from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import platform
import random
import re
import h5py
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from google.colab import drive

if not Path("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")
DATA_ROOT = Path("/content/drive/MyDrive/ABC2027/data_abc")
SELECTED_DIR = Path("/content/drive/MyDrive/ABC2027/training_studies/cnn_tcn_scratch_sweep_v1_7bb23c170d05b8e2/selected_pipeline")
PROJECT_DIR = DATA_ROOT.parent
LATEST_BATCH_SIZE = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
LATEST_DIR = PROJECT_DIR / "baseline_latest" / RUN_ID
if not LATEST_DIR.resolve().is_relative_to(Path("/content/drive/MyDrive").resolve()):
    raise ValueError("Output must be on Drive.")


def latest_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def latest_json(payload, path):
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def latest_child(root, name):
    candidate = (Path(root) / name).resolve()
    if not candidate.is_relative_to(Path(root).resolve()):
        raise ValueError("Path outside artifact directory.")
    return candidate


required = [SELECTED_DIR / name for name in ["pipeline.json", "validation_probabilities.npz", "validation_predictions.csv"]]
required += [DATA_ROOT / name for name in ["streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise FileNotFoundError(f"Thiếu artifacts; sửa SELECTED_DIR nếu đã di chuyển: {missing}")
PIPELINE = json.loads((SELECTED_DIR / "pipeline.json").read_text(encoding="utf-8"))
LATEST_DIR.mkdir(parents=True, exist_ok=False)
latest_json({"device": str(DEVICE), "torch": str(torch.__version__), "cuda": torch.version.cuda,
             "python": platform.python_version(), "source": str(SELECTED_DIR),
             "implementation_sha256": LATEST_IMPLEMENTATION_SHA256}, LATEST_DIR / "runtime.json")
print(f"Device: {DEVICE} | output: {LATEST_DIR}")
if DEVICE.type != "cuda":
    print("CPU chạy được nhưng chậm; nên chọn GPU để kiểm tra toàn bộ validation.")
