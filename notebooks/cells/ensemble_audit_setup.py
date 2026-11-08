from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import h5py
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy.signal import lfilter
from IPython.display import display, Markdown
from google.colab import drive

if not Path("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")
DATA_ROOT = Path("/content/drive/MyDrive/ABC2027/data_abc")
STUDY_DIR = DATA_ROOT.parent / "training_studies/context_state_27d7d2cfc24d83e87dfa"
BUNDLE_DIR = STUDY_DIR / "selected_pipeline"
VERIFY_VAL_RAW_HASHES = True
PLOT_SIGNAL = True
MAX_CASE_FIGURES = 12
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
AUDIT_DIR = DATA_ROOT.parent / "audit_reports" / "ensemble_context_comparison" / RUN_ID
if not AUDIT_DIR.resolve().is_relative_to(Path("/content/drive/MyDrive").resolve()):
    raise ValueError("Output must be on Drive")
for source in [DATA_ROOT, STUDY_DIR, BUNDLE_DIR]:
    if AUDIT_DIR.resolve().is_relative_to(source.resolve()):
        raise ValueError("Output must not be inside a source directory")
AUDIT_DIR.mkdir(parents=True, exist_ok=False)
print("Read-only sources:", STUDY_DIR)
print("New report:", AUDIT_DIR)
print("CPU đủ dùng; không train, không inference lại network, không sửa checkpoint/decoder.")
