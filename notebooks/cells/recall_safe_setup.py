from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import platform
import shutil

import h5py
import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from IPython.display import display
from google.colab import drive

if not Path('/content/drive/MyDrive').is_dir():
    drive.mount('/content/drive')
DATA_ROOT = Path('/content/drive/MyDrive/ABC2027/data_abc')
OOF_SOURCE = DATA_ROOT.parent / 'training_studies/stream_oof_refiner_5ec9f0b34220f81d7421'
FUSION_SOURCE = DATA_ROOT.parent / 'event_fusion_experiments/20261026T044204_246985Z'
ANCHOR_BUNDLE = FUSION_SOURCE / 'selected_event_pipeline'
RUN_ID = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
RS_DIR = DATA_ROOT.parent / 'training_studies' / 'recall_safe_six_model' / RUN_ID
if not RS_DIR.resolve().is_relative_to(Path('/content/drive/MyDrive').resolve()):
    raise ValueError('Output must stay on Drive')
for source in [DATA_ROOT, OOF_SOURCE, FUSION_SOURCE, ANCHOR_BUNDLE]:
    if RS_DIR.resolve().is_relative_to(source.resolve()):
        raise ValueError('Output cannot be inside a source folder')
required = [DATA_ROOT/'streams_events.csv', DATA_ROOT/'src/abc2027/evaluate.py',
            OOF_SOURCE/'completion.json', OOF_SOURCE/'output_manifest.json',
            OOF_SOURCE/'oof_proposals.csv', OOF_SOURCE/'oof_targets_TRAIN_ONLY.csv',
            ANCHOR_BUNDLE/'artifact_manifest.json', ANCHOR_BUNDLE/'selected_policy.json',
            ANCHOR_BUNDLE/'validation_predictions.csv', ANCHOR_BUNDLE/'base_models/pipeline.json']
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise FileNotFoundError('Thiếu artifacts; sửa OOF_SOURCE/FUSION_SOURCE nếu đã di chuyển: '+str(missing))
RS_DIR.mkdir(parents=True, exist_ok=False)


def rs_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def rs_json(payload, path):
    path = Path(path)
    pending = path.with_name(path.name+'.pending')
    pending.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                  indent=2, allow_nan=False), encoding='utf-8')
    pending.replace(path)


def rs_child(root, relative):
    root, path = Path(root).resolve(), (Path(root)/relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Unsafe manifest path')
    return path


print('Read-only OOF source:', OOF_SOURCE)
print('Read-only six-model anchor:', ANCHOR_BUNDLE)
print('New experiment:', RS_DIR)
print('CPU đủ dùng; không train neural network, không sửa baseline/source.')
