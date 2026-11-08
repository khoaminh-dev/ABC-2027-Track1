from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import platform

import h5py
import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from IPython.display import display
from google.colab import drive

if not Path('/content/drive/MyDrive').is_dir(): drive.mount('/content/drive')
DATA_ROOT=Path('/content/drive/MyDrive/ABC2027/data_abc')
OOF_SOURCE=DATA_ROOT.parent/'training_studies/stream_oof_refiner_5ec9f0b34220f81d7421'
FUSION_SOURCE=DATA_ROOT.parent/'event_fusion_experiments/20261026T044204_246985Z'
ANCHOR_BUNDLE=FUSION_SOURCE/'selected_event_pipeline'
RUN_ID=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
MR_DIR=DATA_ROOT.parent/'training_studies'/'marginal_rescue_six_model'/RUN_ID
if not MR_DIR.resolve().is_relative_to(Path('/content/drive/MyDrive').resolve()):
    raise ValueError('Output must stay on Drive')
required=[DATA_ROOT/'streams_events.csv',DATA_ROOT/'src/abc2027/evaluate.py',
          OOF_SOURCE/'completion.json',OOF_SOURCE/'output_manifest.json',
          ANCHOR_BUNDLE/'artifact_manifest.json',ANCHOR_BUNDLE/'selected_policy.json',
          ANCHOR_BUNDLE/'validation_predictions.csv',ANCHOR_BUNDLE/'base_models/pipeline.json']
missing=[str(path) for path in required if not path.is_file()]
if missing: raise FileNotFoundError('Thiếu artifacts: '+str(missing))
MR_DIR.mkdir(parents=True,exist_ok=False)


def mr_sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024**2),b''): digest.update(block)
    return digest.hexdigest()


def mr_json(payload,path):
    path=Path(path);pending=path.with_name(path.name+'.pending')
    pending.write_text(json.dumps(payload,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False),encoding='utf-8')
    pending.replace(path)


def mr_child(root,relative):
    root=Path(root).resolve();path=(root/relative).resolve()
    if not path.is_relative_to(root): raise ValueError('Unsafe manifest path')
    return path


print('OOF source:',OOF_SOURCE)
print('Frozen anchor bundle:',ANCHOR_BUNDLE)
print('New marginal-rescue experiment:',MR_DIR)
print('CPU đủ dùng; không train neural network, không sửa source/baseline.')
