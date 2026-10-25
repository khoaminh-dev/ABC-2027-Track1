"""CPU integration tests with synthetic cached streams (no HDF5 read/GPU training)."""
import ast
import copy
from contextlib import redirect_stdout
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
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
nb = json.loads((ROOT / 'notebooks/experiments/01_cnn_tcn_sweep.ipynb').read_text(encoding='utf-8'))
assert len(nb['cells']) == 7
before = json.loads((ROOT / 'reports/training/main_before_sweep.ipynb').read_text(encoding='utf-8'))
assert nb['cells'][:2] == before['cells'][:2]
sources = [''.join(c['source']) for c in nb['cells']]
for code in sources:
    ast.parse(code)
assert all(not c['outputs'] and c['execution_count'] is None for c in nb['cells'][2:])
assert 'restore_checkpoint' not in ''.join(sources[2:])
assert 'BASELINE_REFERENCE_DIR' not in ''.join(sources[2:])
torch.set_num_threads(2)
try:
    import h5py
except ImportError:
    sys.modules['h5py'] = types.ModuleType('h5py')
spec = importlib.util.spec_from_file_location('sweep_eval', ROOT / 'data/src/abc2027/evaluate.py')
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)

def definitions(code, ns):
    tree = ast.parse(code)
    names = {'MODEL_CONFIG', 'INPUT_FRAMES', 'CORE_FRAMES', 'CONTEXT', 'DECODER_CONFIG'}
    keep = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) or
            isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)]
    exec(compile(ast.Module(body=keep, type_ignores=[]), '<definitions>', 'exec'), ns)

class ToyNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(2, 8, 3, padding=1), nn.GELU(),
                                 nn.Dropout(config['dropout']), nn.Conv1d(8, 1, 1))
    def forward(self, x):
        return self.net(x[:, 0, :, :, 0]).squeeze(1)

with tempfile.TemporaryDirectory(prefix='abc_sweep_test_') as tmp:
    root = Path(tmp)
    rows, gt = [], []
    for sid, frames in [('train_00', 1200), ('train_01', 1250), ('val_00', 615), ('val_01', 237)]:
        x = np.zeros((frames, 3, 2, 368), np.float32)
        y = np.zeros(frames, np.int8)
        a, b = (450, 530) if sid.startswith('train') else (180, 225)
        x[a:b, :, 0, 0] = 2
        y[a:b] = 1
        y[30:60] = -1
        xp, yp = root / f'{sid}_x.npy', root / f'{sid}_y.npy'
        np.save(xp, x); np.save(yp, y)
        rows.append(dict(stream_id=sid, split=sid.split('_')[0], frames=frames,
                         feature_path=str(xp), target_path=str(yp)))
        gt.append(dict(stream_id=sid, t_start=a/50, t_end=b/50, ignore=False))
    index = pd.DataFrame(rows)
    ns = dict(torch=torch, nn=nn, F=F, Dataset=Dataset, DataLoader=DataLoader, np=np, pd=pd,
              Path=Path, math=math, json=json, hashlib=hashlib, copy=copy, shutil=shutil,
              cache_index=index, stream_table=index, gt_records=gt, TRAIN_RMS=np.ones((3, 2)),
              RUN_DIR=root, PROJECT_DIR=root, DATA_ROOT=ROOT/'data', DEVICE=torch.device('cpu'),
              SEED=2027, RATE_HZ=50., PREPROCESS={'version':'synthetic', 'cache_dir':str(root)},
              official_evaluator=evaluator, display=lambda x: None,
              PRED_COLUMNS=['stream_id','t_start','t_end','score'])
    definitions(sources[3], ns)
    definitions(sources[4], ns)
    ns['run_evaluation_contract_tests'](root)
    real_network = ns['FallTemporalNet'](ns['MODEL_CONFIG'])
    assert sum(p.numel() for p in real_network.parameters()) == 327213
    ns['FallTemporalNet'] = ToyNet
    ns['VAL_DURATIONS'] = {r['stream_id']: r['frames']/50 for r in rows if r['split']=='val'}
    ns['VAL_GT'] = [g for g in gt if g['stream_id'].startswith('val')]
    ns['val_loader'] = DataLoader(ns['StreamWindowDataset'](index, gt, 'val', ns['TRAIN_RMS']), batch_size=8)
    code = sources[5]
    engine, runner = code.split('import gc\n', 1)
    exec(compile(engine, '<engine>', 'exec'), ns)
    ns['FIT_CONFIG'].update(epochs=2, samples_per_epoch=8, minimum_epochs=2,
                            warmup_epochs=1, learning_rate=.005, minimum_learning_rate=.0005)
    ns['STUDY_RUNTIME'] = {'gpu': 'synthetic_cpu'}
    config = {**ns['FIT_CONFIG'], 'positive_weight': 1.5}
    full = root/'full'; full.mkdir()
    with redirect_stdout(io.StringIO()):
        network, _, summary = ns['fit_baseline'](config, ns['FIT_DECODERS'], full)
    expected_hash = ns['state_fingerprint'](network)
    interrupted = root/'interrupted'; interrupted.mkdir()
    real_save = ns['atomic_torch_save']
    def stop_after_one(payload, path):
        real_save(payload, path)
        if Path(path).name == 'last.pt' and payload['completed_epoch'] == 1:
            raise KeyboardInterrupt('test interruption')
    ns['atomic_torch_save'] = stop_after_one
    try:
        with redirect_stdout(io.StringIO()):
            ns['fit_baseline'](config, ns['FIT_DECODERS'], interrupted)
    except KeyboardInterrupt:
        pass
    ns['atomic_torch_save'] = real_save
    with redirect_stdout(io.StringIO()):
        resumed, _, _ = ns['fit_baseline'](config, ns['FIT_DECODERS'], interrupted, interrupted/'last.pt')
    assert ns['state_fingerprint'](resumed) == expected_hash
    runner = 'import gc\n' + runner
    runner = runner.replace('torch.cuda.get_device_name(0)', '"synthetic_cpu"')
    runner = runner.replace('[1.0, 1.5, 2.0], [0.15, 0.30]', '[1.0, 1.5], [0.15]')
    with redirect_stdout(io.StringIO()):
        exec(compile(runner, '<study_runner>', 'exec'), ns)
        first_results = copy.deepcopy(ns['study_results'])
        exec(compile(runner, '<study_rerun>', 'exec'), ns)
    assert first_results == ns['study_results']
    assert len(first_results) == 4
    source = sources[6]
    head = source.split('print(f"{len(TRAIN_PLAN)} single models')[0]
    exec(compile(head, '<search_definitions>', 'exec'), ns)
    assert len(ns['DECODER_GRID']) == 276
    source = source.replace('[0.20, 0.30, 0.35, 0.50, 0.65, 0.80], [0.05, 0.10, 0.20, 0.30]', '[0.35, 0.50], [0.20]')
    source = source.replace('[0.0, 0.20, 0.40], [0.20, 0.40, 0.60, 0.80]', '[0.20], [0.20, 0.60]')
    with redirect_stdout(io.StringIO()):
        exec(compile(source, '<search_export>', 'exec'), ns)
        export1 = copy.deepcopy(ns['export'])
        exec(compile(source, '<search_resume>', 'exec'), ns)
    assert ns['export'] == export1
    assert len(ns['ensemble_plans']) == 35
    assert (ns['FINAL_DIR']/'validation_predictions.csv').is_file()
    assert len(ns['search_results']) == 39
    dataset = ns['val_loader'].dataset
    for mapping in list(dataset.features.values()) + list(dataset.targets.values()):
        mapping._mmap.close()
    dataset.features.clear()
    dataset.targets.clear()
print('PASS: notebook syntax; first two preserved; decoder contracts; 327213 params; weighted training; exact epoch resume; completed-run skip; 276 decoder grid; 35 ensembles; export reload/inference; search resume.')
