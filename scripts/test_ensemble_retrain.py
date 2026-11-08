"""Synthetic training/resume/export plus recipe parity with the historical main notebook."""
import ast
import copy
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import platform
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tmp/training08_testdeps"))
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from build_ensemble_retrain import sources, trainer_source, inference_library, read, DESTINATION
from verify_training06 import load_definitions


def rejects(fn, error=ValueError):
    try:
        fn()
    except error:
        return
    raise AssertionError("Expected failure")


def main():
    torch.set_num_threads(2)
    code = sources()
    nb = json.loads(DESTINATION.read_text(encoding='utf-8'))
    assert ["".join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'] == code
    for cell in code:
        ast.parse(cell)
    protected = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / 'notebooks').rglob('*.ipynb') if p != DESTINATION}
    boot = {}
    exec(compile(ast.Module(body=ast.parse(code[0]).body[:3], type_ignores=[]), 'bootstrap', 'exec'), boot)
    backup = boot['RETRAIN_REPRODUCTION_SOURCE']
    ast.parse(backup)
    again = {}
    exec(compile(ast.Module(body=ast.parse(backup).body[:3], type_ignores=[]), 'bootstrap', 'exec'), again)
    assert again['RETRAIN_REPRODUCTION_SOURCE'] == backup
    spec = importlib.util.spec_from_file_location('official', ROOT / 'data/src/abc2027/evaluate.py')
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    with tempfile.TemporaryDirectory(prefix='abc_retrain_') as tmp:
        root = Path(tmp)
        data, runtime, session = root / 'data', root / 'runtime', root / 'session'
        runtime.mkdir(); session.mkdir()
        (data / 'src/abc2027').mkdir(parents=True)
        for name in ['streams_events.csv', 'streams_composition.csv', 'src/abc2027/evaluate.py']:
            shutil.copyfile(ROOT / 'data' / name, data / name)
        rows, ground = [], []
        for split, n in [('train', 900), ('val', 437)]:
            sid = split + '_00'
            directory = data / 'streams' / split
            directory.mkdir(parents=True)
            raw = np.random.default_rng(3).normal(0, .01, (3, n, 368)).astype(np.float32)
            with h5py.File(directory / 'stream_00.h5', 'w') as h:
                h['cir'] = raw
                h['t'] = np.arange(n) / 50
                h['radar_serials'] = [29171, 29444, 30722]
            rows.append({'stream_id': sid, 'split': split, 'frames': n})
            ground.extend([{'stream_id': sid, 't_start': 2., 't_end': 3., 'ignore': False},
                           {'stream_id': sid, 't_start': 6., 't_end': 6.5, 'ignore': True}])
        ns = dict(Path=Path, np=np, pd=pd, torch=torch, nn=nn, F=F, Dataset=Dataset, DataLoader=DataLoader,
                  math=math, copy=copy, hashlib=hashlib, json=json, platform=platform, h5py=h5py, plt=plt,
                  importlib=importlib, DATA_ROOT=data, RUN_DIR=session, DEVICE=torch.device('cpu'), SEED=2027,
                  stream_table=pd.DataFrame(rows), gt_records=ground, official_evaluator=evaluator,
                  display=lambda x: None, PRED_COLUMNS=['stream_id', 't_start', 't_end', 'score'],
                  RETRAIN_TAG='synthetic', RETRAIN_IMPLEMENTATION_SHA256='test_v1', RETRAIN_REPRODUCTION_SOURCE=backup,
                  RETRAIN_INFERENCE_SOURCE=inference_library().replace('Path("/content")', f'Path({str(runtime)!r})'))
        with redirect_stdout(io.StringIO()):
            exec(code[1].replace('Path("/content")', f'Path({str(runtime)!r})'), ns)
        load_definitions(ROOT / 'notebooks/cells/training03_model_smoke.py', ns, True)
        load_definitions(ROOT / 'notebooks/cells/training04_evaluation_pipeline.py', ns, True)
        ns.update(model=None, val_loader=None, VAL_DURATIONS={'val_00': 437/50},
                  VAL_GT=[g for g in ground if g['stream_id'] == 'val_00'],
                  events=pd.DataFrame([{**g, 'fall_type': 'Chute04'} for g in ground]))
        exec(trainer_source(), ns)
        main_nb = json.loads((ROOT / 'notebooks/experiments/01_cnn_tcn_sweep.ipynb').read_text(encoding='utf-8'))
        historical = next(''.join(c['source']) for c in main_nb['cells'] if 'def fit_baseline' in ''.join(c['source']))
        config_nodes = [node for node in ast.parse(historical).body if isinstance(node, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id in {'FIT_CONFIG', 'FIT_DECODERS'} for t in node.targets)]
        old = dict(SEED=2027, DECODER_CONFIG=ns['DECODER_CONFIG'])
        exec(compile(ast.Module(body=config_nodes, type_ignores=[]), 'old_recipe', 'exec'), old)
        assert old['FIT_CONFIG'] == ns['FIT_CONFIG'] and old['FIT_DECODERS'] == ns['FIT_DECODERS']
        def loss_nodes(source):
            tree = ast.parse(source)
            return [ast.dump(node, include_attributes=False) for node in ast.walk(tree)
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in {'logits', 'valid', 'element_loss', 'loss'} for t in node.targets)]
        assert loss_nodes(historical) == loss_nodes(trainer_source())
        assert sum(p.numel() for p in ns['FallTemporalNet'](ns['MODEL_CONFIG']).parameters()) == 327213
        print('PASS original main FIT_CONFIG, 3+1 checkpoint decoder plan, weighted BCE computation, architecture')
        # Small real CNN/TCN configuration only for CPU integration speed.
        ns['MODEL_CONFIG'].update(range_channels=[2, 3, 4], hidden_channels=8, temporal_dilations=[1], pooled_range_bins=2)
        ns['FIT_CONFIG'].update(epochs=2, minimum_epochs=2, early_stop_patience=9, samples_per_epoch=4, batch_size=2, warmup_epochs=1)
        val_data = ns['StreamWindowDataset'](ns['cache_index'], ground, 'val', ns['TRAIN_RMS'])
        ns['val_loader'] = DataLoader(val_data, batch_size=2)
        with redirect_stdout(io.StringIO()):
            exec('import gc\n' + read('ensemble_retrain_run.py'), ns)
            exec(read('ensemble_retrain_export.py'), ns)
        assert len(ns['RETRAIN_RESULTS']) == 4
        assert [r['positive_weight'] for r in ns['RETRAIN_RESULTS']] == [1., 1.5, 2., 1.]
        assert [r['seed'] for r in ns['RETRAIN_RESULTS']] == [3407, 2027, 3407, 2027]
        assert len(ns['RETRAIN_DECODERS']) == 4
        assert ns['RETRAIN_DECODERS'][-1]['min_duration_s'] == .6
        assert ns['pipeline']['historical_checkpoint_loaded'] is False
        assert ns['RETRAIN_FINAL_DECODER']['high_threshold'] == .8
        expected = sum(.25 * p['val_00'].astype(np.float64) for p in ns['RETRAIN_PROBABILITIES'].values()).astype(np.float32)
        np.testing.assert_array_equal(ns['RETRAIN_ENSEMBLE']['val_00'], expected)
        # Check training positive-weight gradient semantics including ignored core/padding.
        logits = torch.zeros(1, 400, requires_grad=True)
        y = torch.zeros(1, 200); y[:, 50:60] = 1; y[:, 100:110] = -1
        valid = y >= 0
        values = F.binary_cross_entropy_with_logits(logits[:, 100:300], y.clamp_min(0), pos_weight=torch.tensor(2.), reduction='none')
        ((values * valid).sum() / valid.sum()).backward()
        assert abs(logits.grad[0, 150] / logits.grad[0, 120]) == 2
        assert (logits.grad[:, 200:210] == 0).all() and (logits.grad[:, :100] == 0).all()
        last_path = ns['RETRAIN_DIR'] / ns['RETRAIN_PLAN'][-1]['run_id'] / 'last.pt'
        reference = torch.load(last_path, weights_only=True)
        assert reference['optimizer_steps'] == 4
        interrupted = root / 'interrupted'; interrupted.mkdir()
        original_save = ns['atomic_torch_save']
        def interrupt(payload, path):
            original_save(payload, path)
            if Path(path).name == 'last.pt' and payload['completed_epoch'] == 1:
                raise KeyboardInterrupt()
        ns['atomic_torch_save'] = interrupt
        with redirect_stdout(io.StringIO()):
            rejects(lambda: ns['fit_baseline'](reference['fit_config'], ns['RETRAIN_DECODERS'], interrupted), KeyboardInterrupt)
        ns['atomic_torch_save'] = original_save
        with redirect_stdout(io.StringIO()):
            ns['fit_baseline'](reference['fit_config'], ns['RETRAIN_DECODERS'], interrupted, interrupted / 'last.pt')
        resumed = torch.load(interrupted / 'last.pt', weights_only=True)
        for k in reference['model_state']:
            torch.testing.assert_close(reference['model_state'][k], resumed['model_state'][k], atol=0, rtol=0)
        with redirect_stdout(io.StringIO()):
            ns['fit_baseline'](reference['fit_config'], ns['RETRAIN_DECODERS'], interrupted, interrupted / 'last.pt')
            rejects(lambda: ns['fit_baseline']({**reference['fit_config'], 'positive_weight': 9.}, ns['RETRAIN_DECODERS'], interrupted, interrupted / 'last.pt'))
        assert torch.load(interrupted / 'last.pt', weights_only=True)['optimizer_steps'] == 4
        print('PASS 4 fresh CPU trainings, weighted/masked gradients, fixed averaging, official metrics, exact resume/completed skip')
        module = ns['retrained_inference']
        with redirect_stdout(io.StringIO()):
            fresh, members, _ = module.latest_predict_h5(data / 'streams/val/stream_00.h5')
            output = module.latest_predict_folder(data / 'streams/val', split_name='val')
        np.testing.assert_allclose(fresh, expected, rtol=1e-5, atol=2e-6)
        evaluator.validate_predictions(output, {'val_00': 437/50})
        actual = evaluator.evaluate(ns['VAL_GT'], evaluator.validate_predictions(output, {'val_00': 437/50}), {'val_00': 437/50})
        assert ns['official_order'](actual) == ns['official_order'](ns['ensemble_report'])
        (ns['export_dir'] / ns['RETRAIN_MEMBERS'][0]['checkpoint']).write_bytes(b'corrupt')
        rejects(lambda: module.load_retrained_pipeline(ns['export_dir'], device='cpu'), IOError)
        for mapping in list(val_data.features.values()) + list(val_data.targets.values()):
            mapping._mmap.close()
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in protected.items())
    print('PASS standalone bundle raw H5 inference / CSV / evaluator, checksum guards, code backup and existing notebooks untouched')
    print('NOT TESTED: full GPU retraining, actual .81771 reproduction, Google Drive transport')


if __name__ == '__main__':
    main()
