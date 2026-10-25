import ast
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

if importlib.util.find_spec('IPython') is None:
    ipython_stub = types.ModuleType('IPython')
    ipython_stub.get_ipython = lambda: None
    ipython_stub.version_info = (9, 0)
    display_stub = types.ModuleType('IPython.display')
    display_stub.display = lambda *args, **kwargs: None
    ipython_stub.display = display_stub
    sys.modules['IPython'] = ipython_stub
    sys.modules['IPython.display'] = display_stub

ROOT = Path(__file__).resolve().parents[2]
source = (ROOT / 'notebooks/cells/training16_permutation_ensemble.py').read_text(encoding='utf-8')
compile(source, 'ensemble16', 'exec')
tree = ast.parse(source)
namespace = {'np': np, 'pd': pd, 'hashlib': hashlib, 'Path': Path, 'math': __import__('math')}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)], type_ignores=[]), 'helpers', 'exec'), namespace)
avg = namespace['ensemble16_average']
a = {'val_00': np.array([0., 1., .2], dtype=np.float32)}
b = {'val_00': np.array([1., 0., .8], dtype=np.float32)}
np.testing.assert_array_equal(avg(a, b)['val_00'], [.5, .5, .5])
np.testing.assert_array_equal(a['val_00'], np.array([0., 1., .2], dtype=np.float32))
for bad in [{'wrong': b['val_00']}, {'val_00': np.zeros(2)}, {'val_00': np.array([np.nan, 0., 0.])}, {'val_00': np.array([1.1, 0., 0.])}]:
    try:
        avg(a, bad)
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid averaging input accepted')
restore = ast.parse((ROOT / 'notebooks/cells/training13_restore_baseline.py').read_text(encoding='utf-8'))
original = next(n for n in restore.body if isinstance(n, ast.FunctionDef) and n.name == 'decode_probabilities')
original.name = 'ensemble16_decode'
assert ast.dump(original) == ast.dump(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'ensemble16_decode'))
if importlib.util.find_spec('h5py') is None:
    stub = types.ModuleType('h5py')
    def unsupported_hdf5(*args, **kwargs):
        raise RuntimeError('This test must not read HDF5')
    stub.File = unsupported_hdf5
    sys.modules['h5py'] = stub

with tempfile.TemporaryDirectory(prefix='abc_ensemble16_') as temp:
    project = Path(temp)
    data = project / 'data'
    (data / 'src/abc2027').mkdir(parents=True)
    evaluator_path = data / 'src/abc2027/evaluate.py'
    shutil.copyfile(ROOT / 'data/src/abc2027/evaluate.py', evaluator_path)
    pd.DataFrame([
        dict(stream_id='val_00', t_start=1., t_end=2., fall_type='Chute01', ignore=False),
        dict(stream_id='val_00', t_start=4., t_end=5., fall_type='Chute04', ignore=False),
        dict(stream_id='val_00', t_start=8., t_end=9., fall_type='Chute04', ignore=True),
        dict(stream_id='val_01', t_start=1., t_end=2., fall_type='Chute03', ignore=False),
    ]).to_csv(data / 'streams_events.csv', index=False)
    pd.DataFrame({'test_only': [1]}).to_csv(data / 'streams_composition.csv', index=False)
    spec = importlib.util.spec_from_file_location('test16_evaluator', evaluator_path)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    durations = {'val_00': 12., 'val_01': 4.}
    ground = evaluator.load_ground_truth(data / 'streams_events.csv', ignore_flagged=True)
    decoder = dict(high_threshold=.35, low_threshold=.2, merge_gap_s=.2, min_duration_s=.6,
                   score='mean_probability_over_final_interval')
    dirs = {name: project / name for name in ['baseline', 'radar_permutation']}
    for name, folder in dirs.items():
        folder.mkdir()
        probs = {sid: np.full(round(seconds * 50), .01, dtype=np.float32) for sid, seconds in durations.items()}
        probs['val_00'][50:100] = .95 if name == 'baseline' else .5
        probs['val_00'][200:250] = .01 if name == 'baseline' else .95
        probs['val_00'][400:450] = .9
        probs['val_01'][50:100] = .95 if name == 'baseline' else .01
        events = [p for sid, values in probs.items() for p in namespace['ensemble16_decode'](values, sid, 50., decoder)]
        pd.DataFrame(events).to_csv(folder / 'best_val_predictions.csv', index=False)
        report = evaluator.evaluate(ground, evaluator.validate_predictions(folder / 'best_val_predictions.csv', durations), durations)
        metadata = dict(model={}, preprocess={}, train_rms=[1., 1., 1.],
                        streams=[dict(stream_id=sid, split='val', frames=round(t * 50)) for sid, t in durations.items()],
                        source_sha256={p: hashlib.sha256((data / p).read_bytes()).hexdigest() for p in ['streams_events.csv', 'streams_composition.csv', 'src/abc2027/evaluate.py']})
        if name == 'radar_permutation':
            metadata['augmentation'] = {'name': 'uniform_radar_axis_permutation_v1'}
        signature = hashlib.sha256(json.dumps(metadata, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        state = {'weight': torch.tensor([1.])}
        fingerprint = hashlib.sha256(b'weight' + state['weight'].numpy().tobytes()).hexdigest()
        epoch = 12 if name == 'baseline' else 13
        (folder / 'manifest.json').write_text(json.dumps(dict(metadata=metadata, signature=signature)), encoding='utf-8')
        (folder / 'summary.json').write_text(json.dumps(dict(best_epoch=epoch, decoder=decoder, report=report, best_model_sha256=fingerprint)), encoding='utf-8')
        (folder / 'best_val_report.json').write_text(json.dumps(report), encoding='utf-8')
        np.savez_compressed(folder / 'best_val_probabilities.npz', **probs)
        torch.save(dict(kind='abc2027_baseline_best_v1' if name == 'baseline' else 'abc2027_radar_permutation_best_v1',
                        epoch=epoch, signature=signature, decoder=decoder, report=report, model_state=state,
                        model_sha256=fingerprint, probabilities={sid: torch.from_numpy(p) for sid, p in probs.items()}), folder / 'best.pt')
    input_hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for folder in dirs.values() for p in folder.iterdir()}
    import IPython.display
    old_display, old_show = IPython.display.display, plt.show
    IPython.display.display = lambda *args, **kwargs: None
    plt.show = lambda: None
    def run():
        env = {'DATA_ROOT': data, 'ENSEMBLE16_BASELINE_DIR': dirs['baseline'],
               'ENSEMBLE16_PERMUTATION_DIR': dirs['radar_permutation']}
        with redirect_stdout(io.StringIO()):
            exec(compile(source, 'ensemble16', 'exec'), env)
        return env
    try:
        env = run()
        metrics = env['ensemble16_metrics'].set_index('candidate')
        assert metrics.loc['baseline', 'tp'] == 2
        assert metrics.loc['radar_permutation', 'tp'] == 2
        assert metrics.loc['ensemble_50_50', 'tp'] == 3
        assert metrics.loc['ensemble_50_50', 'n_ignored_predictions'] == 1
        counts = env['ensemble16_transitions'].query('tiou == 0.3').set_index('transition')['events']
        assert counts.to_dict() == {'kept_TP': 2, 'gained_TP': 1, 'lost_TP': 0, 'still_FN': 0}
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in input_hashes.items())
        first_output = env['ENSEMBLE16_DIR']
        assert first_output.joinpath('ensemble_comparison.png').stat().st_size > 0
        env2 = run()
        assert env2['ENSEMBLE16_DIR'] != first_output
        assert len(env2['ensemble16_events_table']) == 6
        path = dirs['radar_permutation'] / 'best_val_probabilities.npz'
        with np.load(path) as f:
            damaged = {key: f[key].copy() for key in f.files}
        damaged['val_00'][0] = .1
        np.savez_compressed(path, **damaged)
        try:
            run()
        except AssertionError:
            pass
        else:
            raise AssertionError('Checkpoint/NPZ mismatch accepted')
        assert len(list(dirs['radar_permutation'].glob('ensemble16_*'))) == 2
    finally:
        IPython.display.display, plt.show = old_display, old_show
print('PASS: full cell on synthetic CPU artifacts; official matching/ignore; exact decoder; alignment/NaN/range rejection; checkpoint/NPZ consistency; repeat runs create separate outputs; inputs preserved.')
