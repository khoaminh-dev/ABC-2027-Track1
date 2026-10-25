import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile

import numpy as np
import pandas as pd
from scipy.signal import lfilter


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / 'notebooks/cells/training02_prepare_cache.py').read_text(encoding='utf-8')


def main():
    notebook = json.loads((ROOT / 'notebooks/02_Training_Colab.ipynb').read_text(encoding='utf-8'))
    assert len(notebook['cells']) >= 2
    assert ''.join(notebook['cells'][1]['source']).rstrip() == SOURCE.rstrip()
    for cell in notebook['cells']:
        compile(''.join(cell['source']), '<notebook cell>', 'exec')
    assert notebook['cells'][0]['outputs']
    assert not any(line.lstrip().startswith('#') for line in SOURCE.splitlines())
    ns = {
        'np': np, 'math': __import__('math'), 'lfilter': lfilter,
        'EMA_ALPHA': -np.expm1(-1 / 150), 'RATE_HZ': 50.,
        'PREPROCESS': {'ignore_margin_s': 2.},
    }
    for node in ast.parse(SOURCE).body:
        if isinstance(node, ast.FunctionDef):
            exec(compile(ast.Module(body=[node], type_ignores=[]), '<helpers>', 'exec'), ns)
    rng = np.random.default_rng(2027)
    raw = rng.normal(.003, .0002, size=(3, 511, 368)).astype(np.float32)
    raw[:, 351:360] = raw[:, 350:351]
    expected, _, _ = ns['feature_chunk'](raw)
    state = previous = None
    blocks = []
    for start, end in [(0, 1), (1, 70), (70, 351), (351, 354), (354, 511)]:
        block, state, previous = ns['feature_chunk'](raw[:, start:end], state, previous)
        blocks.append(block)
    actual = np.concatenate(blocks)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(expected[:, :, 1], np.concatenate(
        [np.zeros_like(raw[:, :1]), np.diff(raw, axis=1)], axis=1
    ).transpose(1, 0, 2), atol=0, rtol=0)
    assert np.abs(expected[0, :, 0]).max() < 1e-9
    assert np.count_nonzero(expected[352:360, :, 1]) == 0
    records = [
        {'t_start': 1., 't_end': 3., 'ignore': True},
        {'t_start': 2., 't_end': 2.6, 'ignore': False},
        {'t_start': 6.011, 't_end': 6.051, 'ignore': False},
        {'t_start': 9.8, 't_end': 10.5, 'ignore': True},
    ]
    labels = ns['frame_targets'](500, records)
    times = np.arange(500) / 50
    expected_labels = np.zeros(500, dtype=np.int8)
    for event in records:
        if event['ignore']:
            expected_labels[(times >= round(event['t_start'] - 2, 9)) & (times < round(event['t_end'] + 2, 9))] = -1
    for event in records:
        if not event['ignore']:
            expected_labels[(times >= event['t_start']) & (times < event['t_end'])] = 1
    np.testing.assert_array_equal(labels, expected_labels)
    assert (labels[100:130] == 1).all()
    assert labels[250] == 0
    assert (ns['frame_targets'](10, []) == 0).all()

    with tempfile.TemporaryDirectory(prefix='abc2027_training02_verify_') as folder:
        fixture = Path(folder)
        run_dir = fixture / 'reports'
        run_dir.mkdir()
        arrays = {
            'train_00': rng.normal(.003, .0001, size=(3, 2300, 368)).astype(np.float32),
            'train_01': rng.normal(.005, .0002, size=(3, 2300, 368)).astype(np.float32),
            'val_00': rng.normal(30., 20., size=(3, 900, 368)).astype(np.float32),
        }
        fixture_rows = []
        gt = []
        for sid, array in arrays.items():
            fixture_rows.append(dict(stream_id=sid, split=sid.split('_')[0], frames=array.shape[1]))
            gt.append(dict(stream_id=sid, t_start=4., t_end=5.6, ignore=False))
            gt.append(dict(stream_id=sid, t_start=5.2, t_end=6.4, ignore=True))

        class FakeHandle:
            def __init__(self, path, mode):
                assert mode == 'r'
                sid = f'{path.parent.name}_{path.stem.split("_")[1]}'
                self.array = arrays[sid]

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def __getitem__(self, name):
                assert name == 'cir'
                return self.array

        full_ns = dict(
            Path=Path, np=np, pd=pd, json=json,
            DATA_ROOT=fixture / 'data', RUN_DIR=run_dir,
            stream_table=pd.DataFrame(fixture_rows), gt_records=gt,
            official_evaluator=SimpleNamespace(IGNORE_MARGIN_S=2.),
            h5py=SimpleNamespace(File=FakeHandle), display=lambda value: None,
            VERIFY_RUNTIME=fixture,
        )
        output = io.StringIO()
        with redirect_stdout(output):
            exec(compile(SOURCE.replace('CACHE_PARENT = Path("/content")', 'CACHE_PARENT = VERIFY_RUNTIME'), '<synthetic full cell>', 'exec'), full_ns)
        expected_sum = np.zeros((3, 2), dtype=np.float64)
        for sid, array in arrays.items():
            if not sid.startswith('train_'):
                continue
            block, _, _ = ns['feature_chunk'](array)
            expected_sum += np.square(block, dtype=np.float64).sum(axis=(0, 3))
        expected_rms = np.sqrt(expected_sum / (4600 * 368))
        np.testing.assert_allclose(full_ns['TRAIN_RMS'], expected_rms, rtol=1e-7)
        for row in full_ns['cache_index'].itertuples(index=False):
            feature_map = np.load(row.feature_path, mmap_mode='r')
            assert feature_map.shape == (row.frames, 3, 2, 368)
            assert feature_map.dtype == np.float32
            cached_target = np.load(row.target_path)
            reference_target = ns['frame_targets'](row.frames, [x for x in gt if x['stream_id'] == row.stream_id])
            np.testing.assert_array_equal(cached_target, reference_target)
            assert row.negative_frames + row.positive_frames + row.masked_frames == row.frames
            assert not (Path(row.feature_path).parent / f'{row.stream_id}_features.partial.npy').exists()
            del feature_map
        assert (run_dir / 'preprocess.json').is_file()
        assert (run_dir / 'train_rms.npy').is_file()
        assert full_ns['example_x'].shape == (400, 3, 2, 368)
        assert full_ns['train_frame_count'] == 4600
        del full_ns['example_x'], full_ns['example_y']
    print('PASS: notebook syntax, source parity, captured output, no comments')
    print('PASS: EMA/delta chunk continuity including single-frame and repeated-frame chunks')
    print('PASS: half-open labels, clipping, ignore padding, positive priority, empty labels')
    print('PASS: full preparation on synthetic streams with mocked HDF5 reads')
    print('PASS: train-only RMS despite deliberately large validation amplitudes')
    print('Not tested: real Colab HDF5 I/O, GPU, training, challenge score')


if __name__ == '__main__':
    main()
