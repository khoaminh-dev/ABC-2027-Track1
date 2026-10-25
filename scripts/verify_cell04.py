"""Verify Cell 4 locally; never populate notebook outputs as Colab evidence."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import h5py

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / 'notebooks/cells/cell04_stream_integrity.py').read_text(encoding='utf-8')


def run_cell(paths, chunk=5000):
    namespace = dict(DATA_ROOT=ROOT / 'data', RATE_HZ=50., STREAM_PATHS=paths)
    displays = []
    source = SOURCE.replace('CELL4_WRITE_REPORTS = True', 'CELL4_WRITE_REPORTS = False')
    source = source.replace('CELL4_CHUNK_FRAMES = 5000', f'CELL4_CHUNK_FRAMES = {chunk}')
    source = source.replace('from IPython.display import display', 'display = capture_display')
    namespace['capture_display'] = lambda obj: displays.append(obj.copy(deep=True))
    out = StringIO()
    original_show = plt.show
    plt.show = lambda: None
    try:
        with redirect_stdout(out):
            exec(compile(source, '<Cell 4 local verification>', 'exec'), namespace)
    finally:
        plt.show = original_show
    return namespace, out.getvalue()


def main():
    temp = Path(tempfile.mkdtemp(prefix='abc2027_cell04_verify_'))
    path = temp / 'synthetic.h5'
    block = np.ones((3, 7, 368), dtype=np.float32)
    block[0] = np.array([0, 0, 1, 1, 2, 2, 2], dtype=np.float32)[:, None]
    block[1, 3, 0] = np.nan
    block[2] = np.arange(7, dtype=np.float32)[:, None]
    stamps = np.arange(7, dtype=np.float64) / 50
    stamps[2] = stamps[1]  # Error across a 2-frame chunk boundary.
    with h5py.File(path, 'w') as h:
        h['cir'], h['t'], h['radar_serials'] = block, stamps, [29171, 29444, 30722]
    results = []
    for chunk in [2, 5]:
        ns, output = run_cell({'train_00': path}, chunk)
        q = ns['cell4_stream_qc'].iloc[0]
        r = ns['cell4_radar_qc'].set_index('radar')
        assert q['status'] == 'WARN' and q['scanned_frames'] == 7
        assert q['timestamp_offgrid'] == 1 and q['timestamp_bad_steps'] == 2
        assert q['timestamp_nonincreasing'] == 1 and q['cir_nonfinite_values'] == 1
        assert r.loc[29171, 'repeat_pairs'] == 4 and r.loc[29171, 'zero_frames'] == 2
        assert r.loc[29444, 'nonfinite_frames'] == 1 and r.loc[29444, 'finite_pairs'] == 4
        assert r.loc[29444, 'repeat_pairs'] == 4
        assert r.loc[30722, 'delta_rms_p99'] == 1.0 and r.loc[30722, 'raw_abs_max'] == 6.0
        assert ns['CELL4_SAVE_DIR'] is None
        results.append((ns['cell4_stream_qc'].drop(columns='elapsed_s'), ns['cell4_radar_qc']))
        plt.close('all')
    pd.testing.assert_frame_equal(results[0][0], results[1][0])
    pd.testing.assert_frame_equal(results[0][1], results[1][1])
    broken = temp / 'bad_schema.h5'
    with h5py.File(broken, 'w') as h:
        h['cir'] = np.zeros((3, 7, 368), dtype=np.float64)
        h['t'], h['radar_serials'] = np.arange(7) / 50, [29171, 29444, 30722]
    ns, _ = run_cell({'train_00': broken})
    assert ns['cell4_stream_qc']['status'].tolist() == ['ERROR']
    assert ns['cell4_radar_qc'].empty and not ns['cell4_complete']
    print('Synthetic checks passed: invalid values, timestamps, repeated/zero frames, schema errors, chunk invariance.', flush=True)
    started = time.perf_counter()
    paths = {f'{split}_{int(p.stem.split("_")[-1]):02d}': p
             for split in ['train', 'val'] for p in sorted((ROOT / 'data/streams' / split).glob('stream_*.h5'))}
    ns, output = run_cell(paths)
    assert len(ns['cell4_stream_qc']) == 18 and len(ns['cell4_radar_qc']) == 54
    assert ns['cell4_complete'], output
    ns['fig'].savefig(temp / 'cell04_local_preview.png', dpi=110)
    print(f'Full local scan passed: 18 streams / 54 radar rows in {time.perf_counter() - started:.1f}s.')
    print('Local status:', ns['cell4_stream_qc']['status'].value_counts().to_dict())
    print('Preview (local verification, NOT Colab evidence):', temp / 'cell04_local_preview.png')
    plt.close('all')


if __name__ == '__main__':
    main()
