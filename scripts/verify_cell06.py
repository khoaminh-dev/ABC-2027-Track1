"""Verify Cell 6 on synthetic and local data without importing outputs as Colab evidence."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import copy
import hashlib
import json
import tempfile
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import h5py

from verify_cell05 import run_cell as run_cell5

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / 'notebooks/cells/cell06_inspect_artifacts.py').read_text(encoding='utf-8')


def run_cell6(previous, save_root=None):
    keys = ['DATA_ROOT', 'RATE_HZ', 'STREAM_PATHS', 'composition', 'events',
            'cell5_longest_runs', 'cell5_junction_local', 'cell5_settings']
    ns = {key: previous[key] for key in keys}
    ns['cell5_settings'] = copy.deepcopy(ns['cell5_settings'])
    source = SOURCE.replace('from IPython.display import display', 'display = lambda obj: None')
    if save_root is None:
        source = source.replace('CELL6_WRITE_REPORTS = True', 'CELL6_WRITE_REPORTS = False')
    else:
        ns['DATA_ROOT'] = save_root
        ns['cell5_settings']['data_root'] = str(save_root)
    original_show = plt.show
    plt.show = lambda: None
    try:
        with redirect_stdout(StringIO()):
            exec(compile(source, '<Cell 6 local verification>', 'exec'), ns)
    finally:
        plt.show = original_show
    assert len(ns['cell6_cases']) == 3 and len(ns['cell6_signal_checks']) == 9
    assert len(ns['CELL6_FIGURES']) == 3
    assert ns['cell6_signal_checks'].iloc[:3]['focus_constant'].all()
    for case in ns['cell6_cases'][1:]:
        reference = previous['cell5_junction_local'].loc[
            previous['cell5_junction_local']['stream_id'].eq(case['stream_id'])
            & previous['cell5_junction_local']['incoming_segment_id'].eq(case['incoming_segment_id'])].set_index('radar')
        actual = ns['cell6_signal_checks'].loc[ns['cell6_signal_checks']['case_id'].eq(case['case_id'])].set_index('radar')
        for serial in [29171, 29444, 30722]:
            assert actual.loc[serial, 'near_frames'] == reference.loc[serial, 'near_frames']
            assert actual.loc[serial, 'control_frames'] == reference.loc[serial, 'control_frames']
            np.testing.assert_allclose(actual.loc[serial, 'ratio_recomputed'],
                reference.loc[serial, 'p95_ratio_near_to_local'], rtol=1e-10, atol=1e-12)
    return ns


def main():
    tmp = Path(tempfile.mkdtemp(prefix='abc2027_cell06_verify_'))
    path = tmp / 'synthetic.h5'
    times = np.arange(1500) / 50
    wave = .001 * np.sin(np.arange(1500) / 17)
    block = np.broadcast_to(wave[None, :, None], (3, 1500, 368)).astype(np.float32).copy()
    block *= np.array([1., 2., 3.], dtype=np.float32)[:, None, None]
    block[:, :61] = block[:, :1]  # Longest ALL_3 run begins at frame zero.
    block[:, 400:] += .002
    block[:, 1000:] += .003
    with h5py.File(path, 'w') as h:
        h['cir'], h['radar_serials'], h['t'] = block, [29171, 29444, 30722], times
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    comp = pd.DataFrame([dict(stream_id='train_00', segment_id=f's{index}', kind='adl',
        label='Synthetic activity', dataset='', t_start=a, t_end=b, source_t0=0., source_t1=b-a,
        path=f'activities/synthetic_{index}.json') for index, (a,b) in enumerate([(0.,8.2),(8.,20.2),(20.,30.)])])
    events = pd.DataFrame(columns=['stream_id', 't_start', 't_end'])
    previous, _ = run_cell5({'train_00': path}, comp, events)
    plt.close('all')
    # A bogus val path ensures the diagnostic does not read val inadvertently.
    previous['STREAM_PATHS'] = dict(previous['STREAM_PATHS'], val_00=tmp / 'must_not_read.h5')
    ns = run_cell6(previous, save_root=tmp / 'data')
    assert ns['cell6_cases'][0]['window_start_s'] == 0
    assert np.isnan(ns['cell6_cases'][0]['delta'][:, 0]).all()
    assert len(list(ns['CELL6_SAVE_DIR'].glob('*.csv'))) == 3
    assert len(list(ns['CELL6_SAVE_DIR'].glob('*.png'))) == 3
    assert (ns['CELL6_SAVE_DIR'] / 'settings.json').is_file()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    plt.close('all')
    print('Synthetic checks passed: t=0 window, exact constant run, two distinct junctions, all-radar ratios/counts match Cell 5, report saving, raw unchanged, no val read.', flush=True)
    if '--synthetic-only' in sys.argv:
        return
    paths = {f'train_{int(p.stem.split("_")[-1]):02d}': p
             for p in sorted((ROOT / 'data/streams/train').glob('stream_*.h5'))}
    comp = pd.read_csv(ROOT / 'data/streams_composition.csv', keep_default_na=False)
    events = pd.read_csv(ROOT / 'data/streams_events.csv', keep_default_na=False)
    previous, _ = run_cell5(paths, comp, events)
    plt.close('all')
    ns = run_cell6(previous)
    for case, figure in zip(ns['cell6_cases'], ns['CELL6_FIGURES']):
        figure.savefig(tmp / f"local_{case['case_id']}.png", dpi=100)
    print('Real-data test passed: 3 cases, 9 radar checks, all junction metrics reproduce Cell 5.')
    print(ns['cell6_selection'][['case_id', 'stream_id', 'focus_start_s', 'focus_end_s', 'cell5_ratio']].to_string(index=False))
    print('Local previews (NOT Colab evidence):', tmp)
    plt.close('all')


if __name__ == '__main__':
    main()
