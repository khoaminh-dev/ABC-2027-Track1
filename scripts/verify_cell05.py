"""Local verification only; do not import these outputs as user Colab evidence."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import time
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import h5py

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / 'notebooks/cells/cell05_repeats_and_junctions.py').read_text(encoding='utf-8')


def run_cell(paths, composition, events, chunk=5000, report_root=None):
    source = SOURCE.replace('CELL5_CHUNK_FRAMES = 5000', f'CELL5_CHUNK_FRAMES = {chunk}')
    if report_root is None:
        source = source.replace('CELL5_WRITE_REPORTS = True', 'CELL5_WRITE_REPORTS = False')
    source = source.replace('from IPython.display import display', 'display = lambda obj: None')
    namespace = dict(DATA_ROOT=report_root or ROOT / 'data', RATE_HZ=50., STREAM_PATHS=paths,
                     composition=composition, events=events)
    output = StringIO()
    original = plt.show
    plt.show = lambda: None
    try:
        with redirect_stdout(output):
            exec(compile(source, '<Cell 5 local verification>', 'exec'), namespace)
    finally:
        plt.show = original
    return namespace, output.getvalue()


def main():
    tmp = Path(tempfile.mkdtemp(prefix='abc2027_cell05_verify_'))
    path = tmp / 'synthetic.h5'
    block = np.broadcast_to(np.arange(600, dtype=np.float32)[None, :, None] / 1000,
                            (3, 600, 368)).copy()
    block[0, 10:46] = .123
    for r in range(3):
        block[r, 100:140] = r + .5
    with h5py.File(path, 'w') as h:
        h['cir'], h['radar_serials'] = block, [29171, 29444, 30722]
    comp = pd.DataFrame([dict(stream_id='train_00', segment_id='s0', t_start=0., t_end=6.2),
                         dict(stream_id='train_00', segment_id='s1', t_start=6., t_end=12.)])
    events = pd.DataFrame([dict(stream_id='train_00', t_start=10., t_end=10.5)])
    results = []
    for chunk in [7, 128]:
        ns, _ = run_cell({'train_00': path}, comp, events, chunk=chunk)
        summary = ns['cell5_repeat_by_stream'].set_index('radar')
        equal = np.all(block[:, 1:] == block[:, :-1], axis=2)
        for r, serial in enumerate(['29171', '29444', '30722']):
            assert summary.loc[serial, 'equal_pairs'] == equal[r].sum()
        assert summary.loc['29171', 'runs'] == 2
        assert summary.loc['ALL_3', 'equal_pairs'] == 39
        assert summary.loc['ALL_3', 'max_run_frames'] == 40
        assert np.isclose(summary.loc['ALL_3', 'max_unchanged_span_s'], .78)
        assert ns['cell5_settings']['audit_complete'] is True
        f = ns['cell5_constant_runs']
        starts, stops, lengths = f(np.array([False, True, True, False, True]))
        np.testing.assert_array_equal(starts, [0, 3])
        np.testing.assert_array_equal(stops, [3, 5])
        np.testing.assert_array_equal(lengths, [3, 2])
        assert f(np.zeros(5, dtype=bool))[2].size == 0
        assert ns['cell5_ratio'](0., 1.) == 0
        assert np.isnan(ns['cell5_ratio'](1., 0.))
        results.append(ns)
        plt.close('all')
    for table in ['cell5_repeat_by_stream', 'cell5_run_histogram', 'cell5_longest_runs',
                  'cell5_junction_by_stream', 'cell5_junction_local', 'cell5_local_summary']:
        pd.testing.assert_frame_equal(results[0][table], results[1][table])
    # A fall over the junction must be excluded even if it would be ignored for scoring.
    guarded = pd.DataFrame([dict(stream_id='train_00', t_start=6., t_end=6.2, ignored_eval=True)])
    ns, _ = run_cell({'train_00': path}, comp, guarded, report_root=tmp / 'data')
    assert (ns['cell5_junction_by_stream']['near_frames'] == 0).all()
    assert ns['cell5_junction_by_stream']['p95_ratio_near_to_interior'].isna().all()
    folder = ns['CELL5_SAVE_DIR']
    assert len(list(folder.glob('*.csv'))) == 7
    assert (folder / 'repeats_and_junctions.png').is_file()
    assert json.loads((folder / 'settings.json').read_text(encoding='utf-8'))['audit_complete']
    plt.close('all')
    print('Synthetic checks passed: exact run bounds/durations, simultaneous repeats, chunk invariance, fall guards, zero controls, report saving.', flush=True)
    if '--synthetic-only' in sys.argv:
        return
    paths = {f'train_{int(p.stem.split("_")[-1]):02d}': p
             for p in sorted((ROOT / 'data/streams/train').glob('stream_*.h5'))}
    comp = pd.read_csv(ROOT / 'data/streams_composition.csv')
    events = pd.read_csv(ROOT / 'data/streams_events.csv')
    started = time.perf_counter()
    ns, output = run_cell(paths, comp, events)
    assert len(ns['cell5_repeat_by_stream']) == 52
    assert len(ns['cell5_junction_by_stream']) == 39
    assert ns['cell5_settings']['audit_complete']
    # Cell 4 was independently implemented; match its human-supplied rounded pair ratios.
    text = (ROOT / 'reports/eda/2026-10-21/cell04_colab_output.txt').read_text(encoding='utf-8')
    section = text.split('=== THEO RADAR: CIR GỐC VÀ SAI PHÂN GIỮA HAI FRAME LIÊN TIẾP ===')[1].split('=== PHẠM VI VÀ GIỚI HẠN ===')[0].strip().splitlines()
    reference = pd.DataFrame([line.split('\t')[1:] for line in section[1:] if line.strip()],
                             columns=section[0].split('\t'))
    ref = reference.loc[reference['stream_id'].str.startswith('train_')].set_index(['stream_id', 'radar'])
    for row in ns['cell5_repeat_by_stream'].itertuples(index=False):
        if row.radar != 'ALL_3':
            assert abs(row.repeat_pair_pct - float(ref.loc[(row.stream_id, row.radar), 'repeat_pair_pct'])) <= .00051
    ns['fig'].savefig(tmp / 'cell05_local_preview.png', dpi=110)
    print(f'Full local scan passed: 13 train streams, 52 repeat rows, 39 junction rows; {time.perf_counter() - started:.1f}s.')
    print('Independent agreement with all 39 rounded train/radar percentages from supplied Cell 4 output.')
    print('Preview (LOCAL verification only):', tmp / 'cell05_local_preview.png')
    print(ns['cell5_repeat_summary'].to_string(index=False))
    plt.close('all')


if __name__ == '__main__':
    main()
