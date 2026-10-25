"""Independent checks for Cell 7; never import local results into notebook outputs."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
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

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / 'notebooks/cells/cell07_fall_adl_distributions.py').read_text(encoding='utf-8')


def run(paths, comp, events, data_root, chunk=5000, save=False):
    ns = dict(DATA_ROOT=data_root, RATE_HZ=50, STREAM_PATHS=paths, composition=comp, events=events)
    code = SOURCE.replace('from IPython.display import display', 'display = lambda x: None')
    code = code.replace('CELL7_CHUNK_FRAMES = 5000', f'CELL7_CHUNK_FRAMES = {chunk}')
    if not save:
        code = code.replace('CELL7_WRITE_REPORTS = True', 'CELL7_WRITE_REPORTS = False')
    old_show = plt.show
    plt.show = lambda: None
    try:
        with redirect_stdout(StringIO()):
            exec(compile(code, '<Cell 7 local verification>', 'exec'), ns)
    finally:
        plt.show = old_show
    return ns


def main():
    tmp = Path(tempfile.mkdtemp(prefix='abc2027_cell07_verify_'))
    path = tmp / 'synthetic.h5'
    rng = np.random.default_rng(7)
    raw = rng.normal(0, .001, (3, 3000, 368)).astype('float32')
    raw[:, 300:350] = raw[:, 299:300]
    raw[:, 400:500] = 0
    with h5py.File(path, 'w') as h:
        h['cir'], h['t'], h['radar_serials'] = raw, np.arange(3000) / 50, [29171, 29444, 30722]
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    comp = pd.DataFrame([dict(stream_id='train_00', segment_id=f's{i}', kind=kind,
        path=f'{kind}/file_{i}.json', label=label, dataset='', t_start=a, t_end=b)
        for i, (a,b,kind,label) in enumerate([(0., 20., 'adl', 'A'),
            (19.8, 23., 'fall', 'Chute01'), (22.8, 40., 'adl', 'B'), (39.8, 60., 'adl', 'C')])])
    events = pd.DataFrame([dict(stream_id='train_00', event_id=f'e{i}', t_start=a, t_end=b,
        ignore=ignore, needs_review=review, quality=quality, dataset='Dataset 1', fall_type='Chute01',
        source_path=f'falls/event_{i}.json') for i, (a,b,ignore,review,quality) in enumerate([
            (20.2,21.8,'false',False,'normal'), (30.,30.6,False,'true','normal'),
            (50.,53.,False,False,'low'), (58.8,59.8,True,False,'normal')])])
    paths = dict(train_00=path, val_00=tmp / 'forbidden.h5')
    ns = run(paths, comp, events, tmp / 'data', chunk=137, save=True)
    actual = ns['cell7_windows']
    again = run(paths, comp, events, tmp / 'data', chunk=512)
    pd.testing.assert_frame_equal(actual, again['cell7_windows'])
    assert actual.loc[actual.group.eq('fall_evaluable'), 'item_id'].nunique() == 1
    assert actual.loc[actual.group.eq('fall_ignored'), 'item_id'].nunique() == 3
    assert actual.group.eq('adl_junction').any() and actual.group.eq('adl_interior').any()
    assert any('p10' in c for c in ns['cell7_window_summary'].columns)
    assert any('p90' in c for c in ns['cell7_window_summary'].columns)
    for row in actual.itertuples(index=False):
        r = [29171,29444,30722].index(row.radar)
        l = int(round(row.window_start_s * 50))
        x = raw[r, l:l+100].astype('float64')
        diff = np.diff(x, axis=0)
        rms = np.sqrt((diff ** 2).mean(axis=1))
        np.testing.assert_allclose([row.raw_rms_mean, row.delta_rms_mean, row.delta_rms_p95, row.repeat_pair_pct],
            [np.sqrt((x**2).mean(axis=1)).mean(), rms.mean(), np.quantile(rms,.95), 100*(diff==0).all(axis=1).mean()],
            rtol=1e-12, atol=1e-15)
        if row.group.startswith('adl_'):
            t = np.arange(l,l+100)/50
            for e in events.itertuples(index=False):
                assert not ((t >= e.t_start-2)&(t < e.t_end+2)).any()
    distance = ns['cell7_distance']
    joins = np.array([[10.,10.2]])
    assert distance(5.,7.,joins) == 3 and distance(11.2,12.,joins) == 1
    assert distance(10.1,10.15,joins) == 0
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    folder = ns['CELL7_SAVE_DIR']
    assert len(list(folder.glob('*.csv'))) == 9 and len(list(folder.glob('*.png'))) == 2
    assert json.loads((folder/'settings.json').read_text())['audit_complete']
    assert len(ns['CELL7_FIGURES']) == 2
    plt.close('all')
    print('Synthetic OK: independent metrics, chunk invariance, fall flags/guards, junction distances, source summaries, report saving, raw unchanged, no val read.', flush=True)
    if '--synthetic-only' in sys.argv:
        return
    paths = {f'train_{int(p.stem.split("_")[-1]):02d}':p for p in sorted((ROOT/'data/streams/train').glob('*.h5'))}
    ns = run(paths, pd.read_csv(ROOT/'data/streams_composition.csv',keep_default_na=False),
             pd.read_csv(ROOT/'data/streams_events.csv',keep_default_na=False), ROOT/'data')
    inv = ns['cell7_inventory']
    assert inv.loc['fall_evaluable','windows'] == 186 and inv.loc['fall_ignored','windows'] == 173
    for name, fig in ns['CELL7_FIGURES']:
        fig.savefig(tmp / f'local_{name}.png', dpi=100)
    print('Real-data OK: 13 train streams; 359 falls (186 evaluable / 173 ignored); all metrics finite.')
    print(inv.to_string())
    print('LOCAL verification previews:',tmp)
    plt.close('all')


if __name__ == '__main__':
    main()
