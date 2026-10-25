"""Verify metadata-only imbalance plots and save clearly identified local previews."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import tempfile
import tokenize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import h5py

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / 'notebooks/cells/cell08_class_imbalance.py').read_text(encoding='utf-8')


def main():
    rows = []
    for split in ['train', 'val']:
        for path in sorted((ROOT / 'data/streams' / split).glob('*.h5')):
            with h5py.File(path, 'r') as h:
                frames = h['cir'].shape[1]
            rows.append(dict(stream_id=f'{split}_{int(path.stem.split("_")[-1]):02d}',
                             split=split, duration_s=frames / 50, frames=frames))
    streams = pd.DataFrame(rows)
    events = pd.read_csv(ROOT / 'data/streams_events.csv', keep_default_na=False)
    temp = Path(tempfile.mkdtemp(prefix='abc2027_cell08_verify_'))
    ns = dict(DATA_ROOT=temp / 'data', stream_info=streams, events=events)
    code = SOURCE.replace('from IPython.display import display', 'display = lambda x: None')
    old_show = plt.show
    plt.show = lambda: None
    before_events = events.copy(deep=True)
    before_streams = streams.copy(deep=True)
    try:
        with redirect_stdout(StringIO()):
            exec(compile(code, '<Cell 8 local metadata verification>', 'exec'), ns)
    finally:
        plt.show = old_show
    pd.testing.assert_frame_equal(events, before_events)
    pd.testing.assert_frame_equal(streams, before_streams)
    np.testing.assert_array_equal(ns['cell8_status_counts'].to_numpy(), [[186,173],[67,52]])
    assert ns['cell8_position_counts'].loc[('val','Dataset 3'),'Evaluable'] == 0
    table = ns['cell8_time']
    np.testing.assert_allclose(table[['outside_fall_labels_pct','evaluable_fall_pct','ignored_only_fall_pct']].sum(axis=1),100)
    expected = dict(train=[0,0], val=[0,0])
    for row in streams.itertuples(index=False):
        times = np.arange(row.frames) / 50
        all_mask = np.zeros(row.frames,dtype=bool)
        eval_mask = np.zeros(row.frames,dtype=bool)
        for e in ns['cell8_events'].loc[ns['cell8_events'].stream_id.eq(row.stream_id)].itertuples(index=False):
            active = (times >= e.t_start - 1e-9) & (times < e.t_end - 1e-9)
            all_mask |= active
            if not e.ignored_eval:
                eval_mask |= active
        expected[row.split][0] += all_mask.sum() / 50
        expected[row.split][1] += eval_mask.sum() / 50
    for split in ['train','val']:
        np.testing.assert_allclose(table.loc[split,['all_fall_s','evaluable_fall_s']].to_numpy(dtype=float),expected[split],atol=1e-8)
    union = ns['cell8_union_seconds']
    sample = pd.DataFrame(dict(stream_id=['a','a','a','b'],t_start=[1.,2.,4.,0.],t_end=[3.,4.,5.,2.]))
    assert union(sample) == 6
    assert union(sample.iloc[:0]) == 0
    assert not any(t.type==tokenize.COMMENT for t in tokenize.generate_tokens(StringIO(SOURCE).readline))
    folder = ns['CELL8_SAVE_DIR']
    assert len(list(folder.glob('*.csv'))) == 4 and len(list(folder.glob('*.png'))) == 2
    assert json.loads((folder/'settings.json').read_text())['cir_read'] is False
    preview = ROOT / 'reports/eda/previews/cell08_local_metadata'
    preview.mkdir(parents=True,exist_ok=True)
    for name, fig in ns['CELL8_FIGURES']:
        fig.savefig(preview/f'{name}.png',dpi=120)
    print('Metadata checks OK: 478 events, official ignore flags, all time partitions sum to 100%, independent 50Hz occupancy agreement, overlap union, raw input tables unchanged, no code comments, report saving.')
    print(table[['all_fall_pct','outside_to_all_fall_ratio']].to_string())
    print('LOCAL metadata previews (not Colab capture):',preview)
    plt.close('all')


if __name__ == '__main__':
    main()
