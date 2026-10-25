import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from IPython.display import display

if any(k not in globals() for k in ['DATA_ROOT', 'stream_info', 'events']):
    raise RuntimeError('Cần các biến từ Cell 2.')
CELL8_WRITE_REPORTS = True
cell8_splits = ['train', 'val']
cell8_streams = stream_info.loc[stream_info['split'].isin(cell8_splits)].copy()
cell8_events = events.loc[events['stream_id'].isin(cell8_streams['stream_id'])].copy()
cell8_events['split'] = cell8_events['stream_id'].map(cell8_streams.set_index('stream_id')['split'])


def cell8_bool(series):
    values = series.astype(str).str.strip().str.lower()
    mapping = {'true': True, '1': True, 'yes': True, 'false': False, '0': False, 'no': False}
    if not values.isin(mapping).all():
        raise ValueError(f'Boolean không hợp lệ: {series.name}')
    return values.map(mapping).astype(bool)


cell8_events['ignored_eval'] = (cell8_bool(cell8_events['ignore'])
    | cell8_bool(cell8_events['needs_review'])
    | cell8_events['quality'].astype(str).str.strip().str.lower().eq('low'))
cell8_events['status'] = np.where(cell8_events['ignored_eval'], 'Ignored', 'Evaluable')


def cell8_union_seconds(table):
    total = 0.0
    for _, rows in table.groupby('stream_id'):
        stop = -np.inf
        for a, b in rows.sort_values('t_start')[['t_start', 't_end']].itertuples(index=False, name=None):
            total += max(0.0, b - max(a, stop))
            stop = max(stop, b)
    return total


cell8_time_rows = []
for split in cell8_splits:
    subset = cell8_events.loc[cell8_events['split'].eq(split)]
    seconds = float(cell8_streams.loc[cell8_streams['split'].eq(split), 'duration_s'].sum())
    all_fall = cell8_union_seconds(subset)
    evaluable = cell8_union_seconds(subset.loc[~subset['ignored_eval']])
    if seconds <= 0 or all_fall > seconds + 1e-6:
        raise ValueError(f'Thời lượng không hợp lệ: {split}')
    cell8_time_rows.append(dict(split=split, total_hours=seconds / 3600,
        outside_fall_labels_s=seconds - all_fall, evaluable_fall_s=evaluable,
        ignored_only_fall_s=max(0, all_fall - evaluable), all_fall_s=all_fall,
        outside_fall_labels_pct=100 * (seconds - all_fall) / seconds,
        evaluable_fall_pct=100 * evaluable / seconds,
        ignored_only_fall_pct=100 * max(0, all_fall - evaluable) / seconds,
        all_fall_pct=100 * all_fall / seconds,
        outside_to_all_fall_ratio=(seconds - all_fall) / all_fall if all_fall else np.nan))
cell8_time = pd.DataFrame(cell8_time_rows).set_index('split')
cell8_positions = sorted(cell8_events['dataset'].astype(str).unique())
cell8_types = sorted(cell8_events['fall_type'].astype(str).unique())
cell8_position_counts = pd.crosstab([cell8_events['split'], cell8_events['dataset']], cell8_events['status']).reindex(
    pd.MultiIndex.from_product([cell8_splits, cell8_positions], names=['split', 'dataset']), fill_value=0
    ).reindex(columns=['Evaluable', 'Ignored'], fill_value=0)
cell8_type_counts = pd.crosstab([cell8_events['split'], cell8_events['fall_type']], cell8_events['status']).reindex(
    pd.MultiIndex.from_product([cell8_splits, cell8_types], names=['split', 'fall_type']), fill_value=0
    ).reindex(columns=['Evaluable', 'Ignored'], fill_value=0)
cell8_status_counts = pd.crosstab(cell8_events['split'], cell8_events['status']).reindex(
    index=cell8_splits, columns=['Evaluable', 'Ignored'], fill_value=0)
cell8_colors = dict(Evaluable='#c74440', Ignored='#d6a446', Outside='#cbd3dc')

print('=== THỜI LƯỢNG NHÃN FALL / PHẦN NGOÀI NHÃN FALL ===')
display(cell8_time.round(4))
print('\n=== SỐ EVENT THEO VỊ TRÍ VÀ TRẠNG THÁI NHÃN ===')
display(cell8_position_counts)
print('\n=== SỐ EVENT THEO LOẠI TÉ VÀ TRẠNG THÁI NHÃN ===')
display(cell8_type_counts)

fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout='constrained')
ax = axes[0, 0]
left = np.zeros(len(cell8_splits))
for column, label, color in [('evaluable_fall_pct', 'Evaluable fall', cell8_colors['Evaluable']),
    ('ignored_only_fall_pct', 'Ignored-only fall', cell8_colors['Ignored']),
    ('outside_fall_labels_pct', 'Outside all fall labels', cell8_colors['Outside'])]:
    values = cell8_time.loc[cell8_splits, column].to_numpy()
    ax.barh(cell8_splits, values, left=left, label=label, color=color, height=.5)
    left += values
for y, split in enumerate(cell8_splits):
    row = cell8_time.loc[split]
    ax.text(50, y, f'{row.outside_fall_labels_pct:.2f}% outside labels', ha='center', va='center')
    ax.annotate(f'All fall labels: {row.all_fall_pct:.2f}%', xy=(row.all_fall_pct, y),
        xytext=(14, y + .33), fontsize=9, va='center',
        arrowprops=dict(arrowstyle='-', color='#555555'))
ax.set(title='A. Time imbalance (full stream duration)', xlabel='Percentage of stream time (%)', xlim=(0, 100), ylim=(-.65, 1.7))
ax.invert_yaxis()
ax.legend(loc='lower center', fontsize=8, ncols=1)

ax = axes[0, 1]
y = np.arange(len(cell8_position_counts))
left = np.zeros(len(y))
for status in ['Evaluable', 'Ignored']:
    values = cell8_position_counts[status].to_numpy()
    ax.barh(y, values, left=left, color=cell8_colors[status], label=status)
    for i, value in enumerate(values):
        if value:
            ax.text(left[i] + value / 2, i, str(value), ha='center', va='center', fontsize=9)
    left += values
ax.set(yticks=y, yticklabels=[f'{split} | {dataset}' for split, dataset in cell8_position_counts.index],
       title='B. Fall events by position group', xlabel='Number of annotated fall events', xlim=(0, max(1, left.max()) * 1.1))
ax.invert_yaxis()
ax.legend(fontsize=8)

type_max = max(1, int(cell8_type_counts.sum(axis=1).max()))
for ax, split in zip(axes[1], cell8_splits):
    table = cell8_type_counts.loc[split]
    bottom = np.zeros(len(table))
    for status in ['Evaluable', 'Ignored']:
        values = table[status].to_numpy()
        ax.bar(table.index, values, bottom=bottom, color=cell8_colors[status], label=status)
        for i, value in enumerate(values):
            if value:
                ax.text(i, bottom[i] + value / 2, str(value), ha='center', va='center', fontsize=9)
        bottom += values
    ax.set(title=f'{split.upper()}: fall types', xlabel='Fall type', ylabel='Number of annotated fall events', ylim=(0, type_max * 1.15))
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=.15)
fig.suptitle('Class imbalance | Time, position groups and fall types', fontsize=15)
CELL8_FIGURES = [('imbalance_overview', fig)]
plt.show()

ordered = cell8_streams.sort_values(['split', 'stream_id']).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(15, max(5, .4 * len(ordered))), layout='constrained')
for y, row in ordered.iterrows():
    ax.broken_barh([(0, row.duration_s / 60)], (y - .32, .64), facecolors=cell8_colors['Outside'])
    subset = cell8_events.loc[cell8_events['stream_id'].eq(row.stream_id)]
    for status in ['Ignored', 'Evaluable']:
        spans = [(e.t_start / 60, (e.t_end - e.t_start) / 60)
                 for e in subset.loc[subset['status'].eq(status)].itertuples(index=False)]
        if spans:
            ax.broken_barh(spans, (y - .32, .64), facecolors=cell8_colors[status])
ax.set(yticks=np.arange(len(ordered)), yticklabels=ordered['stream_id'],
    xlabel='Time within each stream (minutes)', ylabel='Stream',
    title='Annotated falls along the streams | True interval widths; each stream starts at 0',
    xlim=(0, ordered['duration_s'].max() / 60), ylim=(-.8, len(ordered) - .2))
ax.invert_yaxis()
ax.grid(axis='x', alpha=.15)
ax.legend(handles=[Patch(facecolor=cell8_colors[k], label=label) for k, label in [
    ('Evaluable', 'Evaluable fall'), ('Ignored', 'Ignored fall'), ('Outside', 'Outside all fall labels')]],
    loc='upper center', bbox_to_anchor=(.5, 1.09), ncols=3, fontsize=9)
CELL8_FIGURES.append(('fall_timeline', fig))
plt.show()

CELL8_SAVE_DIR = None
if CELL8_WRITE_REPORTS:
    stamp = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%Y%m%d_%H%M%S_%f')
    CELL8_SAVE_DIR = Path(DATA_ROOT).parent / 'eda_reports' / f'cell08_{stamp}'
    CELL8_SAVE_DIR.mkdir(parents=True, exist_ok=False)
    for name in ['time', 'position_counts', 'type_counts', 'status_counts']:
        globals()[f'cell8_{name}'].to_csv(CELL8_SAVE_DIR / f'{name}.csv')
    for name, fig in CELL8_FIGURES:
        fig.savefig(CELL8_SAVE_DIR / f'{name}.png', dpi=160)
    settings = dict(splits=cell8_splits, data_root=str(DATA_ROOT), cir_read=False,
        time_denominator='Sum of stream T/50; not sum of composition segment durations',
        time_partition='Union of evaluable falls; union of all falls minus evaluable union; outside all fall labels',
        overlap_priority='Evaluable takes priority over ignored if intervals overlap',
        ignored_policy='ignore OR quality=low OR needs_review',
        caveat='Outside fall labels is not verified ADL-only; ignored durations do not include evaluator +/-2s padding; event counts are not negative-window counts')
    (CELL8_SAVE_DIR / 'settings.json').write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding='utf-8')
