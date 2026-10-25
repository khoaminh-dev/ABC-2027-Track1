import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from IPython.display import display

if any(k not in globals() for k in ['DATA_ROOT', 'RATE_HZ', 'STREAM_PATHS', 'events', 'composition']):
    raise RuntimeError('Cần các biến từ Cell 2.')
if RATE_HZ != 50:
    raise ValueError('Cell này dùng lưới 50 Hz đã kiểm tra ở Cell 4.')
CELL7_WRITE_REPORTS = True
CELL7_CHUNK_FRAMES = 5000
CELL7_WINDOW_S = 2.0
CELL7_FALL_GUARD_S = 2.0
CELL7_JOIN_NEAR_S = 0.2
CELL7_JOIN_INTERIOR_S = 1.0
CELL7_SERIALS = [29171, 29444, 30722]
cell7_paths = sorted((sid, Path(p)) for sid, p in STREAM_PATHS.items() if sid.startswith('train_'))
if not cell7_paths:
    raise ValueError('Không tìm thấy stream train.')
cell7_events = events.loc[events['stream_id'].isin(dict(cell7_paths))].copy()

def cell7_bool(series):
    values = series.astype(str).str.strip().str.lower()
    if not values.isin(['true', 'false', '1', '0']).all():
        raise ValueError(f'Cột boolean có giá trị lạ: {series.name}')
    return values.isin(['true', '1'])

cell7_events['ignored_eval'] = (cell7_bool(cell7_events['ignore'])
    | cell7_bool(cell7_events['needs_review'])
    | cell7_events['quality'].astype(str).str.strip().str.lower().eq('low'))
cell7_n = int(round(CELL7_WINDOW_S * RATE_HZ))
cell7_rows, cell7_coverage_rows = [], []
cell7_settings = dict(data_root=str(DATA_ROOT), rate_hz=RATE_HZ,
    streams=[sid for sid, _ in cell7_paths], chunk_frames=CELL7_CHUNK_FRAMES,
    window_s=CELL7_WINDOW_S, adl_stride_s=CELL7_WINDOW_S,
    fall_guard_s=CELL7_FALL_GUARD_S, join_near_s=CELL7_JOIN_NEAR_S,
    join_interior_s=CELL7_JOIN_INTERIOR_S,
    fall_window='100 frames centered on annotated midpoint, clipped by shifting at stream edges; one window per event',
    adl_window='Fixed nonoverlapping 100-frame grid from frame zero; ADL-only coverage; no other/fall source segment; outside all annotated falls +/-2s',
    difference='Signed adjacent-frame difference; 99 pairs wholly inside each window; continuous chunk state; no EMA',
    junction_distance='Minimum distance between window sample support [first,last] and any composition overlap interval',
    independence='Windows/events may share original source paths; descriptive statistics only; no p-values or detection scores',
    source_balanced='Median within (group,radar,source_key), then summary across keys; multi-source ADL windows excluded from this summary',
    metadata_use='Audit/grouping only, not inference inputs; original corpus not accessed', audit_complete=False)
CELL7_SAVE_DIR = None
if CELL7_WRITE_REPORTS:
    stamp = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%Y%m%d_%H%M%S_%f')
    CELL7_SAVE_DIR = Path(DATA_ROOT).parent / 'eda_reports' / f'cell07_{stamp}'
    CELL7_SAVE_DIR.mkdir(parents=True, exist_ok=False)

def cell7_distance(a, b, joins):
    if not len(joins):
        return np.inf
    return float(np.maximum(np.maximum(joins[:, 0] - b, a - joins[:, 1]), 0).min())

for number, (sid, path) in enumerate(cell7_paths, 1):
    print(f'[{number}/{len(cell7_paths)}] {sid}', flush=True)
    comp = composition.loc[composition['stream_id'].eq(sid)].sort_values('t_start')
    ev = cell7_events.loc[cell7_events['stream_id'].eq(sid)]
    if comp.empty:
        raise ValueError(f'{sid}: thiếu composition.')
    bounds = comp[['t_start', 't_end']].to_numpy(dtype=float)
    joins = np.column_stack((bounds[1:, 0], np.maximum(bounds[1:, 0], bounds[:-1, 1])))
    with h5py.File(path, 'r') as h:
        x = h['cir']
        total = x.shape[1]
        if x.ndim != 3 or x.shape[0] != 3 or x.shape[2] != 368 or h['radar_serials'][:].tolist() != CELL7_SERIALS:
            raise ValueError(f'{sid}: schema khác dự kiến.')
        if total < cell7_n:
            raise ValueError(f'{sid}: không đủ một cửa sổ.')
        raw_rms = np.empty((3, total), dtype=np.float64)
        delta_rms = np.full((3, total), np.nan, dtype=np.float64)
        repeats = np.zeros((3, total), dtype=bool)
        previous = None
        for left in range(0, total, CELL7_CHUNK_FRAMES):
            right = min(total, left + CELL7_CHUNK_FRAMES)
            block = x[:, left:right, :].astype(np.float64)
            if not np.isfinite(block).all():
                raise ValueError(f'{sid}: CIR có NaN/Inf.')
            if not np.allclose(h['t'][left:right], np.arange(left, right) / RATE_HZ, rtol=0, atol=1e-6):
                raise ValueError(f'{sid}: timestamp không đúng lưới.')
            raw_rms[:, left:right] = np.sqrt(np.mean(block ** 2, axis=2))
            joined = block if previous is None else np.concatenate((previous[:, None, :], block), axis=1)
            delta = np.diff(joined, axis=1)
            target = left + 1 if previous is None else left
            delta_rms[:, target:right] = np.sqrt(np.mean(delta ** 2, axis=2))
            repeats[:, target:right] = (delta == 0).all(axis=2)
            previous = block[:, -1, :].copy()
    times = np.arange(total) / RATE_HZ
    adl_mask, other_mask, fall_guard = (np.zeros(total, dtype=bool) for _ in range(3))
    for row in comp.itertuples(index=False):
        mask = (times >= row.t_start) & (times < row.t_end)
        if row.kind == 'adl':
            adl_mask |= mask
        else:
            other_mask |= mask
    for row in ev.itertuples(index=False):
        fall_guard |= (times >= row.t_start - CELL7_FALL_GUARD_S) & (times < row.t_end + CELL7_FALL_GUARD_S)

    def add_window(left, group, event=None):
        right = left + cell7_n
        a, b = left / RATE_HZ, right / RATE_HZ
        visible = comp.loc[(comp['t_start'] < b) & (comp['t_end'] > a)]
        paths = sorted(set(visible['path'].astype(str)))
        distance = cell7_distance(a, (right - 1) / RATE_HZ, joins)
        near = distance <= CELL7_JOIN_NEAR_S + 1e-9
        interior = distance >= CELL7_JOIN_INTERIOR_S - 1e-9
        if event is not None:
            source_key = str(event.source_path)
            coverage = np.mean((times[left:right] >= event.t_start) & (times[left:right] < event.t_end))
            item_id = str(event.event_id)
        else:
            source_key = paths[0] if len(paths) == 1 else ''
            coverage = np.nan
            item_id = f'{sid}_adl_{left:07d}'
        common = dict(item_id=item_id, stream_id=sid, group=group,
            window_start_s=a, window_end_s=b, window_frames=cell7_n,
            junction_distance_s=distance,
            junction_band='near' if near else ('interior' if interior else 'buffer'),
            source_key=source_key, n_visible_source_paths=len(paths),
            activity_label=' | '.join(sorted(set(visible['label'].astype(str)))) if event is None else '',
            dataset=str(event.dataset) if event is not None else '',
            fall_type=str(event.fall_type) if event is not None else '',
            event_duration_s=float(event.t_end - event.t_start) if event is not None else np.nan,
            target_fall_fraction=coverage)
        for r, serial in enumerate(CELL7_SERIALS):
            d = delta_rms[r, left + 1:right]
            cell7_rows.append(dict(common, radar=serial, raw_rms_mean=float(raw_rms[r, left:right].mean()),
                delta_rms_mean=float(d.mean()), delta_rms_p95=float(np.quantile(d, .95)),
                repeat_pair_pct=float(100 * repeats[r, left + 1:right].mean())))

    for row in ev.itertuples(index=False):
        midpoint = (float(row.t_start) + float(row.t_end)) / 2
        left = int(np.floor(midpoint * RATE_HZ - cell7_n / 2 + .5))
        left = min(max(left, 0), total - cell7_n)
        add_window(left, 'fall_ignored' if row.ignored_eval else 'fall_evaluable', row)
    counts = dict(stream_id=sid, fall_events=len(ev), adl_grid_candidates=total // cell7_n,
                  excluded_not_pure_adl=0, excluded_fall_guard=0,
                  adl_interior=0, adl_junction=0, adl_buffer=0)
    for left in range(0, total - cell7_n + 1, cell7_n):
        right = left + cell7_n
        if not adl_mask[left:right].all() or other_mask[left:right].any():
            counts['excluded_not_pure_adl'] += 1
            continue
        if fall_guard[left:right].any():
            counts['excluded_fall_guard'] += 1
            continue
        distance = cell7_distance(left / RATE_HZ, (right - 1) / RATE_HZ, joins)
        group = ('adl_junction' if distance <= CELL7_JOIN_NEAR_S + 1e-9 else
                 'adl_interior' if distance >= CELL7_JOIN_INTERIOR_S - 1e-9 else 'adl_buffer')
        add_window(left, group)
        counts[group] += 1
    cell7_coverage_rows.append(counts)

cell7_windows = pd.DataFrame(cell7_rows)
cell7_coverage = pd.DataFrame(cell7_coverage_rows)
cell7_groups = ['fall_evaluable', 'fall_ignored', 'adl_interior', 'adl_junction', 'adl_buffer']
cell7_metrics = ['raw_rms_mean', 'delta_rms_mean', 'delta_rms_p95', 'repeat_pair_pct']
if cell7_windows.empty or cell7_windows.duplicated(['item_id', 'radar']).any():
    raise ValueError('Bảng cửa sổ rỗng hoặc trùng ID/radar.')
if len(cell7_windows.loc[cell7_windows['group'].str.startswith('fall_')]) != 3 * len(cell7_events):
    raise ValueError('Không đủ một cửa sổ cho mỗi fall/radar.')
if not np.isfinite(cell7_windows[cell7_metrics].to_numpy()).all():
    raise ValueError('Đặc trưng không hữu hạn.')

cell7_window_summary = cell7_windows.groupby(['group', 'radar'])[cell7_metrics].agg(
    ['count', 'median', lambda x: x.quantile(.1), lambda x: x.quantile(.9)])
cell7_window_summary.columns = [f'{a}_{dict(zip(["<lambda_0>", "<lambda_1>"], ["p10", "p90"])).get(b, b)}'
                                for a, b in cell7_window_summary.columns]
cell7_unique = cell7_windows.drop_duplicates('item_id')
cell7_inventory = cell7_unique.groupby('group').agg(windows=('item_id', 'size'),
    streams=('stream_id', 'nunique'), multi_source_windows=('n_visible_source_paths', lambda x: int((x > 1).sum())),
    near_junction_windows=('junction_band', lambda x: int(x.eq('near').sum())),
    median_target_fall_fraction=('target_fall_fraction', 'median'))
cell7_fall_coverage = cell7_unique.loc[cell7_unique['group'].str.startswith('fall_')].groupby(
    ['group', 'dataset']).agg(events=('item_id', 'size'),
        median_event_s=('event_duration_s', 'median'), min_fall_fraction=('target_fall_fraction', 'min'),
        median_fall_fraction=('target_fall_fraction', 'median'),
        near_junction_events=('junction_band', lambda x: int(x.eq('near').sum())))
cell7_source_units = cell7_windows.loc[cell7_windows['source_key'].ne('')].groupby(
    ['group', 'radar', 'source_key'], as_index=False)[cell7_metrics].median()
cell7_source_summary = cell7_source_units.groupby(['group', 'radar'])[cell7_metrics].agg(['count', 'median'])
cell7_source_summary.columns = ['_'.join(c) for c in cell7_source_summary.columns]
cell7_reuse = cell7_unique.loc[cell7_unique['source_key'].ne('')].groupby(['group', 'source_key']).agg(
    windows=('item_id', 'size'), streams=('stream_id', 'nunique')).reset_index()
cell7_dataset_summary = cell7_windows.loc[cell7_windows['group'].str.startswith('fall_')].groupby(
    ['group', 'dataset', 'radar']).agg(events=('item_id', 'size'),
        delta_p95_median=('delta_rms_p95', 'median'), repeat_pct_median=('repeat_pair_pct', 'median'))

print('\n=== CỬA SỔ 2 GIÂY: MỘT / FALL; ADL THEO LƯỚI KHÔNG CHỒNG ===')
display(cell7_inventory.reindex(cell7_groups).round(3))
print('\n=== KIỂM KÊ LƯỚI ADL VÀ SỐ CỬA SỔ BỊ LOẠI ===')
display(cell7_coverage)
print('\n=== ĐỘ PHỦ FALL TRONG CỬA SỔ (1 = TOÀN BỘ 2 GIÂY THUỘC FALL) ===')
display(cell7_fall_coverage.round(3))
print('\n=== PHÂN BỐ THEO CỬA SỔ / RADAR: MEDIAN VÀ P10–P90 ===')
with pd.option_context('display.max_columns', None, 'display.float_format', '{:.4g}'.format):
    display(cell7_window_summary)
print('\n=== FALL THEO NHÓM VỊ TRÍ / TRẠNG THÁI NHÃN / RADAR ===')
with pd.option_context('display.float_format', '{:.4g}'.format):
    display(cell7_dataset_summary)
print('\n=== MEDIAN THEO FILE NGUỒN TRƯỚC, SAU ĐÓ MEDIAN GIỮA CÁC FILE ===')
with pd.option_context('display.max_columns', None, 'display.float_format', '{:.4g}'.format):
    display(cell7_source_summary)
print('\n=== CÁC FILE NGUỒN CÓ NHIỀU CỬA SỔ NHẤT (METADATA AUDIT) ===')
display(cell7_reuse.sort_values(['windows', 'group', 'source_key'], ascending=[False, True, True]).head(12))

cell7_colors = dict(fall_evaluable='#c43d3d', fall_ignored='#b88b3e',
                   adl_interior='#2678b2', adl_junction='#7851a9', adl_buffer='#8c8c8c')
cell7_diff_values = cell7_windows['delta_rms_p95'].to_numpy()
cell7_diff_xlim = (max(0, float(cell7_diff_values.min()) * .8),
                  max(1e-7, float(cell7_diff_values.max()) * 1.2))
CELL7_FIGURES = []
fig, axes = plt.subplots(2, 3, figsize=(16, 8), layout='constrained')
for c, serial in enumerate(CELL7_SERIALS):
    for group in cell7_groups:
        subset = cell7_windows.loc[cell7_windows['radar'].eq(serial) & cell7_windows['group'].eq(group)]
        for r, metric in enumerate(['delta_rms_p95', 'repeat_pair_pct']):
            values = np.sort(subset[metric].to_numpy())
            if len(values):
                axes[r, c].step(values, np.arange(1, len(values) + 1) / len(values), where='post',
                    label=f'{group} (n={len(values)})', color=cell7_colors[group], linewidth=1.3)
    axes[0, c].set(title=f'Radar {serial}', xlabel='P95 adjacent-frame difference RMS')
    axes[0, c].set_xscale('symlog', linthresh=1e-7)
    axes[0, c].set_xlim(*cell7_diff_xlim)
    axes[1, c].set(xlabel='Exactly repeated pairs (%)', xlim=(-1, 101))
    for ax in axes[:, c]:
        ax.set(ylabel='Empirical CDF', ylim=(0, 1.02))
        ax.grid(alpha=.2)
    axes[0, c].legend(fontsize=7, loc='lower right')
fig.suptitle('TRAIN | Equal 2-second windows | Descriptive distributions, not detector performance')
CELL7_FIGURES.append(('window_distributions', fig))
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout='constrained')
cell7_fall_diff = cell7_windows.loc[cell7_windows['group'].str.startswith('fall_'), 'delta_rms_p95']
cell7_fall_xlim = (max(0, float(cell7_fall_diff.min()) * .8),
                  max(1e-7, float(cell7_fall_diff.max()) * 1.2))
for ax, serial in zip(axes, CELL7_SERIALS):
    sub = cell7_windows.loc[cell7_windows['radar'].eq(serial) & cell7_windows['group'].str.startswith('fall_')]
    for dataset, color in zip(['Dataset 1', 'Dataset 2', 'Dataset 3'], ['#2678b2', '#32945b', '#7851a9']):
        for group, style in [('fall_evaluable', '-'), ('fall_ignored', '--')]:
            values = np.sort(sub.loc[sub['dataset'].eq(dataset) & sub['group'].eq(group), 'delta_rms_p95'])
            if len(values):
                ax.step(values, np.arange(1, len(values) + 1) / len(values), where='post',
                    color=color, linestyle=style, label=f'{dataset}, {group.removeprefix("fall_")} (n={len(values)})')
    ax.set(title=f'Radar {serial}', xlabel='P95 difference RMS', ylabel='Empirical CDF', ylim=(0, 1.02))
    ax.set_xscale('symlog', linthresh=1e-7)
    ax.set_xlim(*cell7_fall_xlim)
    ax.legend(fontsize=7, loc='lower right')
    ax.grid(alpha=.2)
fig.suptitle('TRAIN falls | Position groups and label flags | No independent-sample inference')
CELL7_FIGURES.append(('fall_position_distributions', fig))
plt.show()

cell7_settings['audit_complete'] = True
if CELL7_SAVE_DIR is not None:
    for name in ['windows', 'coverage', 'inventory', 'fall_coverage', 'window_summary',
                 'source_units', 'source_summary', 'reuse', 'dataset_summary']:
        table = globals()[f'cell7_{name}']
        table.to_csv(CELL7_SAVE_DIR / f'{name}.csv', index=name not in ['windows', 'coverage', 'source_units', 'reuse'])
    for name, fig in CELL7_FIGURES:
        fig.savefig(CELL7_SAVE_DIR / f'{name}.png', dpi=140)
    (CELL7_SAVE_DIR / 'settings.json').write_text(json.dumps(cell7_settings, ensure_ascii=False, indent=2), encoding='utf-8')
