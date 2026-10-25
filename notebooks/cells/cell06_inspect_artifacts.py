import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from IPython.display import display

required = ['DATA_ROOT', 'RATE_HZ', 'STREAM_PATHS', 'composition', 'events',
            'cell5_longest_runs', 'cell5_junction_local', 'cell5_settings']
if any(name not in globals() for name in required):
    raise RuntimeError('Cần biến từ Cell 2 và Cell 5. Nếu Colab vừa reset, chạy lại hai cell đó.')
if not cell5_settings.get('audit_complete', False):
    raise RuntimeError('Cell 5 chưa hoàn tất; chưa chọn ví dụ từ bảng dang dở.')
if str(DATA_ROOT) != cell5_settings['data_root'] or RATE_HZ != cell5_settings['rate_hz']:
    raise RuntimeError('DATA_ROOT/RATE_HZ khác lúc chạy Cell 5; kiểm tra trước khi tiếp tục.')
CELL6_WRITE_REPORTS = True
CELL6_JUNCTION_QUANTILE = 0.90
CELL6_CONTEXT_S = 3.0
CELL6_SERIALS = [29171, 29444, 30722]
cell6_buffer = float(cell5_settings['join_buffer_s'])
cell6_gap = float(cell5_settings['interior_gap_s'])
cell6_guard = float(cell5_settings['fall_guard_s'])
cell6_min_frames = int(cell5_settings['minimum_region_frames'])
cell6_cases = []

pool = cell5_longest_runs.loc[cell5_longest_runs['radar'].astype(str).eq('ALL_3')
                            & cell5_longest_runs['stream_id'].str.startswith('train_')]
if pool.empty:
    raise RuntimeError('Cell 5 không có run ALL_3 để xem; gửi output trước khi đổi cách chọn.')
row = pool.sort_values(['n_frames', 'stream_id', 'start_s'], ascending=[False, True, True]).iloc[0]
cell6_cases.append(dict(case_id='01_long_repeat', kind='long_repeat', stream_id=row.stream_id,
    anchor_s=float(row.start_s), focus_start_s=float(row.start_s), focus_end_s=float(row.end_exclusive_s),
    selected_radar='ALL_3', incoming_segment_id='', cell5_ratio=np.nan,
    selection='Longest observed ALL_3 run from Cell 5; ties by stream/start'))

used = set()
for serial in [29171, 30722]:
    pool = cell5_junction_local.loc[
        cell5_junction_local['stream_id'].str.startswith('train_')
        & cell5_junction_local['radar'].astype(int).eq(serial)
        & np.isfinite(cell5_junction_local['p95_ratio_near_to_local'])
        & cell5_junction_local['near_frames'].ge(cell6_min_frames)
        & cell5_junction_local['control_frames'].ge(cell6_min_frames)].copy()
    pool = pool.loc[[(sid, segment) not in used for sid, segment in
                     pool[['stream_id', 'incoming_segment_id']].itertuples(index=False, name=None)]]
    if pool.empty:
        raise RuntimeError(f'Không có junction hợp lệ cho radar {serial}; gửi output Cell 5.')
    target = float(pool['p95_ratio_near_to_local'].quantile(CELL6_JUNCTION_QUANTILE))
    pool['_distance'] = (pool['p95_ratio_near_to_local'] - target).abs()
    row = pool.sort_values(['_distance', 'stream_id', 'join_start_s']).iloc[0]
    used.add((row.stream_id, row.incoming_segment_id))
    cell6_cases.append(dict(case_id=f'0{len(cell6_cases)+1}_junction_{serial}', kind='junction',
        stream_id=row.stream_id, anchor_s=float(row.join_start_s),
        focus_start_s=float(row.join_start_s), focus_end_s=float(row.join_end_s),
        selected_radar=str(serial), incoming_segment_id=row.incoming_segment_id,
        cell5_ratio=float(row.p95_ratio_near_to_local),
        selection=f'Nearest ratio quantile {CELL6_JUNCTION_QUANTILE:.2f} for radar {serial}; not maximum'))

def cell6_q(values, q):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return float(np.quantile(values, q)) if values.size else np.nan

def cell6_spans(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))

cell6_signal_rows, cell6_segment_rows = [], []
for case in cell6_cases:
    sid = case['stream_id']
    if not sid.startswith('train_'):
        raise ValueError('Cell 6 chỉ được đọc train.')
    with h5py.File(STREAM_PATHS[sid], 'r') as handle:
        source = handle['cir']
        if source.ndim != 3 or source.shape[0] != 3 or source.shape[2] != 368 or handle['radar_serials'][:].tolist() != CELL6_SERIALS:
            raise ValueError(f'{sid}: schema khác dự kiến.')
        total = source.shape[1]
        left = max(0, int(np.floor((case['focus_start_s'] - CELL6_CONTEXT_S) * RATE_HZ)))
        right = min(total, int(np.ceil((case['focus_end_s'] + CELL6_CONTEXT_S) * RATE_HZ)))
        read_left = max(0, left - 1)
        block = source[:, read_left:right, :].astype(np.float64)
        stamps = handle['t'][read_left:right]
    if block.shape[1] < 2 or not np.isfinite(block).all():
        raise ValueError(f'{sid}: đoạn mẫu rỗng hoặc CIR không hữu hạn.')
    if not np.allclose(stamps, np.arange(read_left, right) / RATE_HZ, rtol=0, atol=1e-6):
        raise ValueError(f'{sid}: timestamp mẫu khác lưới 50 Hz.')
    offset = left - read_left
    raw = block[:, offset:, :]
    delta = np.full_like(raw, np.nan)
    delta[:, 0 if left else 1:, :] = np.diff(block, axis=1)
    absolute_t = np.arange(left, right, dtype=float) / RATE_HZ
    equal = (delta == 0).all(axis=2)
    rms = np.sqrt(np.mean(delta ** 2, axis=2))
    segments = composition.loc[composition['stream_id'].eq(sid)].sort_values('t_start')
    bounds = segments[['t_start', 't_end']].to_numpy(dtype=float)
    joins = list(zip(bounds[1:, 0], np.maximum(bounds[1:, 0], bounds[:-1, 1])))
    fall_rows = events.loc[events['stream_id'].eq(sid)]
    eligible = (absolute_t >= cell6_gap) & (absolute_t < total / RATE_HZ - cell6_gap)
    interior = np.ones(len(absolute_t), dtype=bool)
    for a, b in joins:
        interior &= ~((absolute_t >= a - cell6_gap) & (absolute_t < b + cell6_gap))
    for a, b in fall_rows[['t_start', 't_end']].itertuples(index=False, name=None):
        eligible &= ~((absolute_t >= a - cell6_guard) & (absolute_t < b + cell6_guard))
    a, b = case['focus_start_s'], case['focus_end_s']
    if case['kind'] == 'junction':
        near = eligible & (absolute_t >= a - cell6_buffer) & (absolute_t < b + cell6_buffer)
        controls = eligible & interior & (
            ((absolute_t >= a - 2) & (absolute_t < a - 1)) |
            ((absolute_t >= b + 1) & (absolute_t < b + 2)))
    else:
        near = controls = np.zeros(len(absolute_t), dtype=bool)

    visible = segments.loc[(segments['t_start'] < right / RATE_HZ) & (segments['t_end'] > left / RATE_HZ)]
    for _, segment in visible.iterrows():
        item = dict(case_id=case['case_id'])
        item.update({key: segment[key] for key in ['stream_id', 'segment_id', 'kind', 'label',
            'dataset', 't_start', 't_end', 'source_t0', 'source_t1', 'path'] if key in segment.index})
        cell6_segment_rows.append(item)
    case.update(raw=raw, delta=delta, rms=rms, equal=equal, absolute_t=absolute_t,
                relative_t=absolute_t - case['anchor_s'], near=near, controls=controls,
                joins=joins, visible_segments=visible,
                visible_falls=fall_rows.loc[(fall_rows['t_start'] < right / RATE_HZ) & (fall_rows['t_end'] > left / RATE_HZ)],
                window_start_s=left / RATE_HZ, window_end_s=right / RATE_HZ)
    for r, serial in enumerate(CELL6_SERIALS):
        nq = cell6_q(rms[r, near], .95) if near.sum() >= cell6_min_frames else np.nan
        cq = cell6_q(rms[r, controls], .95) if controls.sum() >= cell6_min_frames else np.nan
        ratio = float(nq / cq) if np.isfinite(nq) and np.isfinite(cq) and cq > 0 else np.nan
        constant = None
        if case['kind'] == 'long_repeat':
            i0 = int(round((a - case['window_start_s']) * RATE_HZ))
            i1 = int(round((b - case['window_start_s']) * RATE_HZ))
            if not 0 <= i0 < i1 <= raw.shape[1]:
                raise ValueError('Khoảng run không nằm trong đoạn đã đọc.')
            constant = bool((raw[r, i0:i1] == raw[r, i0]).all())
            if not constant:
                raise ValueError('Run được chọn không giữ nguyên: kiểm tra DATA_ROOT/bảng Cell 5.')
        if case['kind'] == 'junction' and str(serial) == case['selected_radar']:
            if not np.isclose(ratio, case['cell5_ratio'], rtol=1e-5, atol=1e-10):
                raise ValueError('Tỷ số tính lại khác Cell 5; dừng để kiểm tra metadata/setting.')
        cell6_signal_rows.append(dict(case_id=case['case_id'], radar=serial, frames=len(absolute_t),
            focus_constant=constant, window_repeat_pair_pct=100 * equal[r, 1:].mean(),
            window_delta_rms_p95=cell6_q(rms[r], .95), near_frames=int(near.sum()),
            control_frames=int(controls.sum()), near_delta_p95=nq,
            control_delta_p95=cq, ratio_recomputed=ratio))

cell6_selection = pd.DataFrame([{key: case[key] for key in ['case_id', 'kind', 'stream_id',
    'anchor_s', 'focus_start_s', 'focus_end_s', 'selected_radar', 'incoming_segment_id',
    'window_start_s', 'window_end_s', 'cell5_ratio', 'selection']} for case in cell6_cases])
cell6_signal_checks = pd.DataFrame(cell6_signal_rows)
cell6_segment_context = pd.DataFrame(cell6_segment_rows)
print('=== 1. BA VÍ DỤ ĐƯỢC CHỌN CÓ CHỦ ĐÍCH — KHÔNG ĐẠI DIỆN TOÀN TẬP ===')
with pd.option_context('display.max_columns', None):
    display(cell6_selection)
print('\n=== 2. XÁC MINH RUN VÀ TÍNH LẠI TỶ SỐ CELL 5 ===')
with pd.option_context('display.max_columns', None, 'display.float_format', '{:.4e}'.format):
    display(cell6_signal_checks)
print('\n=== 3. CÁC SEGMENT NGUỒN TRONG CỬA SỔ (CHỈ METADATA AUDIT) ===')
with pd.option_context('display.max_rows', 50, 'display.max_columns', None, 'display.max_colwidth', 70):
    display(cell6_segment_context)

def cell6_limit(key):
    values = np.concatenate([np.abs(case[key]).ravel() for case in cell6_cases])
    return max(cell6_q(values, .995), np.finfo(np.float32).tiny)

cell6_raw_limit, cell6_delta_limit = cell6_limit('raw'), cell6_limit('delta')
cell6_rms_limit = max(float(np.nanmax(case['rms'])) for case in cell6_cases) * 1.05
cell6_rms_limit = max(cell6_rms_limit, np.finfo(np.float32).tiny)
CELL6_SAVE_DIR = None
if CELL6_WRITE_REPORTS:
    stamp = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%Y%m%d_%H%M%S_%f')
    CELL6_SAVE_DIR = Path(DATA_ROOT).parent / 'eda_reports' / f'cell06_{stamp}'
    CELL6_SAVE_DIR.mkdir(parents=True, exist_ok=False)
    for filename, table in [('selection', cell6_selection), ('signal_checks', cell6_signal_checks),
                            ('segment_context', cell6_segment_context)]:
        table.to_csv(CELL6_SAVE_DIR / f'{filename}.csv', index=False)
    settings = dict(data_root=str(DATA_ROOT), split='train', context_s=CELL6_CONTEXT_S,
        junction_selection_quantile=CELL6_JUNCTION_QUANTILE, rate_hz=RATE_HZ,
        raw_color_limit=cell6_raw_limit, delta_color_limit=cell6_delta_limit,
        rms_ylim=cell6_rms_limit, source_cell5_settings=cell5_settings,
        representation='Raw CIR; signed adjacent-frame difference, NOT EMA/Doppler',
        selection_warning='Purpose-selected qualitative examples; not population statistics')
    (CELL6_SAVE_DIR / 'settings.json').write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding='utf-8')

CELL6_FIGURES = []
colors = ['#2678b2', '#d98a32', '#32945b']
for case in cell6_cases:
    fig = plt.figure(figsize=(16, 12), layout='constrained')
    grid = fig.add_gridspec(6, 2, height_ratios=[1, 1, 1, 1.1, .8, .9])
    time_axes, heat_axes = [], [[], []]
    t = case['relative_t']
    anchor = case['anchor_s']
    for r, serial in enumerate(CELL6_SERIALS):
        for column, (key, limit) in enumerate([('raw', cell6_raw_limit), ('delta', cell6_delta_limit)]):
            ax = fig.add_subplot(grid[r, column])
            im = ax.imshow(case[key][r].T, origin='lower', aspect='auto',
                extent=[t[0], t[-1] + 1 / RATE_HZ, 0, 368], cmap='RdBu_r',
                vmin=-limit, vmax=limit, interpolation='nearest')
            ax.set_ylabel(f'Radar {serial}\nCIR bin')
            if r == 0:
                ax.set_title('Raw CIR' if column == 0 else 'Signed adjacent-frame difference (NOT EMA)')
            heat_axes[column].append(ax)
            time_axes.append(ax)
            if r == 2:
                fig.colorbar(im, ax=heat_axes[column], shrink=.8, label='Original CIR units')
    energy = fig.add_subplot(grid[3, :])
    for r, color in enumerate(colors):
        energy.plot(t, case['rms'][r], color=color, linewidth=1, label=str(CELL6_SERIALS[r]))
    energy.set(ylabel='Difference RMS', ylim=(0, cell6_rms_limit))
    energy.legend(ncols=3, loc='upper right')
    time_axes.append(energy)
    repeats = fig.add_subplot(grid[4, :])
    repeat_masks = list(case['equal']) + [case['equal'].all(axis=0)]
    for index, mask in enumerate(repeat_masks):
        for left, right in cell6_spans(mask):
            repeats.broken_barh([(t[left], (right - left) / RATE_HZ)], (index + .1, .7),
                               facecolors=colors[index] if index < 3 else '#6a4696')
    repeats.set(yticks=np.arange(4) + .45, yticklabels=[str(x) for x in CELL6_SERIALS] + ['ALL_3'],
                ylim=(0, 4), ylabel='Same as previous\nframe (pair ends at t)')
    time_axes.append(repeats)
    timeline = fig.add_subplot(grid[5, :])
    for index, (_, row) in enumerate(case['visible_segments'].iterrows()):
        a = max(float(row.t_start), case['window_start_s']) - anchor
        b = min(float(row.t_end), case['window_end_s']) - anchor
        color = {'adl': '#c9e5d0', 'fall': '#e9c9c9'}.get(row.kind, '#dddddd')
        y = .05 + (index % 2) * .5
        timeline.broken_barh([(a, b - a)], (y, .4), facecolors=color, edgecolors='gray', linewidth=.5)
        label = f'{row.kind} | {row.label}'
        if str(row.get('dataset', '')):
            label += '\n' + str(row['dataset'])
        timeline.text((a + b) / 2, y + .2, label, ha='center', va='center', fontsize=8, clip_on=True)
    timeline.set(yticks=[], ylim=(0, 1), ylabel='Source segments\n(audit only)',
                 xlabel='Seconds relative to selected run start / junction start')
    time_axes.append(timeline)
    for ax in time_axes:
        ax.set_xlim(t[0], t[-1] + 1 / RATE_HZ)
        if case['kind'] == 'long_repeat':
            ax.axvspan(case['focus_start_s'] - anchor, case['focus_end_s'] - anchor,
                       color='#b498d5', alpha=.16)
        else:
            for mask, color in [(case['near'], '#f1b34c'), (case['controls'], '#69cbd3')]:
                for left, right in cell6_spans(mask):
                    ax.axvspan(t[left], t[right - 1] + 1 / RATE_HZ, color=color, alpha=.14)
        for a, b in case['joins']:
            if b >= case['window_start_s'] and a < case['window_end_s']:
                ax.axvline(a - anchor, color='#b66c14', linestyle=':', linewidth=1)
                ax.axvline(b - anchor, color='#b66c14', linestyle=':', linewidth=1)
        for a, b in case['visible_falls'][['t_start', 't_end']].itertuples(index=False, name=None):
            ax.axvspan(a - anchor, b - anchor, color='red', alpha=.10)
            ax.axvline(a - anchor, color='red', linestyle='--', linewidth=.8)
            ax.axvline(b - anchor, color='red', linestyle='--', linewidth=.8)
    fig.suptitle(f"{case['case_id']} | {case['stream_id']} | selected radar: {case['selected_radar']}", fontsize=13)
    CELL6_FIGURES.append(fig)
    if CELL6_SAVE_DIR is not None:
        fig.savefig(CELL6_SAVE_DIR / f"{case['case_id']}.png", dpi=140)
    plt.show()
