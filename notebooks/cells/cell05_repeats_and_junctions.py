import json
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from IPython.display import display

if any(name not in globals() for name in ['DATA_ROOT', 'RATE_HZ', 'STREAM_PATHS', 'composition', 'events']):
    raise RuntimeError('Chạy Cell 2 trước Cell 5; giữ nguyên metadata đã xử lý ở Cell 2.')
CELL5_WRITE_REPORTS = True
CELL5_CHUNK_FRAMES = 5000
CELL5_LONG_SPAN_S = 0.5
CELL5_JOIN_BUFFER_S = 0.2
CELL5_INTERIOR_GAP_S = 1.0
CELL5_FALL_GUARD_S = 2.0
CELL5_MIN_REGION_FRAMES = 10
CELL5_SERIALS = [29171, 29444, 30722]
CELL5_SAVE_DIR = None
cell5_paths = sorted((sid, Path(path)) for sid, path in STREAM_PATHS.items()
                     if sid.startswith('train_'))
if not cell5_paths:
    raise RuntimeError('Không có stream train.')
if CELL5_WRITE_REPORTS:
    stamp = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%Y%m%d_%H%M%S_%f')
    CELL5_SAVE_DIR = Path(DATA_ROOT).parent / 'eda_reports' / f'cell05_{stamp}'
    CELL5_SAVE_DIR.mkdir(parents=True, exist_ok=False)
cell5_settings = dict(data_root=str(DATA_ROOT), stream_ids=[sid for sid, _ in cell5_paths],
    rate_hz=RATE_HZ, chunk_frames=CELL5_CHUNK_FRAMES, long_unchanged_span_s=CELL5_LONG_SPAN_S,
    join_buffer_s=CELL5_JOIN_BUFFER_S, interior_gap_s=CELL5_INTERIOR_GAP_S,
    fall_guard_s=CELL5_FALL_GUARD_S, minimum_region_frames=CELL5_MIN_REGION_FRAMES,
    run_definition='Exact equality of all 368 bins; runs contain at least 2 frames; ALL_3 requires all three radars unchanged on the same pair',
    time_definition='Frame index / 50 Hz; run end exclusive; unchanged span=(n_frames-1)/rate',
    junction_definition='Incoming segment start to previous segment end (overlap/crossfade), expanded by join_buffer_s',
    control_definition='Interior >1s from all joins; local controls [join_start-2,join_start-1) and [join_end+1,join_end+2)',
    filters='Adjacent-frame difference only; no EMA, no normalization; all fall labels excluded +/-guard for junction comparisons',
    audit_complete=False)

def cell5_save_settings():
    if CELL5_SAVE_DIR is not None:
        (CELL5_SAVE_DIR / 'settings.json').write_text(
            json.dumps(cell5_settings, ensure_ascii=False, indent=2), encoding='utf-8')

def cell5_constant_runs(pair_equal):

    pair_equal = np.asarray(pair_equal, dtype=bool)
    if pair_equal.size and pair_equal[0]:
        raise ValueError('Frame đầu không có cặp trước nó.')
    edges = np.diff(np.r_[False, pair_equal, False].astype(np.int8))
    first_pair, stop_pair = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return first_pair - 1, stop_pair, stop_pair - first_pair + 1

def cell5_q(values, probability):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return float(np.quantile(values, probability)) if values.size else np.nan

def cell5_ratio(numerator, denominator):

    return float(numerator / denominator) if np.isfinite(numerator) and np.isfinite(denominator) and denominator > 0 else np.nan

cell5_save_settings()
cell5_started = time.perf_counter()
cell5_repeat_rows, cell5_hist_rows, cell5_top_rows = [], [], []
cell5_region_rows, cell5_local_rows = [], []

for number, (sid, path) in enumerate(cell5_paths, 1):
    started = last_progress = time.perf_counter()
    print(f'[{number}/{len(cell5_paths)}] {sid}: đang đọc...', flush=True)
    segments = composition.loc[composition['stream_id'].eq(sid)].sort_values('t_start')
    fall_intervals = events.loc[events['stream_id'].eq(sid), ['t_start', 't_end']].to_numpy(dtype=float)
    if segments.empty:
        raise ValueError(f'{sid}: thiếu composition; không thể kiểm tra junction.')
    bounds = segments[['t_start', 't_end']].to_numpy(dtype=float)

    join_start = bounds[1:, 0]
    join_end = np.maximum(join_start, bounds[:-1, 1])
    join_ids = segments['segment_id'].astype(str).to_numpy()[1:]
    with h5py.File(path, 'r') as handle:
        source = handle['cir']
        serials = handle['radar_serials'][:].tolist()
        if source.ndim != 3 or source.shape[0] != 3 or source.shape[2] != 368 or serials != CELL5_SERIALS or source.shape[1] < 2:
            raise ValueError(f'{sid}: schema khác dự kiến. Kiểm tra lại Cell 4.')
        total = source.shape[1]
        pair_equal = np.zeros((3, total), dtype=bool)
        delta_rms = np.full((3, total), np.nan, dtype=np.float64)
        previous = None
        for left in range(0, total, CELL5_CHUNK_FRAMES):
            right = min(left + CELL5_CHUNK_FRAMES, total)
            block = source[:, left:right, :].astype(np.float64)
            if not np.isfinite(block).all():
                raise ValueError(f'{sid}: CIR NaN/Inf, dừng audit; gửi output Cell 4.')
            joined = block if previous is None else np.concatenate((previous[:, None, :], block), axis=1)
            diff = np.diff(joined, axis=1)
            target_left = left + 1 if previous is None else left
            pair_equal[:, target_left:right] = (diff == 0).all(axis=2)
            delta_rms[:, target_left:right] = np.sqrt(np.mean(diff ** 2, axis=2))
            previous = block[:, -1, :].copy()
            if time.perf_counter() - last_progress >= 20:
                print(f'  {sid}: {right:,}/{total:,} frames', flush=True)
                last_progress = time.perf_counter()
    frame_times = np.arange(total, dtype=float) / RATE_HZ
    duration_s = total / RATE_HZ

    eligible = (frame_times >= CELL5_INTERIOR_GAP_S) & (frame_times < duration_s - CELL5_INTERIOR_GAP_S)
    in_fall = np.zeros(total, dtype=bool)
    for a, b in fall_intervals:
        in_fall |= (frame_times >= a) & (frame_times < b)
        eligible &= ~((frame_times >= a - CELL5_FALL_GUARD_S) & (frame_times < b + CELL5_FALL_GUARD_S))
    near_join = np.zeros(total, dtype=bool)
    interior = np.ones(total, dtype=bool)
    for a, b in zip(join_start, join_end):
        near_join |= (frame_times >= a - CELL5_JOIN_BUFFER_S) & (frame_times < b + CELL5_JOIN_BUFFER_S)
        interior &= ~((frame_times >= a - CELL5_INTERIOR_GAP_S) & (frame_times < b + CELL5_INTERIOR_GAP_S))
    near_mask, interior_mask = near_join & eligible, interior & eligible

    masks = list(pair_equal) + [pair_equal.all(axis=0)]
    for label, mask in zip([str(x) for x in serials] + ['ALL_3'], masks):
        starts, stops, lengths = cell5_constant_runs(mask)
        spans = (lengths - 1) / RATE_HZ
        cell5_repeat_rows.append(dict(stream_id=sid, radar=label, frames=total,
            equal_pairs=int(mask.sum()), repeat_pair_pct=100 * mask.sum() / (total - 1),
            runs=len(lengths), run_frames_p50=cell5_q(lengths, .5),
            run_frames_p95=cell5_q(lengths, .95), max_run_frames=int(lengths.max()) if lengths.size else 0,
            max_unchanged_span_s=float(spans.max()) if spans.size else 0.,
            runs_span_ge_0p5s=int((spans >= CELL5_LONG_SPAN_S).sum())))
        unique, counts = np.unique(lengths, return_counts=True)
        cell5_hist_rows.extend(dict(stream_id=sid, radar=label, run_frames=int(length), runs=int(count))
                               for length, count in zip(unique, counts))

        order = np.lexsort((starts, -lengths))[:3]
        for index in order:
            a, b = int(starts[index]), int(stops[index])
            cell5_top_rows.append(dict(stream_id=sid, radar=label,
                start_s=a / RATE_HZ, end_exclusive_s=b / RATE_HZ,
                n_frames=int(lengths[index]), unchanged_span_s=float(spans[index]),
                overlaps_annotated_fall=bool(in_fall[a:b].any()),
                overlaps_join_buffer=bool(near_join[a:b].any())))

    for r, serial in enumerate(serials):
        near_values, inside_values = delta_rms[r, near_mask], delta_rms[r, interior_mask]
        near_p95 = cell5_q(near_values, .95) if near_values.size >= CELL5_MIN_REGION_FRAMES else np.nan
        inside_p95 = cell5_q(inside_values, .95) if inside_values.size >= CELL5_MIN_REGION_FRAMES else np.nan
        cell5_region_rows.append(dict(stream_id=sid, radar=serial, joins=len(join_start),
            near_frames=len(near_values), interior_frames=len(inside_values),
            near_delta_p50=cell5_q(near_values, .5), interior_delta_p50=cell5_q(inside_values, .5),
            near_delta_p95=near_p95, interior_delta_p95=inside_p95,
            p95_ratio_near_to_interior=cell5_ratio(near_p95, inside_p95)))
    for identifier, a, b in zip(join_ids, join_start, join_end):
        around = eligible & (frame_times >= a - CELL5_JOIN_BUFFER_S) & (frame_times < b + CELL5_JOIN_BUFFER_S)
        controls = eligible & interior & (
            ((frame_times >= a - 2) & (frame_times < a - 1)) |
            ((frame_times >= b + 1) & (frame_times < b + 2)))
        for r, serial in enumerate(serials):
            nv, cv = delta_rms[r, around], delta_rms[r, controls]
            nq = cell5_q(nv, .95) if nv.size >= CELL5_MIN_REGION_FRAMES else np.nan
            cq = cell5_q(cv, .95) if cv.size >= CELL5_MIN_REGION_FRAMES else np.nan
            cell5_local_rows.append(dict(stream_id=sid, incoming_segment_id=identifier, radar=serial,
                join_start_s=float(a), join_end_s=float(b), near_frames=len(nv), control_frames=len(cv),
                near_delta_p95=nq, local_control_delta_p95=cq,
                p95_ratio_near_to_local=cell5_ratio(nq, cq)))

    del block, joined, diff, previous, pair_equal, delta_rms, masks
    if CELL5_SAVE_DIR is not None:
        for name, records in [('repeat_by_stream', cell5_repeat_rows), ('repeat_run_histogram', cell5_hist_rows),
                              ('longest_runs', cell5_top_rows), ('junction_by_stream', cell5_region_rows),
                              ('junction_local_controls', cell5_local_rows)]:
            pd.DataFrame(records).to_csv(CELL5_SAVE_DIR / f'{name}.csv', index=False)
    print(f'  Xong: {total:,} frames, {len(join_start)} junctions, {time.perf_counter() - started:.1f}s', flush=True)

cell5_repeat_by_stream = pd.DataFrame(cell5_repeat_rows)
cell5_run_histogram = pd.DataFrame(cell5_hist_rows)
cell5_longest_runs = pd.DataFrame(cell5_top_rows)
cell5_junction_by_stream = pd.DataFrame(cell5_region_rows)
cell5_junction_local = pd.DataFrame(cell5_local_rows)
cell5_repeat_summary = []
for label, group in cell5_repeat_by_stream.groupby('radar', sort=False):
    histogram = cell5_run_histogram.loc[cell5_run_histogram['radar'].eq(label)] if not cell5_run_histogram.empty else pd.DataFrame()
    two = int(histogram.loc[histogram['run_frames'].eq(2), 'runs'].sum()) if not histogram.empty else 0
    nruns = int(group['runs'].sum())
    cell5_repeat_summary.append(dict(radar=label, streams=len(group),
        repeat_pair_pct=100 * group['equal_pairs'].sum() / (group['frames'] - 1).sum(),
        runs=nruns, two_frame_run_pct=100 * two / nruns if nruns else np.nan,
        max_run_frames=int(group['max_run_frames'].max()),
        max_unchanged_span_s=float(group['max_unchanged_span_s'].max()),
        runs_span_ge_0p5s=int(group['runs_span_ge_0p5s'].sum())))
cell5_repeat_summary = pd.DataFrame(cell5_repeat_summary)

print('\n=== 1. TỔNG HỢP RUN LẶP — TRAIN ===')
display(cell5_repeat_summary)
print('\n=== 2. CẢ BA RADAR ĐỒNG THỜI GIỮ NGUYÊN — THEO STREAM ===')
display(cell5_repeat_by_stream.loc[cell5_repeat_by_stream['radar'].eq('ALL_3')])
print('\n=== 3. 15 RUN DÀI NHẤT TRONG BẢNG TOP-3 / STREAM / RADAR ===')
if not cell5_longest_runs.empty:
    display(cell5_longest_runs.sort_values(['n_frames', 'stream_id', 'radar'], ascending=[False, True, True]).head(15))
print('\n=== 4. SAI PHÂN GẦN JUNCTION SO VỚI NỘI BỘ SEGMENT ===')
with pd.option_context('display.max_rows', 100, 'display.max_columns', None, 'display.float_format', '{:.4e}'.format):
    display(cell5_junction_by_stream)
print('\n=== 5. SO SÁNH JUNCTION VỚI ĐỐI CHỨNG CỤC BỘ (MÔ TẢ, KHÔNG KIỂM ĐỊNH) ===')
cell5_local_summary_rows = []
for serial, group in cell5_junction_local.groupby('radar') if not cell5_junction_local.empty else []:
    ratios = group['p95_ratio_near_to_local'].dropna()
    cell5_local_summary_rows.append(dict(radar=serial, junctions=len(group), valid_ratios=len(ratios),
        median_ratio=cell5_q(ratios, .5), p90_ratio=cell5_q(ratios, .9),
        ratio_gt_1_pct=100 * (ratios > 1).mean() if len(ratios) else np.nan))
cell5_local_summary = pd.DataFrame(cell5_local_summary_rows)
display(cell5_local_summary)

fig, axes = plt.subplots(1, 2, figsize=(16, 5), layout='constrained')
run_edges = np.array([2, 3, 4, 5, 10, 26, 51, np.inf])
run_labels = ['2', '3', '4', '5–9', '10–25', '26–50', '51+']
for index, label in enumerate([str(x) for x in CELL5_SERIALS] + ['ALL_3']):
    group = cell5_run_histogram.loc[cell5_run_histogram['radar'].eq(label)] if not cell5_run_histogram.empty else pd.DataFrame()
    counts = np.histogram(group['run_frames'], bins=run_edges, weights=group['runs'])[0] if not group.empty else np.zeros(7)
    percentages = 100 * counts / counts.sum() if counts.sum() else np.zeros(7)
    axes[0].bar(np.arange(7) + (index - 1.5) * .2, np.where(percentages > 0, percentages, np.nan), width=.2, label=label)
if not cell5_run_histogram.empty:
    axes[0].set_yscale('log')
axes[0].set(xticks=np.arange(7), xticklabels=run_labels, xlabel='Identical frames per run (singletons excluded)',
            ylabel='Percent of runs within radar / ALL_3 (log scale)', title='Exact-repeat run lengths — train')
axes[0].legend()
positive_ratio_found = False
for serial in CELL5_SERIALS:
    values = cell5_junction_by_stream.loc[cell5_junction_by_stream['radar'].eq(serial)].set_index('stream_id')['p95_ratio_near_to_interior']
    values = values.reindex([sid for sid, _ in cell5_paths])
    positive_ratio_found |= bool((values > 0).any())
    axes[1].plot(np.arange(len(values)), values.where(values > 0), marker='o', linewidth=1, label=str(serial))
if positive_ratio_found:
    axes[1].set_yscale('log')
axes[1].axhline(1, color='gray', linestyle='--', linewidth=1)
axes[1].set_xticks(np.arange(len(cell5_paths)), [sid for sid, _ in cell5_paths], rotation=90)
axes[1].set(title='P95 difference RMS: near junction / segment interior', ylabel='Ratio (not a fall score)', xlabel='Train stream')
axes[1].legend()
axes[1].grid(alpha=.2)
if CELL5_SAVE_DIR is not None:
    fig.savefig(CELL5_SAVE_DIR / 'repeats_and_junctions.png', dpi=150)
    cell5_repeat_summary.to_csv(CELL5_SAVE_DIR / 'repeat_summary.csv', index=False)
    cell5_local_summary.to_csv(CELL5_SAVE_DIR / 'junction_local_summary.csv', index=False)
plt.show()
cell5_settings['audit_complete'] = True
cell5_settings['elapsed_s'] = round(time.perf_counter() - cell5_started, 2)
cell5_save_settings()
print(f'Thời gian: {(time.perf_counter() - cell5_started) / 60:.2f} phút.')
