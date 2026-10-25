import json
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from IPython.display import display

if any(key not in globals() for key in ['DATA_ROOT', 'RATE_HZ', 'STREAM_PATHS']):
    raise RuntimeError('Chạy Cell 2 trước Cell 4. Không cần chạy lại Cell 3.')

CELL4_WRITE_REPORTS = True
CELL4_CHUNK_FRAMES = 5000
CELL4_SAMPLE_STRIDE = 50
CELL4_TIME_ATOL = 1e-6
CELL4_SERIALS = [29171, 29444, 30722]
CELL4_SAVE_DIR = None
if CELL4_WRITE_REPORTS:
    stamp = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%Y%m%d_%H%M%S_%f')
    CELL4_SAVE_DIR = Path(DATA_ROOT).parent / 'eda_reports' / f'cell04_{stamp}'
    CELL4_SAVE_DIR.mkdir(parents=True, exist_ok=False)

cell4_paths = sorted((sid, Path(path)) for sid, path in STREAM_PATHS.items()
                     if sid.split('_')[0] in ['train', 'val'])
if not cell4_paths:
    raise RuntimeError('Không tìm thấy stream train/val trong STREAM_PATHS.')
cell4_stream_rows, cell4_radar_rows = [], []
cell4_started = time.perf_counter()

def cell4_quantile(values, q):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return float(np.quantile(values, q)) if values.size else np.nan

for number, (sid, path) in enumerate(cell4_paths, 1):
    started = last_progress = time.perf_counter()
    print(f'[{number}/{len(cell4_paths)}] {sid}: đang đọc...', flush=True)
    qc = dict(stream_id=sid, split=sid.split('_')[0], frames=0, scanned_frames=0,
              schema_ok=False, timestamp_nonfinite=0, timestamp_offgrid=0,
              timestamp_bad_steps=0, timestamp_nonincreasing=0,
              timestamp_max_grid_error_s=np.nan, cir_nonfinite_values=0,
              status='ERROR', error='')
    radar_rows = []
    try:
        with h5py.File(path, 'r') as handle:
            cir, stamps = handle['cir'], handle['t']
            serials = handle['radar_serials'][:].tolist()
            qc['cir_shape'] = str(cir.shape)
            qc['cir_dtype'] = str(cir.dtype)
            if (cir.ndim != 3 or cir.shape[0] != 3 or cir.shape[2] != 368
                    or cir.shape[1] < 1 or cir.dtype != np.dtype('float32')
                    or stamps.shape != (cir.shape[1],) or serials != CELL4_SERIALS):
                raise ValueError(f'Schema khác dự kiến: CIR={cir.shape}/{cir.dtype}, '
                                 f't={stamps.shape}, radar={serials}')
            total = cir.shape[1]
            qc.update(frames=total, schema_ok=True, timestamp_max_grid_error_s=0.0)
            bad_values = np.zeros(3, dtype=np.int64)
            bad_frames = np.zeros(3, dtype=np.int64)
            zero_frames = np.zeros(3, dtype=np.int64)
            repeat_pairs = np.zeros(3, dtype=np.int64)
            valid_pairs = np.zeros(3, dtype=np.int64)
            abs_max = np.full(3, -np.inf)
            raw_rms = np.full((3, total), np.nan, dtype=np.float64)
            delta_rms = np.full((3, total), np.nan, dtype=np.float64)
            abs_samples = []
            prev_frame = prev_good = prev_stamp = None
            for left in range(0, total, CELL4_CHUNK_FRAMES):
                right = min(left + CELL4_CHUNK_FRAMES, total)
                block = cir[:, left:right, :]
                t = stamps[left:right].astype(np.float64)
                grid = np.arange(left, right, dtype=np.float64) / RATE_HZ
                finite_t = np.isfinite(t)
                grid_error = np.abs(t - grid)
                qc['timestamp_nonfinite'] += int((~finite_t).sum())
                qc['timestamp_offgrid'] += int((finite_t & (grid_error > CELL4_TIME_ATOL)).sum())
                if finite_t.any():
                    qc['timestamp_max_grid_error_s'] = max(
                        qc['timestamp_max_grid_error_s'], float(grid_error[finite_t].max()))
                joined_t = t if prev_stamp is None else np.concatenate(([prev_stamp], t))
                dt = np.diff(joined_t)
                qc['timestamp_bad_steps'] += int((~np.isfinite(dt) |
                    (np.abs(dt - 1 / RATE_HZ) > CELL4_TIME_ATOL)).sum())
                qc['timestamp_nonincreasing'] += int((np.isfinite(dt) & (dt <= 0)).sum())
                prev_stamp = t[-1]

                finite = np.isfinite(block)
                good = finite.all(axis=2)
                bad_values += (~finite).sum(axis=(1, 2))
                bad_frames += (~good).sum(axis=1)
                zero_frames += (good & (block == 0).all(axis=2)).sum(axis=1)
                safe_abs = np.where(finite, np.abs(block), -np.inf)
                abs_max = np.maximum(abs_max, safe_abs.max(axis=(1, 2)))

                block64 = block.astype(np.float64)
                block64[~finite] = 0.0
                rms = np.sqrt(np.mean(block64 ** 2, axis=2))
                raw_rms[:, left:right] = np.where(good, rms, np.nan)
                joined = block64 if prev_frame is None else np.concatenate(
                    (prev_frame[:, None, :], block64), axis=1)
                joined_good = good if prev_good is None else np.concatenate(
                    (prev_good[:, None], good), axis=1)
                pair_good = joined_good[:, 1:] & joined_good[:, :-1]
                diff = np.diff(joined, axis=1)
                delta = np.sqrt(np.mean(diff ** 2, axis=2))
                target_left = left + 1 if prev_frame is None else left
                delta_rms[:, target_left:right] = np.where(pair_good, delta, np.nan)
                repeat_pairs += (pair_good & (diff == 0).all(axis=2)).sum(axis=1)
                valid_pairs += pair_good.sum(axis=1)
                prev_frame, prev_good = block64[:, -1, :].copy(), good[:, -1].copy()
                sample_mask = np.arange(left, right) % CELL4_SAMPLE_STRIDE == 0
                abs_samples.append(np.abs(block[:, sample_mask, :]))
                qc['scanned_frames'] = right
                qc['cir_nonfinite_values'] = int(bad_values.sum())
                if time.perf_counter() - last_progress >= 20:
                    print(f'  {sid}: {right:,}/{total:,} frames', flush=True)
                    last_progress = time.perf_counter()

            sampled_abs = np.concatenate(abs_samples, axis=1)
            for r, serial in enumerate(serials):
                radar_rows.append(dict(
                    stream_id=sid, split=qc['split'], radar=serial, frames=total,
                    nonfinite_values=int(bad_values[r]), nonfinite_frames=int(bad_frames[r]),
                    zero_frames=int(zero_frames[r]), repeat_pairs=int(repeat_pairs[r]),
                    finite_pairs=int(valid_pairs[r]),
                    repeat_pair_pct=100 * repeat_pairs[r] / valid_pairs[r] if valid_pairs[r] else np.nan,
                    raw_rms_p50=cell4_quantile(raw_rms[r], .5),
                    raw_rms_p99=cell4_quantile(raw_rms[r], .99),
                    delta_rms_p99=cell4_quantile(delta_rms[r], .99),
                    raw_abs_max=float(abs_max[r]) if np.isfinite(abs_max[r]) else np.nan,
                    sampled_abs_p99=cell4_quantile(sampled_abs[r], .99)))
            problems = sum(qc[key] for key in ['timestamp_nonfinite', 'timestamp_offgrid',
                'timestamp_bad_steps', 'timestamp_nonincreasing', 'cir_nonfinite_values'])
            qc['status'] = 'WARN' if problems else 'OK'
    except Exception as exc:
        radar_rows = []
        qc['error'] = f'{type(exc).__name__}: {exc}'
        print(f"  ERROR: {qc['error']}", flush=True)
    finally:

        for key in ['block', 'block64', 'finite', 'safe_abs', 'good', 'rms', 'joined',
                    'joined_good', 'pair_good', 'diff', 'delta', 'sampled_abs',
                    'abs_samples', 'raw_rms', 'delta_rms', 'prev_frame', 'prev_good']:
            globals().pop(key, None)
    qc['elapsed_s'] = round(time.perf_counter() - started, 2)
    cell4_stream_rows.append(qc)
    cell4_radar_rows.extend(radar_rows)
    cell4_stream_qc = pd.DataFrame(cell4_stream_rows)
    cell4_radar_qc = pd.DataFrame(cell4_radar_rows)
    if CELL4_SAVE_DIR is not None:
        cell4_stream_qc.to_csv(CELL4_SAVE_DIR / 'stream_qc.csv', index=False)
        cell4_radar_qc.to_csv(CELL4_SAVE_DIR / 'radar_qc.csv', index=False)
    print(f"  {qc['status']} | {qc['scanned_frames']:,} frames | {qc['elapsed_s']:.1f}s", flush=True)

print('\n=== TOÀN BỘ STREAM: SCHEMA, TIMESTAMP VÀ GIÁ TRỊ KHÔNG HỮU HẠN ===')
with pd.option_context('display.max_rows', 100, 'display.max_columns', None):
    display(cell4_stream_qc.drop(columns=['cir_shape', 'cir_dtype'], errors='ignore'))
print('\n=== THEO RADAR: CIR GỐC VÀ SAI PHÂN GIỮA HAI FRAME LIÊN TIẾP ===')
if not cell4_radar_qc.empty:
    columns = ['stream_id', 'radar', 'nonfinite_values', 'nonfinite_frames', 'zero_frames',
               'repeat_pair_pct', 'raw_rms_p50', 'raw_rms_p99', 'delta_rms_p99',
               'raw_abs_max', 'sampled_abs_p99']
    with pd.option_context('display.max_rows', 100, 'display.max_columns', None,
                           'display.float_format', '{:.4e}'.format):
        display(cell4_radar_qc[columns])

    fig, axes = plt.subplots(1, 2, figsize=(16, 5), layout='constrained')
    for ax, metric, title in zip(axes, ['raw_rms_p50', 'delta_rms_p99'],
            ['Median raw frame RMS (includes static background)',
             'P99 adjacent-frame difference RMS (includes segment joins)']):
        for serial in CELL4_SERIALS:
            values = cell4_radar_qc.loc[cell4_radar_qc['radar'].eq(serial)].set_index('stream_id')[metric]
            values = values.reindex([sid for sid, _ in cell4_paths])
            ax.plot(np.arange(len(values)), values.where(values > 0), marker='o',
                    markersize=4, linewidth=1, label=str(serial))
        ax.set_yscale('log')
        ax.set_xticks(np.arange(len(cell4_paths)), [sid for sid, _ in cell4_paths], rotation=90)
        ax.set(title=title, ylabel='Original CIR units, logarithmic scale', xlabel='Stream')
        ax.grid(alpha=.2)
        ax.legend(title='Radar')
    if CELL4_SAVE_DIR is not None:
        fig.savefig(CELL4_SAVE_DIR / 'radar_amplitude_overview.png', dpi=150)
    plt.show()

cell4_complete = (len(cell4_stream_qc) == len(cell4_paths)
                  and cell4_stream_qc['status'].ne('ERROR').all()
                  and cell4_stream_qc['scanned_frames'].eq(cell4_stream_qc['frames']).all())
cell4_settings = dict(data_root=str(DATA_ROOT), stream_ids=[sid for sid, _ in cell4_paths],
    rate_hz=RATE_HZ, chunk_frames=CELL4_CHUNK_FRAMES, time_atol_s=CELL4_TIME_ATOL,
    sampled_abs_stride_frames=CELL4_SAMPLE_STRIDE, sampled_abs_start_frame=0,
    audit_complete=bool(cell4_complete),
    finite_checks='All CIR values; all timestamps; adjacent pairs include chunk boundaries',
    quantiles='RMS quantiles use all finite frames/pairs; abs percentile uses 1 Hz samples',
    filters='No EMA, no normalization, no label-based selection')
if CELL4_SAVE_DIR is not None:
    (CELL4_SAVE_DIR / 'settings.json').write_text(
        json.dumps(cell4_settings, indent=2, ensure_ascii=False), encoding='utf-8')
print('Quét đủ tất cả file đã liệt kê:', cell4_complete)
print('Trạng thái:', cell4_stream_qc['status'].value_counts().to_dict())
print(f'Tổng thời gian: {(time.perf_counter() - cell4_started) / 60:.2f} phút.')
