# %% prepare
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
import zipfile

deep_required = ['OUT', 'ROOT_OUT', 'events', 'ground', 'composition', 'frames', 'candidates',
                 'gt_audit', 'RADARS', 'SCALES', 'RATE_HZ', 'feature_chunk', 'source_path',
                 'digest', 'save_json', 'meta', 'prep', 'CFG']
deep_missing = [n for n in deep_required if n not in globals()]
if deep_missing:
    raise RuntimeError(f'Cần chạy phần 1–7 trong runtime này trước: {deep_missing}')
DEEP_CONFIG = {'version': 'all_falls_context_v1', 'context_s': 4., 'core_s': 4., 'stride_s': 2.,
    'smooth_s': [.2, .5, 1., 2.], 'seed': 2027, 'near_junction_s': 2., 'lag_max_s': 1.,
    'range_edges': [0, 92, 184, 276, 368], 'main_candidate': 'ensemble_35', 'display_cases': 4}
DEEP_DIR = OUT / ('all_falls_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
DEEP_DIR.mkdir(parents=True, exist_ok=False)
DEEP_CACHE = ROOT_OUT / 'context_trace_cache'
DEEP_CACHE.mkdir(exist_ok=True)
deep_sources = {str(OUT / 'analysis_manifest.json'): digest(OUT / 'analysis_manifest.json')}
deep_parent = json.loads((OUT / 'analysis_manifest.json').read_text(encoding='utf-8'))
for filename in ['gt_audit.csv', 'prediction_audit.csv', 'matched_boundaries.csv']:
    if digest(OUT / filename) != deep_parent['outputs_sha256'][filename]:
        raise ValueError(f'Output gốc đã đổi: {filename}')

def deep_save(name, df, show=False):
    df.to_csv(DEEP_DIR / (name + '.csv'), index=False)
    if show:
        with pd.option_context('display.max_rows', 100, 'display.max_columns', 18, 'display.width', 180):
            display(df)
    return df

def deep_span(start, end, n):
    return max(0, min(n, math.ceil(start * RATE_HZ - 1e-7))), max(0, min(n, math.ceil(end * RATE_HZ - 1e-7)))

def deep_labels(sid):
    n = frames[sid]
    positive, ignored, excluded = [np.zeros(n, bool) for _ in range(3)]
    for g in ground:
        if g['stream_id'] != sid:
            continue
        a, b = deep_span(g['t_start'], g['t_end'], n)
        if not g['ignore']:
            positive[a:b] = True
        pad = evaluator.IGNORE_MARGIN_S
        a, b = deep_span(g['t_start'] - pad, g['t_end'] + pad, n)
        excluded[a:b] = True
        if g['ignore']:
            ignored[a:b] = True
    return positive, ignored, excluded

def deep_junctions(sid):
    segments = composition.loc[composition.stream_id.eq(sid)].sort_values(['t_start', 't_end'])
    if len(segments) < 2:
        return np.array([], float)
    incoming = segments.t_start.to_numpy()[1:]
    outgoing = segments.t_end.to_numpy()[:-1]
    return np.unique(np.r_[incoming, outgoing])

deep_inventory = events.groupby(['split', 'fall_type', 'dataset', 'evaluable'], dropna=False).size().reset_index(name='events')
deep_save('inventory_all_types', deep_inventory, True)
print('Phân tích cả Chute01–04 | không train/tuning |', DEEP_DIR)

# %% traces
def deep_build_trace(sid):
    path = source_path(sid)
    stat = path.stat()
    signature_info = {'version': DEEP_CONFIG['version'], 'preprocess': prep, 'rms': SCALES.tolist(),
        'range_edges': DEEP_CONFIG['range_edges'], 'frames': frames[sid], 'source': str(path),
        'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'metadata_sha256': meta['source_sha256']}
    signature = hashlib.sha256(json.dumps(signature_info, sort_keys=True).encode()).hexdigest()
    folder = DEEP_CACHE / sid / signature[:20]
    folder.mkdir(parents=True, exist_ok=True)
    dest, done = folder / 'trace.npz', folder / 'complete.json'
    if done.is_file():
        record = json.loads(done.read_text(encoding='utf-8'))
        if record['signature'] != signature or digest(dest) != record['sha256']:
            raise ValueError(f'Cache trace hỏng: {folder}; không tái sử dụng.')
        return dest, 'cached'
    n = frames[sid]
    arrays = {k: np.empty((n, 3), np.float32) for k in ['delta_rms', 'ema_rms', 'centroid', 'width']}
    arrays['repeat'] = np.empty((n, 3), bool)
    arrays['delta_band_energy'] = np.empty((n, 3, 4), np.float32)
    arrays['raw_band_mean'] = np.empty((n, 3, 4), np.float32)
    state = previous = None
    raw_digest = hashlib.sha256()
    with h5py.File(path, 'r') as h:
        assert h['cir'].shape == (3, n, 368)
        assert np.asarray(h['radar_serials']).reshape(-1).tolist() == RADARS
        for a in range(0, n, CFG['chunk_frames']):
            b = min(n, a + CFG['chunk_frames'])
            x = np.asarray(h['cir'][:, a:b], dtype=np.float32)
            np.testing.assert_allclose(np.asarray(h['t'][a:b]).reshape(-1), np.arange(a, b) / RATE_HZ, atol=1e-6, rtol=0)
            raw_digest.update(x.tobytes())
            f, state, previous = feature_chunk(x, state, previous)
            f64 = f.astype(np.float64) / SCALES[None, :, :, None]
            power = f64[:, :, 1] ** 2
            total = power.sum(axis=-1)
            bins = np.arange(368, dtype=float)
            centroid = np.divide((power * bins).sum(axis=-1), total, out=np.full_like(total, np.nan), where=total > 0)
            variance = np.divide((power * bins ** 2).sum(axis=-1), total, out=np.full_like(total, np.nan), where=total > 0) - centroid ** 2
            arrays['centroid'][a:b] = centroid
            arrays['width'][a:b] = np.sqrt(np.maximum(variance, 0))
            arrays['delta_rms'][a:b] = np.sqrt(power.mean(axis=-1))
            arrays['ema_rms'][a:b] = np.sqrt((f64[:, :, 0] ** 2).mean(axis=-1))
            arrays['repeat'][a:b] = np.all(f[:, :, 1] == 0, axis=-1)
            for bi, (left, right) in enumerate(zip(DEEP_CONFIG['range_edges'][:-1], DEEP_CONFIG['range_edges'][1:])):
                arrays['delta_band_energy'][a:b, :, bi] = power[:, :, left:right].mean(axis=-1)
                arrays['raw_band_mean'][a:b, :, bi] = x[:, :, left:right].mean(axis=-1).T
            if a and a % (CFG['chunk_frames'] * 20) == 0:
                print(f'  {sid}: {b:,}/{n:,} frames', flush=True)
    partial = folder / 'trace.partial.npz'
    np.savez_compressed(partial, **arrays)
    partial.replace(dest)
    save_json(done, {'signature': signature, 'signature_info': signature_info, 'sha256': digest(dest),
        'raw_float32_stream_sha256': raw_digest.hexdigest(),
        'resume': 'source stat/config + cached payload checksum; raw not reread if unchanged'})
    return dest, 'computed'

deep_trace_paths = {}
for i, sid in enumerate(sorted(frames), 1):
    path, status = deep_build_trace(sid)
    deep_trace_paths[sid] = path
    deep_sources[str(path.parent / 'complete.json')] = digest(path.parent / 'complete.json')
    print(f'[{i:02d}/{len(frames)}] {sid} | compact traces | {status}', flush=True)

def deep_load_trace(sid):
    with np.load(deep_trace_paths[sid], allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}

def deep_fit_activity():
    values = []
    for sid in sorted(frames):
        if sid.startswith('train_'):
            clean = ~deep_labels(sid)[2]
            values.append(deep_load_trace(sid)['delta_rms'][clean])
    if not values or sum(len(x) for x in values) == 0:
        raise ValueError('Không có train ngoài nhãn để fit ngưỡng mô tả.')
    return np.percentile(np.concatenate(values), 95, axis=0), sum(len(x) for x in values)

deep_activity, deep_fit_frames = deep_fit_activity()
save_json(DEEP_DIR / 'train_only_activity.json', {'threshold': deep_activity.tolist(), 'frames': deep_fit_frames,
    'definition': 'P95 per radar over all train frames outside every fall label ±2s; not a detector threshold'})
deep_save('trace_index', pd.DataFrame([{'stream_id': s, 'path': str(p)} for s, p in deep_trace_paths.items()]))
print('Ngưỡng mô tả P95 từ train:', np.round(deep_activity, 4))

# %% windows
def deep_window(wid, sid, a, b, kind, gt_id='', fall_type='outside_fall', dataset='not_assigned', evaluable=False):
    n = frames[sid]
    left, right = deep_span(a, b, n)
    lo, hi = deep_span(a - DEEP_CONFIG['context_s'], b + DEEP_CONFIG['context_s'], n)
    if left >= right:
        raise ValueError('Empty core')
    return {'window_id': wid, 'stream_id': sid, 'split': sid.split('_')[0], 'kind': kind,
        'gt_id': gt_id, 'fall_type': fall_type, 'dataset': dataset, 'evaluable': bool(evaluable),
        't_start': left / RATE_HZ, 't_end': right / RATE_HZ, 'a': left, 'b': right, 'lo': lo, 'hi': hi,
        'context_complete': lo == left - int(DEEP_CONFIG['context_s'] * RATE_HZ) and hi == right + int(DEEP_CONFIG['context_s'] * RATE_HZ)}

deep_windows = [deep_window(r.gt_id, r.stream_id, r.t_start, r.t_end, 'event', r.gt_id, r.fall_type, str(r.dataset), r.evaluable)
                for r in events.itertuples()]
deep_rng = np.random.default_rng(DEEP_CONFIG['seed'])
deep_pairs, deep_control_gaps = [], []
deep_control_intervals = {}
for sid in sorted(frames):
    n, trace = frames[sid], deep_load_trace(sid)
    positive, ignored, excluded = deep_labels(sid)
    prefix_bad = np.r_[0, np.cumsum(excluded)]
    prefix_power = np.vstack([np.zeros(3), np.cumsum(trace['delta_rms'].astype(float) ** 2, axis=0)])
    margin = int(DEEP_CONFIG['context_s'] * RATE_HZ)
    for r in events.loc[events.stream_id.eq(sid) & events.evaluable].itertuples():
        a, b = deep_span(r.t_start, r.t_end, n)
        length = b - a
        starts = np.arange(margin, max(margin, n - margin - length + 1), int(RATE_HZ))
        starts = starts[(prefix_bad[starts + length + margin] - prefix_bad[starts - margin]) == 0]
        if not len(starts):
            deep_control_gaps.append(r.gt_id)
            continue
        event_rms = np.sqrt((prefix_power[b] - prefix_power[a]) / length)
        control_rms = np.sqrt((prefix_power[starts + length] - prefix_power[starts]) / length)
        distances = np.linalg.norm(np.log1p(control_rms) - np.log1p(event_rms), axis=1)
        for selection, idx in [('random', int(deep_rng.integers(len(starts)))), ('energy_matched', int(np.argmin(distances)))]:
            start = int(starts[idx])
            key = (sid, start, start + length)
            if key not in deep_control_intervals:
                wid = f'bg_{sid}_{start}_{start + length}'
                deep_control_intervals[key] = wid
                deep_windows.append(deep_window(wid, sid, start / RATE_HZ, (start + length) / RATE_HZ, 'control'))
            deep_pairs.append({'gt_id': r.gt_id, 'control_window_id': deep_control_intervals[key],
                'selection': selection, 'energy_log_distance': float(distances[idx]), 'eligible_windows': len(starts)})
    core, stride = int(DEEP_CONFIG['core_s'] * RATE_HZ), int(DEEP_CONFIG['stride_s'] * RATE_HZ)
    for a in range(0, max(0, n - core + 1), stride):
        deep_windows.append(deep_window(f'grid_{sid}_{a}', sid, a / RATE_HZ, (a + core) / RATE_HZ, 'grid'))

deep_pred = pd.read_csv(OUT / 'prediction_audit.csv', keep_default_na=False)
deep_fp_links, fp_intervals = [], {}
for r in deep_pred.loc[deep_pred.tiou_threshold.eq(.3) if 'tiou_threshold' in deep_pred else deep_pred.theta.eq(.3)].itertuples():
    if r.status != 'FP':
        continue
    a, b = deep_span(r.t_start, r.t_end, frames[r.stream_id])
    key = (r.stream_id, a, b)
    if key not in fp_intervals:
        wid = f'fp_{r.stream_id}_{a}_{b}'
        fp_intervals[key] = wid
        deep_windows.append(deep_window(wid, r.stream_id, r.t_start, r.t_end, 'fp', fall_type='unassigned_prediction'))
    deep_fp_links.append({'window_id': fp_intervals[key], 'candidate': r.candidate,
                         'pred_id': r.pred_id, 'reason': r.reason, 'score': r.score})

deep_label_cache = {sid: deep_labels(sid) for sid in frames}
for w in deep_windows:
    positive, ignored, excluded = deep_label_cache[w['stream_id']]
    a, b, lo, hi = [w[k] for k in ['a', 'b', 'lo', 'hi']]
    context_idx = np.r_[np.arange(lo, a), np.arange(b, hi)]
    junctions = deep_junctions(w['stream_id'])
    distance = np.maximum(np.maximum(w['t_start'] - junctions, junctions - w['t_end']), 0)
    w.update(core_positive_fraction=float(positive[a:b].mean()), core_ignored_fraction=float(ignored[a:b].mean()),
        context_positive_fraction=float(positive[context_idx].mean()) if len(context_idx) else np.nan,
        context_ignored_fraction=float(ignored[context_idx].mean()) if len(context_idx) else np.nan,
        clean_full_window=not bool(excluded[lo:hi].any()),
        junction_distance_s=float(distance.min()) if len(distance) else np.nan,
        near_junction=bool(len(distance) and distance.min() <= DEEP_CONFIG['near_junction_s']))
deep_window_df = deep_save('windows_all', pd.DataFrame(deep_windows))
deep_pair_df = deep_save('control_pairs', pd.DataFrame(deep_pairs, columns=['gt_id', 'control_window_id', 'selection', 'energy_log_distance', 'eligible_windows']))
deep_fp_df = deep_save('false_positive_links', pd.DataFrame(deep_fp_links, columns=['window_id', 'candidate', 'pred_id', 'reason', 'score']))
deep_save('control_reuse', deep_pair_df.groupby('control_window_id').agg(pair_uses=('gt_id', 'size'), unique_events=('gt_id', 'nunique')).reset_index())
save_json(DEEP_DIR / 'sampling.json', {'missing_controls': deep_control_gaps,
    'controls': 'same stream and duration; entire context outside all fall ±2s; reuse retained and counted; not confirmed ADL',
    'energy_matching': 'closest 3-radar log1p RMS on 1s start grid; selected using GT for diagnostics only',
    'fixed_grid': 'core 4s stride 2s, independent of GT; full cores only, incomplete edge context flagged',
    'false_positives': 'all saved candidates at tIoU .3, deduplicated by exact interval; may overlap fall GT; never assume clean negative'})
deep_save('window_counts', deep_window_df.groupby(['split', 'kind']).size().reset_index(name='windows'), True)

# %% descriptors
def deep_longest(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return int(np.max(np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1), initial=0)) / RATE_HZ

def deep_corr(x, y):
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    return float(np.corrcoef(x, y)[0, 1]) if len(x) >= 10 and min(x.std(), y.std()) > 1e-10 else np.nan

def deep_lag(x, y):
    max_lag = min(int(DEEP_CONFIG['lag_max_s'] * RATE_HZ), max(0, (len(x) - 10) // 2))
    trials = []
    for lag in range(-max_lag, max_lag + 1, 5):
        a, b = (x[:-lag], y[lag:]) if lag > 0 else (x[-lag:], y[:lag]) if lag < 0 else (x, y)
        corr = deep_corr(a, b)
        if np.isfinite(corr):
            trials.append((corr, -abs(lag), lag))
    if not trials:
        return np.nan, np.nan
    corr, _, lag = max(trials)
    return lag / RATE_HZ, corr

def deep_smooth_trace(trace):
    return {s: uniform_filter1d(trace['delta_rms'].astype(float), max(1, round(s * RATE_HZ)), axis=0, mode='nearest')
            for s in DEEP_CONFIG['smooth_s']}

def deep_describe(w, trace, smooth):
    a, b, lo, hi = [w[k] for k in ['a', 'b', 'lo', 'hi']]
    core = trace['delta_rms'][a:b].astype(float)
    result = {'window_id': w['window_id']}
    power = (core ** 2).sum(axis=0)
    result['dominant_radar_share'] = float(power.max() / power.sum()) if power.sum() else np.nan
    result['dominant_radar'] = int(RADARS[np.argmax(power)]) if power.sum() else -1
    for ri, radar in enumerate(RADARS):
        prefix = f'r{radar}_'
        for phase, left, right in [('pre', lo, a), ('core', a, b), ('post', b, hi)]:
            x = trace['delta_rms'][left:right, ri].astype(float)
            result[prefix + phase + '_delta_rms'] = float(np.sqrt(np.mean(x ** 2))) if len(x) else np.nan
            result[prefix + phase + '_ema_rms'] = float(np.sqrt(np.mean(trace['ema_rms'][left:right, ri].astype(float) ** 2))) if len(x) else np.nan
        for side in ['pre', 'post']:
            numerator = result[prefix + side + '_delta_rms']
            denominator = result[prefix + 'core_delta_rms']
            result[prefix + side + '_to_core'] = numerator / denominator if denominator > 1e-12 else np.nan
        repeat_start = max(a, 1)
        result[prefix + 'repeat_fraction'] = float(trace['repeat'][repeat_start:b, ri].mean()) if repeat_start < b else np.nan
        x = core[:, ri]
        threshold = deep_activity[ri]
        result[prefix + 'activity_fraction'] = float((x > threshold).mean())
        result[prefix + 'longest_activity_s'] = deep_longest(x > threshold)
        for seconds, sm in smooth.items():
            segment = sm[a:b, ri]
            suffix = f'{seconds:g}s'
            result[prefix + 'peak_offset_' + suffix] = int(np.argmax(segment)) / RATE_HZ
            result[prefix + 'peak_' + suffix] = float(segment.max())
            result[prefix + 'rise_' + suffix] = float(np.diff(segment).max(initial=0) * RATE_HZ)
        xs = smooth[.2][a:b, ri]
        peaks, _ = find_peaks(xs, height=threshold, distance=max(1, int(.2 * RATE_HZ)))
        result[prefix + 'n_peaks'] = len(peaks)
        result[prefix + 'peak_gap_median_s'] = float(np.median(np.diff(peaks)) / RATE_HZ) if len(peaks) > 1 else np.nan
        centroid = trace['centroid'][a:b, ri]
        finite = centroid[np.isfinite(centroid)]
        result[prefix + 'centroid_iqr_bin'] = float(np.percentile(finite, 75) - np.percentile(finite, 25)) if len(finite) else np.nan
        step = np.diff(centroid)
        result[prefix + 'centroid_step_abs_bin'] = float(np.abs(step[np.isfinite(step)]).mean()) if np.isfinite(step).any() else np.nan
        bands = trace['delta_band_energy'][a:b, ri].astype(float).mean(axis=0)
        for bi, val in enumerate(bands):
            result[prefix + f'band{bi}_share'] = float(val / bands.sum()) if bands.sum() else np.nan
        if lo < a and b < hi:
            before = trace['raw_band_mean'][lo:a, ri].astype(float).mean(axis=0)
            after = trace['raw_band_mean'][b:hi, ri].astype(float).mean(axis=0)
            result[prefix + 'raw_band_pre_post_shift'] = float(np.sqrt(np.mean((after - before) ** 2)) / SCALES[ri, 0])
            result[prefix + 'post_activity_fraction'] = float((trace['delta_rms'][b:hi, ri] > threshold).mean())
        else:
            result[prefix + 'raw_band_pre_post_shift'] = np.nan
            result[prefix + 'post_activity_fraction'] = np.nan
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        prefix = f'r{RADARS[i]}_r{RADARS[j]}_'
        result[prefix + 'corr'] = deep_corr(core[:, i], core[:, j])
        if w['kind'] != 'grid':
            lag, corr = deep_lag(smooth[.2][a:b, i], smooth[.2][a:b, j])
        else:
            lag, corr = np.nan, np.nan
        result[prefix + 'best_lag_s'] = lag
        result[prefix + 'best_lag_corr'] = corr
    return result

deep_desc_rows, deep_prob_rows = [], []
for si, sid in enumerate(sorted(frames), 1):
    trace = deep_load_trace(sid)
    smooth = deep_smooth_trace(trace)
    for w in (x for x in deep_windows if x['stream_id'] == sid):
        deep_desc_rows.append(deep_describe(w, trace, smooth))
        if w['split'] != 'val':
            continue
        for name, c in candidates.items():
            a, b, lo, hi = [w[k] for k in ['a', 'b', 'lo', 'hi']]
            p = c['p'][sid]
            peak = lo + int(np.argmax(p[lo:hi]))
            deep_prob_rows.append({'window_id': w['window_id'], 'candidate': name,
                'core_p_max': float(p[a:b].max()), 'core_p_mean': float(p[a:b].mean()),
                'core_above_high_fraction': float((p[a:b] >= c['decoder']['high_threshold']).mean()),
                'pre_p_max': float(p[lo:a].max()) if lo < a else np.nan,
                'post_p_max': float(p[b:hi].max()) if b < hi else np.nan,
                'window_peak_offset_s': (peak - a) / RATE_HZ,
                'window_peak_phase': 'pre' if peak < a else 'post' if peak >= b else 'core',
                'whole_window_below_high': bool(p[lo:hi].max() < c['decoder']['high_threshold'])})
    print(f'[{si:02d}/{len(frames)}] {sid} | temporal / range / radar features', flush=True)
deep_descriptors = pd.DataFrame(deep_desc_rows)
deep_all = deep_save('window_features', deep_window_df.merge(deep_descriptors, on='window_id', validate='one_to_one'))
deep_probability = deep_save('window_probability', pd.DataFrame(deep_prob_rows))
deep_event_meta = deep_all.loc[deep_all.kind.eq('event')].drop(columns=['t_start', 't_end', 'stream_id', 'fall_type', 'dataset'])
deep_gt = deep_save('all_type_gt_audit', gt_audit.merge(deep_event_meta, on='gt_id', validate='many_to_one'))
deep_gt = deep_gt.merge(deep_probability, on=['window_id', 'candidate'], validate='many_to_one')
deep_save('all_type_gt_context_probability', deep_gt)
deep_save('recall_by_type', deep_gt.assign(tp=deep_gt.status.eq('TP').astype(int)).groupby(['candidate', 'theta', 'fall_type']).agg(
    events=('gt_id', 'size'), tp=('tp', 'sum')).assign(recall=lambda d: d.tp / d.events).reset_index(), True)
deep_save('fn_peak_phase', deep_gt.loc[deep_gt.theta.eq(.3) & deep_gt.status.eq('FN')].groupby(
    ['candidate', 'fall_type', 'window_peak_phase', 'whole_window_below_high']).size().reset_index(name='events'), True)
print('Peak ở pre/post chỉ là vị trí cực đại trong cửa sổ; không tự chứng minh mô hình nhận đúng hành động té.')

# %% compare
deep_main = deep_gt.loc[deep_gt.candidate.eq(DEEP_CONFIG['main_candidate']) & deep_gt.theta.eq(.3)].copy()
deep_save('junction_stratified', deep_main.assign(tp=deep_main.status.eq('TP').astype(int)).groupby(
    ['fall_type', 'dataset', 'near_junction']).agg(events=('gt_id', 'size'), tp=('tp', 'sum')).assign(
    recall=lambda x: x.tp / x.events).reset_index(), True)
deep_feature_names = ['dominant_radar_share'] + [f'r{r}_{k}' for r in RADARS for k in
    ['core_delta_rms', 'core_ema_rms', 'pre_to_core', 'post_to_core', 'activity_fraction',
     'raw_band_pre_post_shift', 'centroid_iqr_bin', 'repeat_fraction']]
deep_controls = deep_all.set_index('window_id')
deep_differences = []
for pair in deep_pair_df.to_dict('records'):
    e, c = deep_controls.loc[pair['gt_id']], deep_controls.loc[pair['control_window_id']]
    row = {**pair, 'split': e['split'], 'fall_type': e['fall_type'], 'dataset': e['dataset']}
    row.update({k + '_difference': float(e[k] - c[k]) for k in deep_feature_names})
    deep_differences.append(row)
deep_save('paired_control_differences', pd.DataFrame(deep_differences))
deep_groups = deep_main.groupby(['fall_type', 'dataset', 'status'])[deep_feature_names].agg(['count', 'median'])
deep_groups.columns = ['_'.join(x) for x in deep_groups.columns]
deep_save('feature_summary_by_type_dataset_status', deep_groups.reset_index())

train_e = deep_all.loc[deep_all.kind.eq('event') & deep_all.split.eq('train') & deep_all.evaluable].copy()
train_values = train_e[deep_feature_names].replace([np.inf, -np.inf], np.nan)
deep_center = train_values.median()
deep_scale = (train_values.quantile(.75) - train_values.quantile(.25))
deep_usable = deep_scale.index[deep_scale.gt(1e-8) & deep_center.notna()].tolist()
save_json(DEEP_DIR / 'nearest_train_scaler.json', {'fit_split': 'train evaluable events only', 'features': deep_usable,
    'median': deep_center[deep_usable].to_dict(), 'iqr': deep_scale[deep_usable].to_dict(),
    'missing': 'median imputation; distances diagnostic, not calibrated OOD scores'})
deep_neighbors = []
for row in deep_main.to_dict('records'):
    pool = train_e.loc[train_e.fall_type.eq(row['fall_type']) & train_e.dataset.eq(row['dataset'])].copy()
    if pool.empty or not deep_usable:
        deep_neighbors.append({'gt_id': row['gt_id'], 'status': row['status'], 'neighbor': '', 'reason': 'no same-type/dataset train or no variable features'})
        continue
    v = pd.Series(row)[deep_usable].astype(float).fillna(deep_center[deep_usable])
    matrix = pool[deep_usable].fillna(deep_center[deep_usable])
    dist = np.sqrt(np.mean(((matrix - v) / deep_scale[deep_usable]) ** 2, axis=1))
    duration_diff = np.abs(np.log((pool.t_end - pool.t_start) / (row['t_end'] - row['t_start'])))
    pool['distance'] = dist
    pool['duration_ratio_distance'] = duration_diff
    nearest = pool.sort_values(['distance', 'duration_ratio_distance', 'window_id']).head(3)
    for rank, n in enumerate(nearest.to_dict('records'), 1):
        deep_neighbors.append({'gt_id': row['gt_id'], 'fall_type': row['fall_type'], 'dataset': row['dataset'],
            'status': row['status'], 'neighbor': n['window_id'], 'rank': rank, 'distance': n['distance'],
            'duration_ratio': (n['t_end'] - n['t_start']) / (row['t_end'] - row['t_start']),
            'reason': 'same type/dataset; train-only scaled features; duration reported, not forced equal'})
deep_save('nearest_train_examples', pd.DataFrame(deep_neighbors), True)

plot_keys = ['core_delta_rms', 'post_to_core', 'raw_band_pre_post_shift']
for fall_type in sorted(events.fall_type.unique()):
    fig, axes = plt.subplots(3, 3, figsize=(16, 11), constrained_layout=True)
    val_type = deep_main.loc[deep_main.fall_type.eq(fall_type)]
    train_type = train_e.loc[train_e.fall_type.eq(fall_type)]
    ids = val_type.gt_id.tolist()
    matched_ids = deep_pair_df.loc[deep_pair_df.gt_id.isin(ids) & deep_pair_df.selection.eq('energy_matched'), 'control_window_id'].unique()
    matched_controls = deep_all.loc[deep_all.window_id.isin(matched_ids)]
    groups = [train_type, val_type.loc[val_type.status.eq('TP')], val_type.loc[val_type.status.eq('FN')], matched_controls]
    for ri, radar in enumerate(RADARS):
        for ki, key in enumerate(plot_keys):
            ax = axes[ki, ri]
            for xi, (group, color) in enumerate(zip(groups, ['#2563eb', '#059669', '#dc2626', '#64748b'])):
                vals = group[f'r{radar}_{key}'].dropna().to_numpy()
                ax.scatter(xi + np.linspace(-.12, .12, len(vals)), vals, color=color, s=20, alpha=.7)
                if len(vals):
                    ax.plot([xi-.18, xi+.18], [np.median(vals)] * 2, color='black')
                ax.text(xi, 1.01, f'n={len(vals)}', transform=ax.get_xaxis_transform(), ha='center', fontsize=8)
            ax.set_xticks(range(4), ['Train', 'Val TP', 'Val FN', 'Matched BG'], rotation=15)
            ax.set_ylabel(key)
            if ki == 0:
                ax.set_title(f'Radar {radar}')
    fig.suptitle(f'{fall_type} | {DEEP_CONFIG["main_candidate"]} tIoU .3 | exploratory, not causal')
    fig.savefig(DEEP_DIR / f'features_{fall_type}.png', dpi=150)
    plt.show()
    plt.close(fig)

# %% evidence
deep_fig = DEEP_DIR / 'cases'
deep_fig.mkdir(exist_ok=True)

def deep_plot(wid, show=True):
    w = deep_all.set_index('window_id').loc[wid]
    trace = deep_load_trace(w.stream_id)
    lo, hi = int(w.lo), int(w.hi)
    time = np.arange(lo, hi) / RATE_HZ
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True, constrained_layout=True)
    for ri, radar in enumerate(RADARS):
        axes[0].plot(time, uniform_filter1d(trace['delta_rms'][:, ri], round(.2 * RATE_HZ))[lo:hi], label=str(radar))
        axes[1].plot(time, trace['centroid'][lo:hi, ri], label=str(radar), alpha=.8)
        axes[2].plot(time, trace['ema_rms'][lo:hi, ri], label=str(radar))
    axes[0].set_ylabel('Delta RMS (0.2s smoothed)')
    axes[1].set_ylabel('Energy centroid (bin)')
    axes[2].set_ylabel('EMA RMS')
    if w.split == 'val':
        for name, c in candidates.items():
            if name != 'baseline_original':
                axes[3].plot(time, c['p'][w.stream_id][lo:hi], label=name)
    axes[3].set(ylim=(-.02, 1.02), ylabel='Fall probability', xlabel='Stream time (s)')
    for ax in axes:
        for g in ground:
            if g['stream_id'] != w.stream_id:
                continue
            pad = evaluator.IGNORE_MARGIN_S if g['ignore'] else 0
            left, right = max(lo / RATE_HZ, g['t_start'] - pad), min(hi / RATE_HZ, g['t_end'] + pad)
            if left < right:
                ax.axvspan(left, right, color='gray' if g['ignore'] else '#dc2626', alpha=.13)
        for j in deep_junctions(w.stream_id):
            if lo / RATE_HZ <= j <= hi / RATE_HZ:
                ax.axvline(j, color='#d97706', ls=':', alpha=.7)
        ax.axvline(w.t_start, color='black', ls='--')
        ax.axvline(w.t_end, color='black', ls='--')
        ax.legend(loc='upper right', fontsize=8)
        ax.set_xlim(lo / RATE_HZ, hi / RATE_HZ)
    fig.suptitle(f'{wid} | {w.fall_type} | {w.dataset} | {w.kind}\nRed: evaluable GT; gray: ignore ±2s; orange: composition boundary')
    fig.savefig(deep_fig / (wid + '.png'), dpi=150)
    if show:
        plt.show()
    plt.close(fig)

deep_case_selection = []
for fall_type, group in deep_main.groupby('fall_type'):
    for status in ['TP', 'FN']:
        pool = group.loc[group.status.eq(status)]
        if not pool.empty:
            row = pool.sort_values(['p_max', 'gt_id']).iloc[0]
            deep_case_selection.append({'window_id': row.window_id, 'selection': f'{fall_type} {status}, lowest core p_max'})
fp_pool = deep_fp_df.loc[deep_fp_df.candidate.eq(DEEP_CONFIG['main_candidate'])].sort_values(['score', 'window_id'], ascending=[False, True]).head(4)
deep_case_selection.extend({'window_id': r.window_id, 'selection': 'high-score FP, main candidate; not necessarily clean background'} for r in fp_pool.itertuples())
deep_save('case_selection', pd.DataFrame(deep_case_selection))
for i, row in enumerate(deep_case_selection):
    deep_plot(row['window_id'], show=i < DEEP_CONFIG['display_cases'])

deep_grid = deep_all.loc[deep_all.kind.eq('grid')].copy()
deep_grid['label_group'] = np.select([deep_grid.core_positive_fraction.gt(0), deep_grid.core_ignored_fraction.gt(0),
    deep_grid.clean_full_window], ['overlaps_evaluable', 'ignored_only_core', 'clean_full_context'], default='other_context')
deep_save('grid_coverage', deep_grid.groupby(['split', 'label_group', 'context_complete']).size().reset_index(name='windows'), True)
deep_save('grid_feature_summary', deep_grid.groupby(['split', 'label_group'])[deep_feature_names].median().reset_index())
deep_save('false_positive_context', deep_fp_df.merge(deep_all, on='window_id', validate='many_to_one'))
deep_dictionary = pd.DataFrame([
    ['pre/post_to_core', 'RMS of pre/post divided by core RMS; variable-length GT cores vs fixed grid cores', 'Not a causal/online latency measure'],
    ['raw_band_pre_post_shift', 'RMS difference of four raw-CIR band means, divided by train EMA RMS', 'Signed band means can cancel; coarse proxy, not posture proof'],
    ['centroid_iqr/step', 'Variation of range-energy centroid, NaN when delta power zero', 'Not distance in meters; static/noisy bins may dominate'],
    ['best_lag_s', 'Positive lag: second radar delayed relative to first; maximize signed correlation ±1s, 0.1s steps', 'No lag search on fixed grid for cost; not travel time or causality'],
    ['activity/peaks', 'Threshold from all clean-label train frames; peaks on 0.2s smoothed delta RMS', 'Descriptor only, not a tuned fall detector'],
    ['near_junction', 'Distance from core interval to incoming starts/outgoing ends ≤2s', 'Composition audit only, not model input'],
    ['grid_features', '4s cores every 2s, ±4s context, no GT-dependent feature boundaries', 'Overlapping windows not independent; noncausal offline context; no predictive improvement established'],
    ['probability_peak_phase', 'Location of first window probability maximum relative to core', 'When probabilities tiny/flat, peak location may be uninformative'],
], columns=['feature', 'definition', 'caution'])
deep_save('feature_dictionary', deep_dictionary, True)
deep_save('review_checklist', pd.DataFrame([
    ['Recognition', 'FN with low probability in whole context vs only inside GT', 'Compare all_type_gt_context_probability and same-type/dataset train examples'],
    ['Timing', 'Probability peak outside GT; multi-scale movement peaks disagree', 'Inspect full context and source boundaries; do not change labels automatically'],
    ['Radar fusion', 'Dominant radar changes across train/val or TP/FN', 'Condition on dataset; compare lag/correlation with energy-matched controls'],
    ['Context', 'Pre/post features differ from matched controls', 'Repeat on fixed grid; ensure gains not due to GT crop or contaminated context'],
    ['Artifact', 'Failures clustered near composition boundaries', 'Compare within type/dataset; association is not proof of shortcut learning'],
], columns=['hypothesis', 'question', 'next_check']), True)
save_json(DEEP_DIR / 'manifest.json', {'config': DEEP_CONFIG, 'parent_analysis': str(OUT), 'sources': deep_sources,
    'outputs_sha256': {str(p.relative_to(DEEP_DIR)): digest(p) for p in sorted(DEEP_DIR.rglob('*')) if p.is_file()},
    'scope': 'all-fall exploratory diagnostic, no training/no new decoder; development validation, no independent test',
    'limitations': ['GT-aligned and energy-matched comparisons are diagnostic', 'No train predictions loaded',
        'Control reuse and overlapping grid windows are not independent samples', 'Coarse range bands not full spatial reconstruction',
        'Fixed-grid feature extraction is executable without GT, but summaries use GT; not validated as a detector']})
deep_bundle = DEEP_DIR.with_suffix('.zip')
with zipfile.ZipFile(deep_bundle, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for p in sorted(DEEP_DIR.rglob('*')):
        if p.is_file():
            z.write(p, p.relative_to(DEEP_DIR))
print('Kết quả:', DEEP_DIR)
print('Gói bảng + hình để đọc đầy đủ:', deep_bundle)
