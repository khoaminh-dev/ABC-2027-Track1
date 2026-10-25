# %% setup
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from scipy.signal import lfilter
from IPython.display import display

if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive')

PROJECT = Path('/content/drive/MyDrive/ABC2027')
DATA = PROJECT / 'data_abc'
STUDY = PROJECT / 'training_studies/cnn_tcn_scratch_sweep_v1_7bb23c170d05b8e2'
BASELINE = PROJECT / 'training_reports/20261021T102934_656346Z/baseline_20261021T121809_411669Z'
D1 = PROJECT / 'training_studies/baseline_d1_a97330c1ab9dabec/D1_hard_negative'
ROOT_OUT = PROJECT / 'chute04_analysis'
CFG = {'version': 'chute04_v1', 'context_s': 4., 'control_seed': 2027,
       'chunk_frames': 2048, 'train_activity_percentile': 95, 'figure_percentile': 99.5}
DISPLAY_CASES = 4
REQUIRE_D1 = False

if not ROOT_OUT.resolve().is_relative_to(Path('/content/drive/MyDrive').resolve()):
    raise ValueError('Thư mục kết quả phải nằm trên Drive.')
OUT = ROOT_OUT / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
OUT.mkdir(parents=True, exist_ok=False)
SOURCES = {}

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()

def track(path):
    path = Path(path)
    SOURCES[str(path)] = digest(path)
    return path

def read_json(path):
    return json.loads(track(path).read_text(encoding='utf-8'))

def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)

def table(name, value, show=False):
    value.to_csv(OUT / (name + '.csv'), index=False)
    if show:
        display(value)
    return value

manifest = read_json(BASELINE / 'manifest.json')
meta = manifest['metadata']
for name, expected in meta['source_sha256'].items():
    if digest(track(DATA / name)) != expected:
        raise ValueError(f'Metadata/evaluator khác baseline: {name}')
prep = meta['preprocess']
RATE_HZ = float(prep['rate_hz'])
EMA_ALPHA = -np.expm1(-1. / (RATE_HZ * prep['ema_tau_s']))
SCALES = np.asarray(meta['train_rms'], dtype=np.float64)
RADARS = prep['radar_serials']
if (RATE_HZ != 50 or RADARS != [29171, 29444, 30722] or SCALES.shape != (3, 2)
        or not np.isfinite(SCALES).all() or (SCALES <= 0).any()
        or prep['channels'] != ['ema_residual', 'frame_difference']
        or prep['state_reset'] != 'stream_start_only'):
    raise ValueError('Preprocessing không tương thích.')
frames = {r['stream_id']: int(r['frames']) for r in meta['streams']}
durations = {s: n / RATE_HZ for s, n in frames.items() if s.startswith('val_')}
spec = importlib.util.spec_from_file_location('chute04_evaluator', DATA / 'src/abc2027/evaluate.py')
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)
ground = evaluator.load_ground_truth(DATA / 'streams_events.csv', ignore_flagged=True)
events = pd.read_csv(track(DATA / 'streams_events.csv'))
composition = pd.read_csv(track(DATA / 'streams_composition.csv'))
if len(events) != len(ground):
    raise ValueError('GT không cùng số hàng.')
for i, g in enumerate(ground):
    row = events.iloc[i]
    assert row.stream_id == g['stream_id']
    np.testing.assert_allclose([row.t_start, row.t_end], [g['t_start'], g['t_end']], rtol=0, atol=1e-8)
    g.update(gt_id=f'gt_{i:04d}', fall_type=str(row.fall_type), dataset=str(row.dataset))
events['gt_id'] = [g['gt_id'] for g in ground]
events['evaluable'] = [not g['ignore'] for g in ground]
events['split'] = events.stream_id.str.split('_').str[0]
events['duration_s'] = events.t_end - events.t_start
if (events.duration_s <= 0).any() or not set(events.stream_id) <= frames.keys():
    raise ValueError('GT/stream không hợp lệ.')
save_json(OUT / 'settings.json', {'config': CFG, 'preprocess': prep, 'baseline': str(BASELINE),
                                  'study': str(STUDY), 'd1': str(D1)})
print(f'{len(events)} event | không training, không tìm decoder | {OUT}')

# %% artifacts
def check_manifest(path):
    m = read_json(path)['metadata']
    assert m['streams'] == meta['streams'], 'Stream metadata khác nhau'
    np.testing.assert_allclose(m['train_rms'], SCALES, rtol=0, atol=1e-12)
    for key in ['rate_hz', 'ema_tau_s', 'channels', 'radar_serials', 'state_reset', 'normalization']:
        assert m['preprocess'][key] == prep[key], f'Preprocessing khác: {key}'
    assert m['source_sha256'] == meta['source_sha256'], 'Data signature khác nhau'

def load_probs(path):
    with np.load(track(path), allow_pickle=False) as z:
        assert set(z.files) == set(durations), 'Sai danh sách stream probability'
        p = {s: z[s].copy() for s in z.files}
    for s, x in p.items():
        if x.shape != (frames[s],) or not np.isfinite(x).all() or ((x < 0) | (x > 1)).any():
            raise ValueError(f'Probability không hợp lệ: {s}')
    return p

D08 = {'high_threshold': .35, 'low_threshold': .2, 'merge_gap_s': .2,
       'min_duration_s': .6, 'score': 'mean_probability_over_final_interval'}
candidates = {}
val_ground = [g for g in ground if g['stream_id'] in durations]

def add_candidate(name, p, decoder, expected=None, saved_csv=None):
    pred = [e for s, x in sorted(p.items()) for e in ma_decode(x, s, RATE_HZ, decoder)]
    path = OUT / (name + '_predictions.csv')
    pd.DataFrame(pred, columns=['stream_id', 't_start', 't_end', 'score']).to_csv(path, index=False)
    pred = evaluator.validate_predictions(path, durations)
    report = evaluator.evaluate(val_ground, pred, durations)
    if expected is not None:
        ma_assert_same(report, expected)
    if saved_csv is not None:
        ma_assert_same(pred, evaluator.validate_predictions(track(saved_csv), durations))
    for i, item in enumerate(pred):
        item['pred_id'] = f'pred_{i:04d}'
    candidates[name] = {'p': p, 'decoder': decoder, 'pred': pred, 'report': report}
    save_json(OUT / (name + '_report.json'), report)

base_p = load_probs(BASELINE / 'best_val_probabilities.npz')
base_summary = read_json(BASELINE / 'summary.json')
add_candidate('baseline_original', base_p, base_summary['decoder'],
              read_json(BASELINE / 'best_val_report.json'), BASELINE / 'best_val_predictions.csv')
add_candidate('baseline_D08', base_p, D08)
single_probs = {}
for name in ['ensemble_05', 'ensemble_35']:
    folder = STUDY / 'decoder_ensemble_search' / name
    saved = read_json(folder / 'best.json')
    members, weights = saved['members'], saved['weights']
    if (len(members) != len(weights) or len(set(members)) != len(members)
            or not np.isfinite(weights).all() or min(weights) < 0 or not np.isclose(sum(weights), 1)):
        raise ValueError('Weights ensemble không hợp lệ.')
    for member in members:
        if member not in single_probs:
            check_manifest(STUDY / member / 'manifest.json')
            single_probs[member] = load_probs(STUDY / member / 'best_val_probabilities.npz')
    p = {s: sum(w * single_probs[m][s].astype(np.float64) for m, w in zip(members, weights)).astype(np.float32)
         for s in durations}
    add_candidate(name, p, saved['decoder'], saved['report'], folder / 'val_predictions.csv')
if (D1 / 'best_val_probabilities.npz').is_file():
    check_manifest(D1 / 'manifest.json')
    d1_summary = read_json(D1 / 'summary.json')
    for key in ['high_threshold', 'low_threshold', 'merge_gap_s', 'min_duration_s', 'score']:
        assert d1_summary['decoder'][key] == D08[key], 'D1 không dùng D08'
    add_candidate('D1', load_probs(D1 / 'best_val_probabilities.npz'), D08,
                  read_json(D1 / 'best_val_report.json'), D1 / 'best_val_predictions.csv')
elif REQUIRE_D1:
    raise FileNotFoundError(f'Thiếu D1: {D1}')
else:
    print('Thiếu artifact D1; ghi rõ thiếu, không suy diễn kết quả D1.')
metrics = table('metrics', pd.DataFrame([ma_metric(n, c['report']) for n, c in candidates.items()]), True)
g_tables, p_tables, pair_tables = [], [], []
for name, c in candidates.items():
    for theta in [.3, .5]:
        g, p, pairs, _ = ma_tables(evaluator, val_ground, c['pred'], durations, c['p'], c['decoder'], RATE_HZ, theta)
        g = g.merge(events[['gt_id', 'fall_type', 'dataset']], on='gt_id', validate='one_to_one')
        loose = {**c['decoder'], 'min_duration_s': 0.}
        before_duration_filter = {s: ma_decode(x, s, RATE_HZ, loose) for s, x in c['p'].items()}
        g['overlap_before_duration_filter'] = [any(min(r.t_end, q['t_end']) > max(r.t_start, q['t_start'])
            for q in before_duration_filter[r.stream_id]) for r in g.itertuples()]
        g['duration_filter_overlap_removed'] = (g.overlapping_predictions.eq(0) & g.overlap_before_duration_filter)
        for df, dest in [(g, g_tables), (p, p_tables), (pairs, pair_tables)]:
            dest.append(df.assign(candidate=name, theta=theta))
gt_audit = table('gt_audit', pd.concat(g_tables, ignore_index=True))
table('prediction_audit', pd.concat(p_tables, ignore_index=True))
table('matched_boundaries', pd.concat(pair_tables, ignore_index=True))
chute = gt_audit.loc[gt_audit.fall_type.eq('Chute04')].copy()
table('chute04_errors', chute)
display(chute.loc[chute.theta.eq(.3), ['candidate', 'gt_id', 'status', 'reason', 'p_max', 'best_tiou', 'duration_filter_overlap_removed']])
print('Đối chiếu artifacts: PASS. Bỏ lọc duration chỉ để chẩn đoán, không chọn decoder mới.')

# %% inventory
inventory = events.loc[events.fall_type.eq('Chute04')].copy()
table('chute04_inventory', inventory)
table('chute04_counts', inventory.groupby(['split', 'dataset', 'evaluable'], dropna=False).size().reset_index(name='events'), True)
table('chute04_status_matrix', chute.pivot(index=['gt_id', 'stream_id', 'dataset'], columns=['candidate', 'theta'], values='status').reset_index())

def bounds(start, end, n):
    return max(0, min(n, math.ceil(start * RATE_HZ - 1e-7))), max(0, min(n, math.ceil(end * RATE_HZ - 1e-7)))

def context_counts(sid, a, b, own_id):
    n = frames[sid]
    left, right = bounds(a, b, n)
    time = np.arange(left, right) / RATE_HZ
    other = np.zeros(len(time), bool)
    ignored = np.zeros(len(time), bool)
    for g in ground:
        if g['stream_id'] != sid:
            continue
        pad = evaluator.IGNORE_MARGIN_S if g['ignore'] else 0.
        mask = (time >= g['t_start'] - pad - 1e-8) & (time < g['t_end'] + pad - 1e-8)
        if g['ignore']:
            ignored |= mask
        elif g['gt_id'] != own_id:
            other |= mask
    return int(other.sum()), int(ignored.sum())

windows = []
for row in events.itertuples():
    n = frames[row.stream_id]
    lo, hi = bounds(row.t_start - CFG['context_s'], row.t_end + CFG['context_s'], n)
    other, ignored = context_counts(row.stream_id, lo / RATE_HZ, hi / RATE_HZ, row.gt_id)
    windows.append({'window_id': row.gt_id, 'gt_id': row.gt_id, 'stream_id': row.stream_id,
        'split': row.split, 'fall_type': row.fall_type, 'dataset': str(row.dataset), 'evaluable': bool(row.evaluable),
        'kind': 'event', 't_start': float(row.t_start), 't_end': float(row.t_end), 'lo': lo, 'hi': hi,
        'other_evaluable_context_frames': other, 'ignored_context_frames': ignored})

rng = np.random.default_rng(CFG['control_seed'])
used_controls = {s: [] for s in frames}
missing_controls = []
for row in events.loc[events.fall_type.eq('Chute04') & events.evaluable].itertuples():
    sid, n = row.stream_id, frames[row.stream_id]
    length = math.ceil(row.duration_s * RATE_HZ - 1e-7)
    margin = int(round(CFG['context_s'] * RATE_HZ))
    starts = np.arange(margin, max(margin, n - margin - length + 1), int(RATE_HZ))
    chosen = None
    for a in rng.permutation(starts):
        lo, hi = int(a - margin), int(a + length + margin)
        if any(min(hi, v) > max(lo, u) for u, v in used_controls[sid]):
            continue
        if any(g['stream_id'] == sid and min(hi / RATE_HZ, g['t_end'] + evaluator.IGNORE_MARGIN_S)
               > max(lo / RATE_HZ, g['t_start'] - evaluator.IGNORE_MARGIN_S) for g in ground):
            continue
        chosen = (int(a), lo, hi)
        break
    if chosen is None:
        missing_controls.append(row.gt_id)
        continue
    a, lo, hi = chosen
    used_controls[sid].append((lo, hi))
    windows.append({'window_id': 'control_' + row.gt_id, 'gt_id': row.gt_id, 'stream_id': sid,
        'split': row.split, 'fall_type': 'outside_fall', 'dataset': 'not_assigned', 'evaluable': False,
        'kind': 'control', 't_start': a / RATE_HZ, 't_end': (a + length) / RATE_HZ,
        'lo': lo, 'hi': hi, 'other_evaluable_context_frames': 0, 'ignored_context_frames': 0})
window_table = table('windows', pd.DataFrame(windows))
save_json(OUT / 'control_selection.json', {'missing_controls': missing_controls,
    'method': 'same stream, matched duration, random grid, no overlap with any fall ±2s or another full control window; NOT confirmed ADL'})
segment_rows = []
for w in windows:
    selected = composition.loc[composition.stream_id.eq(w['stream_id']) &
        composition.t_start.lt(w['hi'] / RATE_HZ) & composition.t_end.gt(w['lo'] / RATE_HZ)]
    for r in selected.to_dict('records'):
        segment_rows.append({'window_id': w['window_id'], **r})
table('window_source_segments', pd.DataFrame(segment_rows))
print(f'{len(windows)} cửa sổ | {len(missing_controls)} ca không tìm được control đủ sạch nhãn')

# %% signals
def source_path(sid):
    return DATA / 'streams' / sid.split('_')[0] / f"stream_{sid.rsplit('_', 1)[1]}.h5"

def extract_stream(sid, selected, folder):
    path = source_path(sid)
    stat = path.stat()
    signature_data = {'config': CFG, 'preprocess': prep, 'rms': SCALES.tolist(), 'windows': selected,
        'source': str(path), 'source_size': stat.st_size, 'source_mtime_ns': stat.st_mtime_ns,
        'metadata_sha256': meta['source_sha256']}
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()
    dest = folder / sid / signature[:20]
    dest.mkdir(parents=True, exist_ok=True)
    done = dest / 'complete.json'
    if done.is_file():
        record = json.loads(done.read_text(encoding='utf-8'))
        assert record['signature'] == signature
        expected = {w['window_id'] + '.npz' for w in selected}
        assert set(record['sha256']) == expected
        for name, sha in record['sha256'].items():
            if digest(dest / name) != sha:
                raise ValueError(f'Cache hỏng: {dest / name}; đổi version CFG để tạo cache mới.')
        return dest, 'cached'
    buffers = {w['window_id']: {'raw': np.empty((w['hi'] - w['lo'], 3, 368), np.float32),
        'features': np.empty((w['hi'] - w['lo'], 3, 2, 368), np.float32), 'filled': 0} for w in selected}
    state = previous = None
    raw_hash = hashlib.sha256()
    n = frames[sid]
    with h5py.File(path, 'r') as h:
        assert h['cir'].shape == (3, n, 368)
        assert np.asarray(h['radar_serials']).reshape(-1).tolist() == RADARS
        for a in range(0, n, CFG['chunk_frames']):
            b = min(n, a + CFG['chunk_frames'])
            raw = np.asarray(h['cir'][:, a:b, :], dtype=np.float32)
            stamps = np.asarray(h['t'][a:b]).reshape(-1)
            np.testing.assert_allclose(stamps, np.arange(a, b) / RATE_HZ, rtol=0, atol=1e-6)
            block, state, previous = feature_chunk(raw, state, previous)
            raw_hash.update(raw.tobytes())
            for w in selected:
                left, right = max(a, w['lo']), min(b, w['hi'])
                if left < right:
                    dst, src = slice(left - w['lo'], right - w['lo']), slice(left - a, right - a)
                    buf = buffers[w['window_id']]
                    buf['raw'][dst] = raw[:, src, :].transpose(1, 0, 2)
                    buf['features'][dst] = block[src]
                    buf['filled'] += right - left
    saved_hashes = {}
    for w in selected:
        buf = buffers[w['window_id']]
        assert buf['filled'] == w['hi'] - w['lo']
        name = w['window_id'] + '.npz'
        partial = dest / (w['window_id'] + '.partial.npz')
        np.savez_compressed(partial, raw=buf['raw'], features=buf['features'],
                            time=np.arange(w['lo'], w['hi']) / RATE_HZ)
        partial.replace(dest / name)
        saved_hashes[name] = digest(dest / name)
    save_json(done, {'signature': signature, 'signature_data': signature_data, 'sha256': saved_hashes,
        'raw_float32_stream_sha256': raw_hash.hexdigest(),
        'resume_validation': 'source path/size/mtime + metadata/config signature + every cached payload SHA256; raw stream not reread on resume'})
    return dest, 'computed'

cache_paths, cache_records = {}, []
for i, sid in enumerate(sorted(window_table.stream_id.unique()), 1):
    selected = [w for w in windows if w['stream_id'] == sid]
    folder, status = extract_stream(sid, selected, ROOT_OUT / 'signal_cache')
    cache_paths.update({w['window_id']: folder / (w['window_id'] + '.npz') for w in selected})
    cache_records.append({'stream_id': sid, 'manifest': str(folder / 'complete.json'), 'sha256': digest(folder / 'complete.json')})
    print(f'[{i:02d}/{window_table.stream_id.nunique()}] {sid} | {len(selected)} windows | {status}')
table('cache_index', pd.DataFrame([{'window_id': k, 'path': str(v)} for k, v in cache_paths.items()]))
save_json(OUT / 'cache_manifests.json', cache_records)

def load_window(wid):
    with np.load(cache_paths[wid], allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}

# %% features
def core_mask(time, w):
    return (time >= w['t_start'] - 1e-8) & (time < w['t_end'] - 1e-8)

train_control_rms = []
train_viz = [[], []]
for w in windows:
    if w['split'] != 'train':
        continue
    z = load_window(w['window_id'])
    normalized = z['features'].astype(np.float64) / SCALES[None, :, :, None]
    if w['kind'] == 'control':
        train_control_rms.append(np.sqrt(np.mean(normalized[core_mask(z['time'], w), :, 1] ** 2, axis=-1)))
    if w['kind'] == 'event' and w['evaluable'] and w['fall_type'] == 'Chute04':
        for ci in range(2):
            train_viz[ci].append(np.abs(normalized[::10, :, ci, ::4]).ravel())
if not train_control_rms or any(not x for x in train_viz):
    raise ValueError('Không đủ train control/Chute04 để xác định ngưỡng mô tả.')
activity_threshold = np.percentile(np.concatenate(train_control_rms), CFG['train_activity_percentile'], axis=0)
color_limits = [max(float(np.percentile(np.concatenate(x), CFG['figure_percentile'])), 1e-8) for x in train_viz]
save_json(OUT / 'train_only_scales.json', {'activity_threshold': activity_threshold.tolist(), 'color_limits': color_limits,
    'note': 'Activity P95 from sampled train control cores, not all background; color sampled train Chute04, signed asinh heatmaps.'})

def longest_run(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return int(np.max(np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1), initial=0))

def describe_window(w, z):
    t, raw = z['time'], z['raw'].astype(np.float64)
    f = z['features'].astype(np.float64) / SCALES[None, :, :, None]
    energy = np.mean(f[:, :, 1] ** 2, axis=-1)
    rms = np.sqrt(energy)
    phases = {'pre': t < w['t_start'] - 1e-8, 'core': core_mask(t, w), 'post': t >= w['t_end'] - 1e-8}
    rows = []
    for phase, mask in phases.items():
        for ri, radar in enumerate(RADARS):
            r = {'window_id': w['window_id'], 'phase': phase, 'radar': radar, 'frames': int(mask.sum())}
            if mask.any():
                values = rms[mask, ri]
                spatial = np.mean(f[mask, ri, 1] ** 2, axis=0)
                total = spatial.sum()
                centroid = float(np.dot(spatial, np.arange(368)) / total) if total > 0 else np.nan
                width = float(np.sqrt(np.dot(spatial, (np.arange(368) - centroid) ** 2) / total)) if total > 0 else np.nan
                repeat_mask = mask & (t > 0)
                r.update(delta_rms=float(np.sqrt(energy[mask, ri].mean())),
                    ema_rms=float(np.sqrt(np.mean(f[mask, ri, 0] ** 2))),
                    peak_rms=float(values.max()), rise_peak_per_s=float(np.diff(values).max(initial=0) * RATE_HZ),
                    activity_fraction=float((values > activity_threshold[ri]).mean()),
                    longest_activity_s=longest_run(values > activity_threshold[ri]) / RATE_HZ,
                    range_centroid_bin=centroid, range_width_bin=width,
                    repeat_pair_fraction=float(np.all(z['features'][repeat_mask, ri, 1] == 0, axis=1).mean()) if repeat_mask.any() else np.nan,
                    peak_offset_from_gt_start_s=float(t[mask][np.argmax(values)] - w['t_start']))
            rows.append(r)
    core = phases['core']
    totals = energy[core].sum(axis=0)
    combined = {'window_id': w['window_id'], 'dominant_radar_share': float(totals.max() / totals.sum()) if totals.sum() else np.nan}
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        xa, xb = rms[core, a], rms[core, b]
        combined[f'corr_{RADARS[a]}_{RADARS[b]}'] = float(np.corrcoef(xa, xb)[0, 1]) if len(xa) > 1 and min(xa.std(), xb.std()) > 1e-12 else np.nan
    for ri, radar in enumerate(RADARS):
        if phases['pre'].any() and phases['post'].any():
            shift = np.mean(raw[phases['post'], ri], axis=0) - np.mean(raw[phases['pre'], ri], axis=0)
            combined[f'raw_pre_post_shift_{radar}'] = float(np.sqrt(np.mean(shift ** 2)) / SCALES[ri, 0])
    return rows, combined

feature_rows, cross_rows = [], []
for w in windows:
    rows, combined = describe_window(w, load_window(w['window_id']))
    feature_rows.extend(rows)
    cross_rows.append(combined)
features = table('features_by_phase_radar', pd.DataFrame(feature_rows).merge(window_table, on='window_id', validate='many_to_one'))
cross_features = table('features_cross_radar', pd.DataFrame(cross_rows).merge(window_table, on='window_id', validate='one_to_one'))
print('Đặc trưng mô tả đã lưu. Các pha dựa trên GT: chỉ dùng điều tra, chưa phải đầu vào hợp lệ khi test.')

# %% plots
focus = window_table.loc[window_table.kind.eq('event') & window_table.fall_type.eq('Chute04')]
plot_cases = focus.loc[focus.split.eq('val') & focus.evaluable].copy()
for dataset, group in focus.loc[focus.split.eq('train') & focus.evaluable].groupby('dataset'):
    distance = ((group.t_end - group.t_start) - (group.t_end - group.t_start).median()).abs()
    plot_cases = pd.concat([plot_cases, group.loc[[distance.idxmin()]]])
table('figure_selection', plot_cases.assign(selection='all val evaluable; one median-duration train event per dataset'))
FIG_DIR = OUT / 'figures'
FIG_DIR.mkdir(exist_ok=True)

def plot_case(w, show=False):
    z = load_window(w['window_id'])
    t = z['time']
    f = z['features'].astype(float) / SCALES[None, :, :, None]
    fig, axes = plt.subplots(5, 3, figsize=(18, 17), sharex=True, constrained_layout=True)
    local = [g for g in ground if g['stream_id'] == w['stream_id']]
    for ri, radar in enumerate(RADARS):
        axes[0, ri].plot(t, np.mean(z['raw'][:, ri], axis=-1), color='#172554')
        axes[0, ri].set_title(f'Radar {radar} | mean CIR over bins')
        for ci in range(2):
            limit = np.arcsinh(color_limits[ci])
            im = axes[1 + ci, ri].imshow(np.arcsinh(f[:, ri, ci]).T, origin='lower', aspect='auto',
                extent=(t[0], t[-1] + 1 / RATE_HZ, -.5, 367.5), cmap='RdBu_r', vmin=-limit, vmax=limit)
            axes[1 + ci, ri].set_ylabel(['EMA residual | range bin', 'Frame difference | range bin'][ci])
            fig.colorbar(im, ax=axes[1 + ci, ri], shrink=.65, label='asinh(feature / train RMS)')
        for ci, color in [(0, '#2563eb'), (1, '#ea580c')]:
            axes[3, ri].plot(t, np.sqrt(np.mean(f[:, ri, ci] ** 2, axis=-1)), color=color, label=['EMA RMS', 'Delta RMS'][ci])
        axes[3, ri].axhline(activity_threshold[ri], color='#6b7280', ls=':', label='train-control delta P95')
        axes[3, ri].legend(fontsize=8)
        if w['split'] == 'val':
            for name, c in candidates.items():
                if name == 'baseline_original':
                    continue
                axes[4, ri].plot(t, c['p'][w['stream_id']][w['lo']:w['hi']], label=name)
            axes[4, ri].legend(fontsize=8)
        else:
            axes[4, ri].text(.5, .5, 'Train: no prediction loaded', ha='center', transform=axes[4, ri].transAxes)
        axes[4, ri].set(ylim=(-.03, 1.03), ylabel='Fall probability', xlabel='Stream time (s)')
        for ax in axes[:, ri]:
            for g in local:
                pad = evaluator.IGNORE_MARGIN_S if g['ignore'] else 0
                left, right = max(t[0], g['t_start'] - pad), min(t[-1] + 1/RATE_HZ, g['t_end'] + pad)
                if left < right:
                    ax.axvspan(left, right, color='gray' if g['ignore'] else 'crimson', alpha=.13)
            ax.axvline(w['t_start'], color='#be123c', ls='--', lw=.8)
            ax.axvline(w['t_end'], color='#be123c', ls='--', lw=.8)
            ax.set_xlim(t[0], t[-1] + 1/RATE_HZ)
    rms_ylim = max(ax.get_ylim()[1] for ax in axes[3])
    for ax in axes[3]:
        ax.set_ylim(0, rms_ylim)
    status = chute.loc[chute.gt_id.eq(w['gt_id']) & chute.theta.eq(.3), ['candidate', 'status']]
    subtitle = ' | '.join(f'{r.candidate}: {r.status}' for r in status.itertuples())
    fig.suptitle(f"{w['window_id']} | {w['stream_id']} | {w['dataset']}\n{subtitle}", fontsize=13)
    fig.savefig(FIG_DIR / (w['window_id'] + '.png'), dpi=150)
    if show:
        plt.show()
    plt.close(fig)

for i, w in enumerate(plot_cases.to_dict('records')):
    plot_case(w, show=i < DISPLAY_CASES)
print(f'{len(plot_cases)} hình lớn đã lưu; hiển thị {min(DISPLAY_CASES, len(plot_cases))}. Dùng plot_case(w, True) để mở ca khác.')

# %% comparisons
status = gt_audit.loc[gt_audit.candidate.eq('ensemble_35') & gt_audit.theta.eq(.3), ['gt_id', 'status', 'reason', 'p_max', 'best_tiou']]
analysis = features.loc[features.phase.eq('core')].merge(status, on='gt_id', how='left', validate='many_to_one')
analysis['group'] = np.select([
    analysis.kind.eq('control'), ~analysis.evaluable,
    analysis.split.eq('train') & analysis.fall_type.eq('Chute04'),
    analysis.split.eq('val') & analysis.fall_type.eq('Chute04') & analysis.status.eq('TP'),
    analysis.split.eq('val') & analysis.fall_type.eq('Chute04') & analysis.status.eq('FN')],
    ['outside_fall_control', 'ignored_event', 'train_Chute04', 'val_Chute04_TP', 'val_Chute04_FN'],
    default='other_fall')
feature_names = ['delta_rms', 'ema_rms', 'activity_fraction', 'longest_activity_s',
                 'range_centroid_bin', 'range_width_bin', 'repeat_pair_fraction']
table('feature_case_groups', analysis)
summary = analysis.groupby(['split', 'dataset', 'group', 'radar'], dropna=False)[feature_names].agg(['count', 'median', 'min', 'max'])
summary.columns = ['_'.join(c) for c in summary.columns]
table('feature_summary_stratified', summary.reset_index())
fig, axes = plt.subplots(len(feature_names), 3, figsize=(18, 22), constrained_layout=True)
groups = ['train_Chute04', 'val_Chute04_TP', 'val_Chute04_FN', 'outside_fall_control', 'other_fall']
colors = ['#2563eb', '#059669', '#dc2626', '#64748b', '#9333ea']
for j, radar in enumerate(RADARS):
    for i, name in enumerate(feature_names):
        ax = axes[i, j]
        for x, (group, color) in enumerate(zip(groups, colors)):
            pool = analysis.loc[analysis.radar.eq(radar) & analysis.group.eq(group)]
            if group in ['outside_fall_control', 'other_fall']:
                pool = pool.loc[pool.split.eq('val') & (pool.kind.eq('control') | pool.evaluable)]
            values = pool[name].dropna().to_numpy()
            ax.scatter(x + np.linspace(-.16, .16, len(values)), values, s=20, alpha=.7, color=color)
            if len(values):
                ax.plot([x-.2, x+.2], [np.median(values)]*2, color='black', lw=2)
            ax.text(x, 1.01, f'n={len(values)}', ha='center', transform=ax.get_xaxis_transform(), fontsize=8)
        ax.set_xticks(range(5), ['Train C04', 'Val TP', 'Val FN', 'Val control', 'Val other'], rotation=30)
        ax.set_ylabel(name)
        if i == 0:
            ax.set_title(f'Radar {radar}')
fig.savefig(OUT / 'feature_distributions.png', dpi=150)
plt.show()
plt.close(fig)

pair_event = analysis.loc[analysis.kind.eq('event') & analysis.evaluable & analysis.fall_type.eq('Chute04')]
pair_control = analysis.loc[analysis.kind.eq('control')]
paired = pair_event.merge(pair_control[['gt_id', 'radar', *feature_names]], on=['gt_id', 'radar'], suffixes=('_event', '_control'), validate='one_to_one')
for name in feature_names:
    paired[name + '_difference'] = paired[name + '_event'] - paired[name + '_control']
table('event_minus_same_stream_control', paired)
table('chute04_val_priority', chute.loc[chute.candidate.eq('ensemble_35') & chute.theta.eq(.3)].sort_values(['status', 'p_max']), True)

questions = pd.DataFrame([
    ['H1', 'Khác biệt train–val trong Chute04', 'Phân bố đặc trưng theo dataset; hình train đối chiếu', 'Chưa kết luận; phải tách vị trí và thời lượng'],
    ['H2', 'Xác suất không vượt high, dù tín hiệu có biến đổi', 'p_max, RMS, phân bố range và cross-radar', 'Năng lượng không tự chứng minh tín hiệu té đủ rõ'],
    ['H3', 'Decoder loại đoạn ngắn hoặc ghép biên không phù hợp', 'overlap_before_duration_filter, matched_boundaries, probability plots', 'Phép bỏ lọc duration không phải decoder được chọn'],
    ['H4', 'Thông tin nằm ở thay đổi trước–sau', 'raw_pre_post_shift, feature phases; kiểm tra context contamination', 'Pha dùng GT; cần chuyển sang cửa sổ trượt trước khi dùng làm input'],
    ['H5', 'Frame lặp/điểm ghép liên quan lỗi', 'repeat_pair_fraction, window_source_segments, raw signals', 'Tương quan không chứng minh mất gói hay nguyên nhân'],
    ['H6', 'Đặc trưng chỉ nhận biết chuyển động', 'event-minus-control, các kiểu té khác và control nhiều năng lượng', 'Control là ngoài nhãn fall, chưa xác nhận ADL từ tín hiệu'],
], columns=['hypothesis', 'question', 'evidence_to_read', 'limit'])
table('hypothesis_checklist', questions, True)
save_json(OUT / 'analysis_manifest.json', {'config': CFG, 'sources_sha256': SOURCES,
    'candidates': {n: c['decoder'] for n, c in candidates.items()}, 'cache_manifests': cache_records,
    'outputs_sha256': {str(p.relative_to(OUT)): digest(p) for p in sorted(OUT.rglob('*')) if p.is_file()},
    'scope': 'exploratory development analysis; no model training; no validation threshold fitting; no causal claims',
    'missing': [] if 'D1' in candidates else ['D1 artifacts'],
    'train_predictions': 'not loaded; do not interpret train as TP/FN',
    'signal_resume': 'checks stat+metadata+cache checksum, not full raw rehash on every rerun'})
print('Hoàn tất phân tích:', OUT)
