import json
from datetime import datetime
from zoneinfo import ZoneInfo
from scipy.signal import lfilter

required = ['events', 'composition', 'STREAM_PATHS', 'RATE_HZ', 'DATA_ROOT']
if any(name not in globals() for name in required):
    raise RuntimeError('Hãy chạy Cell 2 mới trước Cell 3.')

WRITE_REPORTS = True
PRE_S, POST_S, EMA_TAU_S, WARMUP_S = 3.0, 4.0, 1.0, 3.0
CELL3_FIGURES, cases = [], []
train_events = events.loc[events['split'].eq('train')]

def middle_example(table):
    table = table.copy()
    table['_distance'] = (table['duration_s'] - table['duration_s'].median()).abs()
    return table.sort_values(['_distance', 'stream_id', 't_start']).iloc[0]

for dataset in ['Dataset 1', 'Dataset 2', 'Dataset 3']:
    pool = train_events.loc[train_events['dataset'].eq(dataset) & train_events['evaluable']]
    if not pool.empty:
        row = middle_example(pool)
        cases.append(dict(name=f'{dataset} | evaluable | {row.fall_type}',
                          stream_id=row.stream_id, sample_id=row.event_id,
                          start=max(0.0, row.t_start - PRE_S), end=row.t_end + POST_S,
                          anchor=row.t_start, gt_start=row.t_start, gt_end=row.t_end))

pool = train_events.loc[train_events['dataset'].eq('Dataset 3') & train_events['quality_low']]
if not pool.empty:
    row = middle_example(pool)
    cases.append(dict(name=f'Dataset 3 | low quality, ignored | {row.fall_type}',
                      stream_id=row.stream_id, sample_id=row.event_id,
                      start=max(0.0, row.t_start - PRE_S), end=row.t_end + POST_S,
                      anchor=row.t_start, gt_start=row.t_start, gt_end=row.t_end))

adl_pool = composition.loc[composition['split'].eq('train') & composition['kind'].eq('adl')
                           & composition['duration_s'].ge(10)].copy()
walking = adl_pool.loc[adl_pool['label'].astype(str).str.contains('march', case=False, na=False)]
if not walking.empty:
    adl_pool = walking
while not adl_pool.empty:
    row = middle_example(adl_pool)
    center = (row.t_start + row.t_end) / 2
    other_events = train_events.loc[train_events['stream_id'].eq(row.stream_id)]
    intersects = ((other_events['t_start'] - 2 < center + 4)
                  & (other_events['t_end'] + 2 > center - 4)).any()
    if not intersects:
        cases.append(dict(name=f'ADL | {row.label}', stream_id=row.stream_id,
                          sample_id=row.segment_id, start=center - 4, end=center + 4,
                          anchor=center, gt_start=None, gt_end=None))
        break
    adl_pool = adl_pool.drop(row.name)
if not cases:
    raise RuntimeError('Không chọn được ví dụ. Gửi output Cell 2 để kiểm tra.')

stats = []
for case in cases:
    with h5py.File(STREAM_PATHS[case['stream_id']], 'r') as handle:
        count = handle['cir'].shape[1]
        left = max(0, int(np.floor(case['start'] * RATE_HZ)))
        right = min(count, int(np.ceil(case['end'] * RATE_HZ)))
        warm_left = max(0, left - int(WARMUP_S * RATE_HZ))
        block = handle['cir'][:, warm_left:right, :]
        stamps = handle['t'][warm_left:right]
        serials = handle['radar_serials'][:].tolist()
    if block.shape[1] < 2 or not np.isfinite(block).all():
        raise ValueError(f"{case['sample_id']}: CIR rỗng hoặc có NaN/Inf trong đoạn mẫu.")
    if not np.allclose(stamps, np.arange(warm_left, right) / RATE_HZ, rtol=0, atol=1e-6):
        raise ValueError(f"{case['sample_id']}: timestamp đoạn mẫu không khớp 50 Hz.")
    alpha = np.exp(-1 / (RATE_HZ * EMA_TAU_S))
    background, _ = lfilter([1 - alpha], [1, -alpha], block, axis=1,
                            zi=alpha * block[:, :1, :].astype(np.float64))
    offset = left - warm_left
    case['raw'] = block[:, offset:, :]
    case['residual'] = (block - background)[:, offset:, :].astype(np.float32)
    case['time'] = stamps[offset:] - case['anchor']
    case['rms'] = np.sqrt(np.mean(case['residual'].astype(np.float64)**2, axis=2))
    case['serials'] = serials
    joins = composition.loc[composition['stream_id'].eq(case['stream_id']), 't_start'].to_numpy()
    case['joins'] = joins[(joins > stamps[offset]) & (joins < stamps[-1])] - case['anchor']
    fall_mask = (case['time'] >= 0) & (case['time'] < case['gt_end'] - case['gt_start']) if case['gt_start'] is not None else np.zeros(len(case['time']), dtype=bool)
    for radar, serial in enumerate(serials):
        stats.append(dict(sample_id=case['sample_id'], case=case['name'], radar=serial,
                          raw_abs_p99=float(np.percentile(np.abs(case['raw'][radar]), 99)),
                          window_rms_mean=float(case['rms'][radar].mean()),
                          window_rms_peak=float(case['rms'][radar].max()),
                          fall_rms_mean=float(case['rms'][radar, fall_mask].mean()) if fall_mask.any() else np.nan,
                          fall_rms_peak=float(case['rms'][radar, fall_mask].max()) if fall_mask.any() else np.nan))

def shared_limit(key):
    samples = np.concatenate([np.abs(case[key][:, ::3, ::2]).ravel() for case in cases])
    return max(float(np.percentile(samples, 99.5)), np.finfo(np.float32).tiny)

RAW_LIMIT, RESIDUAL_LIMIT = shared_limit('raw'), shared_limit('residual')
RMS_LIMIT = max(float(case['rms'].max()) for case in cases) * 1.05
RMS_LIMIT = max(RMS_LIMIT, np.finfo(np.float32).tiny)
case_selection = pd.DataFrame([{key: case[key] for key in
    ['name', 'stream_id', 'sample_id', 'start', 'end', 'anchor', 'gt_start', 'gt_end']}
    for case in cases])
signal_stats = pd.DataFrame(stats)
print('=== CÁC VÍ DỤ ĐƯỢC CHỌN (CHỈ TRAIN) ===')
display(case_selection)
print('=== BIÊN ĐỘ THEO RADAR (ĐƠN VỊ CIR GỐC, KHÔNG PHẢI SNR) ===')
with pd.option_context('display.max_rows', 30, 'display.max_columns', None, 'display.float_format', '{:.3e}'.format):
    display(signal_stats)

CELL3_SAVE_DIR = None
if WRITE_REPORTS:
    stamp = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%Y%m%d_%H%M%S_%f')
    CELL3_SAVE_DIR = DATA_ROOT.parent / 'eda_reports' / f'cell03_{stamp}'
    CELL3_SAVE_DIR.mkdir(parents=True, exist_ok=False)
    case_selection.to_csv(CELL3_SAVE_DIR / 'case_selection.csv', index=False)
    signal_stats.to_csv(CELL3_SAVE_DIR / 'signal_stats.csv', index=False)
    settings = dict(ema_tau_s=EMA_TAU_S, warmup_s=WARMUP_S, rate_hz=RATE_HZ,
                    raw_color_limit=RAW_LIMIT, residual_color_limit=RESIDUAL_LIMIT,
                    split='train', source_data_root=str(DATA_ROOT),
                    selection='Duration nearest group median, not signal strength')
    (CELL3_SAVE_DIR / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')

colors = ['#2678b2', '#d98a32', '#32945b']
for number, case in enumerate(cases, 1):
    fig = plt.figure(figsize=(14, 8), layout='constrained')
    grid = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 1.1])
    heat_axes = [[], []]
    plot_axes = []
    for radar in range(3):
        for column, (key, limit) in enumerate([('raw', RAW_LIMIT), ('residual', RESIDUAL_LIMIT)]):
            ax = fig.add_subplot(grid[radar, column])
            t = case['time']
            image = ax.imshow(case[key][radar].T, origin='lower', aspect='auto',
                              extent=[t[0], t[-1] + 1 / RATE_HZ, 0, 368],
                              cmap='RdBu_r', vmin=-limit, vmax=limit, interpolation='nearest')
            ax.set_ylabel(f"Radar {case['serials'][radar]}\nRange bin")
            if radar == 0:
                ax.set_title('Raw CIR' if column == 0 else f'Causal EMA residual (tau={EMA_TAU_S:g}s)')
            if radar == 2:
                ax.set_xlabel('Time relative to fall onset / ADL center (s)')
            heat_axes[column].append(ax)
            plot_axes.append(ax)
            if radar == 2:
                fig.colorbar(image, ax=heat_axes[column], shrink=.85, label='CIR amplitude')
    ax_energy = fig.add_subplot(grid[3, :])
    for radar, color in enumerate(colors):
        ax_energy.plot(case['time'], case['rms'][radar], color=color,
                       label=str(case['serials'][radar]), linewidth=1)
    ax_energy.set(xlabel='Time relative to fall onset / ADL center (s)',
                  ylabel='Residual RMS', ylim=(0, RMS_LIMIT))
    ax_energy.legend(loc='upper right', ncols=3)
    plot_axes.append(ax_energy)
    for ax in plot_axes:
        if case['gt_start'] is not None:
            length = case['gt_end'] - case['gt_start']
            ax.axvline(0, color='black', linestyle='--', linewidth=1)
            ax.axvline(length, color='black', linestyle='--', linewidth=1)
            ax.axvspan(0, length, color='gold', alpha=.12)
        for join in case['joins']:
            ax.axvline(join, color='#777777', linestyle=':', linewidth=.8)
    fig.suptitle(f"{number}. {case['name']} | {case['sample_id']}", fontsize=13)
    CELL3_FIGURES.append(fig)
    if CELL3_SAVE_DIR is not None:
        fig.savefig(CELL3_SAVE_DIR / f"{number:02d}_{case['sample_id']}.png", dpi=140)
    plt.show()
