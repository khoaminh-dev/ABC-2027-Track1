# %% contract
from scipy.stats import rankdata
from itertools import combinations

HX_REQUIRED = ['DEEP_DIR', 'deep_all', 'deep_gt', 'deep_fp_df', 'deep_pair_df', 'deep_main',
    'deep_load_trace', 'deep_activity', 'deep_labels', 'deep_plot', 'deep_junctions',
    'deep_span', 'deep_longest', 'deep_corr', 'deep_lag', 'candidates', 'single_probs',
    'STUDY', 'DATA', 'OUT', 'cache_paths', 'load_window', 'feature_chunk', 'EMA_ALPHA']
hx_missing = [k for k in HX_REQUIRED if k not in globals()]
if hx_missing:
    raise RuntimeError(f'Chạy phần 1–13 trong runtime này trước: {hx_missing}')
HX_CONFIG = {'version': 'hypothesis_v1', 'reference': 'ensemble_35', 'theta': .3,
    'context_scales_s': [1., 2., 4.], 'range_support_percentiles': [50, 95],
    'near_junction_s': 2., 'ema_reset_audit': True, 'display_cases': 2,
    'probe_features': ['max_core_rms', 'active_any_fraction', 'active_two_fraction',
        'radar_dominance', 'mean_band_entropy', 'mean_supported_centroid_step',
        'mean_repeat_fraction', 'mean_pre1_logratio', 'mean_pre2_logratio',
        'mean_pre4_logratio', 'mean_post1_logratio', 'mean_post2_logratio',
        'mean_post4_logratio', 'max_raw_band_shift4', 'max_pair_corr']}
HX_DIR = DEEP_DIR / ('hypotheses_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
HX_DIR.mkdir(parents=True, exist_ok=False)
hx_sources = {}

def hx_track(path):
    path = Path(path)
    hx_sources[str(path)] = digest(path)
    return path

def hx_table(name, df, show=False):
    df.to_csv(HX_DIR / (name + '.csv'), index=False)
    if show:
        with pd.option_context('display.max_rows', 160, 'display.max_columns', 20, 'display.width', 200):
            display(df)
    return df

hx_parent = json.loads(hx_track(DEEP_DIR / 'manifest.json').read_text(encoding='utf-8'))
for name in ['window_features.csv', 'all_type_gt_context_probability.csv', 'control_pairs.csv',
             'false_positive_links.csv', 'nearest_train_examples.csv']:
    if digest(hx_track(DEEP_DIR / name)) != hx_parent['outputs_sha256'][name]:
        raise ValueError(f'Artifact phân tích đã đổi: {name}')
for sid, path in deep_trace_paths.items():
    done = json.loads(hx_track(path.parent / 'complete.json').read_text(encoding='utf-8'))
    if digest(path) != done['sha256']:
        raise ValueError(f'Trace cache không khớp: {sid}')
for path, expected in SOURCES.items():
    if digest(hx_track(path)) != expected:
        raise ValueError(f'Nguồn gốc khác lần audit: {path}')
hx_registry = pd.DataFrame([
    ['H01', 'Mô hình không phản ứng hay phản ứng ngoài GT?', 'phase_vs_detection.csv', 'Có peak không đồng nghĩa nhận đúng té'],
    ['H02', 'Xác suất bị ngắt quãng; bước decoder nào loại đoạn?', 'decoder_stages.csv', 'Counterfactual decoder chỉ chẩn đoán, không chọn cấu hình'],
    ['H03', 'Thành viên ensemble phản ứng lệch thời điểm?', 'member_alignment.csv', 'Không dịch xác suất để tăng điểm'],
    ['H04', 'Bước nhảy junction và phần dư EMA tồn tại trong GT?', 'ema_reset_sensitivity.csv', 'Reset theo metadata là phép giả định, không phải pipeline test'],
    ['H05', 'Tâm range dao động vì năng lượng thấp/frame lặp?', 'range_support.csv', 'Ngưỡng từ train là mô tả, không phải SNR'],
    ['H06', 'Quan hệ trước–sau/ba radar có giúp phân biệt?', 'feature_auc_diagnostic.csv', 'AUC một đặc trưng không phải event F1'],
    ['H07', 'Đặc trưng còn phân biệt với đối chứng khó?', 'paired_specificity.csv', 'Control chọn theo GT chỉ phục vụ điều tra'],
    ['H08', 'Khác biệt vị trí/thời lượng/train–val?', 'support_and_duration.csv', 'Khác biệt không chứng minh lỗi nhãn'],
    ['H09', 'FP là background, sai biên hay cạnh tranh matching?', 'fp_context_review.csv', 'FP không mặc định là ADL'],
    ['H10', 'Tác dụng còn tồn tại xa junction, khi đổi stream?', 'feature_auc_sensitivity.csv', 'Không phải cross-validation độc lập'],
    ['H11', 'Cửa sổ/pha bị nhiễm event khác hoặc ignored?', 'context_contamination.csv', 'Không gọi pre/post là nền sạch nếu chưa kiểm tra'],
    ['H12', 'Feature hoạt động mà không biết GT ở test?', 'fixed_grid_features.csv', 'Cửa sổ offline dùng tương lai; chưa kiểm chứng detector'],
], columns=['id', 'question', 'evidence_file', 'limit'])
hx_table('hypotheses', hx_registry, True)
save_json(HX_DIR / 'settings.json', HX_CONFIG)
hx_context = deep_all.loc[deep_all.kind.eq('event'), ['window_id', 'gt_id', 'stream_id', 'split', 'fall_type', 'dataset',
    'evaluable', 'context_complete', 'context_positive_fraction', 'context_ignored_fraction', 'near_junction']]
hx_table('context_contamination', hx_context)
print('Kiểm tra nguồn/cache: PASS | không train, không chỉnh nhãn, không chọn decoder mới')

# %% probabilities
def hx_runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))

def hx_best_iou(pred, start, end):
    return max((evaluator.temporal_iou(start, end, p['t_start'], p['t_end']) for p in pred), default=0.)

hx_stage_rows, hx_fragment_rows = [], []
hx_event_windows = deep_all.loc[deep_all.kind.eq('event') & deep_all.split.eq('val') & deep_all.evaluable]
for name, c in candidates.items():
    configs = {'final': c['decoder'],
        'before_duration': {**c['decoder'], 'min_duration_s': 0.},
        'before_merge': {**c['decoder'], 'merge_gap_s': 0., 'min_duration_s': 0.},
        'low_only': {**c['decoder'], 'high_threshold': c['decoder']['low_threshold'], 'merge_gap_s': 0., 'min_duration_s': 0.}}
    stages = {stage: {sid: ma_decode(p, sid, RATE_HZ, dec) for sid, p in c['p'].items()} for stage, dec in configs.items()}
    for w in hx_event_windows.itertuples():
        p = c['p'][w.stream_id]
        core, context = p[w.a:w.b], p[w.lo:w.hi]
        low, high = c['decoder']['low_threshold'], c['decoder']['high_threshold']
        low_runs, high_runs = hx_runs(core >= low), hx_runs(core >= high)
        internal_gaps = [(low_runs[i+1][0] - low_runs[i][1]) / RATE_HZ for i in range(len(low_runs)-1)]
        hx_fragment_rows.append({'candidate': name, 'gt_id': w.gt_id, 'fall_type': w.fall_type,
            'stream_id': w.stream_id, 'low_runs_inside_gt': len(low_runs), 'high_runs_inside_gt': len(high_runs),
            'longest_low_s': max((b-a for a,b in low_runs), default=0) / RATE_HZ,
            'longest_high_s': max((b-a for a,b in high_runs), default=0) / RATE_HZ,
            'low_coverage': float((core >= low).mean()), 'high_coverage': float((core >= high).mean()),
            'max_internal_low_gap_s': max(internal_gaps, default=0.),
            'core_total_variation_per_s': float(np.abs(np.diff(core.astype(float))).sum() / ((w.b-w.a)/RATE_HZ)),
            'context_p_max': float(context.max()), 'core_p_max': float(core.max())})
        scores = {stage: hx_best_iou(pred[w.stream_id], w.t_start, w.t_end) for stage, pred in stages.items()}
        status_row = gt_audit.loc[gt_audit.candidate.eq(name) & gt_audit.theta.eq(.3) & gt_audit.gt_id.eq(w.gt_id)].iloc[0]
        hx_stage_rows.append({'candidate': name, 'gt_id': w.gt_id, 'fall_type': w.fall_type,
            'status_official': status_row.status, 'reason_official': status_row.reason,
            **{stage + '_best_iou': score for stage, score in scores.items()},
            'duration_removed_overlap': scores['final'] == 0 and scores['before_duration'] > 0,
            'merge_changed_best_iou': not np.isclose(scores['before_merge'], scores['before_duration']),
            'high_gate_removed_all_overlap': scores['before_merge'] == 0 and scores['low_only'] > 0})
hx_stages = hx_table('decoder_stages', pd.DataFrame(hx_stage_rows))
hx_fragments = hx_table('probability_fragmentation', pd.DataFrame(hx_fragment_rows))
hx_phase = deep_gt[['candidate', 'theta', 'gt_id', 'fall_type', 'status', 'reason', 'window_peak_phase',
    'whole_window_below_high', 'core_p_max', 'pre_p_max', 'post_p_max', 'window_peak_offset_s']].copy()
hx_table('phase_vs_detection', hx_phase)
hx_table('decoder_stage_summary', hx_stages.loc[hx_stages.status_official.eq('FN')].groupby(['candidate','fall_type']).agg(
    fn=('gt_id','size'), duration_removed_overlap=('duration_removed_overlap','sum'),
    high_gate_removed_overlap=('high_gate_removed_all_overlap','sum'), merge_changed_iou=('merge_changed_best_iou','sum')).reset_index(), True)

hx_member_rows, hx_pair_rows = [], []
for ensemble in ['ensemble_05', 'ensemble_35']:
    saved = json.loads(hx_track(STUDY / 'decoder_ensemble_search' / ensemble / 'best.json').read_text(encoding='utf-8'))
    members, weights = saved['members'], np.asarray(saved['weights'], float)
    for sid in durations:
        reconstructed = sum(w * single_probs[m][sid].astype(float) for m,w in zip(members, weights)).astype(np.float32)
        np.testing.assert_array_equal(reconstructed, candidates[ensemble]['p'][sid])
    for w in hx_event_windows.itertuples():
        core = np.stack([single_probs[m][w.stream_id][w.a:w.b] for m in members]).astype(float)
        peaks = np.argmax(core, axis=1) / RATE_HZ
        maxima = core.max(axis=1)
        mean_p = candidates[ensemble]['p'][w.stream_id][w.a:w.b]
        hx_member_rows.append({'ensemble': ensemble, 'gt_id': w.gt_id, 'fall_type': w.fall_type,
            'weighted_member_max': float(weights @ maxima), 'ensemble_max': float(mean_p.max()),
            'peak_misalignment_gap': float(weights @ maxima - mean_p.max()),
            'member_peak_spread_s': float(np.ptp(peaks)), 'member_peak_min_probability': float(maxima.min()),
            'mean_member_std': float(core.std(axis=0).mean()),
            'members_above_ensemble_high': int((maxima >= candidates[ensemble]['decoder']['high_threshold']).sum()),
            'n_members': len(members)})
        for i,j in combinations(range(len(members)), 2):
            lag,corr = deep_lag(core[i], core[j])
            hx_pair_rows.append({'ensemble': ensemble, 'gt_id': w.gt_id, 'member_a': members[i], 'member_b': members[j],
                'corr_zero_lag': deep_corr(core[i], core[j]), 'best_lag_s': lag, 'best_lag_corr': corr,
                'a_max': maxima[i], 'b_max': maxima[j]})
hx_alignment = hx_table('member_alignment', pd.DataFrame(hx_member_rows))
hx_table('member_pair_lags', pd.DataFrame(hx_pair_rows))
hx_alignment_status = hx_alignment.merge(gt_audit.loc[gt_audit.theta.eq(.3), ['candidate','gt_id','status']],
    left_on=['ensemble','gt_id'], right_on=['candidate','gt_id'], validate='one_to_one')
hx_table('member_alignment_summary', hx_alignment_status.groupby(['ensemble','fall_type','status']).agg(
    events=('gt_id','size'), median_peak_spread_s=('member_peak_spread_s','median'),
    median_misalignment_gap=('peak_misalignment_gap','median'), median_member_std=('mean_member_std','median')).reset_index(), True)
print('Stage IoU là overlap từng GT, KHÔNG phải số TP từ matching một-một. Không sửa prediction hay decoder.')

# %% ema
hx_ema_rows, hx_support_rows = [], []
for i,w in enumerate(deep_all.loc[deep_all.kind.eq('event')].itertuples(), 1):
    z = load_window(w.window_id)
    time, raw, f = z['time'], z['raw'], z['features']
    core = (time >= w.t_start - 1e-8) & (time < w.t_end - 1e-8)
    if not core.any():
        raise ValueError(f'Empty core: {w.window_id}')
    incoming = composition.loc[composition.stream_id.eq(w.stream_id)].sort_values('t_start').t_start.to_numpy()[1:]
    # Only a preceding incoming boundary inside the saved raw context is eligible.
    eligible = incoming[(incoming <= w.t_start + 1e-8) & (incoming >= time[0] + 1/RATE_HZ - 1e-8)]
    reset_time = float(eligible[-1]) if len(eligible) else None
    for ri, radar in enumerate(RADARS):
        row = {'gt_id':w.gt_id,'split':w.split,'fall_type':w.fall_type,'dataset':w.dataset,
            'evaluable':w.evaluable,'radar':radar,'reset_eligible':reset_time is not None,
            'reset_time':reset_time,'gt_start_minus_reset_s':w.t_start-reset_time if reset_time is not None else np.nan,
            **{k:np.nan for k in ['original_ema_core_rms','hypothetical_reset_core_rms',
                'inherited_state_difference_rms','difference_to_original_rms','boundary_single_pair_delta_rms']}}
        if reset_time is not None:
            j = int(np.searchsorted(time, reset_time - 1e-8))
            residual = f[:,ri,0].astype(float)
            tail = np.zeros_like(residual)
            tail[j:] = (1-EMA_ALPHA)**np.arange(0,len(time)-j)[:,None] * residual[j]
            alternative = residual-tail
            scale = SCALES[ri,0]
            original_rms = float(np.sqrt(np.mean((residual[core]/scale)**2)))
            reset_rms = float(np.sqrt(np.mean((alternative[core]/scale)**2)))
            changed_rms = float(np.sqrt(np.mean((tail[core]/scale)**2)))
            row.update(original_ema_core_rms=original_rms, hypothetical_reset_core_rms=reset_rms,
                inherited_state_difference_rms=changed_rms,
                difference_to_original_rms=changed_rms/original_rms if original_rms>1e-12 else np.nan,
                boundary_single_pair_delta_rms=float(np.sqrt(np.mean(((raw[j,ri].astype(float)-raw[j-1,ri])/SCALES[ri,1])**2))))
        hx_ema_rows.append(row)
    if i % 50 == 0:
        print(f'EMA memory audit: {i}/{int(deep_all.kind.eq("event").sum())}', flush=True)
hx_ema = hx_table('ema_reset_sensitivity', pd.DataFrame(hx_ema_rows))
hx_status = gt_audit.loc[gt_audit.candidate.eq(HX_CONFIG['reference']) & gt_audit.theta.eq(.3), ['gt_id','status']]
hx_ema_val = hx_ema.loc[hx_ema.split.eq('val') & hx_ema.evaluable].merge(hx_status,on='gt_id',validate='many_to_one')
hx_table('ema_reset_summary', hx_ema_val.loc[hx_ema_val.reset_eligible].groupby(['fall_type','status','radar']).agg(
    events=('gt_id','size'), original_rms=('original_ema_core_rms','median'), reset_rms=('hypothetical_reset_core_rms','median'),
    state_difference_ratio=('difference_to_original_rms','median')).reset_index(), True)
print('Reset EMA là phép giả định dùng boundary metadata, không phải sửa tín hiệu thật; không inference lại. Tỷ lệ sai khác có thể >1, không phải phần trăm năng lượng do junction gây ra.')

# %% features
def hx_fit_floor():
    clean_values=[]
    for sid in sorted(frames):
        if sid.startswith('train_'):
            tr=deep_load_trace(sid)
            clean_values.append(tr['delta_rms'][~deep_labels(sid)[2]])
    if not clean_values or not sum(map(len,clean_values)):
        raise ValueError('Không có train sạch nhãn.')
    return np.maximum(np.percentile(np.concatenate(clean_values), 50, axis=0), 1e-12)

hx_floor=hx_fit_floor()
save_json(HX_DIR/'train_only_floor.json', {'median_clean_train_rms':hx_floor.tolist(),
    'purpose':'ratio stabilizer/support diagnostic, not physical noise floor; P95 reused from previous train fit'})

def hx_describe(w,tr):
    a,b,lo,hi=[int(w[k]) for k in ['a','b','lo','hi']]
    rms=tr['delta_rms'][a:b].astype(float)
    energy=rms**2
    core_rms=np.sqrt(energy.mean(axis=0))
    active=rms>deep_activity
    total=energy.sum(axis=0)
    row={'window_id':w['window_id'], 'max_core_rms':float(core_rms.max()),
        'active_any_fraction':float(active.any(axis=1).mean()),
        'active_two_fraction':float((active.sum(axis=1)>=2).mean()),
        'radar_dominance':float(total.max()/total.sum()) if total.sum() else np.nan}
    repeat=tr['repeat'][max(a,1):b]
    row['mean_repeat_fraction']=float(repeat.mean()) if len(repeat) else np.nan
    p=tr['delta_band_energy'][a:b].astype(float).mean(axis=0)
    sums=p.sum(axis=1,keepdims=True)
    proportions=np.divide(p,sums,out=np.zeros_like(p),where=sums>0)
    entropy=-np.sum(proportions*np.log(np.maximum(proportions,1e-12)),axis=1)/np.log(4)
    row['mean_band_entropy']=float(entropy[sums[:,0]>0].mean()) if (sums>0).any() else np.nan
    corr=[deep_corr(rms[:,i],rms[:,j]) for i,j in combinations(range(3),2)]
    row['max_pair_corr']=max([x for x in corr if np.isfinite(x)],default=np.nan)
    supported_steps=[]
    reliability=[]
    for ri,radar in enumerate(RADARS):
        centroid=tr['centroid'][a:b,ri]
        for percentile,threshold in [(50,hx_floor[ri]),(95,deep_activity[ri])]:
            supported=(rms[:,ri]>threshold)&np.isfinite(centroid)&(~tr['repeat'][a:b,ri])
            consecutive=supported[:-1]&supported[1:]
            steps=np.abs(np.diff(centroid.astype(float)))
            value=float(steps[consecutive].mean()) if consecutive.any() else np.nan
            if percentile==50 and np.isfinite(value):
                supported_steps.append(value)
            reliability.append({'window_id':w['window_id'],'radar':radar,'support_percentile':percentile,
                'supported_fraction':float(supported.mean()), 'supported_pairs':int(consecutive.sum()),
                'supported_step_abs_bin':value,
                'all_finite_step_abs_bin':float(steps[np.isfinite(steps)].mean()) if np.isfinite(steps).any() else np.nan})
    row['mean_supported_centroid_step']=float(np.mean(supported_steps)) if supported_steps else np.nan
    for seconds in HX_CONFIG['context_scales_s']:
        count=round(seconds*RATE_HZ)
        for side,left,right in [('pre',max(0,a-count),a),('post',b,min(frames[w['stream_id']],b+count))]:
            complete=right-left==count
            row[f'{side}{seconds:g}_complete']=complete
            if complete:
                ctx=np.sqrt(np.mean(tr['delta_rms'][left:right].astype(float)**2,axis=0))
                value=float(np.log((ctx+hx_floor)/(core_rms+hx_floor)).mean())
            else:
                value=np.nan
            row[f'mean_{side}{seconds:g}_logratio']=value
    count=round(4*RATE_HZ)
    if a>=count and b+count<=frames[w['stream_id']]:
        before=tr['raw_band_mean'][a-count:a].astype(float).mean(axis=0)
        after=tr['raw_band_mean'][b:b+count].astype(float).mean(axis=0)
        row['max_raw_band_shift4']=float((np.sqrt(np.mean((after-before)**2,axis=1))/SCALES[:,0]).max())
    else:
        row['max_raw_band_shift4']=np.nan
    return row,reliability

hx_feature_rows,hx_reliability_rows=[],[]
for i,sid in enumerate(sorted(frames),1):
    tr=deep_load_trace(sid)
    for w in deep_all.loc[deep_all.stream_id.eq(sid)].to_dict('records'):
        row,reliability=hx_describe(w,tr)
        hx_feature_rows.append(row)
        hx_reliability_rows.extend(reliability)
    print(f'[{i:02d}/{len(frames)}] {sid} | context / reliability / fixed grid',flush=True)
hx_values=pd.DataFrame(hx_feature_rows)
hx_meta_cols=['window_id','gt_id','stream_id','split','kind','fall_type','dataset','evaluable','t_start','t_end',
    'context_complete','core_positive_fraction','core_ignored_fraction','context_positive_fraction',
    'context_ignored_fraction','clean_full_window','near_junction']
hx_features=hx_table('features_all_windows',deep_all[hx_meta_cols].merge(hx_values,on='window_id',validate='one_to_one'))
hx_reliability=hx_table('range_support',pd.DataFrame(hx_reliability_rows))
hx_rel_events=hx_reliability.merge(hx_features.loc[hx_features.kind.eq('event'),['window_id','gt_id','split','fall_type','evaluable']],on='window_id',validate='many_to_one')
hx_rel_events=hx_rel_events.merge(hx_status,on='gt_id',how='left',validate='many_to_one')
hx_table('range_support_summary',hx_rel_events.loc[hx_rel_events.split.eq('val')&hx_rel_events.evaluable].groupby(
    ['fall_type','status','radar','support_percentile']).agg(events=('window_id','size'),
    median_supported_fraction=('supported_fraction','median'),median_valid_pairs=('supported_pairs','median'),
    raw_step=('all_finite_step_abs_bin','median'),supported_step=('supported_step_abs_bin','median')).reset_index())
hx_grid=hx_features.loc[hx_features.kind.eq('grid')].copy()
hx_grid['diagnostic_label']=np.select([hx_grid.core_positive_fraction.gt(0)&hx_grid.core_ignored_fraction.eq(0),
    hx_grid.clean_full_window],[1,0],default=-1)
hx_table('fixed_grid_features',hx_grid)
print('Đặc trưng grid không đọc GT; GT chỉ dùng chọn nhóm đánh giá sau tính feature. Nhãn 1=core chồng evaluable và không chồng ignore; 0=toàn cửa sổ sạch nhãn; -1=không đánh giá.')

# %% specificity
def hx_auc(y,score):
    y=np.asarray(y); score=np.asarray(score,float)
    valid=np.isfinite(score)&np.isin(y,[0,1])
    y,score=y[valid],score[valid]
    n1,n0=int((y==1).sum()),int((y==0).sum())
    if not n1 or not n0:
        return np.nan,n1,n0
    auc=(rankdata(score,method='average')[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
    return float(auc),n1,n0

hx_probe_rows,hx_sensitivity_rows=[],[]
hx_directions={}
for key in HX_CONFIG['probe_features']:
    train=hx_grid.loc[hx_grid.split.eq('train')&hx_grid.context_complete&hx_grid.diagnostic_label.ge(0)]
    train_auc,n1,n0=hx_auc(train.diagnostic_label,train[key])
    direction=-1 if np.isfinite(train_auc) and train_auc<.5 else 1
    hx_directions[key]=direction
    for split in ['train','val']:
        pool=hx_grid.loc[hx_grid.split.eq(split)&hx_grid.context_complete&hx_grid.diagnostic_label.ge(0)]
        auc,p_count,n_count=hx_auc(pool.diagnostic_label,direction*pool[key])
        hx_probe_rows.append({'feature':key,'direction_from_train':direction,'split':split,'auc':auc,
            'positive_windows':p_count,'negative_windows':n_count,'missing_fraction':float(pool[key].isna().mean()) if len(pool) else np.nan,
            'train_direction_identifiable':bool(np.isfinite(train_auc) and not np.isclose(train_auc,.5))})
    val=hx_grid.loc[hx_grid.split.eq('val')&hx_grid.context_complete&hx_grid.diagnostic_label.ge(0)]
    subsets=[('far_junction',val.loc[~val.near_junction]),('near_junction',val.loc[val.near_junction])]
    subsets += [('without_'+sid,val.loc[val.stream_id.ne(sid)]) for sid in sorted(val.stream_id.unique())]
    for label,pool in subsets:
        auc,np_,nn_=hx_auc(pool.diagnostic_label,direction*pool[key])
        hx_sensitivity_rows.append({'feature':key,'subset':label,'auc':auc,'positive_windows':np_,'negative_windows':nn_})
hx_auc_table=hx_table('feature_auc_diagnostic',pd.DataFrame(hx_probe_rows),True)
hx_table('feature_auc_sensitivity',pd.DataFrame(hx_sensitivity_rows))
save_json(HX_DIR/'train_only_feature_directions.json',hx_directions)

hx_index=hx_features.set_index('window_id')
hx_paired=[]
for pair in deep_pair_df.to_dict('records'):
    e= hx_index.loc[pair['gt_id']]
    c= hx_index.loc[pair['control_window_id']]
    for key in HX_CONFIG['probe_features']:
        hx_paired.append({'gt_id':pair['gt_id'],'control_window_id':pair['control_window_id'],
            'selection':pair['selection'],'split':e['split'],'fall_type':e['fall_type'],'dataset':e['dataset'],
            'feature':key,'event_value':e[key],'control_value':c[key],
            'oriented_difference':hx_directions[key]*(e[key]-c[key])})
hx_pair_features=hx_table('paired_specificity',pd.DataFrame(hx_paired))
hx_pair_summary=hx_pair_features.groupby(['split','fall_type','selection','feature']).agg(
    finite_pairs=('oriented_difference','count'),unique_events=('gt_id','nunique'),
    unique_controls=('control_window_id','nunique'),median_difference=('oriented_difference','median'),
    fraction_positive=('oriented_difference',lambda x: float((x.dropna()>0).mean()) if x.notna().any() else np.nan)).reset_index()
hx_table('paired_specificity_summary',hx_pair_summary)
hx_support=[]
for r in events.itertuples():
    train=events.loc[events.split.eq('train')&events.evaluable&events.fall_type.eq(r.fall_type)&events.dataset.eq(r.dataset)]
    values=train.duration_s.to_numpy()
    hx_support.append({'gt_id':r.gt_id,'split':r.split,'fall_type':r.fall_type,'dataset':r.dataset,'evaluable':r.evaluable,
        'duration_s':r.duration_s,'train_evaluable_support':len(values),
        'duration_percentile_in_train':float((values<=r.duration_s).mean()) if len(values) else np.nan,
        'outside_train_duration_range':bool(r.duration_s<values.min() or r.duration_s>values.max()) if len(values) else None})
hx_table('support_and_duration',pd.DataFrame(hx_support))
hx_fp_review=deep_fp_df.merge(hx_features,on='window_id',validate='many_to_one')
hx_fp_review['audit_group']=np.select([hx_fp_review.core_positive_fraction.gt(0),hx_fp_review.core_ignored_fraction.gt(0),
    hx_fp_review.clean_full_window],['overlaps_evaluable','overlaps_ignore','outside_fall_clean_context'],default='outside_fall_other_context')
hx_table('fp_context_review',hx_fp_review)
hx_table('fp_group_counts',hx_fp_review.groupby(['candidate','reason','audit_group']).size().reset_index(name='predictions'),True)
print('AUC là chẩn đoán một feature, không phải event F1. Không fit classifier/threshold; không chọn winner. Grid chồng lấn và val đã dùng nhiều lần, không suy diễn ý nghĩa thống kê hay test độc lập.')

# %% report
hx_reference=deep_gt.loc[deep_gt.candidate.eq(HX_CONFIG['reference'])&deep_gt.theta.eq(.3)].copy()
hx_priority=hx_reference[['gt_id','fall_type','dataset','status','reason','near_junction','core_p_max',
    'window_peak_phase','whole_window_below_high','context_positive_fraction','context_ignored_fraction']].merge(
    hx_stages.loc[hx_stages.candidate.eq(HX_CONFIG['reference'])].drop(columns=['candidate','fall_type']),on='gt_id',validate='one_to_one')
hx_priority=hx_priority.merge(hx_alignment.loc[hx_alignment.ensemble.eq(HX_CONFIG['reference'])].drop(columns=['ensemble','fall_type']),on='gt_id',validate='one_to_one')
hx_table('event_review_priority',hx_priority.sort_values(['status','fall_type','core_p_max']),True)
hx_table('junction_review_counts',hx_reference.assign(tp=hx_reference.status.eq('TP').astype(int)).groupby(
    ['fall_type','dataset','near_junction']).agg(events=('gt_id','size'),tp=('tp','sum')).reset_index(),True)

fig,axes=plt.subplots(1,2,figsize=(15,6),constrained_layout=True)
for status,color in [('TP','#059669'),('FN','#dc2626')]:
    g=hx_alignment_status.loc[hx_alignment_status.ensemble.eq(HX_CONFIG['reference'])&hx_alignment_status.status.eq(status)]
    axes[0].scatter(g.member_peak_spread_s,g.peak_misalignment_gap,label=f'{status} n={len(g)}',c=color,alpha=.7)
axes[0].set(xlabel='Member peak spread inside GT (s)',ylabel='Weighted member maxima − ensemble maximum',title='Alignment diagnostic, not causal')
axes[0].legend()
probe=hx_auc_table.pivot(index='feature',columns='split',values='auc').reindex(HX_CONFIG['probe_features'])
ys=np.arange(len(probe))
axes[1].scatter(probe['train'],ys,label='train',color='#2563eb')
axes[1].scatter(probe['val'],ys,label='development val',color='#ea580c')
axes[1].set_yticks(ys,probe.index)
axes[1].axvline(.5,color='gray',ls='--')
axes[1].set(xlim=(0,1),xlabel='Single-feature AUC, orientation fixed on train',title='No detector trained; overlapping fixed-grid windows')
axes[1].legend()
fig.savefig(HX_DIR/'diagnostic_overview.png',dpi=160)
plt.show(); plt.close(fig)

hx_selected=[]
for g in hx_reference.loc[hx_reference.status.eq('FN')].itertuples():
    hx_selected.append({'window_id':g.window_id,'selection':'every FN of fixed reference at .3'})
nearest=pd.read_csv(DEEP_DIR/'nearest_train_examples.csv',keep_default_na=False)
fn_ids={r['window_id'] for r in hx_selected}
if 'rank' in nearest:
    for r in nearest.loc[nearest.gt_id.isin(fn_ids)&pd.to_numeric(nearest['rank'],errors='coerce').eq(1)].itertuples():
        if r.neighbor:
            hx_selected.append({'window_id':r.neighbor,'selection':f'nearest train for {r.gt_id}; no train prediction'})
for kind,g in hx_reference.loc[hx_reference.status.eq('TP')].groupby('fall_type'):
    row=g.sort_values(['core_p_max','gt_id']).iloc[0]
    hx_selected.append({'window_id':row.window_id,'selection':f'lowest-pmax TP of {kind}'})
hx_selected += [{'window_id':wid,'selection':'every FP interval of reference at .3'} for wid in deep_fp_df.loc[
    deep_fp_df.candidate.eq(HX_CONFIG['reference']),'window_id'].unique()]
hx_table('case_selection',pd.DataFrame(hx_selected))
hx_old_fig=deep_fig
deep_fig=HX_DIR/'cases'; deep_fig.mkdir(exist_ok=True)
try:
    for i,wid in enumerate(dict.fromkeys(x['window_id'] for x in hx_selected)):
        deep_plot(wid,show=i<HX_CONFIG['display_cases'])
        if (i+1)%10==0:
            print(f'Case figures: {i+1}',flush=True)
finally:
    deep_fig=hx_old_fig
hx_fn=hx_reference.loc[hx_reference.status.eq('FN')]
hx_summary=(f'# All-fall hypothesis audit\n\nReference: {HX_CONFIG["reference"]}, tIoU .3.\n\n'
    f'- Evaluable validation events: {len(hx_reference)}; FN: {len(hx_fn)}.\n'
    f'- FN with no high crossing anywhere in context: {int(hx_fn.whole_window_below_high.sum())}.\n'
    '- No model trained, label edited, or new decoder selected.\n'
    '- EMA reset sensitivity uses source metadata and is NOT a deployable preprocessing recommendation.\n'
    '- Feature AUC describes selected fixed-grid labels, NOT event detection performance.\n'
    '- Member peak positions at very low probability are uninformative; read amplitudes together with lags.\n'
    '- Train neighbors are descriptive, not proof of similarity in full CIR or model feature space.\n'
    '- Read paired controls, stratified tables and contamination flags before proposing architecture changes.\n')
(HX_DIR/'READ_ME.md').write_text(hx_summary,encoding='utf-8')
save_json(HX_DIR/'manifest.json',{'config':HX_CONFIG,'parent':str(DEEP_DIR),'source_sha256':hx_sources,
    'outputs_sha256':{str(p.relative_to(HX_DIR)):digest(p) for p in sorted(HX_DIR.rglob('*')) if p.is_file()},
    'scope':'exploratory diagnostics, no causal attribution or predictive-improvement claim'})
hx_bundle=HX_DIR.with_suffix('.zip')
with zipfile.ZipFile(hx_bundle,'w',compression=zipfile.ZIP_DEFLATED) as archive:
    for folder,label in [(HX_DIR,'hypotheses'),(DEEP_DIR,'previous_context_analysis')]:
        for p in sorted(folder.rglob('*')):
            if p.is_file() and (folder==HX_DIR or (not p.is_relative_to(HX_DIR) and p.suffix!='.zip' and not any(x.startswith('hypotheses_') for x in p.relative_to(folder).parts))):
                archive.write(p,Path(label)/p.relative_to(folder))
print('Kết quả:',HX_DIR)
print('ZIP đầy đủ bảng + hình mới và vòng trước:',hx_bundle)
