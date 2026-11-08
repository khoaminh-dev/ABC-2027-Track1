pa_gt_rows, pa_pred_rows = [], []
for name in dict.fromkeys([PA_ANCHOR, 'context__D08', PA_SELECTED]):
    for theta in [.1, .3, .5, .7]:
        gr, pr = pa_match_rows(PA_PREDICTIONS[name], VAL_GT, VAL_DURATIONS, official_evaluator, theta)
        for row in gr:
            info = event_metadata[(row['stream_id'], round(row['t_start'], 7), round(row['t_end'], 7))]
            length = row['t_end']-row['t_start']
            row.update(info)
            row.update(candidate=name, duration_s=length,
                       duration_group='<1s' if length < 1 else '1-2s' if length < 2 else '2-3s' if length < 3 else '>=3s',
                       near_join=pa_in_intervals((row['t_start']+row['t_end'])/2, JOIN_ZONES[row['stream_id']]))
            row['start_error_s'] = row['pred_start']-row['t_start']
            row['end_error_s'] = row['pred_end']-row['t_end']
            row['duration_ratio'] = (row['pred_end']-row['pred_start'])/length
            row['start_error_relative'] = row['start_error_s']/length
            row['end_error_relative'] = row['end_error_s']/length
            row['center_shift_relative'] = (row['start_error_relative']+row['end_error_relative'])/2
            row['duration_error_relative'] = row['duration_ratio']-1
            # GT-window descriptors are diagnostics ONLY, never proposal features.
            ia, ib = audit_bounds(row['t_start'], row['t_end'], frames[row['stream_id']])
            for family in ['old', 'context', 'blend']:
                values = PROBABILITIES[family][row['stream_id']][ia:ib]
                row[family+'_pmax_inside_gt_AUDIT_ONLY'] = float(values.max()) if len(values) else np.nan
                row[family+'_fraction_ge035_inside_gt_AUDIT_ONLY'] = float((values >= .35).mean()) if len(values) else np.nan
            pa_gt_rows.append(row)
        pa_pred_rows.extend(dict(row, candidate=name,
            near_join=pa_in_intervals((row['t_start']+row['t_end'])/2, JOIN_ZONES[row['stream_id']])) for row in pr)
PA_GT = pd.DataFrame(pa_gt_rows)
PA_PRED = pd.DataFrame(pa_pred_rows, columns=['stream_id', 't_start', 't_end', 'score', 't_alarm', 'tiou', 'status', 'reason', 'best_gt_tiou', 'matched_gt_start', 'candidate', 'near_join'])
PA_GT.to_csv(AUDIT_DIR / 'all_gt_matches_and_relative_boundaries.csv', index=False)
PA_PRED.to_csv(AUDIT_DIR / 'all_predictions_official_status.csv', index=False)
PA_SELECTED_GT = PA_GT.loc[PA_GT.candidate.eq(PA_SELECTED)].copy()
PA_SELECTED_PRED = PA_PRED.loc[PA_PRED.candidate.eq(PA_SELECTED)].copy()

# A diagnostic pool, not a newly selected system: union of selected events,
# context proposals and D08 decoding of each frozen context member.
def pa_key(sid, a, b):
    return sid, round(float(a), 7), round(float(b), 7)
pool = {}
def pa_add_pool(events, origin):
    for p in events:
        key = pa_key(p['stream_id'], p['t_start'], p['t_end'])
        if key not in pool:
            pool[key] = {'stream_id': p['stream_id'], 't_start': p['t_start'], 't_end': p['t_end'], 'origins': set()}
        pool[key]['origins'].add(origin)
pa_add_pool(PA_PREDICTIONS[PA_SELECTED], 'selected')
pa_add_pool(PA_PREDICTIONS[PA_ANCHOR], 'anchor')
pa_add_pool(PA_PREDICTIONS['context__D08'], 'context_mean_D08')
for idx, member in enumerate(context_ids):
    pa_add_pool([p for sid, a in sorted(MEMBERS[member].items()) for p in decode_probabilities(a, sid, 50, EF_DECODERS['D08'])], f'context_member{idx}_D08')
decision_index = {pa_key(r['stream_id'], r['t_start'], r['t_end']): r for r in PA_DECISIONS.to_dict('records')}
selected_status = {(pa_key(r['stream_id'], r['t_start'], r['t_end']), r['tiou']): r for r in PA_SELECTED_PRED.to_dict('records')}
context_status = {(pa_key(r['stream_id'], r['t_start'], r['t_end']), r['tiou']): r for r in PA_PRED.loc[PA_PRED.candidate.eq('context__D08')].to_dict('records')}
proposal_rows = []
for i, (key, row) in enumerate(sorted(pool.items())):
    decision = decision_index.get(key, {})
    record = {**row, 'proposal_id': f'proposal_{i:04d}', 'origins': '|'.join(sorted(row['origins'])),
              'selected_decision': decision.get('decision', 'not_a_context_mean_proposal'),
              'near_join': pa_in_intervals((row['t_start']+row['t_end'])/2, JOIN_ZONES[row['stream_id']])}
    for theta in [.3, .5]:
        record[f'selected_status_{theta}'] = selected_status.get((key, theta), {}).get('status', 'NOT_EMITTED')
        record[f'context_status_{theta}'] = context_status.get((key, theta), {}).get('status', 'NOT_CONTEXT_PROPOSAL')
    proposal_rows.append(record)
PA_PROPOSALS = pd.DataFrame(proposal_rows, columns=['stream_id', 't_start', 't_end', 'origins', 'proposal_id', 'selected_decision', 'near_join', 'selected_status_0.3', 'context_status_0.3', 'selected_status_0.5', 'context_status_0.5'])

# Geometry gives opportunities, NOT achievable one-to-one TP totals or an oracle F1.
fn_rows = []
for row in PA_SELECTED_GT.loc[PA_SELECTED_GT.tp.eq(0)].to_dict('records'):
    candidates = [r for r in proposal_rows if r['stream_id'] == row['stream_id']]
    overlaps = [(audit_iou(row, p), p) for p in candidates]
    best_iou, best = max(overlaps, key=lambda t: t[0]) if overlaps else (0., None)
    accepted = [(v, p) for v, p in overlaps if 'selected' in p['origins'].split('|')]
    best_selected = max((v for v, _ in accepted), default=0.)
    eligible = [p for v, p in overlaps if v >= row['tiou']]
    rejects = sorted(set(p['selected_decision'] for p in eligible if p['selected_decision'] != 'accepted'))
    if best_selected >= row['tiou']:
        reason = 'selected_eligible_but_matching_competition'
    elif any(p['selected_decision'] == 'support_gate_failed' for p in eligible):
        reason = 'eligible_context_rejected_by_gate'
    elif any(p['selected_decision'] in ['anchor_overlap', 'added_context_overlap'] for p in eligible):
        reason = 'eligible_context_rejected_by_overlap'
    elif eligible:
        reason = 'eligible_only_in_diagnostic_pool'
    elif best_iou > 0:
        reason = 'pool_overlap_but_low_tiou'
    else:
        reason = 'no_pool_overlap'
    fn_rows.append({**row, 'reason': reason, 'best_selected_tiou': best_selected,
                   'best_pool_tiou': best_iou, 'best_pool_proposal_id': best['proposal_id'] if best else None,
                   'eligible_pool_count': len(eligible), 'eligible_rejection_reasons': '|'.join(rejects)})
PA_FN = pd.DataFrame(fn_rows, columns=list(PA_SELECTED_GT.columns) + ['reason', 'best_selected_tiou', 'best_pool_tiou', 'best_pool_proposal_id', 'eligible_pool_count', 'eligible_rejection_reasons'])
PA_FN.to_csv(AUDIT_DIR / 'all_fn_geometry_and_gate_opportunities_NOT_oracle.csv', index=False)
PA_FN_COUNTS = PA_FN.groupby(['tiou', 'fall_type', 'reason']).size().rename('events').reset_index()
PA_FN_COUNTS.to_csv(AUDIT_DIR / 'fn_reason_counts.csv', index=False)
keys = ['stream_id', 'event_id']
t03 = PA_SELECTED_GT.loc[PA_SELECTED_GT.tiou.eq(.3)]
t05 = PA_SELECTED_GT.loc[PA_SELECTED_GT.tiou.eq(.5), keys+['tp', 'matched_tiou']].rename(columns={'tp': 'tp_at_05', 'matched_tiou': 'matched_tiou_at_05'})
PA_THRESHOLD_TRANSITIONS = t03.merge(t05, on=keys, validate='one_to_one')
PA_THRESHOLD_TRANSITIONS['lost_at_05'] = PA_THRESHOLD_TRANSITIONS.tp.eq(1) & PA_THRESHOLD_TRANSITIONS.tp_at_05.eq(0)
PA_THRESHOLD_TRANSITIONS.to_csv(AUDIT_DIR / 'threshold_03_to_05_all_gt.csv', index=False)

for group in ['fall_type', 'dataset', 'stream_id', 'duration_group', 'near_join']:
    if group not in PA_GT:
        continue
    table = PA_GT.groupby(['candidate', 'tiou', group], dropna=False).agg(evaluable=('tp', 'size'), tp=('tp', 'sum')).reset_index()
    table['fn'], table['recall'] = table.evaluable-table.tp, table.tp/table.evaluable
    table.to_csv(AUDIT_DIR / f'recall_by_{group}.csv', index=False)
# FP cannot be assigned a GT duration/type legitimately: no duration-stratified F1.
boundary = PA_SELECTED_GT.loc[PA_SELECTED_GT.tp.eq(1)].copy()
for col in ['start_error_s', 'end_error_s', 'start_error_relative', 'end_error_relative']:
    boundary[col+'_abs'] = boundary[col].abs()
PA_BOUNDARY = boundary.groupby(['tiou', 'duration_group'], observed=True).agg(
    matched=('tp', 'size'), start_mae_s=('start_error_s_abs', 'mean'), end_mae_s=('end_error_s_abs', 'mean'),
    start_relative_mae=('start_error_relative_abs', 'mean'), end_relative_mae=('end_error_relative_abs', 'mean'),
    median_duration_ratio=('duration_ratio', 'median')).reset_index()
PA_BOUNDARY.to_csv(AUDIT_DIR / 'boundary_error_by_gt_duration_TP_only.csv', index=False)
join_rows, alarm_rows = [], []
for sid, duration in sorted(VAL_DURATIONS.items()):
    exposure_near = sum(b-a for a, b in JOIN_ZONES[sid])
    for near in [True, False]:
        exposure = exposure_near if near else duration-exposure_near
        pred = PA_SELECTED_PRED.loc[PA_SELECTED_PRED.stream_id.eq(sid) & PA_SELECTED_PRED.tiou.eq(.3) & PA_SELECTED_PRED.near_join.eq(near)]
        gt = t03.loc[t03.stream_id.eq(sid) & t03.near_join.eq(near)]
        join_rows.append({'stream_id': sid, 'near_join': near, 'gross_exposure_s': exposure,
                         'evaluable': len(gt), 'tp': int(gt.tp.sum()), 'fp_by_midpoint': int(pred.status.eq('FP').sum()),
                         'fp_per_gross_hour': float(pred.status.eq('FP').sum())/(exposure/3600) if exposure > 0 else np.nan})
    selected = [p for p in PA_PREDICTIONS[PA_SELECTED] if p['stream_id'] == sid]
    ignore_zones = pa_union([(g['t_start']-2, g['t_end']+2) for g in VAL_GT if g['stream_id'] == sid and g['ignore']], duration)
    coverage = pa_union([(p['t_start'], p['t_end']) for p in selected], duration)
    overlap_s = sum(max(0, min(b, d)-max(a, c)) for a, b in coverage for c, d in ignore_zones)
    pr = PA_SELECTED_PRED.loc[PA_SELECTED_PRED.stream_id.eq(sid) & PA_SELECTED_PRED.tiou.eq(.3)]
    alarm_rows.append({'stream_id': sid, 'hours': duration/3600, 'total_events': len(selected),
                      'total_events_per_hour': len(selected)/(duration/3600), 'official_fp': int(pr.status.eq('FP').sum()),
                      'official_ignored_predictions': int(pr.status.eq('IGNORED').sum()),
                      'prediction_union_s': sum(b-a for a, b in coverage), 'prediction_union_inside_ignore_s': overlap_s})
PA_JOIN = pd.DataFrame(join_rows)
PA_JOIN.to_csv(AUDIT_DIR / 'join_exposure_matched_by_midpoint_NOT_causal.csv', index=False)
PA_ALARMS = pd.DataFrame(alarm_rows)
PA_ALARMS.to_csv(AUDIT_DIR / 'alarm_burden_including_ignored.csv', index=False)

# Exposure-aware join controls. A join is near evaluable GT if its expanded
# window intersects one, not merely because its source-kind is 'fall'.
join_details, control_rows = [], []
for sid, duration in sorted(VAL_DURATIONS.items()):
    evaluable = [g for g in VAL_GT if g['stream_id']==sid and not g['ignore']]
    ignored = pa_union([(g['t_start']-official_evaluator.IGNORE_MARGIN_S,g['t_end']+official_evaluator.IGNORE_MARGIN_S)
                       for g in VAL_GT if g['stream_id']==sid and g['ignore']],duration)
    gt_join_zones = []
    selected03 = PA_SELECTED_PRED.loc[PA_SELECTED_PRED.stream_id.eq(sid)&PA_SELECTED_PRED.tiou.eq(.3)]
    for join in [j for j in joins if j['stream_id']==sid]:
        a,b=max(0,join['join_start']-2),min(duration,join['join_end']+2)
        ngt=sum(min(g['t_end'],b)>max(g['t_start'],a) for g in evaluable)
        if ngt:
            gt_join_zones.append((a,b))
        hits=selected03.loc[((selected03.t_start+selected03.t_end)/2).ge(a)&((selected03.t_start+selected03.t_end)/2).lt(b)]
        join_details.append({**join,'audit_window_start':a,'audit_window_end':b,'overlapping_evaluable_gt':ngt,
                             'ignore_overlap_s':sum(max(0,min(b,y)-max(a,x)) for x,y in ignored),
                             'emitted_midpoints':len(hits),'fp_midpoints':int(hits.status.eq('FP').sum())})
    gt_join_zones=pa_union(gt_join_zones,duration)
    zones={'join_with_evaluable_nearby':gt_join_zones,
           'join_without_evaluable_nearby':pa_subtract(JOIN_ZONES[sid],gt_join_zones),
           'away_from_joins':pa_subtract([[0,duration]],JOIN_ZONES[sid])}
    assert np.isclose(sum(b-a for items in zones.values() for a,b in items),duration)
    for label, intervals in zones.items():
        exposure=sum(b-a for a,b in intervals)
        ignore_s=sum(max(0,min(b,y)-max(a,x)) for a,b in intervals for x,y in ignored)
        hits=selected03.loc[((selected03.t_start+selected03.t_end)/2).map(lambda t:pa_in_intervals(t,intervals))]
        gt=t03.loc[t03.stream_id.eq(sid)&((t03.t_start+t03.t_end)/2).map(lambda t:pa_in_intervals(t,intervals))]
        control_rows.append({'stream_id':sid,'zone':label,'gross_exposure_s':exposure,'ignored_exposure_s':ignore_s,
                             'evaluable':len(gt),'tp_gt':int(gt.tp.sum()),'fp_midpoints':int(hits.status.eq('FP').sum()),
                             'fp_per_gross_hour':float(hits.status.eq('FP').sum())/(exposure/3600) if exposure else np.nan})
pd.DataFrame(join_details).to_csv(AUDIT_DIR/'each_join_with_gt_and_ignore_context_AUDIT_ONLY.csv',index=False)
PA_JOIN_CONTROLS=pd.DataFrame(control_rows)
PA_JOIN_CONTROLS.to_csv(AUDIT_DIR/'join_controls_disjoint_exposures_NOT_causal.csv',index=False)
PA_JOIN_POOLED=PA_JOIN_CONTROLS.groupby('zone',as_index=False)[['gross_exposure_s','ignored_exposure_s','evaluable','tp_gt','fp_midpoints']].sum()
PA_JOIN_POOLED['fp_per_gross_hour']=PA_JOIN_POOLED.fp_midpoints/(PA_JOIN_POOLED.gross_exposure_s/3600).replace(0,np.nan)
PA_JOIN_POOLED.to_csv(AUDIT_DIR/'join_controls_pooled.csv',index=False)
print('=== FN: PHÂN NHÓM CƠ HỘI — KHÔNG PHẢI ORACLE TP ===')
display(PA_FN_COUNTS.loc[PA_FN_COUNTS.tiou.isin([.3, .5])])
print('=== BIÊN THEO ĐỘ DÀI GT — CHỈ CÁC TP ===')
display(PA_BOUNDARY.loc[PA_BOUNDARY.tiou.isin([.3, .5])].round(4))
print('Mọi GT/FP/gate reject đã lưu. Không gán loại té hay độ dài GT cho FP không match.')
