def pc_key(p):
    return p['stream_id'], round(float(p['t_start']), 7), round(float(p['t_end']), 7)


def pc_extend_pool(previous, old_predictions):
    """Deduplicate by interval, preserving provenance, not averaging scores."""
    pool = {}
    for row in previous.to_dict('records'):
        key = pc_key(row)
        if key in pool:
            raise ValueError('Duplicate previous-pool interval')
        pool[key] = dict(stream_id=key[0], t_start=float(row['t_start']), t_end=float(row['t_end']),
                         previous_proposal_id=row['proposal_id'], origins=set(str(row['origins']).split('|')),
                         existed_before=True)
    for p in old_predictions:
        key = pc_key(p)
        if key not in pool:
            pool[key] = dict(stream_id=key[0], t_start=float(p['t_start']), t_end=float(p['t_end']),
                             previous_proposal_id=None, origins=set(), existed_before=False)
        pool[key]['origins'].add('old_E35')
    rows = []
    for i, (_, row) in enumerate(sorted(pool.items())):
        rows.append({**row, 'origins': '|'.join(sorted(row['origins'])), 'proposal_id': f'complete_{i:04d}'})
    return pd.DataFrame(rows, columns=['stream_id','t_start','t_end','previous_proposal_id','origins','existed_before','proposal_id'])


def pc_pool_coverage(gt_rows, pool):
    """Per-GT geometry only: never a deployable prediction or oracle F1."""
    rows = []
    for gt in gt_rows.to_dict('records'):
        here = pool.loc[pool.stream_id.eq(gt['stream_id'])].to_dict('records')
        scored = [(audit_iou(gt, p), p) for p in here]
        old_pool = [(v,p) for v,p in scored if p['existed_before']]
        best_before = max((v for v,_ in old_pool), default=0.)
        best_after = max((v for v,_ in scored), default=0.)
        eligible_old = [p for v,p in scored if v >= gt['tiou'] and 'old_E35' in p['origins'].split('|')]
        eligible = [p for v,p in scored if v >= gt['tiou']]
        if best_after + 1e-12 < best_before:
            raise AssertionError('Extending pool reduced geometric coverage')
        rows.append({**gt, 'best_before_tiou': best_before, 'best_after_tiou': best_after,
                     'eligible_before': best_before >= gt['tiou'], 'eligible_after': best_after >= gt['tiou'],
                     'newly_eligible_by_old': best_before < gt['tiou'] <= best_after,
                     'old_eligible_ids': '|'.join(p['proposal_id'] for p in eligible_old),
                     'all_eligible_ids': '|'.join(p['proposal_id'] for p in eligible),
                     'pool_geometry_after': 'eligible' if eligible else 'overlap_low_tiou' if best_after > 0 else 'no_overlap'})
    return pd.DataFrame(rows)


def pc_alternatives(gt_rows, pool):
    """All candidate-to-GT edges with overlap; descriptive, not replacements."""
    rows = []
    for gt in gt_rows.to_dict('records'):
        length = gt['t_end']-gt['t_start']
        for p in pool.loc[pool.stream_id.eq(gt['stream_id'])].to_dict('records'):
            value = audit_iou(gt, p)
            if value <= 0:
                continue
            same = (pd.notna(gt.get('pred_start')) and abs(p['t_start']-gt['pred_start']) < 1e-7
                    and abs(p['t_end']-gt['pred_end']) < 1e-7)
            rows.append({'stream_id':gt['stream_id'],'event_id':gt['event_id'],'tiou':gt['tiou'],
                         'gt_start':gt['t_start'],'gt_end':gt['t_end'],'selected_tp':gt['tp'],
                         'proposal_id':p['proposal_id'],'origins':p['origins'],
                         'proposal_start':p['t_start'],'proposal_end':p['t_end'],'tiou_to_gt':value,
                         'eligible':value>=gt['tiou'],'same_as_selected_match':same,
                         'selected_matched_tiou':gt.get('matched_tiou',np.nan),
                         'delta_vs_selected_matched_tiou':value-gt['matched_tiou'] if gt['tp'] else np.nan,
                         'start_error_s':p['t_start']-gt['t_start'],'end_error_s':p['t_end']-gt['t_end'],
                         'duration_ratio':(p['t_end']-p['t_start'])/length})
    return pd.DataFrame(rows, columns=['stream_id','event_id','tiou','gt_start','gt_end','selected_tp','proposal_id','origins',
        'proposal_start','proposal_end','tiou_to_gt','eligible','same_as_selected_match','selected_matched_tiou',
        'delta_vs_selected_matched_tiou','start_error_s','end_error_s','duration_ratio'])
