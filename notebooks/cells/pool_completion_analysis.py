PC_POOL=pc_extend_pool(PC_PREVIOUS,PA_PREDICTIONS['old__E35'])
PC_POOL.to_csv(AUDIT_DIR/'completed_pool_intervals_AUDIT_ONLY.csv',index=False)
PC_COVERAGE=pc_pool_coverage(PC_GT,PC_POOL)
PC_COVERAGE.to_csv(AUDIT_DIR/'all_gt_geometric_coverage_NOT_achievable_TP.csv',index=False)
PC_FN=PC_COVERAGE.loc[PC_COVERAGE.tp.eq(0)].merge(
    PC_PREV_FN[['stream_id','event_id','tiou','reason','best_pool_tiou']],on=['stream_id','event_id','tiou'],validate='one_to_one')
np.testing.assert_allclose(PC_FN.best_before_tiou,PC_FN.best_pool_tiou,atol=1e-7,rtol=1e-7)
PC_FN.to_csv(AUDIT_DIR/'fn_before_after_old_pool.csv',index=False)
PC_FN_SUMMARY=PC_FN.groupby(['tiou','reason','pool_geometry_after'],dropna=False).agg(
    events=('event_id','size'),newly_eligible=('newly_eligible_by_old','sum')).reset_index()
PC_FN_SUMMARY.to_csv(AUDIT_DIR/'fn_reclassification_counts.csv',index=False)
PC_EDGES=pc_alternatives(PC_GT,PC_POOL)
PC_EDGES.to_csv(AUDIT_DIR/'all_gt_proposal_edges_AUDIT_ONLY.csv',index=False)
conflicts=PC_EDGES.loc[PC_EDGES.eligible].groupby(['tiou','proposal_id']).agg(
    eligible_gt_count=('event_id','size'),gt_ids=('event_id',lambda x:'|'.join(x))).reset_index()
conflicts.to_csv(AUDIT_DIR/'eligible_proposal_gt_competition.csv',index=False)
# Record every overlap with current selected intervals. NO event replacement.
overlaps=[]
for p in PC_POOL.to_dict('records'):
    for j,q in enumerate(PA_PREDICTIONS[PA_SELECTED]):
        if p['stream_id']==q['stream_id'] and audit_overlap(p,q):
            overlaps.append({'proposal_id':p['proposal_id'],'origins':p['origins'],'selected_index':j,
                'stream_id':p['stream_id'],'proposal_start':p['t_start'],'proposal_end':p['t_end'],
                'selected_start':q['t_start'],'selected_end':q['t_end'],'interval_tiou':audit_iou(p,q),
                'identical_interval':pc_key(p)==pc_key(q)})
PC_OVERLAPS=pd.DataFrame(overlaps,columns=['proposal_id','origins','selected_index','stream_id','proposal_start','proposal_end','selected_start','selected_end','interval_tiou','identical_interval'])
PC_OVERLAPS.to_csv(AUDIT_DIR/'proposal_selected_overlap_links_NO_replacement.csv',index=False)
rows=[]
for p in PC_POOL.to_dict('records'):
    f=pa_probability_features(p['stream_id'],p['t_start'],p['t_end'],PROBABILITIES,[MEMBERS[k] for k in context_ids])
    f.update(pa_signal_features(PC_TRACES[p['stream_id']],p['t_start'],p['t_end']))
    rows.append({'proposal_id':p['proposal_id'],**f})
PC_FEATURES=pd.DataFrame(rows)
PC_FEATURES.to_csv(AUDIT_DIR/'completed_pool_features_LABEL_FREE.csv',index=False)
PC_ANNOTATED=PC_POOL.merge(PC_FEATURES,on='proposal_id',validate='one_to_one')
status={}
old_gt=[]
for theta in [.3,.5]:
    gr,pr=pa_match_rows(PA_PREDICTIONS['old__E35'],VAL_GT,VAL_DURATIONS,official_evaluator,theta)
    old_gt.extend(gr)
    for p in pr:
        status[(pc_key(p),theta)]=p['status']
for theta in [.3,.5]:
    PC_ANNOTATED[f'old_standalone_status_{theta}']=[status.get((pc_key(p),theta),'NOT_OLD_INTERVAL') for p in PC_POOL.to_dict('records')]
PC_ANNOTATED.to_csv(AUDIT_DIR/'completed_pool_features_with_provenance_AUDIT_ONLY.csv',index=False)
old_gt=pd.DataFrame(old_gt).rename(columns={'tp':'old_tp','pred_start':'old_pred_start','pred_end':'old_pred_end','matched_tiou':'old_matched_tiou'})
PC_OLD_GT=PC_GT.loc[PC_GT.tiou.isin([.3,.5])].merge(old_gt[['stream_id','t_start','t_end','tiou','old_tp','old_matched_tiou']],
    on=['stream_id','t_start','t_end','tiou'],validate='one_to_one')
PC_OLD_GT['transition']=np.select([PC_OLD_GT.tp.eq(0)&PC_OLD_GT.old_tp.eq(1),PC_OLD_GT.tp.eq(1)&PC_OLD_GT.old_tp.eq(0),PC_OLD_GT.tp.eq(1)],
    ['old_matches_selected_misses','selected_matches_old_misses','both_match'],default='neither_match')
PC_OLD_GT.to_csv(AUDIT_DIR/'old_vs_selected_same_gt.csv',index=False)
print('=== BỔ SUNG OLD E35: SỐ INTERVAL, KHÔNG PHẢI ĐIỂM MỚI ===')
print(f'Pool cũ: {len(PC_PREVIOUS)} | pool đầy đủ: {len(PC_POOL)} | interval mới: {int((~PC_POOL.existed_before).sum())}')
print('=== FN TRƯỚC/SAU — CƠ HỘI HÌNH HỌC, KHÔNG CỘNG THÀNH TP ===')
display(PC_FN_SUMMARY.loc[PC_FN_SUMMARY.tiou.isin([.3,.5])])
print('=== NHỮNG GT OLD MATCH NHƯNG SELECTED BỎ SÓT ===')
display(PC_OLD_GT.loc[PC_OLD_GT.transition.eq('old_matches_selected_misses'),
    ['stream_id','event_id','fall_type','tiou','t_start','t_end','old_matched_tiou']].round(5))
print('=== FN MỚI CÓ ELIGIBLE PROPOSAL SAU BỔ SUNG OLD ===')
display(PC_FN.loc[PC_FN.newly_eligible_by_old & PC_FN.tiou.isin([.3,.5]),
    ['stream_id','event_id','fall_type','tiou','reason','best_before_tiou','best_after_tiou']].round(5))
