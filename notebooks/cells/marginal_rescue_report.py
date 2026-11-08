ARMS={'anchor_083204':(mr_rank_anchors(ANCHORS),[]),
      'anchor_plus_all_ranked_rescue':mr_apply(ANCHORS,VAL_RESCUES,VAL_UTILITY,float('-inf')),
      'anchor_plus_marginal_rescue':mr_apply(ANCHORS,VAL_RESCUES,VAL_UTILITY,SELECTED_THRESHOLD)}
REPORTS={};result_rows=[]
for name,(predictions,decisions) in ARMS.items():
    pd.DataFrame(predictions,columns=PRED_COLUMNS).to_csv(MR_DIR/(name+'.csv'),index=False)
    validated=official_evaluator.validate_predictions(MR_DIR/(name+'.csv'),VAL_DURATIONS)
    report=official_evaluator.evaluate(VAL_GT,validated,VAL_DURATIONS)
    REPORTS[name]=report;mr_json(report,MR_DIR/(name+'_report.json'))
    if decisions: pd.DataFrame(decisions).to_csv(MR_DIR/(name+'_decisions.csv'),index=False)
    result_rows.append({**mr_result_row(name,report),'events':len(predictions),
        'accepted_rescues':sum(d.get('decision')=='accepted' for d in decisions)})
if REPORTS['anchor_083204']!=ANCHOR_REPORT: raise AssertionError('Anchor report changed')


def mr_gt_status(predictions):
    rows,_=ef_gt_status(predictions,VAL_GT,VAL_DURATIONS,official_evaluator)
    return {(r['stream_id'],r['tiou'],r['t_start'],r['t_end']):r['tp'] for r in rows}


anchor_status=mr_gt_status(ARMS['anchor_083204'][0]);transition_rows=[]
for name,(predictions,_) in ARMS.items():
    status=mr_gt_status(predictions)
    lost=[key for key,value in anchor_status.items() if value and not status[key]]
    if lost: raise AssertionError(f'{name} lost anchor matches: {lost[:3]}')
    for key,before in anchor_status.items():
        after=status[key]
        transition_rows.append({'candidate':name,'stream_id':key[0],'tiou':key[1],
            't_start':key[2],'t_end':key[3],'anchor_tp':before,'candidate_tp':after,
            'transition':'gained_TP' if after>before else 'kept_TP' if after else 'still_FN'})
TRANSITIONS=pd.DataFrame(transition_rows)
TRANSITIONS.to_csv(MR_DIR/'all_gt_transitions.csv',index=False)
transition_counts=TRANSITIONS.groupby(['candidate','tiou','transition']).size().rename('events').reset_index()
transition_counts.to_csv(MR_DIR/'transition_counts.csv',index=False)
RESULTS=pd.DataFrame(result_rows)
anchor_score=REPORTS['anchor_083204']['ranking_score']['f1_mean']
RESULTS['delta_vs_anchor_pp']=100*(RESULTS.mean_event_f1-anchor_score)
RESULTS.to_csv(MR_DIR/'all_results.csv',index=False)
print('=== DEVELOPMENT — MARGINAL SELECTOR ĐÃ FROZEN TRÊN TRAIN OOF ===')
display(RESULTS.round(5))
print('\n=== GT TRANSITIONS; ANCHOR TP PHẢI ĐƯỢC GIỮ ===')
display(transition_counts)

# Post-hoc only: reveal which validation candidates were individually useful after predictions are frozen.
VAL_MARGINAL=mr_marginal_targets(ANCHORS,VAL_RESCUES,VAL_GT,VAL_DURATIONS,official_evaluator)
decision_by_index={d['proposal']:d for d in ARMS['anchor_plus_marginal_rescue'][1]}
candidate_audit=pd.DataFrame([{**event,**target,'predicted_gain':VAL_GAIN[i],'predicted_fp':VAL_FP[i],
    'marginal_utility':VAL_UTILITY[i],'decision':decision_by_index[i]['decision']}
    for i,(event,target) in enumerate(zip(VAL_RESCUES,VAL_MARGINAL))])
candidate_audit.to_csv(MR_DIR/'validation_candidate_outcomes_POSTHOC.csv',index=False)
posthoc=candidate_audit.groupby(['decision']).agg(proposals=('stream_id','size'),
    individual_tp_labels_at_03=('gain@0.3','sum'),individual_fp_labels_at_03=('fp@0.3','sum'),
    mean_predicted_gain=('predicted_gain','mean'),mean_predicted_fp=('predicted_fp','mean')).reset_index()
print('\n=== SELECTOR AUDIT SAU FROZEN — KHÔNG DÙNG ĐỂ TUNE ===')
display(posthoc.round(4))

event_meta=events.loc[events.stream_id.isin(VAL_DURATIONS),['stream_id','t_start','t_end','fall_type']]
status=TRANSITIONS.merge(event_meta,on=['stream_id','t_start','t_end'],how='left',validate='many_to_one')
recall=status.groupby(['candidate','tiou','fall_type']).candidate_tp.agg(['count','sum']).reset_index()
recall['recall']=recall['sum']/recall['count'];recall.to_csv(MR_DIR/'recall_by_fall_type_POSTHOC.csv',index=False)
print('\n=== RECALL LOẠI TÉ @0.3 — POST-HOC ===')
display(recall.loc[recall.tiou.eq(.3)].round(4))

best_new=max([name for name in ARMS if name!='anchor_083204'],key=lambda name:mr_official_key(REPORTS[name]))
best_overall=max(ARMS,key=lambda name:mr_official_key(REPORTS[name]))
verdict=('Có cải thiện development; chưa promote, cần replication/test độc lập.'
         if REPORTS[best_new]['ranking_score']['f1_mean']>anchor_score else
         'Không vượt anchor; giữ hệ 0,83204.')
report_text=f'''# Marginal rescue selector — six-model anchor

Status COMPLETE. Anchor **{anchor_score:.8f}**. Best new `{best_new}` =
**{REPORTS[best_new]['ranking_score']['f1_mean']:.8f}**. Best overall `{best_overall}`. {verdict}

## Train-only selection
Positive multiplier `{SELECTED_MULTIPLIER:g}`; FP penalty `{SELECTED_FP_PENALTY:g}`;
utility threshold `{'all' if np.isneginf(SELECTED_THRESHOLD) else SELECTED_THRESHOLD}`.
Target của mỗi rescue là official marginal TP/FP/ignored khi thêm riêng sau frozen train anchor.
Constraint áp dụng lên **additional rescue TP**, không còn áp dụng lên tổng TP hệ thống.
Mọi model/config được frozen trước khi đọc six-model validation probability.

## Development results
```
{RESULTS.round(5).to_string(index=False)}
```

## Ý nghĩa và giới hạn
- Toàn bộ anchor interval và mọi anchor-matched GT .1/.3/.5/.7 được bảo toàn.
- Rescue score là ranking utility, không phải calibrated probability.
- Individual marginal labels không mô hình hóa hoàn hảo competition khi nhiều rescue cùng xuất hiện;
  overlap clustering giảm duplicate nhưng có thể bỏ hai event gần nhau.
- Stream OOF không source-disjoint; 89/85/81 source paths lặp giữa fit/held.
- Hai-model OOF → six-model deployment có distribution shift; train selection không phải CV độc lập.
- Validation development đã được xem nhiều vòng; subtype table chỉ post-hoc.
- Một seed, 186 train/67 val evaluable; không có test độc lập hay ý nghĩa thống kê.
- Offline/noncausal; start offset không phải online alarm latency.
- Không tự promote hoặc gửi submission.

## Artifacts
Protocol trước selection, marginal targets, full train grid, frozen model/hash, six-model frozen scores,
từng decision/CSV/report, transitions, post-hoc candidate outcomes/subtype và notebook backup đều trong run này.
'''
(MR_DIR/'REPORT.md').write_text(report_text,encoding='utf-8')
mr_json({'status':'COMPLETE','anchor_mean_event_f1':anchor_score,'best_new':best_new,
         'best_new_mean_event_f1':REPORTS[best_new]['ranking_score']['f1_mean'],
         'best_overall':best_overall,'anchor_matches_preserved_all_thresholds':True,
         'automatic_promotion':False,'development_only':True},MR_DIR/'completion.json')
mr_json({'sha256':{p.relative_to(MR_DIR).as_posix():mr_sha(p) for p in sorted(MR_DIR.rglob('*'))
                   if p.is_file() and p.name!='output_manifest.json'}},MR_DIR/'output_manifest.json')
print('\nCOMPLETE | anchor:',anchor_score,'| best new:',best_new,REPORTS[best_new]['ranking_score']['f1_mean'])
print(verdict);print('Report:',MR_DIR/'REPORT.md')
