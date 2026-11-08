ARMS={}
ARMS['anchor_083204']=(rs_rank_anchors(ANCHORS),[])
ARMS['anchor_plus_all_rescue']=rs_apply(ANCHORS,SIX_POOL,VAL_QUALITY,0.,VAL_DURATIONS)
ARMS['anchor_plus_recall_safe']=rs_apply(ANCHORS,SIX_POOL,VAL_QUALITY,QUALITY_THRESHOLD,VAL_DURATIONS)
ARMS['anchor_plus_recall_safe_boundary']=rs_apply(ANCHORS,SIX_POOL,VAL_QUALITY,QUALITY_THRESHOLD,
    VAL_DURATIONS,VAL_SHIFTS,VAL_BENEFIT,BENEFIT_THRESHOLD)

RS_REPORTS,rows={},{ }
metric_rows=[]
for name,(predictions,decisions) in ARMS.items():
    frame=pd.DataFrame(predictions,columns=PRED_COLUMNS)
    frame.to_csv(RS_DIR/(name+'.csv'),index=False)
    validated=official_evaluator.validate_predictions(RS_DIR/(name+'.csv'),VAL_DURATIONS)
    report=official_evaluator.evaluate(VAL_GT,validated,VAL_DURATIONS)
    RS_REPORTS[name]=report
    rs_json(report,RS_DIR/(name+'_report.json'))
    if decisions:
        pd.DataFrame(decisions).to_csv(RS_DIR/(name+'_decisions.csv'),index=False)
    row=rs_row(name,report)
    row['events']=len(predictions)
    row['accepted_rescues']=sum(d.get('decision')=='accepted' for d in decisions)
    row['corrected_rescues']=sum(d.get('boundary_corrected',False) and d.get('decision')=='accepted' for d in decisions)
    metric_rows.append(row)

if RS_REPORTS['anchor_083204']!=ANCHOR_REPORT:
    raise AssertionError('Anchor reranking changed official report')

# Strong preservation: every GT matched by the historical anchor stays matched at every reported threshold.
def rs_gt_map(predictions):
    records,_=ef_gt_status(predictions,VAL_GT,VAL_DURATIONS,official_evaluator)
    return {(r['stream_id'],r['tiou'],r['t_start'],r['t_end']):r['tp'] for r in records}


anchor_status=rs_gt_map(ARMS['anchor_083204'][0])
transition_rows=[]
for name,(predictions,_) in ARMS.items():
    status=rs_gt_map(predictions)
    lost=[key for key,value in anchor_status.items() if value and not status[key]]
    if lost:
        raise AssertionError(f'{name} lost historical anchor matches: {lost[:3]}')
    for key,before in anchor_status.items():
        after=status[key]
        transition_rows.append({'candidate':name,'stream_id':key[0],'tiou':key[1],
            't_start':key[2],'t_end':key[3],'anchor_tp':before,'candidate_tp':after,
            'transition':'gained_TP' if after>before else 'kept_TP' if after else 'still_FN'})
TRANSITIONS=pd.DataFrame(transition_rows)
TRANSITIONS.to_csv(RS_DIR/'all_gt_transitions.csv',index=False)
transition_counts=TRANSITIONS.groupby(['candidate','tiou','transition']).size().rename('events').reset_index()
transition_counts.to_csv(RS_DIR/'transition_counts.csv',index=False)

RESULTS=pd.DataFrame(metric_rows)
anchor_score=RS_REPORTS['anchor_083204']['ranking_score']['f1_mean']
RESULTS['delta_vs_anchor_pp']=100*(RESULTS.mean_event_f1-anchor_score)
RESULTS.to_csv(RS_DIR/'all_results.csv',index=False)
print('=== FINAL DEVELOPMENT COMPARISON — RULES ĐÃ FROZEN TRÊN TRAIN OOF ===')
display(RESULTS.round(5))
print('\n=== GT TRANSITIONS — ANCHOR TP KHÔNG ĐƯỢC PHÉP MẤT ===')
display(transition_counts)

# Post-hoc diagnostics only; never feed subtype/stream findings back into this run.
event_meta=events.loc[events.stream_id.isin(VAL_DURATIONS),['stream_id','t_start','t_end','fall_type']]
status=TRANSITIONS.merge(event_meta,on=['stream_id','t_start','t_end'],how='left',validate='many_to_one')
recall=status.groupby(['candidate','tiou','fall_type']).candidate_tp.agg(['count','sum']).reset_index()
recall['recall']=recall['sum']/recall['count']
recall.to_csv(RS_DIR/'recall_by_fall_type_POSTHOC.csv',index=False)
stream_rows=[]
for name,(predictions,_) in ARMS.items():
    for sid,duration in VAL_DURATIONS.items():
        report=rs_report([e for e in predictions if e['stream_id']==sid],
                         [g for g in VAL_GT if g['stream_id']==sid],{sid:duration},official_evaluator)
        stream_rows.append({'candidate':name,'stream_id':sid,**rs_row(name,report)})
pd.DataFrame(stream_rows).to_csv(RS_DIR/'per_stream_POSTHOC.csv',index=False)
print('\n=== RECALL THEO LOẠI TÉ @0.3 — CHỈ PHÂN TÍCH SAU KHI FROZEN ===')
display(recall.loc[recall.tiou.eq(.3)].round(4))

new_names=[name for name in ARMS if name!='anchor_083204']
best_new=max(new_names,key=lambda name:rs_official_key(RS_REPORTS[name]))
best_overall=max(ARMS,key=lambda name:rs_official_key(RS_REPORTS[name]))
verdict=('Có cải thiện development so với anchor; chưa promote, cần replication/test độc lập.'
         if RS_REPORTS[best_new]['ranking_score']['f1_mean']>anchor_score else
         'Không phương án mới nào vượt anchor; giữ nguyên hệ 0,83204.')
negative=RESULTS.loc[RESULTS.delta_vs_anchor_pp<0].copy()
report_text=f'''# Recall-safe rescue trên hệ sáu model

Status: COMPLETE. Run `{RUN_ID}`.

## Kết luận
Anchor lịch sử: **{anchor_score:.8f}**. Best new: `{best_new}` = **{RS_REPORTS[best_new]['ranking_score']['f1_mean']:.8f}**.
Best overall: `{best_overall}`. {verdict}
Mọi TP anchor tại .1/.3/.5/.7 được bảo toàn: PASS. Không tự thay baseline, không gửi submission.

## Thiết kế train-only
Quality multiplier `{QUALITY_MULTIPLIER:g}`, threshold `{QUALITY_THRESHOLD:g}`.
Boundary benefit threshold `{'disabled' if math.isinf(BENEFIT_THRESHOLD) else BENEFIT_THRESHOLD}`.
Các lựa chọn được chốt bằng cross-fitted TRAIN proposals trước khi đọc six-model validation.
Quality phải giữ ít nhất 95% TP của unfiltered OOF ở .3 và .5.
Boundary không được giảm TP so với quality-only OOF ở .3 hoặc .5.
Anchor 0,83204 giữ nguyên toàn bộ interval; proposal mới không được chồng anchor và luôn xếp hạng sau anchor.
Boundary chỉ tác động rescue proposal; nếu dịch vào anchor hoặc duration <.2 s thì rollback.

## Kết quả development
```
{RESULTS.round(5).to_string(index=False)}
```

### Kết quả âm
```
{negative.round(5).to_string(index=False)}
```

## Diễn giải đúng và giới hạn
- Điểm là validation development đã được xem nhiều lần, không phải test độc lập.
- Stream OOF không source-disjoint; các fold có đường dẫn nguồn lặp. Không gọi đây là CV độc lập.
- Refiner học từ OOF của hai model nhưng áp dụng lên aggregate sáu model: có distribution shift.
- Threshold/config được chọn trên train OOF, nhưng train selection không phải ước lượng tổng quát hóa không chệch.
- Quality target là eligibility hình học trung bình, không mô hình hóa matching one-to-one trực tiếp.
- Một seed, 186 evaluable train và 67 evaluable val; không tuyên bố ý nghĩa thống kê.
- Recall subtype/per-stream chỉ post-hoc; không dùng để chỉnh policy trong run này.
- Offline/noncausal; start error không phải latency cảnh báo online.

## Truy vết
- `protocol_before_model_selection.json`, `runtime.json`, `RUN_ALL_BACKUP.ipynb`, source core.
- `train_oof_quality_candidates.csv`, `train_oof_boundary_candidates.csv`, frozen models + hashes.
- `six_model_proposals_with_frozen_scores.csv`, từng CSV/report/decision, transitions, subtype/stream tables.
- Source OOF và six-model bundle được kiểm checksum; source không bị sửa.
'''
(RS_DIR/'REPORT.md').write_text(report_text,encoding='utf-8')
rs_json({'status':'COMPLETE','anchor_mean_event_f1':anchor_score,'best_new':best_new,
         'best_new_mean_event_f1':RS_REPORTS[best_new]['ranking_score']['f1_mean'],
         'best_overall':best_overall,'anchor_matches_preserved_all_thresholds':True,
         'automatic_promotion':False,'development_only':True},RS_DIR/'completion.json')
rs_json({'sha256':{p.relative_to(RS_DIR).as_posix():rs_sha(p) for p in sorted(RS_DIR.rglob('*'))
                   if p.is_file() and p.name!='output_manifest.json'}},RS_DIR/'output_manifest.json')
print('\nCOMPLETE | anchor:',anchor_score,'| best new:',best_new,RS_REPORTS[best_new]['ranking_score']['f1_mean'])
print(verdict)
print('Report:',RS_DIR/'REPORT.md')
