OR_RESULTS,OR_REPORTS,OR_PREDICTIONS=[],{},{}
def or_score(name,pred):
    report=write_and_score_events(pred,VAL_GT,VAL_DURATIONS,OR_DIR/(name+'.csv'))
    ign_json_save(report,OR_DIR/(name+'_report.json'))
    OR_RESULTS.append(metric_row(name,report))
    OR_REPORTS[name],OR_PREDICTIONS[name]=report,pred

for family,decoder in [('old','E35'),('context','D08'),('blend','E35')]:
    p=OR_VAL_PROB.get(family)
    if p is None: p={s:.75*OR_VAL_PROB['old'][s]+.25*OR_VAL_PROB['context'][s] for s in val_ids}
    pred=[e for sid in sorted(p) for e in decode_probabilities(p[sid],sid,RATE_HZ,OR_DECODERS[decoder])]
    or_score('fresh_'+family,pred)
for arm in OR_ARMS:
    pred,decisions=or_apply(OR_VAL_POOL,OR_VAL_X,OR_REFINER,VAL_DURATIONS,arm)
    pd.DataFrame(decisions).to_csv(OR_DIR/(arm+'_decisions.csv'),index=False)
    or_score(arm,pred)

# Read-only verified historical reference. Missing source is reported, not invented.
reference_note='Historical reference unavailable; 0.83204 is not a result of this run.'
if OR_REFERENCE.is_dir():
    complete=json.loads((OR_REFERENCE/'completion.json').read_text())
    manifest=json.loads((OR_REFERENCE/'output_manifest.json').read_text())['sha256']
    if complete.get('status')!='COMPLETE': raise ValueError('Historical run incomplete')
    for name in [complete['selected']+'.csv',complete['selected']+'_report.json']:
        if name not in manifest or ign_file_sha(OR_REFERENCE/name)!=manifest[name]:
            raise IOError('Historical reference checksum mismatch')
    original=json.loads((OR_REFERENCE/(complete['selected']+'_report.json')).read_text())
    ref=official_evaluator.validate_predictions(OR_REFERENCE/(complete['selected']+'.csv'),VAL_DURATIONS)
    reproduced=official_evaluator.evaluate(VAL_GT,ref,VAL_DURATIONS)
    if reproduced!=original: raise ValueError('Historical report/data mismatch')
    or_score('historical_6model_rescue',ref)
    reference_note=f"Historical reference replayed: {reproduced['ranking_score']['f1_mean']:.8f}. Six models, not the two-model ablation backbone."

results=pd.DataFrame(OR_RESULTS)
pool_score=OR_REPORTS['pool_control']['ranking_score']['f1_mean']
results['delta_vs_same_pool_pp']=100*(results.mean_event_f1-pool_score)
results.to_csv(OR_DIR/'all_results.csv',index=False)
display(results.round(5))

# Post-hoc per-stream/type diagnostics only after all predictions were frozen.
status_rows,stream_rows=[],[]
for name,pred in OR_PREDICTIONS.items():
    rows,_=ef_gt_status(pred,VAL_GT,VAL_DURATIONS,official_evaluator)
    status_rows.extend(dict(candidate=name,**r) for r in rows)
    for sid in val_ids:
        report=official_evaluator.evaluate([g for g in VAL_GT if g['stream_id']==sid],
                 [{**e,'t_alarm':e.get('t_alarm')} for e in pred if e['stream_id']==sid],{sid:VAL_DURATIONS[sid]})
        stream_rows.append(dict(candidate=name,stream_id=sid,**metric_row(name,report)))
status=pd.DataFrame(status_rows)
status.to_csv(OR_DIR/'all_gt_matches.csv',index=False)
pd.DataFrame(stream_rows).to_csv(OR_DIR/'per_stream.csv',index=False)
event_meta=events.loc[events.stream_id.isin(val_ids)].copy()
for col in ['fall_type','label']:
    if col in event_meta:
        status=status.merge(event_meta[['stream_id','t_start','t_end',col]],
                  on=['stream_id','t_start','t_end'],how='left',validate='many_to_one')
        recall=status.groupby(['candidate','tiou',col],dropna=False).tp.agg(['count','sum']).reset_index()
        recall['recall']=recall['sum']/recall['count']
        recall.to_csv(OR_DIR/'recall_by_fall_type.csv',index=False)
        display(recall.loc[recall.tiou.eq(.3)])
        break

def or_order(name):
    return ef_official_order(OR_REPORTS[name])
new_names=[n for n in OR_REPORTS if n!='historical_6model_rescue']
best_new=max(new_names,key=or_order)
best_all=max(OR_REPORTS,key=or_order)
# Reload serialized refiner, reproduce all outputs exactly (no hidden state).
restored=joblib.load(OR_DIR/'refiner.joblib')  # trusted artifact created by this run
for arm in OR_ARMS:
    replay,_=or_apply(OR_VAL_POOL,OR_VAL_X,restored,VAL_DURATIONS,arm)
    if replay!=OR_PREDICTIONS[arm]: raise AssertionError('Serialized refiner replay mismatch')
ign_json_save(dict(features=OR_FEATURE_NAMES,protocol=or_contract,
                  new_best=best_new,overall_best=best_all,development_only=True),OR_DIR/'experiment_summary.json')
report=f'''# Stream-OOF proposal verifier + boundary refinement

Status: COMPLETE. Study `{OR_KEY}`.

## Hypothesis and locked design
Prior audit found missing old proposals, false alarms and low-IoU localization.
Three stream folds, two CNN–TCN branches per fold, 20 fixed epochs; then two full-train branches.
No validation or held-fold checkpoint selection. Eight models total, 160 epochs.
RMS and descriptor scaler fit each fold's fitting streams. Refiner sees only train OOF proposals.
No ignored supervision: ignored ±2 s remain masked in neural loss; conservative proposal exclusion.
No GT-shaped proposals, validation feature fitting, subtype-specific thresholds or new decoder sweep.
Four primary arms share the same old/context/blend proposal pool and IoU NMS .30.
Quality = predicted mean of IoU eligibility at .1/.3/.5, NOT calibrated TP probability.
It does not implement one-to-one matching: only official evaluator defines TP/FP/FN.
Quality filter .45; boundary Ridge, shift clip ±1 s, 50 Hz quantization and rollback if duration <.2 s.
Thresholds fixed before run, not optimized on validation.

## Results
Best new candidate: `{best_new}` ({OR_REPORTS[best_new]['ranking_score']['f1_mean']:.8f}).
Overall best among available controls: `{best_all}`.
{reference_note}

```
{results.round(5).to_string(index=False)}
```

## Interpretation and limits
Compare quality_only/boundary_only/quality_boundary against pool_control to isolate effects.
Also compare against fresh_old/context/blend: pool union itself may hurt.
Historical six-model system differs in architecture mixture, count and checkpoint selection;
a lower score in this two-model pilot does not by itself prove verifier failure.
No automatic promotion or modification of historical pipeline.
Stream OOF is NOT source-disjoint: repeated source paths span folds (see overlap audit).
Thus refiner inputs may still be optimistic; no claim of independent CV or absence of source leakage.
This notebook has no meta-level CV performance estimate; refiner fits all OOF proposals once.
Fold models train on fewer streams than deployment models: score distribution shift is possible.
Only one seed and 186 evaluable train events. Validation development has already guided hypotheses.
No independent test result; mean event F1 .1/.3/.5 with official ignore-flagged evaluator.
Offline/noncausal; timestamp errors are NOT online alarm latency.

## Reproducibility
protocol.json, fold_source_overlap_AUDIT_ONLY.csv, runtime.json, source code and RUN_ALL_BACKUP.ipynb.
Each fold/full model: last.pt optimizer/RNG/weights/config, history, preprocessing, held probabilities + checksums.
OOF tables/targets/features; refiner.joblib; all candidate CSV/reports/decisions, per-stream and GT matching.
Serialized refiner replay checked. Resume via same notebook Run all; do not run two writers simultaneously.
This is an experiment bundle, NOT a packaged raw-H5 test submission pipeline.
Next step only if promising: source-disjoint/purged training design and replication, then integrate with six-model system.
'''
(OR_DIR/'REPORT.md').write_text(report,encoding='utf-8')
ign_json_save(dict(status='COMPLETE',new_best=best_new,overall_best=best_all,
                   serialized_refiner_replay='PASS',historical_untouched=True),OR_DIR/'completion.json')
ign_json_save({'sha256':{p.relative_to(OR_DIR).as_posix():ign_file_sha(p)
                        for p in sorted(OR_DIR.rglob('*')) if p.is_file() and p.name!='output_manifest.json'}},OR_DIR/'output_manifest.json')
print('COMPLETE | best new:',best_new,'| all controls:',best_all)
print('Report:',OR_DIR/'REPORT.md')
print('Không ghi đè/promote baseline. Đây là development, chưa phải test độc lập.')
