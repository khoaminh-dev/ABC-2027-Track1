OOF_RECORDS=[]
for row in OOF_POOL.to_dict('records'):
    OOF_RECORDS.append({**row,'stream_id':str(row['stream_id']),'t_start':float(row['t_start']),
                        't_end':float(row['t_end']),'score':float(row['score']),
                        'from_old':int(row['from_old']),'from_context':int(row['from_context']),
                        'from_blend':int(row['from_blend']),'fold':int(row['fold'])})
OOF_FOLDS=np.asarray([row['fold'] for row in OOF_RECORDS],int)
OOF_ANCHORS=rs_anchor_from_oof(OOF_RECORDS)
if not OOF_ANCHORS:
    raise ValueError('No OOF blend anchors')

quality_scores={}
quality_rows=[]
for multiplier in RS_MULTIPLIERS:
    scores=rs_crossfit_quality(OOF_X,OOF_TARGETS,OOF_FOLDS,multiplier)
    quality_scores[multiplier]=scores
    unfiltered,_=rs_apply(OOF_ANCHORS,OOF_RECORDS,scores,0.,TRAIN_DURATIONS)
    unfiltered_report=rs_report(unfiltered,TRAIN_GT,TRAIN_DURATIONS,official_evaluator)
    minimum_tp={theta:math.ceil(.95*unfiltered_report['by_theta'][theta]['tp']) for theta in ['0.3','0.5']}
    for threshold in RS_QUALITY_THRESHOLDS:
        predictions,decisions=rs_apply(OOF_ANCHORS,OOF_RECORDS,scores,threshold,TRAIN_DURATIONS)
        report=rs_report(predictions,TRAIN_GT,TRAIN_DURATIONS,official_evaluator)
        eligible=all(report['by_theta'][theta]['tp']>=minimum_tp[theta] for theta in minimum_tp)
        quality_rows.append({'positive_multiplier':multiplier,'quality_threshold':threshold,
            'recall_constraint_pass':eligible,'accepted_rescues':sum(d['decision']=='accepted' for d in decisions),
            'unfiltered_tp@0.3':unfiltered_report['by_theta']['0.3']['tp'],
            'unfiltered_tp@0.5':unfiltered_report['by_theta']['0.5']['tp'],**rs_row('train_oof',report)})
QUALITY_TABLE=pd.DataFrame(quality_rows)
eligible=QUALITY_TABLE.loc[QUALITY_TABLE.recall_constraint_pass].copy()
if eligible.empty:
    raise RuntimeError('No recall-safe quality configuration; do not silently relax constraint')
eligible['_key']=list(zip(eligible.mean_event_f1,eligible['f1@0.5'],-eligible['fp@0.3'],
                          -eligible.quality_threshold,-eligible.positive_multiplier))
selected_index=max(eligible.index,key=lambda i:eligible.loc[i,'_key'])
QUALITY_SELECTED=QUALITY_TABLE.loc[selected_index].drop(labels=['_key'],errors='ignore').to_dict()
QUALITY_MULTIPLIER=float(QUALITY_SELECTED['positive_multiplier'])
QUALITY_THRESHOLD=float(QUALITY_SELECTED['quality_threshold'])
OOF_QUALITY=quality_scores[QUALITY_MULTIPLIER]
QUALITY_MODEL=rs_fit_quality(OOF_X,OOF_TARGETS,np.arange(len(OOF_X)),QUALITY_MULTIPLIER)
QUALITY_TABLE.to_csv(RS_DIR/'train_oof_quality_candidates.csv',index=False)
joblib.dump(QUALITY_MODEL,RS_DIR/'quality_model.joblib')
rs_json({k:(bool(v) if isinstance(v,(np.bool_,bool)) else float(v) if isinstance(v,(np.floating,float)) else int(v) if isinstance(v,(np.integer,int)) else v)
         for k,v in QUALITY_SELECTED.items()},RS_DIR/'quality_selection.json')
print('=== TRAIN-OOF QUALITY SELECTION — KHÔNG PHẢI VALIDATION SCORE ===')
display(QUALITY_TABLE.sort_values(['recall_constraint_pass','mean_event_f1'],ascending=False).head(12).round(5))
print('Selected:',QUALITY_MULTIPLIER,QUALITY_THRESHOLD,'| recall constraint PASS')

# Nested benefit prediction: every score for a fold is learned without that fold.
OOF_SHIFTS,OOF_BENEFIT,BENEFIT_MODEL,OOF_GAINS,OOF_GAIN_VALID = rs_nested_crossfit_benefit(
    OOF_X,OOF_RECORDS,OOF_TARGETS,OOF_FOLDS,TRAIN_DURATIONS)
BOUNDARY_MODEL=rs_fit_boundary(OOF_X,OOF_TARGETS,np.arange(len(OOF_X)))
quality_only,_=rs_apply(OOF_ANCHORS,OOF_RECORDS,OOF_QUALITY,QUALITY_THRESHOLD,TRAIN_DURATIONS)
quality_report=rs_report(quality_only,TRAIN_GT,TRAIN_DURATIONS,official_evaluator)
boundary_rows=[]
for threshold in RS_BENEFIT_THRESHOLDS:
    predictions,decisions=rs_apply(OOF_ANCHORS,OOF_RECORDS,OOF_QUALITY,QUALITY_THRESHOLD,TRAIN_DURATIONS,
                                   OOF_SHIFTS,OOF_BENEFIT,threshold)
    report=rs_report(predictions,TRAIN_GT,TRAIN_DURATIONS,official_evaluator)
    safe=all(report['by_theta'][theta]['tp']>=quality_report['by_theta'][theta]['tp'] for theta in ['0.3','0.5'])
    boundary_rows.append({'benefit_threshold':'disabled' if math.isinf(threshold) else threshold,
        'numeric_threshold':threshold,'boundary_constraint_pass':safe,
        'corrected_rescues':sum(d['boundary_corrected'] for d in decisions),**rs_row('train_oof',report)})
BOUNDARY_TABLE=pd.DataFrame(boundary_rows)
safe=BOUNDARY_TABLE.loc[BOUNDARY_TABLE.boundary_constraint_pass].copy()
if safe.empty:
    raise RuntimeError('Even disabled boundary arm failed identity constraint')
safe['_key']=list(zip(safe.mean_event_f1,safe['f1@0.5'],-safe['fp@0.3'],safe.numeric_threshold))
boundary_index=max(safe.index,key=lambda i:safe.loc[i,'_key'])
BENEFIT_THRESHOLD=float(BOUNDARY_TABLE.loc[boundary_index,'numeric_threshold'])
BOUNDARY_SELECTED=BOUNDARY_TABLE.loc[boundary_index].drop(labels=['_key'],errors='ignore').to_dict()
BOUNDARY_TABLE.drop(columns=['numeric_threshold']).to_csv(RS_DIR/'train_oof_boundary_candidates.csv',index=False)
joblib.dump({'boundary':BOUNDARY_MODEL,'benefit':BENEFIT_MODEL},RS_DIR/'boundary_models.joblib')
rs_json({'benefit_threshold':'disabled' if math.isinf(BENEFIT_THRESHOLD) else BENEFIT_THRESHOLD,
         'boundary_constraint_pass':bool(BOUNDARY_SELECTED['boundary_constraint_pass']),
         'train_oof_mean_event_f1':float(BOUNDARY_SELECTED['mean_event_f1'])},RS_DIR/'boundary_selection.json')
print('\n=== TRAIN-OOF BOUNDARY SELECTION — KHÔNG PHẢI VALIDATION SCORE ===')
display(BOUNDARY_TABLE.drop(columns=['numeric_threshold']).round(5))
print('Selected benefit threshold:','disabled' if math.isinf(BENEFIT_THRESHOLD) else BENEFIT_THRESHOLD)

# Serialization replay before any six-model validation feature is read.
quality_reloaded=joblib.load(RS_DIR/'quality_model.joblib')
boundary_reloaded=joblib.load(RS_DIR/'boundary_models.joblib')
np.testing.assert_array_equal(QUALITY_MODEL.predict(OOF_X),quality_reloaded.predict(OOF_X))
np.testing.assert_array_equal(BOUNDARY_MODEL.predict(OOF_X),boundary_reloaded['boundary'].predict(OOF_X))
rs_json({'status':'FROZEN','quality_multiplier':QUALITY_MULTIPLIER,'quality_threshold':QUALITY_THRESHOLD,
         'benefit_threshold':'disabled' if math.isinf(BENEFIT_THRESHOLD) else BENEFIT_THRESHOLD,
         'quality_sha256':rs_sha(RS_DIR/'quality_model.joblib'),
         'boundary_sha256':rs_sha(RS_DIR/'boundary_models.joblib'),
         'fit_split':'train OOF only','validation_accessed':False},RS_DIR/'frozen_refiner.json')
print('Refiner frozen + serialized replay PASS. Bắt đầu cell sau mới đọc six-model validation.')
