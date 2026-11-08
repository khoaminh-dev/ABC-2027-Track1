ANCHOR_TRAIN_REPORT=mr_report(mr_rank_anchors(OOF_ANCHORS),TRAIN_GT,TRAIN_DURATIONS,official_evaluator)
selection_rows=[];crossfit_cache={}
for multiplier in MR_POSITIVE_MULTIPLIERS:
    gain,fp=mr_crossfit(OOF_RESCUE_X,MR_TARGETS,OOF_RESCUE_FOLDS,multiplier)
    crossfit_cache[multiplier]=(gain,fp)
    for penalty in MR_FP_PENALTIES:
        utility=gain-penalty*fp
        all_predictions,all_decisions=mr_apply(OOF_ANCHORS,OOF_RESCUES,utility,float('-inf'))
        all_report=mr_report(all_predictions,TRAIN_GT,TRAIN_DURATIONS,official_evaluator)
        all_gain={theta:max(0,all_report['by_theta'][theta]['tp']-ANCHOR_TRAIN_REPORT['by_theta'][theta]['tp'])
                  for theta in ['0.3','0.5']}
        required={theta:math.ceil(MR_RESCUE_RECALL_FRACTION*all_gain[theta]) for theta in all_gain}
        for threshold in MR_THRESHOLDS:
            predictions,decisions=mr_apply(OOF_ANCHORS,OOF_RESCUES,utility,threshold)
            report=mr_report(predictions,TRAIN_GT,TRAIN_DURATIONS,official_evaluator)
            selected_gain={theta:report['by_theta'][theta]['tp']-ANCHOR_TRAIN_REPORT['by_theta'][theta]['tp']
                           for theta in required}
            # A degenerate ordering that gains no TP cannot win by selecting zero rescue.
            safe=all_gain['0.3']>0 and all(selected_gain[theta]>=required[theta] for theta in required)
            selection_rows.append({'positive_multiplier':multiplier,'fp_penalty':penalty,
                'utility_threshold':'all' if np.isneginf(threshold) else threshold,
                'numeric_threshold':threshold,'rescue_recall_constraint_pass':safe,
                'accepted_rescues':sum(d['decision']=='accepted' for d in decisions),
                'all_rescue_gain@0.3':all_gain['0.3'],'all_rescue_gain@0.5':all_gain['0.5'],
                'selected_gain@0.3':selected_gain['0.3'],'selected_gain@0.5':selected_gain['0.5'],
                **mr_result_row('train_oof',report)})
SELECTION_TABLE=pd.DataFrame(selection_rows)
safe=SELECTION_TABLE.loc[SELECTION_TABLE.rescue_recall_constraint_pass].copy()
if safe.empty: raise RuntimeError('No marginal policy satisfies rescue-specific recall; no silent relaxation')
safe['_key']=list(zip(safe.mean_event_f1,safe['f1@0.5'],-safe['fp@0.3'],
                      safe['selected_gain@0.3'],safe['selected_gain@0.5'],
                      -safe.positive_multiplier,-safe.fp_penalty))
selected_index=max(safe.index,key=lambda i:safe.loc[i,'_key'])
SELECTED=SELECTION_TABLE.loc[selected_index].to_dict()
SELECTED_MULTIPLIER=float(SELECTED['positive_multiplier'])
SELECTED_FP_PENALTY=float(SELECTED['fp_penalty'])
SELECTED_THRESHOLD=float(SELECTED['numeric_threshold'])
FINAL_MODELS=mr_fit_models(OOF_RESCUE_X,MR_TARGETS,np.arange(len(OOF_RESCUES)),SELECTED_MULTIPLIER)
OOF_GAIN,OOF_FP=crossfit_cache[SELECTED_MULTIPLIER]
OOF_UTILITY=OOF_GAIN-SELECTED_FP_PENALTY*OOF_FP
SELECTION_TABLE.drop(columns=['numeric_threshold']).to_csv(MR_DIR/'train_oof_marginal_policy_grid.csv',index=False)
joblib.dump(FINAL_MODELS,MR_DIR/'marginal_models.joblib')
mr_json({'positive_multiplier':SELECTED_MULTIPLIER,'fp_penalty':SELECTED_FP_PENALTY,
         'utility_threshold':'all' if np.isneginf(SELECTED_THRESHOLD) else SELECTED_THRESHOLD,
         'train_oof_mean_event_f1':float(SELECTED['mean_event_f1']),
         'all_rescue_gain@0.3':int(SELECTED['all_rescue_gain@0.3']),
         'selected_gain@0.3':int(SELECTED['selected_gain@0.3']),
         'rescue_recall_constraint_pass':bool(SELECTED['rescue_recall_constraint_pass'])},
        MR_DIR/'selected_train_policy.json')
print('=== MARGINAL POLICY SELECTION — TRAIN OOF, KHÔNG PHẢI VALIDATION ===')
display(SELECTION_TABLE.sort_values(['rescue_recall_constraint_pass','mean_event_f1'],ascending=False)
        .drop(columns=['numeric_threshold']).head(16).round(5))
print('Selected:',SELECTED_MULTIPLIER,SELECTED_FP_PENALTY,
      'all' if np.isneginf(SELECTED_THRESHOLD) else SELECTED_THRESHOLD)

# Exact serialization replay and freeze before any validation probability is loaded.
reloaded=joblib.load(MR_DIR/'marginal_models.joblib')
for key in ['gain','fp']:
    np.testing.assert_array_equal(FINAL_MODELS[key].predict(OOF_RESCUE_X),reloaded[key].predict(OOF_RESCUE_X))
mr_json({'status':'FROZEN','fit_split':'train OOF rescue candidates only','validation_accessed':False,
         'model_sha256':mr_sha(MR_DIR/'marginal_models.joblib'),
         'positive_multiplier':SELECTED_MULTIPLIER,'fp_penalty':SELECTED_FP_PENALTY,
         'utility_threshold':'all' if np.isneginf(SELECTED_THRESHOLD) else SELECTED_THRESHOLD},
        MR_DIR/'frozen_marginal_selector.json')
print('Marginal selector frozen + serialization replay PASS. Cell sau mới đọc six-model validation.')
