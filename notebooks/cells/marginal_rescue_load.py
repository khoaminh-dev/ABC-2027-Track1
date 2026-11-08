RATE_HZ=50.
PRED_COLUMNS=['stream_id','t_start','t_end','score']
spec=importlib.util.spec_from_file_location('mr_official_evaluator',DATA_ROOT/'src/abc2027/evaluate.py')
official_evaluator=importlib.util.module_from_spec(spec);spec.loader.exec_module(official_evaluator)


def mr_durations(split):
    output={}
    for path in sorted((DATA_ROOT/'streams'/split).glob('stream_*.h5')):
        sid=f'{split}_{int(path.stem.split("_")[-1]):02d}'
        with h5py.File(path,'r') as handle:
            shape=handle['cir'].shape;n=int(shape[1])
            if shape[0]!=3 or shape[2]!=368 or np.asarray(handle['radar_serials']).tolist()!=[29171,29444,30722]:
                raise ValueError('CIR/radar schema mismatch')
            if not np.allclose(np.asarray(handle['t']).reshape(-1),np.arange(n)/RATE_HZ,rtol=0,atol=1e-5):
                raise ValueError('Timestamp mismatch')
        output[sid]=n/RATE_HZ
    return output


TRAIN_DURATIONS,VAL_DURATIONS=mr_durations('train'),mr_durations('val')
GROUND=official_evaluator.load_ground_truth(DATA_ROOT/'streams_events.csv',ignore_flagged=True)
TRAIN_GT=[g for g in GROUND if g['stream_id'] in TRAIN_DURATIONS]
VAL_GT=[g for g in GROUND if g['stream_id'] in VAL_DURATIONS]
events=pd.read_csv(DATA_ROOT/'streams_events.csv')
if (len(TRAIN_DURATIONS),len(VAL_DURATIONS),sum(not g['ignore'] for g in TRAIN_GT),sum(not g['ignore'] for g in VAL_GT))!=(13,5,186,67):
    raise ValueError('Unexpected data release')

completion=json.loads((OOF_SOURCE/'completion.json').read_text(encoding='utf-8'))
if completion.get('status')!='COMPLETE': raise ValueError('OOF source incomplete')
manifest=json.loads((OOF_SOURCE/'output_manifest.json').read_text(encoding='utf-8'))['sha256']
oof_required=(['completion.json','protocol.json','refiner_manifest.json','oof_proposals.csv',
               'oof_targets_TRAIN_ONLY.csv','fold_source_overlap_AUDIT_ONLY.csv']+
              [f'fold{i}/features.npz' for i in range(3)]+
              [f'descriptors_full_train/{name}' for name in ['preprocessing.json']+
               [f'val_{i:02d}.npy' for i in range(5)]])
for name in oof_required:
    path=mr_child(OOF_SOURCE,name)
    if name not in manifest or not path.is_file() or mr_sha(path)!=manifest[name]:
        raise IOError('OOF artifact mismatch: '+name)
OOF_POOL=pd.read_csv(OOF_SOURCE/'oof_proposals.csv')
xs=[]
for fold in range(3):
    with np.load(OOF_SOURCE/f'fold{fold}/features.npz',allow_pickle=False) as saved: xs.append(saved['x'].copy())
OOF_X=np.concatenate(xs)
OOF_FEATURES=json.loads((OOF_SOURCE/'refiner_manifest.json').read_text(encoding='utf-8'))['features']
if len(OOF_POOL)!=len(OOF_X) or OOF_X.shape[1]!=len(OOF_FEATURES) or not np.isfinite(OOF_X).all():
    raise ValueError('OOF alignment/schema mismatch')
OOF_RECORDS=[]
for row in OOF_POOL.to_dict('records'):
    OOF_RECORDS.append({**row,'stream_id':str(row['stream_id']),'t_start':float(row['t_start']),
        't_end':float(row['t_end']),'score':float(row['score']),'from_old':int(row['from_old']),
        'from_context':int(row['from_context']),'from_blend':int(row['from_blend']),'fold':int(row['fold'])})
OOF_ANCHORS=[{'stream_id':e['stream_id'],'t_start':e['t_start'],'t_end':e['t_end'],'score':e['score']}
             for e in OOF_RECORDS if e['from_blend']==1]
OOF_RESCUE_INDEX=mr_rescue_indices(OOF_ANCHORS,OOF_RECORDS)
OOF_RESCUES=[OOF_RECORDS[i] for i in OOF_RESCUE_INDEX]
OOF_RESCUE_X=OOF_X[OOF_RESCUE_INDEX]
OOF_RESCUE_FOLDS=np.asarray([e['fold'] for e in OOF_RESCUES],int)
if not len(OOF_RESCUES) or sorted(set(OOF_RESCUE_FOLDS.tolist()))!=[0,1,2]:
    raise ValueError('Missing rescue candidates/folds')

MR_TARGETS=mr_marginal_targets(OOF_ANCHORS,OOF_RESCUES,TRAIN_GT,TRAIN_DURATIONS,official_evaluator)
target_table=pd.DataFrame([{**e,**t} for e,t in zip(OOF_RESCUES,MR_TARGETS)])
target_table.to_csv(MR_DIR/'train_oof_marginal_targets.csv',index=False)
target_summary=pd.DataFrame([{'proposals':len(MR_TARGETS),
    'helpful_any_threshold':sum(t['gain_mean']>0 for t in MR_TARGETS),
    'fp_all_thresholds':sum(t['fp_mean']==1 for t in MR_TARGETS),
    'ignored_all_thresholds':sum(t['ignored_mean']==1 for t in MR_TARGETS),
    'unique_gained_gt@0.3':len({t['gained_gt@0.3'] for t in MR_TARGETS if t['gained_gt@0.3']}),
    **{f'individual_tp_labels@{theta:.1f}':sum(t[f'gain@{theta:.1f}'] for t in MR_TARGETS)
       for theta in MR_THETAS}}])

MR_PROTOCOL={'version':'marginal_rescue_six_model_v1','implementation_sha256':MR_IMPLEMENTATION_SHA256,
    'created_utc':datetime.now(timezone.utc).isoformat(),'oof_source':str(OOF_SOURCE),'anchor_bundle':str(ANCHOR_BUNDLE),
    'target':'official one-candidate marginal TP/FP/ignored against lower-ranked frozen blend OOF anchors',
    'positive_multipliers':list(MR_POSITIVE_MULTIPLIERS),'fp_penalties':list(MR_FP_PENALTIES),
    'thresholds':['all' if np.isneginf(v) else v for v in MR_THRESHOLDS],
    'constraint':f'keep >= ceil({MR_RESCUE_RECALL_FRACTION} * all-rescue additional TP) at .3 and .5',
    'deployment_anchor':'all intervals of historical 0.83204; immutable and ranked before rescue',
    'candidate_overlap':'reject positive overlap with anchor; among rescue keep highest predicted utility per overlap cluster',
    'validation_use':'only after final models/config frozen','automatic_promotion':False,
    'limits':['stream OOF not source-disjoint','train meta-selection not unbiased CV','two-to-six-model feature shift','development reused']}
mr_json(MR_PROTOCOL,MR_DIR/'protocol_before_selection.json')
mr_json({'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,
         'pandas':pd.__version__,'sklearn':sklearn.__version__},MR_DIR/'runtime.json')
mr_json(MR_NOTEBOOK_BACKUP,MR_DIR/'RUN_ALL_BACKUP.ipynb')
(MR_DIR/'marginal_rescue_core.py').write_text(MR_CORE_SOURCE,encoding='utf-8')
print(f'OOF verified: {len(OOF_RECORDS)} total → {len(OOF_RESCUES)} non-anchor rescue candidates')
display(target_summary)
print('Protocol and marginal targets saved before model/config selection. No validation used.')
