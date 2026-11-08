RATE_HZ = 50.
PRED_COLUMNS = ['stream_id','t_start','t_end','score']
spec = importlib.util.spec_from_file_location('rs_official_evaluator', DATA_ROOT/'src/abc2027/evaluate.py')
official_evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official_evaluator)


def rs_durations(split):
    output = {}
    for path in sorted((DATA_ROOT/'streams'/split).glob('stream_*.h5')):
        sid = f'{split}_{int(path.stem.split("_")[-1]):02d}'
        with h5py.File(path,'r') as handle:
            shape = handle['cir'].shape
            if len(shape)!=3 or shape[0]!=3 or shape[2]!=368:
                raise ValueError('CIR schema mismatch')
            if np.asarray(handle['radar_serials']).tolist()!=[29171,29444,30722]:
                raise ValueError('Radar order mismatch')
            n=int(shape[1])
            if not np.allclose(np.asarray(handle['t']).reshape(-1),np.arange(n)/RATE_HZ,rtol=0,atol=1e-5):
                raise ValueError('Timestamp mismatch')
        output[sid]=n/RATE_HZ
    return output


TRAIN_DURATIONS, VAL_DURATIONS = rs_durations('train'), rs_durations('val')
GROUND = official_evaluator.load_ground_truth(DATA_ROOT/'streams_events.csv',ignore_flagged=True)
TRAIN_GT = [g for g in GROUND if g['stream_id'] in TRAIN_DURATIONS]
VAL_GT = [g for g in GROUND if g['stream_id'] in VAL_DURATIONS]
events = pd.read_csv(DATA_ROOT/'streams_events.csv')
if (len(TRAIN_DURATIONS),len(VAL_DURATIONS),sum(not g['ignore'] for g in TRAIN_GT),
    sum(not g['ignore'] for g in VAL_GT)) != (13,5,186,67):
    raise ValueError('Unexpected data release')

# Minimal official-contract smoke check.
toy_gt=[{'stream_id':'toy','t_start':1.,'t_end':2.,'ignore':False},
        {'stream_id':'toy','t_start':4.,'t_end':5.,'ignore':True}]
toy_pred=[{'stream_id':'toy','t_start':1.,'t_end':2.,'score':.9,'t_alarm':None},
          {'stream_id':'toy','t_start':5.5,'t_end':6.,'score':.8,'t_alarm':None},
          {'stream_id':'toy','t_start':8.,'t_end':9.,'score':.7,'t_alarm':None}]
toy=official_evaluator.evaluate(toy_gt,toy_pred,{'toy':10.})
assert all((r['tp'],r['fp'],r['fn'],r['n_ignored_predictions'])==(1,1,0,1)
           for r in toy['by_theta'].values())
print('Official evaluator contract: PASS | train 186 evaluable | val 67 evaluable')

# Verify only required prior-study artifacts; unused checkpoints are not silently trusted.
oof_completion=json.loads((OOF_SOURCE/'completion.json').read_text(encoding='utf-8'))
if oof_completion.get('status')!='COMPLETE':
    raise ValueError('OOF source is incomplete')
oof_manifest=json.loads((OOF_SOURCE/'output_manifest.json').read_text(encoding='utf-8'))['sha256']
oof_required=(['completion.json','protocol.json','refiner_manifest.json','oof_proposals.csv',
               'oof_targets_TRAIN_ONLY.csv','fold_source_overlap_AUDIT_ONLY.csv']+
              [f'fold{i}/features.npz' for i in range(3)]+
              [f'descriptors_full_train/{name}' for name in ['preprocessing.json']+
               [f'val_{i:02d}.npy' for i in range(5)]])
for name in oof_required:
    path=rs_child(OOF_SOURCE,name)
    if name not in oof_manifest or not path.is_file() or rs_sha(path)!=oof_manifest[name]:
        raise IOError('OOF artifact mismatch: '+name)

OOF_POOL=pd.read_csv(OOF_SOURCE/'oof_proposals.csv')
target_frame=pd.read_csv(OOF_SOURCE/'oof_targets_TRAIN_ONLY.csv',keep_default_na=False)
OOF_TARGETS=[]
for row in target_frame.to_dict('records'):
    row['keep']=str(row['keep']).lower() in {'true','1'}
    row['boundary']=str(row['boundary']).lower() in {'true','1'}
    row['gt_key']=None if row['gt_key'] in ('','nan') else row['gt_key']
    for key in ['iou','quality','delta_start','delta_end']:
        row[key]=float(row[key])
    OOF_TARGETS.append(row)
xs=[]
for fold in range(3):
    with np.load(OOF_SOURCE/f'fold{fold}/features.npz',allow_pickle=False) as saved:
        xs.append(saved['x'].copy())
OOF_X=np.concatenate(xs)
feature_manifest=json.loads((OOF_SOURCE/'refiner_manifest.json').read_text(encoding='utf-8'))
OOF_FEATURES=feature_manifest['features']
if len(OOF_POOL)!=len(OOF_TARGETS) or len(OOF_POOL)!=len(OOF_X):
    raise ValueError('OOF row alignment mismatch')
if list(sorted(OOF_POOL['fold'].unique())) != [0,1,2] or not OOF_POOL.stream_id.str.startswith('train_').all():
    raise ValueError('Expected three train-only OOF folds')
if not np.isfinite(OOF_X).all() or OOF_X.shape[1]!=len(OOF_FEATURES):
    raise ValueError('Invalid OOF features')
fold_overlap=pd.read_csv(OOF_SOURCE/'fold_source_overlap_AUDIT_ONLY.csv')

RS_PROTOCOL = {
    'version':'recall_safe_six_model_v1','implementation_sha256':RS_IMPLEMENTATION_SHA256,
    'created_utc':datetime.now(timezone.utc).isoformat(),'oof_source':str(OOF_SOURCE),
    'anchor_bundle':str(ANCHOR_BUNDLE),'objective':'official mean event F1 @.1/.3/.5',
    'quality_models':{'positive_multipliers':list(RS_MULTIPLIERS),'thresholds':list(RS_QUALITY_THRESHOLDS)},
    'quality_constraint':'train OOF TP@.3 and TP@.5 >= ceil(95% of unfiltered rescue)',
    'boundary_gain_thresholds':['disabled' if math.isinf(v) else v for v in RS_BENEFIT_THRESHOLDS],
    'boundary_constraint':'train OOF TP@.3 and TP@.5 not below selected quality-only arm',
    'anchor_policy':'preserve every historical 0.83204 interval and its ordering; anchors outrank additions',
    'proposal_policy':'six-model old E35 + context D08 + 75/25 blend E35; exact dedup; reject anchor overlap; rescue NMS .30',
    'feature_policy':'no GT/type/dataset/source/stream identity/absolute timestamp in X',
    'validation_policy':'models and thresholds frozen first; val only final development comparison',
    'limits':['stream OOF is not source-disjoint','train selection is not nested CV performance',
              'two-model OOF to six-model deployment distribution shift','development repeatedly inspected'],
    'automatic_promotion':False,'test_submission':False,
}
rs_json(RS_PROTOCOL,RS_DIR/'protocol_before_model_selection.json')
rs_json({'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,
         'pandas':pd.__version__,'sklearn':sklearn.__version__},RS_DIR/'runtime.json')
rs_json(RS_NOTEBOOK_BACKUP,RS_DIR/'RUN_ALL_BACKUP.ipynb')
(RS_DIR/'recall_safe_core.py').write_text(RS_CORE_SOURCE,encoding='utf-8')
print(f'OOF source verified: {len(OOF_POOL)} proposals × {OOF_X.shape[1]} features')
display(fold_overlap)
print('Protocol saved BEFORE model/threshold fitting. Validation not loaded into learning functions.')
