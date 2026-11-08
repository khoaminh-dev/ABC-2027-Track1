frozen=json.loads((MR_DIR/'frozen_marginal_selector.json').read_text(encoding='utf-8'))
if frozen.get('status')!='FROZEN' or frozen.get('validation_accessed') is not False or \
   mr_sha(MR_DIR/'marginal_models.joblib')!=frozen['model_sha256']:
    raise ValueError('Marginal selector not frozen or changed')

anchor_manifest=json.loads((ANCHOR_BUNDLE/'artifact_manifest.json').read_text(encoding='utf-8'))['sha256']
for i,(name,digest) in enumerate(anchor_manifest.items(),1):
    path=mr_child(ANCHOR_BUNDLE,name)
    if not path.is_file() or mr_sha(path)!=digest: raise IOError('Anchor bundle mismatch: '+name)
    if i%20==0: print(f'Anchor manifest {i}/{len(anchor_manifest)} verified')
policy=json.loads((ANCHOR_BUNDLE/'selected_policy.json').read_text(encoding='utf-8'))
if policy.get('candidate')!='blend_rescue_dual_moderate': raise ValueError('Unexpected anchor policy')
ANCHORS=official_evaluator.validate_predictions(ANCHOR_BUNDLE/'validation_predictions.csv',VAL_DURATIONS)
ANCHOR_REPORT=mr_report(ANCHORS,VAL_GT,VAL_DURATIONS,official_evaluator)
if ANCHOR_REPORT!=policy['report'] or not np.isclose(ANCHOR_REPORT['ranking_score']['f1_mean'],.83204,atol=5e-6):
    raise ValueError('Historical anchor reproduction failed')

base=ANCHOR_BUNDLE/'base_models'
base_manifest=json.loads((base/'artifact_manifest.json').read_text(encoding='utf-8'))['sha256']
pipeline=json.loads((base/'pipeline.json').read_text(encoding='utf-8'))
old_members=[];context_members=[]
for member in pipeline['members']:
    path=mr_child(base,member['checkpoint']);relative=path.relative_to(base).as_posix()
    if relative not in base_manifest or mr_sha(path)!=base_manifest[relative] or mr_sha(path)!=member['sha256']:
        raise IOError('Checkpoint mismatch')
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    probabilities={sid:tensor.numpy().copy() for sid,tensor in checkpoint['probabilities'].items()}
    if set(probabilities)!=set(VAL_DURATIONS): raise ValueError('Probability stream mismatch')
    for sid,array in probabilities.items():
        if array.shape!=(round(VAL_DURATIONS[sid]*RATE_HZ),) or not np.isfinite(array).all() or ((array<0)|(array>1)).any():
            raise ValueError('Invalid member probabilities')
    (context_members if checkpoint['model_config'].get('use_context',False) else old_members).append(probabilities)
if len(old_members)!=4 or len(context_members)!=2: raise ValueError('Expected 4 old + 2 context')


def mr_average(members,weights):
    return {sid:sum(w*m[sid].astype(np.float64) for w,m in zip(weights,members)).astype(np.float32)
            for sid in sorted(VAL_DURATIONS)}


SIX_PROBABILITIES={'old':mr_average(old_members,[.25]*4),'context':mr_average(context_members,[.5]*2)}
descriptor_dir=OOF_SOURCE/'descriptors_full_train'
descriptor_meta=json.loads((descriptor_dir/'preprocessing.json').read_text(encoding='utf-8'))
if set(descriptor_meta['fit_ids'])!=set(TRAIN_DURATIONS) or set(descriptor_meta['predict_ids'])!=set(VAL_DURATIONS):
    raise ValueError('Descriptor split mismatch')
VAL_DESCRIPTORS={}
for sid in sorted(VAL_DURATIONS):
    path=descriptor_dir/(sid+'.npy')
    if mr_sha(path)!=descriptor_meta['descriptor_hashes'][sid]: raise IOError('Descriptor hash mismatch')
    values=np.load(path,allow_pickle=False)
    if values.shape!=(round(VAL_DURATIONS[sid]*RATE_HZ),129): raise ValueError('Descriptor shape mismatch')
    VAL_DESCRIPTORS[sid]=ctx_standardize(values,descriptor_meta['scaler'])
SIX_POOL=or_pool(SIX_PROBABILITIES,decode_probabilities)
SIX_X,six_names=or_features(SIX_POOL,SIX_PROBABILITIES,VAL_DESCRIPTORS)
if six_names!=OOF_FEATURES: raise ValueError('Feature schema changed')
VAL_RESCUE_INDEX=mr_rescue_indices(ANCHORS,SIX_POOL)
VAL_RESCUES=[SIX_POOL[i] for i in VAL_RESCUE_INDEX]
VAL_RESCUE_X=SIX_X[VAL_RESCUE_INDEX]
models=joblib.load(MR_DIR/'marginal_models.joblib')
VAL_GAIN=np.clip(models['gain'].predict(VAL_RESCUE_X),0,1)
VAL_FP=np.clip(models['fp'].predict(VAL_RESCUE_X),0,1)
VAL_UTILITY=VAL_GAIN-SELECTED_FP_PENALTY*VAL_FP
if not all(np.isfinite(v).all() for v in [VAL_GAIN,VAL_FP,VAL_UTILITY]): raise ValueError('Nonfinite selector output')
pd.DataFrame(VAL_RESCUES).assign(predicted_gain=VAL_GAIN,predicted_fp=VAL_FP,
    marginal_utility=VAL_UTILITY).to_csv(MR_DIR/'six_model_rescue_candidates_frozen_scores.csv',index=False)
print(f'PASS anchor 0.83204 + six checkpoints | pool {len(SIX_POOL)} → {len(VAL_RESCUES)} non-anchor rescues.')
print('Selector đã frozen; không dùng validation label trong feature/score.')
