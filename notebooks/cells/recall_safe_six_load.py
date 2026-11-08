# The refiner must already be frozen before this cell is allowed to read validation probabilities.
frozen=json.loads((RS_DIR/'frozen_refiner.json').read_text(encoding='utf-8'))
if frozen.get('status')!='FROZEN' or frozen.get('validation_accessed') is not False:
    raise ValueError('Refiner was not frozen train-only')
if rs_sha(RS_DIR/'quality_model.joblib')!=frozen['quality_sha256'] or \
   rs_sha(RS_DIR/'boundary_models.joblib')!=frozen['boundary_sha256']:
    raise IOError('Frozen refiner changed')

# Verify the complete deployable historical bundle (six checkpoints + postprocessor artifacts).
anchor_manifest=json.loads((ANCHOR_BUNDLE/'artifact_manifest.json').read_text(encoding='utf-8'))['sha256']
for i,(name,digest) in enumerate(anchor_manifest.items(),1):
    path=rs_child(ANCHOR_BUNDLE,name)
    if not path.is_file() or rs_sha(path)!=digest:
        raise IOError('Six-model bundle mismatch: '+name)
    if i%20==0:
        print(f'Anchor manifest {i}/{len(anchor_manifest)} verified')
policy=json.loads((ANCHOR_BUNDLE/'selected_policy.json').read_text(encoding='utf-8'))
if policy.get('version')!='event_fusion_rescue_v1' or policy.get('candidate')!='blend_rescue_dual_moderate':
    raise ValueError('Unexpected historical anchor policy')
ANCHORS=official_evaluator.validate_predictions(ANCHOR_BUNDLE/'validation_predictions.csv',VAL_DURATIONS)
ANCHOR_REPORT=rs_report(ANCHORS,VAL_GT,VAL_DURATIONS,official_evaluator)
if ANCHOR_REPORT!=policy['report'] or not np.isclose(ANCHOR_REPORT['ranking_score']['f1_mean'],.83204,atol=5e-6):
    raise ValueError('Historical 0.83204 anchor no longer reproduces')

base=ANCHOR_BUNDLE/'base_models'
base_manifest=json.loads((base/'artifact_manifest.json').read_text(encoding='utf-8'))['sha256']
pipeline=json.loads((base/'pipeline.json').read_text(encoding='utf-8'))
old_members,context_members=[],[]
for member in pipeline['members']:
    path=rs_child(base,member['checkpoint'])
    relative=path.relative_to(base).as_posix()
    if relative not in base_manifest or rs_sha(path)!=base_manifest[relative] or rs_sha(path)!=member['sha256']:
        raise IOError('Member checkpoint mismatch')
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    probabilities={sid:tensor.numpy().copy() for sid,tensor in checkpoint['probabilities'].items()}
    if set(probabilities)!=set(VAL_DURATIONS):
        raise ValueError('Member validation streams mismatch')
    for sid,array in probabilities.items():
        n=round(VAL_DURATIONS[sid]*RATE_HZ)
        if array.shape!=(n,) or not np.isfinite(array).all() or ((array<0)|(array>1)).any():
            raise ValueError('Invalid member probability')
    (context_members if checkpoint['model_config'].get('use_context',False) else old_members).append(probabilities)
if len(old_members)!=4 or len(context_members)!=2:
    raise ValueError('Expected 4 old + 2 context members')


def rs_average(members,weights):
    return {sid:sum(w*m[sid].astype(np.float64) for w,m in zip(weights,members)).astype(np.float32)
            for sid in sorted(VAL_DURATIONS)}


SIX_PROBABILITIES={'old':rs_average(old_members,[.25]*4),
                   'context':rs_average(context_members,[.5]*2)}
expected_weights=[float(m['weight']) for m in pipeline['members']]
if sorted(expected_weights)!=sorted([.1875]*4+[.125]*2):
    raise ValueError('Unexpected six-model blend weights')

# Descriptor arrays are label-free and standardized with the full TRAIN scaler saved by notebook 05.
descriptor_dir=OOF_SOURCE/'descriptors_full_train'
descriptor_meta=json.loads((descriptor_dir/'preprocessing.json').read_text(encoding='utf-8'))
if set(descriptor_meta['fit_ids'])!=set(TRAIN_DURATIONS) or set(descriptor_meta['predict_ids'])!=set(VAL_DURATIONS):
    raise ValueError('Descriptor scaler split mismatch')
VAL_DESCRIPTORS={}
for sid in sorted(VAL_DURATIONS):
    path=descriptor_dir/(sid+'.npy')
    if rs_sha(path)!=descriptor_meta['descriptor_hashes'][sid]:
        raise IOError('Descriptor hash mismatch: '+sid)
    values=np.load(path,allow_pickle=False)
    if values.shape!=(round(VAL_DURATIONS[sid]*RATE_HZ),129) or not np.isfinite(values).all():
        raise ValueError('Descriptor alignment mismatch')
    VAL_DESCRIPTORS[sid]=ctx_standardize(values,descriptor_meta['scaler'])

SIX_POOL=or_pool(SIX_PROBABILITIES,decode_probabilities)
SIX_X,six_names=or_features(SIX_POOL,SIX_PROBABILITIES,VAL_DESCRIPTORS)
if six_names!=OOF_FEATURES:
    raise ValueError('Train/deployment feature schema mismatch')
QUALITY_MODEL=joblib.load(RS_DIR/'quality_model.joblib')
boundary_payload=joblib.load(RS_DIR/'boundary_models.joblib')
VAL_QUALITY=np.clip(QUALITY_MODEL.predict(SIX_X),0,1)
VAL_SHIFTS=np.clip(boundary_payload['boundary'].predict(SIX_X),-RS_MAX_SHIFT_S,RS_MAX_SHIFT_S)
VAL_BENEFIT=boundary_payload['benefit'].predict(np.concatenate([SIX_X,VAL_SHIFTS],axis=1))
if not all(np.isfinite(a).all() for a in [VAL_QUALITY,VAL_SHIFTS,VAL_BENEFIT]):
    raise ValueError('Nonfinite frozen-refiner output')
pd.DataFrame(SIX_POOL).assign(quality=VAL_QUALITY,delta_start=VAL_SHIFTS[:,0],
    delta_end=VAL_SHIFTS[:,1],predicted_boundary_benefit=VAL_BENEFIT).to_csv(
        RS_DIR/'six_model_proposals_with_frozen_scores.csv',index=False)
print(f'PASS: anchor 0.83204, six checkpoints, {len(SIX_POOL)} proposals, descriptors and frozen refiner.')
print('Không dùng validation label trong probability, feature, quality hoặc boundary prediction.')
