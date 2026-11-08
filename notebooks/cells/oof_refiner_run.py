# Protocol is persisted before any new model training or validation scoring.
train_ids=sorted(cache_index.loc[cache_index.split.eq('train'),'stream_id'].tolist())
val_ids=sorted(cache_index.loc[cache_index.split.eq('val'),'stream_id'].tolist())
assert len(train_ids)==13 and len(val_ids)==5 and set(train_ids).isdisjoint(val_ids)
shuffled=np.asarray(train_ids).copy()
np.random.default_rng(2027).shuffle(shuffled)
OR_FOLDS=[sorted(a.tolist()) for a in np.array_split(shuffled,3)]
OR_MODEL_CONFIG=copy.deepcopy(MODEL_CONFIG)
or_contract=dict(version='stream_oof_refiner_v1',implementation=OR_IMPLEMENTATION_SHA256,
    config=OR_CONFIG,folds=OR_FOLDS,model=OR_MODEL_CONFIG,
    raw_hashes=IGN_RAW_HASHES,metadata={n:ign_file_sha(DATA_ROOT/n) for n in
         ['streams_events.csv','streams_composition.csv','src/abc2027/evaluate.py']},
    decoder=OR_DECODERS,arms=list(OR_ARMS),neural_selection='fixed epoch 20, no val or held selection',
    refiner='ExtraTrees quality, Ridge boundary; fixed .45 threshold; NMS .30; shift clip 1s',
    isolation='stream OOF, NOT source-disjoint OOF; repeated paths audited, not inputs',
    validation_use='one final development comparison; never loss/sampler/scaler/refiner fit',
    reference_run=str(OR_REFERENCE))
OR_KEY=hashlib.sha256(json.dumps(or_contract,sort_keys=True).encode()).hexdigest()[:20]
OR_DIR=DATA_ROOT.parent/'training_studies'/('stream_oof_refiner_'+OR_KEY)
OR_DIR.mkdir(parents=True,exist_ok=True)
(OR_DIR/'reduced').mkdir(exist_ok=True)
if (OR_DIR/'protocol.json').exists() and json.loads((OR_DIR/'protocol.json').read_text())!=or_contract:
    raise ValueError('Study protocol mismatch')
ign_json_save(or_contract,OR_DIR/'protocol.json')
ign_json_save(dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                   sklearn=sklearn.__version__,cuda=torch.version.cuda),OR_DIR/'runtime.json')
ign_json_save(OR_NOTEBOOK_BACKUP,OR_DIR/'RUN_ALL_BACKUP.ipynb')
(OR_DIR/'refiner_core.py').write_text(OR_CORE_SOURCE,encoding='utf-8')
overlap_rows=[]
for fold,held in enumerate(OR_FOLDS):
    fit=sorted(set(train_ids)-set(held))
    a=composition.loc[composition.stream_id.isin(fit),'source_key']
    b=composition.loc[composition.stream_id.isin(held),'source_key']
    overlap_rows.append(dict(fold=fold,fit_streams=len(fit),held_streams=len(held),
                             shared_source_paths=len(set(a)&set(b))))
pd.DataFrame(overlap_rows).to_csv(OR_DIR/'fold_source_overlap_AUDIT_ONLY.csv',index=False)
print('Study:',OR_DIR)
display(pd.DataFrame(overlap_rows))
print('8 models × 20 epochs. Stream OOF only; NOT source-independent CV. No val in training.')

OR_OOF_POOL,OR_OOF_TARGETS,OR_OOF_X=[],[],[]
OR_FEATURE_NAMES=None
for fold,held in enumerate(OR_FOLDS):
    fit=sorted(set(train_ids)-set(held))
    probabilities,descriptors=or_train_pair(fit,held,f'fold{fold}')
    pool=or_pool(probabilities,decode_probabilities)
    x,names=or_features(pool,probabilities,descriptors)
    targets=or_targets(pool,[g for g in gt_records if g['stream_id'] in held])
    if not len(pool):
        raise RuntimeError('Empty held-out proposal pool; inspect detector training before refiner')
    if OR_FEATURE_NAMES is None: OR_FEATURE_NAMES=names
    assert names==OR_FEATURE_NAMES
    for e in pool: e['fold']=fold
    pd.DataFrame(pool).to_csv(OR_DIR/f'fold{fold}/proposals.csv',index=False)
    pd.DataFrame(targets).to_csv(OR_DIR/f'fold{fold}/targets_TRAIN_ONLY.csv',index=False)
    or_save_npz(OR_DIR/f'fold{fold}/features.npz',x=x)
    OR_OOF_POOL.extend(pool)
    OR_OOF_TARGETS.extend(targets)
    OR_OOF_X.append(x)
    print(f'Fold {fold}: {len(pool)} proposals | positive quality {sum(t["quality"]>0 for t in targets)} | ignored excluded {sum(not t["keep"] for t in targets)}')
    del probabilities,descriptors,x
    gc.collect()
OR_OOF_X=np.concatenate(OR_OOF_X)
OR_REFINER=or_fit(OR_OOF_X,OR_OOF_TARGETS,OR_FEATURE_NAMES)
pd.DataFrame(OR_OOF_POOL).to_csv(OR_DIR/'oof_proposals.csv',index=False)
pd.DataFrame(OR_OOF_TARGETS).to_csv(OR_DIR/'oof_targets_TRAIN_ONLY.csv',index=False)
pd.DataFrame(dict(feature=OR_FEATURE_NAMES,importance=OR_REFINER['quality'].feature_importances_)).sort_values(
    'importance',ascending=False).to_csv(OR_DIR/'quality_feature_importance_TRAIN_ONLY.csv',index=False)
pending=OR_DIR/'refiner.pending.joblib'
joblib.dump(OR_REFINER,pending)
pending.replace(OR_DIR/'refiner.joblib')
ign_json_save(dict(status='FIT_COMPLETE',fit_split='train',proposals=len(OR_OOF_POOL),
                   features=OR_FEATURE_NAMES,sha256=ign_file_sha(OR_DIR/'refiner.joblib'),
                   oof_scope='held stream, repeated source paths possible'),OR_DIR/'refiner_manifest.json')
print('Refiner trained and frozen BEFORE full-train/validation inference.')

# Two full-train models use the same architecture, seed, schedule and last epoch
# as fold models. No transfer from historical val-selected checkpoints.
OR_VAL_PROB,OR_VAL_CONTEXT=or_train_pair(train_ids,val_ids,'full_train')
OR_VAL_POOL=or_pool(OR_VAL_PROB,decode_probabilities)
OR_VAL_X,or_names=or_features(OR_VAL_POOL,OR_VAL_PROB,OR_VAL_CONTEXT)
if len(OR_VAL_POOL) and or_names!=OR_FEATURE_NAMES:
    raise AssertionError('Feature schema changed at validation')
print('Full-train models finished; next cell evaluates frozen ablations.')
