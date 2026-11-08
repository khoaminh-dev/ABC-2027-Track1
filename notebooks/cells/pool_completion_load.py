DEEP_MANIFEST = json.loads((DEEP_RUN/'output_manifest.json').read_text(encoding='utf-8'))
for i,(name,digest) in enumerate(DEEP_MANIFEST['sha256'].items(),1):
    if audit_sha(audit_child(DEEP_RUN,name)) != digest:
        raise IOError(f'Deep audit artifact changed: {name}')
    if i%25==0:
        print(f'Deep audit verified {i}/{len(DEEP_MANIFEST["sha256"])} files')
deep_completion=json.loads((DEEP_RUN/'completion.json').read_text(encoding='utf-8'))
deep_source=json.loads((DEEP_RUN/'source_verification.json').read_text(encoding='utf-8'))
if deep_completion['status']!='COMPLETE' or deep_completion['selected']!=PA_SELECTED:
    raise ValueError('Incomplete or mismatched deep audit')
if deep_source['source_output_manifest_sha256']!=audit_sha(FUSION_RUN/'output_manifest.json'):
    raise ValueError('Deep audit and fusion run differ')
if deep_source['composition_sha256']!=COMPOSITION_SHA:
    raise ValueError('Composition differs from deep audit')
PC_PREVIOUS=pd.read_csv(DEEP_RUN/'proposal_features_with_outcomes_AUDIT_ONLY.csv')
PC_GT_ALL=pd.read_csv(DEEP_RUN/'all_gt_matches_and_relative_boundaries.csv')
PC_GT=PC_GT_ALL.loc[PC_GT_ALL.candidate.eq(PA_SELECTED)].copy()
if PC_GT.duplicated(['stream_id','event_id','tiou']).any():
    raise ValueError('Duplicate GT audit identity')
for theta in [.1,.3,.5,.7]:
    gr,_=pa_match_rows(PA_PREDICTIONS[PA_SELECTED],VAL_GT,VAL_DURATIONS,official_evaluator,theta)
    actual=pd.DataFrame(gr)[['stream_id','t_start','t_end','tp','pred_start','pred_end','matched_tiou']]
    previous=PC_GT.loc[PC_GT.tiou.eq(theta),actual.columns]
    cols=['stream_id','t_start','t_end']
    pd.testing.assert_frame_equal(actual.sort_values(cols).reset_index(drop=True),previous.sort_values(cols).reset_index(drop=True),check_dtype=False,atol=1e-7,rtol=1e-7)
PC_PREV_FN=pd.read_csv(DEEP_RUN/'all_fn_geometry_and_gate_opportunities_NOT_oracle.csv')
PC_PREV_FN['tiou']=pd.to_numeric(PC_PREV_FN['tiou'],errors='raise').astype(float)
PC_PREV_FN['best_pool_tiou']=pd.to_numeric(PC_PREV_FN['best_pool_tiou'],errors='raise').astype(float)
PC_TRACES={}
for sid,n in frames.items():
    path=DEEP_RUN/f'signal_traces/{sid}.npz'
    if path.relative_to(DEEP_RUN).as_posix() not in DEEP_MANIFEST['sha256']:
        raise ValueError('Trace not covered by source manifest')
    with np.load(path,allow_pickle=False) as f:
        PC_TRACES[sid]={k:f[k].copy() for k in f.files}
    expected={'rms':(n,3,2),'band_log_energy':(n,3,2,4),'motion_centroid':(n,3),
              'motion_entropy':(n,3),'raw_band_mean':(n,3,4)}
    for k,shape in expected.items():
        if PC_TRACES[sid][k].shape!=shape or np.isinf(PC_TRACES[sid][k]).any():
            raise ValueError(f'Invalid trace shape/value {sid}/{k}')
        if k!='motion_centroid' and not np.isfinite(PC_TRACES[sid][k]).all():
            raise ValueError('Unexpected trace NaN')
print('PASS: deep audit/source linkage, same-GT matching and cached real-CIR traces. Không tính lại CIR.')
