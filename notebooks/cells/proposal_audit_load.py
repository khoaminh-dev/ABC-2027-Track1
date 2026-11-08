if not (FUSION_RUN / 'completion.json').is_file():
    raise FileNotFoundError('Cần run fusion hoàn tất; không dùng run dở dang.')
completion = json.loads((FUSION_RUN / 'completion.json').read_text(encoding='utf-8'))
if completion.get('status') != 'COMPLETE':
    raise ValueError('Source run incomplete')
SOURCE_MANIFEST = json.loads((FUSION_RUN / 'output_manifest.json').read_text(encoding='utf-8'))
for i, (name, digest) in enumerate(SOURCE_MANIFEST['sha256'].items(), 1):
    if audit_sha(audit_child(FUSION_RUN, name)) != digest:
        raise IOError(f'Fusion output changed: {name}')
    if i % 25 == 0:
        print(f'Fusion manifest: {i}/{len(SOURCE_MANIFEST["sha256"])} files verified')
PA_SELECTED = completion['selected']
PA_RULE = json.loads((FUSION_RUN / 'selected_event_pipeline/selected_policy.json').read_text(encoding='utf-8'))
if PA_RULE['candidate'] != PA_SELECTED:
    raise ValueError('Selected rule mismatch')
PA_REPORTS, PA_PREDICTIONS = {}, {}
saved_table = pd.read_csv(FUSION_RUN / 'all_9_candidates.csv')
expected_names = set(NATIVE + [p['id'] for p in ef_plan()])
if set(saved_table.candidate) != expected_names or len(saved_table) != 9:
    raise ValueError('Expected the locked nine source candidates')
for name in saved_table.candidate:
    pred = official_evaluator.validate_predictions(FUSION_RUN / (name + '.csv'), VAL_DURATIONS)
    report = official_evaluator.evaluate(VAL_GT, pred, VAL_DURATIONS)
    stored = json.loads((FUSION_RUN / (name + '_report.json')).read_text(encoding='utf-8'))
    if report != stored:
        raise AssertionError(f'Official report mismatch: {name}')
    np.testing.assert_allclose(report['ranking_score']['f1_mean'], saved_table.loc[saved_table.candidate.eq(name), 'mean_event_f1'].iloc[0], rtol=0, atol=1e-12)
    PA_REPORTS[name], PA_PREDICTIONS[name] = report, pred
if PA_REPORTS[PA_SELECTED] != PA_RULE['report']:
    raise ValueError('Selected report mismatch')
policy = next((p for p in ef_plan() if p['id'] == PA_SELECTED), None)
if policy is None:
    raise ValueError('This audit expects a selected rescue policy, not a control')
PA_ANCHOR = policy['anchor'] + '__E35'
reproduced, decisions = ef_predictions(PROBABILITIES, [MEMBERS[k] for k in context_ids], policy)
write_and_score_events(reproduced, VAL_GT, VAL_DURATIONS, AUDIT_DIR / 'selected_replayed.csv')
replayed = official_evaluator.validate_predictions(AUDIT_DIR / 'selected_replayed.csv', VAL_DURATIONS)
if replayed != PA_PREDICTIONS[PA_SELECTED]:
    raise AssertionError('Cached replay changed predictions')
PA_DECISIONS = pd.DataFrame(decisions, columns=EF_DECISION_COLUMNS)
prior_decisions = pd.read_csv(FUSION_RUN / 'every_context_proposal_decision.csv')
prior_decisions = prior_decisions.loc[prior_decisions.candidate.eq(PA_SELECTED)].reset_index(drop=True)
pd.testing.assert_frame_equal(PA_DECISIONS.reset_index(drop=True), prior_decisions[EF_DECISION_COLUMNS], check_dtype=False, atol=1e-7, rtol=1e-7)
PA_DECISIONS.to_csv(AUDIT_DIR / 'selected_decisions_verified.csv', index=False)
composition_path = DATA_ROOT / 'streams_composition.csv'
if not composition_path.is_file():
    raise FileNotFoundError('Cần streams_composition.csv để audit biên ghép; không dùng làm input model.')
COMPOSITION_SHA = audit_sha(composition_path)
composition = pd.read_csv(composition_path)
required = {'stream_id', 'segment_id', 'kind', 't_start', 't_end'}
if not required.issubset(composition):
    raise ValueError('Composition schema mismatch')
composition = composition.loc[composition.stream_id.isin(frames)].copy()
JOIN_ZONES, joins = {}, []
for sid, duration in sorted(VAL_DURATIONS.items()):
    rows = composition.loc[composition.stream_id.eq(sid)].sort_values(['t_start', 't_end']).to_dict('records')
    if not rows:
        raise ValueError(f'Missing composition for {sid}')
    for row in rows:
        if not np.isfinite([row['t_start'], row['t_end']]).all() or not 0 <= row['t_start'] < row['t_end'] <= duration + .04:
            raise ValueError('Invalid source segment time')
    regions = []
    for prev, nxt in zip(rows, rows[1:]):
        a, b = sorted([float(prev['t_end']), float(nxt['t_start'])])
        regions.append((a-2, b+2))
        joins.append({'stream_id': sid, 'left_segment': prev['segment_id'], 'right_segment': nxt['segment_id'],
                      'join_start': a, 'join_end': b, 'gap_signed_s': nxt['t_start']-prev['t_end'],
                      'left_kind': prev['kind'], 'right_kind': nxt['kind']})
    JOIN_ZONES[sid] = pa_union(regions, duration)
pd.DataFrame(joins).to_csv(AUDIT_DIR / 'composition_joins_AUDIT_ONLY.csv', index=False)
audit_json({'source_run': str(FUSION_RUN), 'selected': PA_SELECTED, 'report': PA_REPORTS[PA_SELECTED],
            'composition_sha256': COMPOSITION_SHA, 'composition_in_training_inputs': False,
            'source_output_manifest_sha256': audit_sha(FUSION_RUN / 'output_manifest.json'),
            'raw_hashes_verified': VERIFY_VAL_RAW_HASHES, 'optimizer_steps': 0,
            'new_threshold_search': False}, AUDIT_DIR / 'source_verification.json')
print('PASS: source manifest, all nine official reports, selected replay and proposal decisions.')
print('Chỉ audit; không chọn lại winner:', PA_SELECTED)
display(pd.DataFrame([metric_row(n, PA_REPORTS[n]) for n in [PA_ANCHOR, 'context__D08', PA_SELECTED]]).round(5))
