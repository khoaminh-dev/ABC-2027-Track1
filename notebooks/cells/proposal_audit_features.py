# Read each published stream continuously. Do not reset EMA at crops, joins or GT.
import time
PA_TRACES = {}
rms = np.asarray(pipeline['train_rms'], np.float64)
EMA_ALPHA = -np.expm1(-1./(50*pipeline['preprocess']['ema_tau_s']))
signal_directory = AUDIT_DIR / 'signal_traces'
signal_directory.mkdir(exist_ok=True)
for sid in sorted(frames):
    state = previous = None
    chunks, last_log = {}, time.monotonic()
    print(f'{sid}: đọc CIR thật và tính trace liên tục ({frames[sid]:,} frames)')
    with h5py.File(raw_paths[sid], 'r') as handle:
        for start in range(0, frames[sid], 2048):
            stop = min(frames[sid], start+2048)
            raw = handle['cir'][:, start:stop]
            block, state, previous = feature_chunk(raw, state, previous)
            reduced = pa_signal_reduce(raw, block, rms)
            for name, values in reduced.items():
                chunks.setdefault(name, []).append(values)
            if time.monotonic()-last_log > 20:
                print(f'  {sid}: {stop:,}/{frames[sid]:,}')
                last_log = time.monotonic()
    PA_TRACES[sid] = {name: np.concatenate(values, axis=0) for name, values in chunks.items()}
    np.savez_compressed(signal_directory / f'{sid}.npz', **PA_TRACES[sid])
    print(f'{sid}: trace saved; RMS/train RMS không phải SNR; centroid là range-bin chuẩn hóa, không phải tọa độ cơ thể.')

feature_rows = []
for row in PA_PROPOSALS.to_dict('records'):
    sid, a, b = row['stream_id'], row['t_start'], row['t_end']
    values = pa_probability_features(sid, a, b, PROBABILITIES, [MEMBERS[k] for k in context_ids])
    values.update(pa_signal_features(PA_TRACES[sid], a, b))
    feature_rows.append({'proposal_id': row['proposal_id'], **values})
feature_columns = list(pa_probability_features(next(iter(frames)), 0, min(.2, next(iter(VAL_DURATIONS.values()))),
                                              PROBABILITIES, [MEMBERS[k] for k in context_ids]))
feature_columns += list(pa_signal_features(PA_TRACES[next(iter(frames))], 0, min(.2, next(iter(VAL_DURATIONS.values())))))
PA_FEATURES_ONLY = pd.DataFrame(feature_rows, columns=['proposal_id']+feature_columns)
PA_FEATURES_ONLY.to_csv(AUDIT_DIR / 'proposal_features_LABEL_FREE.csv', index=False)
# Attach labels/metadata AFTER extraction. Never feed this diagnostic join into training.
PA_FEATURE_AUDIT = PA_PROPOSALS.merge(PA_FEATURES_ONLY, on='proposal_id', how='left', validate='one_to_one')
PA_FEATURE_AUDIT.to_csv(AUDIT_DIR / 'proposal_features_with_outcomes_AUDIT_ONLY.csv', index=False)
feature_manifest = {
    'fixed_rate_hz': 50, 'proposal_context_seconds_each_side': 2, 'member_active_threshold_diagnostic_only': .35,
    'features': feature_columns, 'uses_gt_as_feature_input': False, 'uses_composition_as_feature_input': False,
    'train_rms_source': str(BUNDLE_DIR / 'pipeline.json'), 'fit_new_scaler': False,
    'peak_lag_note': 'Argmax may be unstable for saturated plateaus; interpret only with peak_lag_supported and onset/offset.',
    'centroid_note': 'Squared frame-difference energy centroid in normalized bin index; not physical velocity or body position.',
    'raw_profile_note': 'Signed four-band mean change may cancel structure; diagnostic only, not a posture label.',
    'signal_context_note': 'Pre/post windows may contain other falls/ignore/motion; never assumed clean background.',
    'relationship_to_existing_context': 'Energy/profile features partly overlap existing context; added dimension is proposal-centered shape and member timing; no gain claimed.',
}
audit_json(feature_manifest, AUDIT_DIR / 'feature_dictionary.json')
summary_columns = ['duration_s', 'joint_fraction', 'activation_jaccard', 'exclusive_fraction',
                   'onset_disagreement_s', 'offset_disagreement_s', 'member_abs_difference',
                   'joint_longest_run_s', 'context_variation_per_s', 'context_active_runs',
                   'r0_profile_pre_post_change', 'r1_profile_pre_post_change', 'r2_profile_pre_post_change']
summary_rows = []
# Mean-context proposals only: do not mix pool duplicates or single-member-only
# intervals into a purported comparison of gate behavior.
mean_proposals = PA_FEATURE_AUDIT.loc[PA_FEATURE_AUDIT.origins.str.split('|').map(lambda items: 'context_mean_D08' in items)]
for (decision, context_status), group in mean_proposals.groupby(['selected_decision', 'context_status_0.3'], dropna=False):
    for feature in summary_columns:
        v = group[feature].dropna()
        summary_rows.append({'decision': decision, 'context_standalone_status_03': context_status, 'proposals': len(group),
                             'feature': feature, 'valid_values': len(v), 'median': v.median(),
                             'q25': v.quantile(.25) if len(v) else np.nan, 'q75': v.quantile(.75) if len(v) else np.nan})
PA_FEATURE_SUMMARY = pd.DataFrame(summary_rows, columns=['decision', 'context_standalone_status_03', 'proposals', 'feature', 'valid_values', 'median', 'q25', 'q75'])
PA_FEATURE_SUMMARY.to_csv(AUDIT_DIR / 'feature_descriptives_NOT_threshold_selection.csv', index=False)
# Member complementarity on the SAME GT: official matching, not maxima inside GT.
member_gt = []
for idx, key in enumerate(context_ids):
    predictions = [p for sid, values in sorted(MEMBERS[key].items()) for p in decode_probabilities(values, sid, 50, EF_DECODERS['D08'])]
    write_and_score_events(predictions, VAL_GT, VAL_DURATIONS, AUDIT_DIR / f'diagnostic_context_member{idx}_D08.csv')
    predictions = official_evaluator.validate_predictions(AUDIT_DIR / f'diagnostic_context_member{idx}_D08.csv', VAL_DURATIONS)
    for theta in [.3, .5]:
        gr, _ = pa_match_rows(predictions, VAL_GT, VAL_DURATIONS, official_evaluator, theta)
        member_gt.extend(dict(g, member=idx) for g in gr)
mg = pd.DataFrame(member_gt)
pair = mg.pivot(index=['stream_id', 't_start', 't_end', 'tiou'], columns='member', values='tp').reset_index().rename(columns={0: 'member0_tp', 1: 'member1_tp'})
pair['outcome'] = np.select([pair.member0_tp.eq(1)&pair.member1_tp.eq(1), pair.member0_tp.eq(1), pair.member1_tp.eq(1)],
                             ['both_match', 'member0_only', 'member1_only'], default='neither_match')
pair.to_csv(AUDIT_DIR / 'member_complementarity_same_gt_NOT_ensemble.csv', index=False)
PA_MEMBER_COUNTS = pair.groupby(['tiou', 'outcome']).size().rename('events').reset_index()
PA_MEMBER_COUNTS.to_csv(AUDIT_DIR / 'member_complementarity_counts.csv', index=False)
pair_with_meta=pair.merge(PA_SELECTED_GT[['stream_id','t_start','t_end','tiou','event_id','fall_type','dataset']],
                          on=['stream_id','t_start','t_end','tiou'],validate='one_to_one')
pair_with_meta.to_csv(AUDIT_DIR/'member_complementarity_by_gt_type_dataset.csv',index=False)
pair_with_meta.groupby(['tiou','fall_type','outcome']).size().rename('events').reset_index().to_csv(
    AUDIT_DIR/'member_complementarity_counts_by_type.csv',index=False)
print('=== CÁC CA HAI MEMBER BỔ SUNG CHO NHAU — CÙNG GT, KHÔNG PHẢI ĐIỂM ENSEMBLE ===')
display(PA_MEMBER_COUNTS)
print('Features đã lưu. Không fit classifier, không quét threshold, không dùng nhãn validation để tạo rule mới.')
