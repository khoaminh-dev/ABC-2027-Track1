"""Diagnostic features have no GT/type/ignore/composition argument."""
def pa_runs(mask):
    mask = np.asarray(mask, bool)
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def pa_union(intervals, duration):
    merged = []
    for a, b in sorted((max(0., a), min(duration, b)) for a, b in intervals if b > 0 and a < duration):
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return merged


def pa_in_intervals(t, intervals):
    return any(a <= t < b for a, b in intervals)


def pa_subtract(intervals, exclusion):
    """Subtract disjoint merged half-open zones without double-counted exposure."""
    result = []
    for a, b in intervals:
        remaining = [(a, b)]
        for x, y in exclusion:
            remaining = [(u, min(v, x)) for u, v in remaining if u < x and min(v, x) > u] + [
                (max(u, y), v) for u, v in remaining if v > y and v > max(u, y)]
        result.extend(remaining)
    return sorted(result)


def pa_probability_features(sid, start, end, families, members, rate=50.):
    n = len(families['context'][sid])
    a, b = audit_bounds(start, end, n, rate)
    if b <= a:
        raise ValueError('Empty predicted interval')
    out = {'duration_s': end-start}
    member = [np.asarray(m[sid][a:b], np.float64) for m in members]
    m0, m1 = member
    active0, active1 = m0 >= .35, m1 >= .35
    joint, union = active0 & active1, active0 | active1
    out.update(joint_fraction=float(joint.mean()), either_fraction=float(union.mean()),
               activation_jaccard=float(joint.sum()/union.sum()) if union.any() else np.nan,
               exclusive_fraction=float((active0 ^ active1).mean()),
               member_abs_difference=float(np.abs(m0-m1).mean()),
               member_peak_lag_s=abs(int(m0.argmax())-int(m1.argmax()))/rate,
               peak_lag_supported=bool(active0.any() and active1.any()))
    for i, mask in enumerate([active0, active1]):
        runs = pa_runs(mask)
        out[f'member{i}_fraction'] = float(mask.mean())
        out[f'member{i}_onset_s'] = runs[0][0]/rate if runs else np.nan
        out[f'member{i}_offset_s'] = runs[-1][1]/rate if runs else np.nan
    out['onset_disagreement_s'] = abs(out['member0_onset_s']-out['member1_onset_s'])
    out['offset_disagreement_s'] = abs(out['member0_offset_s']-out['member1_offset_s'])
    jr = pa_runs(joint)
    out['joint_longest_run_s'] = max((v-u for u, v in jr), default=0)/rate
    for family, probabilities in families.items():
        p = np.asarray(probabilities[sid], np.float64)
        segment = p[a:b]
        out.update({f'{family}_mean': float(segment.mean()), f'{family}_pmax': float(segment.max()),
                    f'{family}_p90': float(np.quantile(segment, .9)),
                    f'{family}_variation_per_s': float(np.abs(np.diff(segment)).sum()/max((b-a)/rate, 1/rate)),
                    f'{family}_active_runs': len(pa_runs(segment >= .35)),
                    f'{family}_first_quarter_mean': float(segment[:max(1, len(segment)//4)].mean()),
                    f'{family}_last_quarter_mean': float(segment[-max(1, len(segment)//4):].mean())})
        for label, lo, hi in [('pre', max(0, a-100), a), ('post', b, min(n, b+100))]:
            out[f'{family}_{label}_mean'] = float(p[lo:hi].mean()) if hi > lo else np.nan
    return out


def pa_signal_reduce(raw, feature, rms):
    raw, f = np.asarray(raw, np.float64), np.asarray(feature, np.float64)
    rms = np.asarray(rms, np.float64)
    if raw.shape != (3, len(f), 368) or f.shape[1:] != (3, 2, 368) or rms.shape != (3, 2):
        raise ValueError('Invalid signal shape')
    if not np.isfinite(raw).all() or not np.isfinite(f).all() or not np.isfinite(rms).all() or (rms <= 0).any():
        raise ValueError('Invalid signal values')
    energy = np.square(f / rms[None, :, :, None])
    motion_bins = energy[:, :, 1, :]
    mass = motion_bins.sum(-1)
    index = np.linspace(0., 1., 368)
    centroid = (motion_bins*index).sum(-1)/np.maximum(mass, 1e-12)
    centroid[mass <= 1e-12] = np.nan
    bands = energy.reshape(-1, 3, 2, 4, 92).mean(-1)
    shares = (bands[:, :, 1] + 1e-12)/(bands[:, :, 1].sum(-1, keepdims=True)+4e-12)
    return {'rms': np.sqrt(energy.mean(-1)).astype(np.float32),
            'band_log_energy': np.log1p(bands).astype(np.float32),
            'motion_centroid': centroid.astype(np.float32),
            'motion_entropy': (-(shares*np.log(shares)).sum(-1)/np.log(4)).astype(np.float32),
            'raw_band_mean': (raw.transpose(1, 0, 2).reshape(-1, 3, 4, 92).mean(-1)/rms[None, :, 0, None]).astype(np.float32)}


def pa_signal_features(trace, start, end, rate=50.):
    n = len(trace['rms'])
    a, b = audit_bounds(start, end, n, rate)
    if b <= a:
        raise ValueError('Empty signal interval')
    intervals = {'pre': (max(0, a-100), a), 'inside': (a, b), 'post': (b, min(n, b+100))}
    out = {}
    for side, (lo, hi) in intervals.items():
        out[f'{side}_coverage'] = (hi-lo)/(b-a if side == 'inside' else 100)
        for radar in range(3):
            for ch, label in enumerate(['residual', 'difference']):
                v = trace['rms'][lo:hi, radar, ch]
                out[f'r{radar}_{label}_{side}_mean'] = float(v.mean()) if len(v) else np.nan
                out[f'r{radar}_{label}_{side}_p90'] = float(np.quantile(v, .9)) if len(v) else np.nan
    for radar in range(3):
        pre, post = intervals['pre'], intervals['post']
        if pre[1] > pre[0] and post[1] > post[0]:
            before = trace['raw_band_mean'][pre[0]:pre[1], radar].mean(0)
            after = trace['raw_band_mean'][post[0]:post[1], radar].mean(0)
            out[f'r{radar}_profile_pre_post_change'] = float(np.linalg.norm(after-before))
            out[f'r{radar}_post_profile_variance'] = float(trace['raw_band_mean'][post[0]:post[1], radar].var(0).mean())
        else:
            out[f'r{radar}_profile_pre_post_change'] = np.nan
            out[f'r{radar}_post_profile_variance'] = np.nan
        center = trace['motion_centroid'][a:b, radar]
        valid = np.isfinite(center[:-1]) & np.isfinite(center[1:])
        out[f'r{radar}_centroid_total_variation'] = float(np.abs(np.diff(center))[valid].sum())
        out[f'r{radar}_centroid_valid_fraction'] = float(np.isfinite(center).mean())
        out[f'r{radar}_motion_entropy_mean'] = float(trace['motion_entropy'][a:b, radar].mean())
    return out


def pa_match_rows(predictions, ground, durations, evaluator, theta):
    gt_rows, pred_rows = [], []
    for sid in sorted(durations):
        gt = [g for g in ground if g['stream_id'] == sid]
        pred = [p for p in predictions if p['stream_id'] == sid]
        result = evaluator._match_stream(gt, pred, theta)
        by_gt = {j: (i, tiou) for i, j, tiou in result['pairs']}
        by_pred = {i: (j, tiou) for i, j, tiou in result['pairs']}
        ignore = [[g['t_start']-evaluator.IGNORE_MARGIN_S, g['t_end']+evaluator.IGNORE_MARGIN_S] for g in gt if g['ignore']]
        for j, g in enumerate(result['scored']):
            p = pred[by_gt[j][0]] if j in by_gt else None
            gt_rows.append({**g, 'tiou': theta, 'tp': int(p is not None),
                'matched_tiou': by_gt[j][1] if p else np.nan,
                'pred_start': p['t_start'] if p else np.nan, 'pred_end': p['t_end'] if p else np.nan})
        for i, p in enumerate(pred):
            best = max((evaluator.temporal_iou(p['t_start'], p['t_end'], g['t_start'], g['t_end']) for g in result['scored']), default=0.)
            ignored = any(min(p['t_end'], b) > max(p['t_start'], a) for a, b in ignore)
            status = 'TP' if i in by_pred else 'IGNORED' if ignored else 'FP'
            reason = 'matched' if i in by_pred else 'ignored' if ignored else 'competition' if best >= theta else 'overlap_low_tiou' if best > 0 else 'no_evaluable_overlap'
            pred_rows.append({**p, 'tiou': theta, 'status': status, 'reason': reason, 'best_gt_tiou': best,
                              'matched_gt_start': result['scored'][by_pred[i][0]]['t_start'] if i in by_pred else np.nan})
        assert sum(r['status'] == 'FP' for r in pred_rows if r['stream_id'] == sid) == result['false_positive']
    return gt_rows, pred_rows
