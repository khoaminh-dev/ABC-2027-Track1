"""Train-only proposal supervision and label-free deployment postprocessing."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

OR_DECODERS = {
    "D08": dict(high_threshold=.35, low_threshold=.20, merge_gap_s=.20,
                min_duration_s=.60, score="mean_probability_over_final_interval"),
    "E35": dict(high_threshold=.80, low_threshold=.30, merge_gap_s=.40,
                min_duration_s=.20, score="mean_probability_over_final_interval"),
}
OR_ARMS = ("pool_control", "quality_only", "boundary_only", "quality_boundary")


def or_iou(a, b):
    intersection = max(0., min(a['t_end'], b['t_end']) - max(a['t_start'], b['t_start']))
    return intersection / max(1e-12, a['t_end']-a['t_start'] + b['t_end']-b['t_start']-intersection)


def or_pool(probabilities, decode, rate=50.):
    """Deduplicate exact frame intervals; retain every provenance bit, not GT."""
    if set(probabilities) != {'old', 'context'} or set(probabilities['old']) != set(probabilities['context']):
        raise ValueError('Expected aligned old/context probabilities')
    pool = {}
    for sid in sorted(probabilities['old']):
        old, context = (np.asarray(probabilities[k][sid]) for k in ['old', 'context'])
        if old.ndim != 1 or old.shape != context.shape or not len(old):
            raise ValueError('Probability alignment')
        if any(not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() for p in [old, context]):
            raise ValueError('Invalid probabilities')
        families = {'old': old, 'context': context, 'blend': .75*old+.25*context}
        for family, decoder in [('old','E35'), ('context','D08'), ('blend','E35')]:
            for e in decode(families[family], sid, rate, OR_DECODERS[decoder]):
                key = (sid, round(e['t_start']*rate), round(e['t_end']*rate))
                if key not in pool:
                    pool[key] = {**e, 'from_old': 0, 'from_context': 0, 'from_blend': 0}
                pool[key]['from_'+family] = 1
                pool[key]['score'] = max(pool[key]['score'], e['score'])
    return [pool[k] for k in sorted(pool)]


def or_features(pool, probabilities, descriptors, rate=50.):
    """Only predicted intervals, probability and continuous signal descriptors.

    No absolute time, stream ID, fall type, dataset/source or labels in X.
    Context is already standardized using the corresponding fold TRAIN scaler.
    """
    rows, names = [], None
    for event in pool:
        sid = event['stream_id']
        old, context = probabilities['old'][sid], probabilities['context'][sid]
        n = len(old)
        a, b = round(event['t_start']*rate), round(event['t_end']*rate)
        if not 0 <= a < b <= n:
            raise ValueError('Invalid proposal interval')
        row = {'duration_s': (b-a)/rate, **{k: event[k] for k in ['from_old','from_context','from_blend']}}
        for label, p in [('old',old), ('context',context), ('blend',.75*old+.25*context)]:
            segment = p[a:b]
            for stat, value in [('mean',segment.mean()), ('max',segment.max()), ('std',segment.std()),
                                ('q25',np.quantile(segment,.25)), ('q75',np.quantile(segment,.75)),
                                ('frac35',(segment>=.35).mean()), ('frac80',(segment>=.8).mean()),
                                ('first',segment[0]), ('last',segment[-1]),
                                ('peak_fraction',np.argmax(segment)/max(1,b-a-1))]:
                row[label+'_'+stat] = float(value)
            for seconds in [1, 2]:
                h = round(seconds*rate)
                pre, post = p[max(0,a-h):a], p[b:min(n,b+h)]
                row[f'{label}_pre{seconds}'] = float(pre.mean()) if len(pre) else 0.
                row[f'{label}_post{seconds}'] = float(post.mean()) if len(post) else 0.
        row['joint35'] = float(((old[a:b]>=.35)&(context[a:b]>=.35)).mean())
        row['disagreement'] = float(np.abs(old[a:b]-context[a:b]).mean())
        row['pre_coverage'] = min(a,100)/100
        row['post_coverage'] = min(n-b,100)/100
        d = descriptors[sid]
        if d.shape != (n,129):
            raise ValueError('Expected 129 aligned context features')
        # Compact predefined groups: avoid hundreds of weak dimensions on ~186 GT.
        for label, lo, hi in [('energy',0,24), ('entropy',24,30), ('radar_share',30,33),
                              ('context1',33,65), ('context2',65,97), ('context4',97,129)]:
            z = d[a:b,lo:hi]
            row[label+'_mean'] = float(z.mean())
            row[label+'_abs'] = float(np.abs(z).mean())
            row[label+'_std'] = float(z.std())
        if names is None:
            names = list(row)
        assert list(row) == names
        rows.append(list(row.values()))
    if not rows:
        return np.empty((0,0),np.float64), []
    x = np.asarray(rows,np.float64)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite verifier features')
    return x, names


def or_targets(pool, train_gt):
    """Soft localization quality, not official one-to-one TP labels.

    Best evaluable overlap first; ignored±2 s proposals with no evaluable overlap
    are excluded conservatively. Low-IoU evaluable overlaps remain training data.
    The official evaluator remains the sole source of reported event metrics.
    """
    if any(not g['stream_id'].startswith('train_') for g in train_gt) or any(
            not e['stream_id'].startswith('train_') for e in pool):
        raise ValueError('Validation must never enter refiner training')
    output = []
    for e in pool:
        scored = [g for g in train_gt if g['stream_id']==e['stream_id'] and not g['ignore']]
        overlaps = [or_iou(e,g) for g in scored]
        j = int(np.argmax(overlaps)) if overlaps else None
        iou = overlaps[j] if j is not None else 0.
        ignored = any(g['stream_id']==e['stream_id'] and g['ignore'] and
                      min(e['t_end'],g['t_end']+2)>max(e['t_start'],g['t_start']-2) for g in train_gt)
        g = scored[j] if iou>0 else None
        output.append(dict(keep=bool(iou>0 or not ignored), iou=float(iou),
                           quality=float(np.mean([iou>=t for t in [.1,.3,.5]])),
                           boundary=bool(iou>=.3),
                           delta_start=0. if g is None else float(g['t_start']-e['t_start']),
                           delta_end=0. if g is None else float(g['t_end']-e['t_end']),
                           gt_key=None if g is None else f"{g['stream_id']}:{g['t_start']}:{g['t_end']}"))
    return output


def or_fit(x, targets, names):
    keep = np.array([t['keep'] for t in targets])
    quality = np.array([t['quality'] for t in targets])
    boundary = np.array([t['boundary'] for t in targets]) & keep
    if keep.sum()<30 or boundary.sum()<15 or not (quality[keep]==0).any() or not (quality[keep]>0).any():
        raise ValueError('Insufficient OOF positive/negative/boundary proposals; no silent fallback')
    # Avoid overweighting one fall that produced multiple duplicate-like proposals.
    counts = {}
    for t in targets:
        if t['keep'] and t['gt_key']:
            counts[t['gt_key']] = counts.get(t['gt_key'],0)+1
    weight = np.array([1./counts[t['gt_key']] if t['gt_key'] in counts else 1. for t in targets])
    q = ExtraTreesRegressor(n_estimators=200, max_depth=6, min_samples_leaf=8,
                           max_features=.8, random_state=2027, n_jobs=1)
    q.fit(x[keep], quality[keep], sample_weight=weight[keep])
    b = make_pipeline(StandardScaler(), Ridge(alpha=30.))
    y = np.clip([[t['delta_start'],t['delta_end']] for t in targets],-1.,1.)
    b.fit(x[boundary],y[boundary],ridge__sample_weight=weight[boundary])
    return dict(quality=q,boundary=b,names=names,threshold=.45,nms_iou=.30,max_shift_s=1.)


def or_apply(pool, x, trained, durations, arm):
    """Four locked ablations, identical pool/NMS; no GT accepted."""
    if arm not in OR_ARMS:
        raise ValueError('Unknown ablation')
    if len(pool)!=len(x):
        raise ValueError('Pool/features mismatch')
    if not pool:
        return [], []
    quality = np.clip(trained['quality'].predict(x),0,1)
    shifts = np.clip(trained['boundary'].predict(x),-trained['max_shift_s'],trained['max_shift_s'])
    use_q, use_b = arm in ('quality_only','quality_boundary'), arm in ('boundary_only','quality_boundary')
    decisions, candidates = [], []
    for i,e in enumerate(pool):
        a,b = e['t_start'],e['t_end']
        decision = 'pending'
        if use_q and quality[i]<trained['threshold']:
            decision = 'quality_reject'
        if use_b:
            # Quantize to the original 50 Hz grid, clamp to physical stream extent.
            a = max(0., round((a+shifts[i,0])*50)/50)
            b = min(durations[e['stream_id']],round((b+shifts[i,1])*50)/50)
            if b-a<.20:
                a,b = e['t_start'],e['t_end']  # explicit safe rollback
        rank = float(quality[i]) if use_q else float(e['score'])
        decisions.append(dict(proposal=i,arm=arm,stream_id=e['stream_id'],original_start=e['t_start'],
                              original_end=e['t_end'],t_start=a,t_end=b,quality=float(quality[i]),
                              delta_start=float(shifts[i,0]),delta_end=float(shifts[i,1]),decision=decision))
        if decision=='pending':
            candidates.append((i,dict(stream_id=e['stream_id'],t_start=a,t_end=b,score=rank)))
    accepted = []
    for i,e in sorted(candidates,key=lambda z:(-z[1]['score'],z[1]['stream_id'],z[1]['t_start'],z[0])):
        if any(e['stream_id']==p['stream_id'] and or_iou(e,p)>trained['nms_iou'] for p in accepted):
            decisions[i]['decision']='nms_reject'
        else:
            decisions[i]['decision']='accepted'
            accepted.append(e)
    return accepted, decisions
