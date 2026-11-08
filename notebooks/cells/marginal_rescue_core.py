"""Train-only marginal-value learning for proposals outside a frozen anchor."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

MR_POSITIVE_MULTIPLIERS = (1.0, 3.0, 6.0)
MR_FP_PENALTIES = (0.25, 0.5, 1.0, 2.0)
MR_THRESHOLDS = (float('-inf'), -0.50, -0.25, 0.0, 0.10, 0.20, 0.30, 0.40)
MR_RESCUE_RECALL_FRACTION = 0.80
MR_THETAS = (0.1, 0.3, 0.5)


class MRConstantRegressor:
    def __init__(self, value):
        self.value=float(value)

    def predict(self, x):
        return np.full(len(x),self.value,np.float64)


def mr_overlap(a,b):
    return min(float(a['t_end']),float(b['t_end']))>max(float(a['t_start']),float(b['t_start']))


def mr_rank_anchors(anchors):
    order=sorted(range(len(anchors)),key=lambda i:(-float(anchors[i]['score']),i))
    rank={idx:.5+.5*(len(anchors)-position)/(len(anchors)+1) for position,idx in enumerate(order)}
    return [{**event,'score':rank[i]} for i,event in enumerate(anchors)]


def mr_rescue_indices(anchors,pool):
    """Candidates are exact pool rows with no positive overlap with any frozen anchor."""
    return np.asarray([i for i,event in enumerate(pool)
        if not any(event['stream_id']==anchor['stream_id'] and mr_overlap(event,anchor) for anchor in anchors)],int)


def mr_ready(events):
    return [{**event,'t_alarm':event.get('t_alarm')} for event in events]


def mr_report(events,ground,durations,evaluator):
    return evaluator.evaluate(ground,mr_ready(events),durations)


def mr_stream_matches(events,ground,duration,evaluator,theta):
    matched=evaluator._match_stream(ground,mr_ready(events),theta)
    return {(g['stream_id'],float(g['t_start']),float(g['t_end']))
            for _,j,_ in matched['pairs'] for g in [matched['scored'][j]]}


def mr_marginal_targets(anchors,candidates,ground,durations,evaluator):
    """Official one-candidate-at-a-time increments against a lower-ranked fixed anchor."""
    ranked=mr_rank_anchors(anchors)
    by_stream={sid:[a for a in ranked if a['stream_id']==sid] for sid in durations}
    gt_by_stream={sid:[g for g in ground if g['stream_id']==sid] for sid in durations}
    base={}
    base_match={}
    for sid in durations:
        base[sid]=mr_report(by_stream[sid],gt_by_stream[sid],{sid:durations[sid]},evaluator)
        for theta in MR_THETAS:
            base_match[sid,theta]=mr_stream_matches(by_stream[sid],gt_by_stream[sid],durations[sid],evaluator,theta)
    targets=[]
    for event in candidates:
        sid=event['stream_id']
        proposal={**event,'score':.49}
        report=mr_report(by_stream[sid]+[proposal],gt_by_stream[sid],{sid:durations[sid]},evaluator)
        gains=[];fps=[];ignored=[];gained_keys=[]
        for theta in MR_THETAS:
            key=f'{theta:.1f}'
            gains.append(report['by_theta'][key]['tp']-base[sid]['by_theta'][key]['tp'])
            fps.append(report['by_theta'][key]['fp']-base[sid]['by_theta'][key]['fp'])
            ignored.append(report['by_theta'][key]['n_ignored_predictions']-
                           base[sid]['by_theta'][key]['n_ignored_predictions'])
            after=mr_stream_matches(by_stream[sid]+[proposal],gt_by_stream[sid],durations[sid],evaluator,theta)
            new=sorted(after-base_match[sid,theta])
            gained_keys.append('' if not new else f'{new[0][0]}:{new[0][1]}:{new[0][2]}')
        if any(v not in (0,1) for v in gains+fps+ignored):
            raise AssertionError('One proposal changed an official count by more than one')
        if any(g+f+i!=1 for g,f,i in zip(gains,fps,ignored)):
            raise AssertionError('Proposal was not exactly TP, FP or ignored')
        targets.append({'gain_mean':float(np.mean(gains)),'fp_mean':float(np.mean(fps)),
            'ignored_mean':float(np.mean(ignored)),
            **{f'gain@{theta:.1f}':int(value) for theta,value in zip(MR_THETAS,gains)},
            **{f'fp@{theta:.1f}':int(value) for theta,value in zip(MR_THETAS,fps)},
            'gained_gt@0.3':gained_keys[1]})
    return targets


def mr_duplicate_weights(targets):
    counts={}
    for target in targets:
        key=target['gained_gt@0.3']
        if key: counts[key]=counts.get(key,0)+1
    return np.asarray([1./counts[t['gained_gt@0.3']] if t['gained_gt@0.3'] in counts else 1.
                       for t in targets],np.float64)


def mr_fit_models(x,targets,indices,positive_multiplier):
    indices=np.asarray(indices,int)
    gain=np.asarray([t['gain_mean'] for t in targets],np.float64)
    cost=np.asarray([t['fp_mean'] for t in targets],np.float64)
    if len(indices)<20 or not (gain[indices]>0).any() or not (cost[indices]>0).any():
        raise ValueError('Insufficient marginal TP/FP proposals')
    base_weight=mr_duplicate_weights(targets)[indices]
    gain_weight=base_weight*np.where(gain[indices]>0,float(positive_multiplier),1.)
    def fit(y,weight,seed):
        if np.all(y==y[0]): return MRConstantRegressor(y[0])
        model=ExtraTreesRegressor(n_estimators=240,max_depth=6,min_samples_leaf=6,
            max_features=.8,random_state=seed,n_jobs=1)
        model.fit(x[indices],y,sample_weight=weight)
        return model
    return {'gain':fit(gain[indices],gain_weight,2027),
            'fp':fit(cost[indices],base_weight,3407)}


def mr_crossfit(x,targets,folds,positive_multiplier):
    folds=np.asarray(folds,int)
    gain=np.full(len(x),np.nan);cost=np.full(len(x),np.nan)
    for held in sorted(set(folds.tolist())):
        train,test=np.flatnonzero(folds!=held),np.flatnonzero(folds==held)
        models=mr_fit_models(x,targets,train,positive_multiplier)
        gain[test]=models['gain'].predict(x[test])
        cost[test]=models['fp'].predict(x[test])
    if not np.isfinite(gain).all() or not np.isfinite(cost).all():
        raise ValueError('Incomplete marginal cross-fitting')
    return np.clip(gain,0,1),np.clip(cost,0,1)


def mr_apply(anchors,candidates,utility,threshold):
    if len(candidates)!=len(utility): raise ValueError('Candidate score mismatch')
    anchors=mr_rank_anchors(anchors)
    accepted=[];decisions=[]
    chosen=[i for i,value in enumerate(utility) if value>=threshold]
    chosen.sort(key=lambda i:(-float(utility[i]),candidates[i]['stream_id'],
                              float(candidates[i]['t_start']),i))
    for i in range(len(candidates)):
        decisions.append({'proposal':i,'stream_id':candidates[i]['stream_id'],
            't_start':float(candidates[i]['t_start']),'t_end':float(candidates[i]['t_end']),
            'marginal_utility':float(utility[i]),'threshold':'all' if np.isneginf(threshold) else float(threshold),
            'decision':'utility_reject' if i not in chosen else 'pending'})
    for rank,i in enumerate(chosen):
        event=candidates[i]
        if any(event['stream_id']==other['stream_id'] and mr_overlap(event,other) for other in accepted):
            decisions[i]['decision']='rescue_overlap_reject'
            continue
        decisions[i]['decision']='accepted'
        accepted.append({**event,'score':.49*(len(chosen)-rank)/(len(chosen)+1)})
    return anchors+accepted,decisions


def mr_result_row(name,report):
    p=report['by_theta']['0.3']
    return {'candidate':name,'mean_event_f1':report['ranking_score']['f1_mean'],
        **{f'f1@{theta}':report['by_theta'][theta]['f1'] for theta in ['0.1','0.3','0.5','0.7']},
        'tp@0.3':p['tp'],'fp@0.3':p['fp'],'fn@0.3':p['fn'],
        'fa_per_hour@0.3':p['false_alarms_per_hour'],
        'start_median_abs_s@0.3':p['start_error_median_abs'],
        'end_mae_s@0.3':p['end_error_mean_abs'],'ignored_predictions@0.3':p['n_ignored_predictions']}


def mr_official_key(report):
    p=report['by_theta']['0.3']
    return (report['ranking_score']['f1_mean'],report['by_theta']['0.5']['f1'],-p['fp'])
