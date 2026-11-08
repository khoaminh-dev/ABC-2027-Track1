"""Synthetic contracts for recall-safe meta-learning; no real-data score claim."""
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import sys
import io
from contextlib import redirect_stdout

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tmp/training08_testdeps'))
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_recall_safe_refiner import ROOT, DESTINATION, sources, read


def main():
    code=sources()
    notebook=json.loads(DESTINATION.read_text(encoding='utf-8'))
    assert [''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']==code
    for source in code: ast.parse(source)
    protected={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'notebooks').rglob('*.ipynb')}
    # Backup remains a runnable, finite self-contained notebook after restoration.
    boot={}
    exec(compile(ast.Module(body=ast.parse(code[0]).body[:4],type_ignores=[]),'backup','exec'),boot)
    backup=boot['RS_NOTEBOOK_BACKUP']
    boot2={}
    exec(compile(ast.Module(body=ast.parse(''.join(backup['cells'][0]['source'])).body[:4],type_ignores=[]),'backup2','exec'),boot2)
    assert backup==boot2['RS_NOTEBOOK_BACKUP'] and len(backup['cells'])==5
    for cell in backup['cells']: ast.parse(''.join(cell['source']))

    evaluator_spec=importlib.util.spec_from_file_location('official',ROOT/'data/src/abc2027/evaluate.py')
    evaluator=importlib.util.module_from_spec(evaluator_spec)
    evaluator_spec.loader.exec_module(evaluator)
    ns=dict(np=np,pd=pd,math=math,ExtraTreesRegressor=ExtraTreesRegressor,Ridge=Ridge,
            make_pipeline=make_pipeline,StandardScaler=StandardScaler)
    exec(read('recall_safe_core.py'),ns)
    rng=np.random.default_rng(11)
    pool,targets,features,folds,ground,durations=[],[],[],[],[],{}
    for fold in range(3):
        sid=f'train_{fold:02d}'
        durations[sid]=500.
        # 24 fixed blend anchors.
        for j in range(24):
            start=2.+j*6
            gt=dict(stream_id=sid,t_start=start+.10,t_end=start+1.30,ignore=False)
            ground.append(gt)
            pool.append(dict(stream_id=sid,t_start=start,t_end=start+1.4,score=.9,
                             from_old=1,from_context=0,from_blend=1,fold=fold))
            targets.append(dict(keep=True,iou=.8,quality=1.,boundary=True,
                delta_start=.10,delta_end=-.10,gt_key=f'{sid}:{gt["t_start"]}:{gt["t_end"]}'))
            features.append(np.r_[.9,.2,rng.normal(size=18)])
            folds.append(fold)
        # 18 positive rescues outside anchor intervals, varied boundary direction.
        for j in range(18):
            start=180.+j*5
            ds=.30 if j%3 else -.25
            de=-.20 if j%4 else .25
            gt=dict(stream_id=sid,t_start=start+ds,t_end=start+1.4+de,ignore=False)
            ground.append(gt)
            pool.append(dict(stream_id=sid,t_start=start,t_end=start+1.4,score=.6,
                             from_old=j%2,from_context=1,from_blend=0,fold=fold))
            iou=ns['rs_tiou'](pool[-1],gt)
            targets.append(dict(keep=True,iou=iou,quality=float(np.mean([iou>=v for v in [.1,.3,.5]])),
                boundary=iou>=.3,delta_start=ds,delta_end=de,
                gt_key=f'{sid}:{gt["t_start"]}:{gt["t_end"]}'))
            features.append(np.r_[.72+rho(rng,.03),ds+rho(rng,.1),rng.normal(size=18)])
            folds.append(fold)
        # 24 hard/obvious negatives; one ignored zone is excluded from fitting.
        for j in range(24):
            start=300.+j*4
            pool.append(dict(stream_id=sid,t_start=start,t_end=start+1.,score=.4,
                             from_old=0,from_context=1,from_blend=0,fold=fold))
            targets.append(dict(keep=j!=0,iou=0.,quality=0.,boundary=False,
                                delta_start=0.,delta_end=0.,gt_key=None))
            features.append(np.r_[.15+rho(rng,.04),rho(rng,.1),rng.normal(size=18)])
            folds.append(fold)
    x=np.asarray(features,np.float64)
    folds=np.asarray(folds)
    # All held quality and benefit scores are finite and reproducible.
    q=ns['rs_crossfit_quality'](x,targets,folds,3.)
    q2=ns['rs_crossfit_quality'](x,targets,folds,3.)
    np.testing.assert_array_equal(q,q2)
    shifts,benefit,bmodel,gains,valid=ns['rs_nested_crossfit_benefit'](x,pool,targets,folds,durations)
    assert np.isfinite(shifts).all() and np.isfinite(benefit).all() and valid.sum()>30
    assert not any('val_' in t.get('gt_key','') for t in targets if t.get('gt_key'))
    anchors=ns['rs_anchor_from_oof'](pool)
    predictions,decisions=ns['rs_apply'](anchors,pool,q,.25,durations,shifts,benefit,0.)
    report=ns['rs_report'](predictions,ground,durations,evaluator)
    assert 0<=report['ranking_score']['f1_mean']<=1
    assert all(0<=e['t_start']<e['t_end']<=durations[e['stream_id']] for e in predictions)
    assert all(not ns['rs_overlap'](e,a) for e in predictions[len(anchors):] for a in predictions[:len(anchors)]
               if e['stream_id']==a['stream_id'])
    # Deliberate shifted rescue cannot invade an anchor; correction rolls back.
    invade=[dict(stream_id='train_00',t_start=150.,t_end=151.,score=.8,from_old=1,from_context=1,from_blend=0)]
    fixed_anchor=[dict(stream_id='train_00',t_start=151.1,t_end=152.,score=.9)]
    pred,decision=ns['rs_apply'](fixed_anchor,invade,np.array([.9]),.1,durations,
                                 np.array([[1.,1.]]),np.array([1.]),0.)
    assert not decision[0]['boundary_corrected'] and decision[0]['decision']=='accepted'
    # Anchor intervals/order stay exact except documented score reranking.
    ranked=ns['rs_rank_anchors'](fixed_anchor)
    assert [(p['t_start'],p['t_end']) for p in ranked]==[(151.1,152.)]
    assert ns['rs_apply']([],[],np.array([]),0.,durations)==([],[])
    with tempfile.TemporaryDirectory(prefix='rs_test_') as tmp:
        run=Path(tmp)
        path=run/'models.joblib'
        payload={'q':ns['rs_fit_quality'](x,targets,np.arange(len(x)),3.),
                 'b':ns['rs_fit_boundary'](x,targets,np.arange(len(x))),'g':bmodel}
        joblib.dump(payload,path)
        restored=joblib.load(path)
        np.testing.assert_array_equal(payload['q'].predict(x),restored['q'].predict(x))
        np.testing.assert_array_equal(payload['b'].predict(x),restored['b'].predict(x))
        def save_json(payload,path):
            Path(path).write_text(json.dumps(payload,allow_nan=False),encoding='utf-8')
        def sha(path):
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        fit_ns={**ns,'OOF_POOL':pd.DataFrame(pool),'OOF_X':x,'OOF_TARGETS':targets,
                'TRAIN_DURATIONS':durations,'TRAIN_GT':ground,'official_evaluator':evaluator,
                'RS_DIR':run,'rs_json':save_json,'rs_sha':sha,'joblib':joblib,'display':lambda value:None}
        with redirect_stdout(io.StringIO()): exec(read('recall_safe_fit.py'),fit_ns)
        frozen=json.loads((run/'frozen_refiner.json').read_text())
        assert frozen['status']=='FROZEN' and frozen['validation_accessed'] is False
        assert pd.read_csv(run/'train_oof_quality_candidates.csv').recall_constraint_pass.any()
        assert pd.read_csv(run/'train_oof_boundary_candidates.csv').boundary_constraint_pass.any()
        # Execute the actual final reporting cell on a synthetic frozen validation set.
        tree=ast.parse(read('event_fusion_core.py'))
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='ef_gt_status')
        exec(compile(ast.Module(body=[node],type_ignores=[]),'ef_gt_status','exec'),fit_ns)
        rename=lambda sid:sid.replace('train_','val_')
        val_pool=[{**event,'stream_id':rename(event['stream_id'])} for event in pool]
        val_gt=[{**event,'stream_id':rename(event['stream_id'])} for event in ground]
        val_durations={rename(sid):duration for sid,duration in durations.items()}
        val_anchors=[{**event,'stream_id':rename(event['stream_id'])} for event in anchors]
        fit_ns.update(ANCHORS=val_anchors,SIX_POOL=val_pool,VAL_QUALITY=fit_ns['OOF_QUALITY'],
            VAL_SHIFTS=fit_ns['OOF_SHIFTS'],VAL_BENEFIT=fit_ns['OOF_BENEFIT'],
            VAL_DURATIONS=val_durations,VAL_GT=val_gt,
            events=pd.DataFrame(val_gt).assign(fall_type='Chute04'),PRED_COLUMNS=['stream_id','t_start','t_end','score'],
            ANCHOR_REPORT=fit_ns['rs_report'](val_anchors,val_gt,val_durations,evaluator),RUN_ID='synthetic')
        with redirect_stdout(io.StringIO()): exec(read('recall_safe_report.py'),fit_ns)
        complete=json.loads((run/'completion.json').read_text())
        assert complete['status']=='COMPLETE' and complete['anchor_matches_preserved_all_thresholds']
        assert len(pd.read_csv(run/'all_results.csv'))==4
    # Structural leakage guards for the actual notebook.
    assert 'VAL_GT' not in code[2] and 'SIX_POOL' not in code[2] and 'ANCHOR_BUNDLE' not in code[2]
    assert code[3].index("frozen_refiner.json") < code[3].index("artifact_manifest.json")
    assert "raise AssertionError(f'{name} lost historical anchor matches" in code[4]
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==digest for p,digest in protected.items())
    print('PASS syntax, backup roundtrip, deterministic 3-fold quality, nested boundary-benefit, official evaluator')
    print('PASS anchor immutability/overlap rollback, empty proposals, serialization, structural val-after-freeze guards')
    print('No real-data score claimed.')


def rho(rng,scale):
    return float(rng.normal(scale=scale))


if __name__=='__main__': main()
