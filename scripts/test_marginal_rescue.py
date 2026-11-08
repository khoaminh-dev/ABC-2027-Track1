"""Synthetic end-to-end contracts for notebook 07; no real-data score claim."""
import ast
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tmp/training08_testdeps'))
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from build_marginal_rescue import ROOT,DESTINATION,sources,read


def main():
    code=sources();notebook=json.loads(DESTINATION.read_text(encoding='utf-8'))
    assert [''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']==code
    for source in code: ast.parse(source)
    protected={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'notebooks').rglob('*.ipynb')}
    boot={};exec(compile(ast.Module(body=ast.parse(code[0]).body[:4],type_ignores=[]),'backup','exec'),boot)
    backup=boot['MR_NOTEBOOK_BACKUP'];boot2={}
    exec(compile(ast.Module(body=ast.parse(''.join(backup['cells'][0]['source'])).body[:4],type_ignores=[]),'backup2','exec'),boot2)
    assert backup==boot2['MR_NOTEBOOK_BACKUP'] and len(backup['cells'])==5
    for cell in backup['cells']: ast.parse(''.join(cell['source']))

    spec=importlib.util.spec_from_file_location('official',ROOT/'data/src/abc2027/evaluate.py')
    evaluator=importlib.util.module_from_spec(spec);spec.loader.exec_module(evaluator)
    ns=dict(np=np,pd=pd,math=math,ExtraTreesRegressor=ExtraTreesRegressor)
    exec(read('marginal_rescue_core.py'),ns)
    rng=np.random.default_rng(27)
    pool,features,folds,ground,durations=[],[],[],[],{}
    for fold in range(3):
        sid=f'train_{fold:02d}';durations[sid]=300.
        # Frozen anchors detect 18 events.
        for j in range(18):
            start=2+j*5
            ground.append(dict(stream_id=sid,t_start=start,t_end=start+1.2,ignore=False))
            pool.append(dict(stream_id=sid,t_start=start,t_end=start+1.2,score=.9,
                             from_old=1,from_context=0,from_blend=1,fold=fold))
            features.append(np.r_[.9,.1,rng.normal(size=10)]);folds.append(fold)
        # Ten useful non-overlapping rescues.
        for j in range(10):
            start=110+j*4
            ground.append(dict(stream_id=sid,t_start=start+.1,t_end=start+1.1,ignore=False))
            pool.append(dict(stream_id=sid,t_start=start,t_end=start+1.2,score=.7,
                             from_old=j%2,from_context=1,from_blend=0,fold=fold))
            features.append(np.r_[.78+rng.normal(scale=.03),.15,rng.normal(size=10)]);folds.append(fold)
        # Ten false rescues.
        for j in range(10):
            start=170+j*4
            pool.append(dict(stream_id=sid,t_start=start,t_end=start+1.,score=.4,
                             from_old=0,from_context=1,from_blend=0,fold=fold))
            features.append(np.r_[.18+rng.normal(scale=.03),.85,rng.normal(size=10)]);folds.append(fold)
        # Two ignored rescues; evaluator must not label them FP.
        for j in range(2):
            start=230+j*5
            ground.append(dict(stream_id=sid,t_start=start,t_end=start+1.,ignore=True))
            pool.append(dict(stream_id=sid,t_start=start+.2,t_end=start+.8,score=.5,
                             from_old=0,from_context=1,from_blend=0,fold=fold))
            features.append(np.r_[.45,.45,rng.normal(size=10)]);folds.append(fold)
    x=np.asarray(features);folds=np.asarray(folds)
    anchors=[dict(stream_id=e['stream_id'],t_start=e['t_start'],t_end=e['t_end'],score=e['score'])
             for e in pool if e['from_blend']]
    indices=ns['mr_rescue_indices'](anchors,pool);rescues=[pool[i] for i in indices];rx=x[indices];rf=folds[indices]
    targets=ns['mr_marginal_targets'](anchors,rescues,ground,durations,evaluator)
    assert sum(t['gain@0.3'] for t in targets)==30
    assert sum(t['fp@0.3'] for t in targets)==30
    assert sum(t['ignored_mean']==1 for t in targets)==6
    gain,fp=ns['mr_crossfit'](rx,targets,rf,3.)
    gain2,fp2=ns['mr_crossfit'](rx,targets,rf,3.)
    np.testing.assert_array_equal(gain,gain2);np.testing.assert_array_equal(fp,fp2)
    assert gain[:10].mean()>gain[10:20].mean() and fp[10:20].mean()>fp[:10].mean()
    utility=gain-fp
    pred,decisions=ns['mr_apply'](anchors,rescues,utility,0.)
    report=ns['mr_report'](pred,ground,durations,evaluator)
    assert 0<=report['ranking_score']['f1_mean']<=1
    assert all(not ns['mr_overlap'](a,b) for a in pred[len(anchors):] for b in pred[:len(anchors)]
               if a['stream_id']==b['stream_id'])
    assert ns['mr_apply']([],[],np.array([]),0.)==([],[])

    with tempfile.TemporaryDirectory(prefix='marginal_rescue_test_') as tmp:
        run=Path(tmp)
        def save_json(payload,path): Path(path).write_text(json.dumps(payload,allow_nan=False),encoding='utf-8')
        def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        fit_ns={**ns,'OOF_ANCHORS':anchors,'OOF_RESCUES':rescues,'OOF_RESCUE_X':rx,
            'OOF_RESCUE_FOLDS':rf,'MR_TARGETS':targets,'TRAIN_GT':ground,'TRAIN_DURATIONS':durations,
            'official_evaluator':evaluator,'MR_DIR':run,'joblib':joblib,'mr_json':save_json,'mr_sha':sha,
            'display':lambda value:None}
        with redirect_stdout(io.StringIO()): exec(read('marginal_rescue_fit.py'),fit_ns)
        frozen=json.loads((run/'frozen_marginal_selector.json').read_text())
        assert frozen['status']=='FROZEN' and frozen['validation_accessed'] is False
        grid=pd.read_csv(run/'train_oof_marginal_policy_grid.csv')
        assert grid.rescue_recall_constraint_pass.any()
        assert fit_ns['SELECTED']['selected_gain@0.3']>=.8*fit_ns['SELECTED']['all_rescue_gain@0.3']
        # Execute actual final report on renamed synthetic validation after freeze.
        tree=ast.parse(read('event_fusion_core.py'))
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='ef_gt_status')
        exec(compile(ast.Module(body=[node],type_ignores=[]),'status','exec'),fit_ns)
        rename=lambda sid:sid.replace('train_','val_')
        val_anchors=[{**e,'stream_id':rename(e['stream_id'])} for e in anchors]
        val_rescues=[{**e,'stream_id':rename(e['stream_id'])} for e in rescues]
        val_gt=[{**e,'stream_id':rename(e['stream_id'])} for e in ground]
        val_durations={rename(s):v for s,v in durations.items()}
        models=fit_ns['FINAL_MODELS'];vg=np.clip(models['gain'].predict(rx),0,1);vf=np.clip(models['fp'].predict(rx),0,1)
        fit_ns.update(ANCHORS=val_anchors,VAL_RESCUES=val_rescues,
            VAL_GAIN=vg,VAL_FP=vf,VAL_UTILITY=vg-fit_ns['SELECTED_FP_PENALTY']*vf,
            VAL_GT=val_gt,VAL_DURATIONS=val_durations,official_evaluator=evaluator,
            ANCHOR_REPORT=fit_ns['mr_report'](val_anchors,val_gt,val_durations,evaluator),
            events=pd.DataFrame(val_gt).assign(fall_type='Chute04'),PRED_COLUMNS=['stream_id','t_start','t_end','score'],
            RUN_ID='synthetic')
        with redirect_stdout(io.StringIO()): exec(read('marginal_rescue_report.py'),fit_ns)
        complete=json.loads((run/'completion.json').read_text())
        assert complete['status']=='COMPLETE' and complete['anchor_matches_preserved_all_thresholds']
        assert len(pd.read_csv(run/'all_results.csv'))==3
        assert (run/'validation_candidate_outcomes_POSTHOC.csv').is_file()
    assert 'VAL_GT' not in code[2] and 'ANCHOR_BUNDLE' not in code[2]
    assert code[3].index('frozen_marginal_selector.json')<code[3].index('artifact_manifest.json')
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==digest for p,digest in protected.items())
    print('PASS official marginal TP/FP/ignored targets, three-fold models, rescue-specific constraint')
    print('PASS freeze-before-validation, anchor preservation, final report, backup roundtrip, source notebooks unchanged')
    print('No real-data score claimed.')


if __name__=='__main__': main()
