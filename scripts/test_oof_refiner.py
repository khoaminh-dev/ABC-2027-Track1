"""Synthetic CPU integration: real architecture, resume, fold preprocessing, refiner/evaluator."""
import ast
import copy
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import platform
import shutil
import tempfile
import sys
from contextlib import redirect_stdout

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tmp/training08_testdeps'))
import h5py
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.signal import lfilter
from build_oof_refiner import ROOT, DESTINATION, sources, read
from verify_training06 import load_definitions


def rejects(fn):
    try: fn()
    except (ValueError,AssertionError,IOError): return
    raise AssertionError('Expected rejection')


def main():
    torch.set_num_threads(2)
    code=sources()
    nb=json.loads(DESTINATION.read_text(encoding='utf-8'))
    assert [''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']==code
    for c in code: ast.parse(c)
    protected={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'notebooks').rglob('*.ipynb')}
    # Backup bootstrap round-trip without executing Colab imports.
    boot={}
    exec(compile(ast.Module(body=ast.parse(code[0]).body[:4],type_ignores=[]),'backup','exec'),boot)
    backup=boot['OR_NOTEBOOK_BACKUP']
    boot2={}
    exec(compile(ast.Module(body=ast.parse(''.join(backup['cells'][0]['source'])).body[:4],type_ignores=[]),'backup2','exec'),boot2)
    assert backup==boot2['OR_NOTEBOOK_BACKUP']
    for c in backup['cells']: ast.parse(''.join(c['source']))
    evaluator_spec=importlib.util.spec_from_file_location('official',ROOT/'data/src/abc2027/evaluate.py')
    evaluator=importlib.util.module_from_spec(evaluator_spec)
    evaluator_spec.loader.exec_module(evaluator)
    with tempfile.TemporaryDirectory(prefix='oof_refiner_test_') as tmp:
        root=Path(tmp)
        ns=dict(np=np,pd=pd,torch=torch,nn=nn,F=F,Dataset=Dataset,DataLoader=DataLoader,
                Path=Path,math=math,copy=copy,hashlib=hashlib,json=json,h5py=h5py,shutil=shutil,
                platform=platform,lfilter=lfilter,joblib=joblib,official_evaluator=evaluator,
                DEVICE=torch.device('cpu'),RATE_HZ=50.,CHUNK_FRAMES=256,EMA_ALPHA=.01,
                OR_DIR=root,OR_KEY='test',OR_CONFIG=dict(epochs=2,windows=4,batch=2),
                CACHE_DIR=root/'local',PRED_COLUMNS=['stream_id','t_start','t_end','score'],
                display=lambda x:None,PREPROCESS={'ignore_margin_s':2.})
        ns['CACHE_DIR'].mkdir()
        (root/'reduced').mkdir()
        load_definitions(ROOT/'notebooks/cells/training02_prepare_cache.py',ns)
        load_definitions(ROOT/'notebooks/cells/training03_model_smoke.py',ns,True)
        exec(read('context_state_model.py'),ns)
        load_definitions(ROOT/'notebooks/cells/training04_evaluation_pipeline.py',ns,True)
        inf=code[3][code[3].rindex('@torch.inference_mode()'):]
        exec(inf,ns)
        # Only helper definitions from shared cache module (no real data side effects).
        tree=ast.parse(read('ignored_supervision_cache.py'))
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef)],type_ignores=[]),'cachehelpers','exec'),ns)
        exec(code[4],ns)
        ns['OR_MODEL_CONFIG']=copy.deepcopy(ns['MODEL_CONFIG'])
        # Real model, three tiny streams; held source changes must not change scaler/RMS.
        rows,gt,manifest,raw_paths=[],[],{},{}
        for sid in ['train_00','train_01','val_00']:
            n=650
            raw=np.random.default_rng(3).normal(0,.01,(3,n,368)).astype('float32')
            raw[:,250:350]*=5
            path=root/(sid+'.h5')
            with h5py.File(path,'w') as h:
                h['cir']=raw
                h['t']=np.arange(n)/50
            raw_paths[sid]=path
            features,_,_=ns['feature_chunk'](raw)
            event=dict(stream_id=sid,t_start=5.,t_end=7.,ignore=False)
            gt.append(event)
            target=ns['frame_targets'](n,[event])
            fp,tp=root/(sid+'_x.npy'),root/(sid+'_y.npy')
            np.save(fp,features)
            np.save(tp,target)
            rows.append(dict(stream_id=sid,split=sid.split('_')[0],frames=n,feature_path=str(fp),target_path=str(tp)))
            manifest[sid]=dict(frames=n,sumsq=np.square(features,dtype=np.float64).sum(axis=(0,3)).tolist())
        ns.update(cache_index=pd.DataFrame(rows),gt_records=gt,cache_manifest={'streams':manifest},ign_sources=raw_paths)
        with redirect_stdout(io.StringIO()):
            p,d=ns['or_train_pair'](['train_00'],['train_01'],'fold0')
        assert set(p['old'])=={'train_01'} and set(p['context'])=={'train_01'}
        prep=json.loads((root/'descriptors_fold0/preprocessing.json').read_text())
        assert prep['scaler']['train_frames']==650 and prep['fit_ids']==['train_00']
        expected=np.sqrt(np.asarray(manifest['train_00']['sumsq'])/(650*368))
        np.testing.assert_array_equal(prep['rms'],expected)
        before=hashlib.sha256((root/'fold0/old/last.pt').read_bytes()).hexdigest()
        with redirect_stdout(io.StringIO()): p2,d2=ns['or_train_pair'](['train_00'],['train_01'],'fold0')
        assert before==hashlib.sha256((root/'fold0/old/last.pt').read_bytes()).hexdigest()
        for arm in p: np.testing.assert_array_equal(p[arm]['train_01'],p2[arm]['train_01'])
        # Resume from epoch1, retrain epoch2; exactly same CPU weights/probability.
        clean=torch.load(root/'fold0/old/last.pt',weights_only=True)
        ns['OR_CONFIG']['epochs']=1
        with redirect_stdout(io.StringIO()): ns['or_train_pair'](['train_00'],['train_01'],'interrupted')
        for arm in ['old','context']:
            path=root/'interrupted'/arm/'last.pt'
            saved=torch.load(path,weights_only=True)
            saved['contract']['epochs']=2
            ns['or_atomic_torch'](saved,path)
            # Remove only temporary fixture probability artifacts to force reinference.
            for name in ['held_probabilities.npz','held_probabilities.sha.json','probability_provenance.json']:
                (path.parent/name).unlink()
        ns['OR_CONFIG']['epochs']=2
        with redirect_stdout(io.StringIO()): resumed,_=ns['or_train_pair'](['train_00'],['train_01'],'interrupted')
        # LR for epochs 1/2 identical regardless total schedule.
        for arm in p: np.testing.assert_array_equal(p[arm]['train_01'],resumed[arm]['train_01'])
        rejects(lambda:ns['or_prepare_context'](['val_00'],['train_00'],root/'bad'))
        rejects(lambda:ns['or_prepare_context'](['train_00'],['train_00'],root/'bad'))
        tests=ns['run_evaluation_contract_tests'](root)
        assert tests.status.eq('PASS').all()
        print('PASS real old/context training, exact coverage, completed + interrupted resume, fold RMS/scaler isolation, BTC contracts')

        # Build a varied realistic-sized synthetic OOF candidate table.
        prob={'old':{},'context':{}}
        desc={}
        train_gt=[]
        for idx in range(4):
            sid=f'train_{idx:02d}'
            a=np.zeros(12000,np.float32)
            b=a.copy()
            for j in range(12):
                start=100+j*900
                a[start:start+100]=.95
                b[start+10:start+115]=.85
                if j%2==0: train_gt.append(dict(stream_id=sid,t_start=start/50,t_end=(start+105)/50,ignore=False))
            prob['old'][sid],prob['context'][sid]=a,b
            desc[sid]=np.random.default_rng(idx).normal(size=(12000,129)).astype('float32')
        pool=ns['or_pool'](prob,ns['decode_probabilities'])
        x,names=ns['or_features'](pool,prob,desc)
        targets=ns['or_targets'](pool,train_gt)
        trained=ns['or_fit'](x,targets,names)
        assert len(names)==x.shape[1] and not any('stream' in n or 'start_s' in n for n in names)
        assert len({(e['stream_id'],e['t_start'],e['t_end']) for e in pool})==len(pool)
        rejects(lambda:ns['or_targets'](pool,[dict(stream_id='val_00',t_start=1,t_end=2,ignore=False)]))
        ignored=[dict(stream_id='train_00',t_start=1.,t_end=2.,ignore=True)]
        event=dict(stream_id='train_00',t_start=2.5,t_end=3.,score=.9)
        assert not ns['or_targets']([event],ignored)[0]['keep']
        assert ns['or_targets']([event],ignored+[dict(stream_id='train_00',t_start=2.8,t_end=3.1,ignore=False)])[0]['keep']
        rejects(lambda:ns['or_pool']({'old':{'x':np.array([np.nan])},'context':{'x':np.zeros(1)}},ns['decode_probabilities']))
        durations={s:240. for s in prob['old']}
        for arm in ns['OR_ARMS']:
            pred,decisions=ns['or_apply'](pool,x,trained,durations,arm)
            assert len(decisions)==len(pool)
            report=ns['write_and_score_events'](pred,train_gt,durations,root/(arm+'.csv'))
            assert 0<=report['ranking_score']['f1_mean']<=1
            assert all(0<=e['t_start']<e['t_end']<=240 for e in pred)
        assert ns['or_apply']([],np.empty((0,0)),trained,durations,'quality_only')==([],[])
        joblib.dump(trained,root/'model.joblib')
        restored=joblib.load(root/'model.joblib')
        assert ns['or_apply'](pool,x,trained,durations,'quality_boundary')==ns['or_apply'](pool,x,restored,durations,'quality_boundary')
        print('PASS proposal dedup/features/ignore precedence, train-only target guard, four ablations, empty proposals, serialized replay')

        # Run the actual report cell on synthetic val, missing historical reference.
        def val_name(s): return s.replace('train_','val_')
        ns.update(OR_VAL_PROB={k:{val_name(s):v for s,v in p.items()} for k,p in prob.items()},
                  OR_VAL_CONTEXT={val_name(s):v for s,v in desc.items()},
                  OR_REFINER=trained,OR_FEATURE_NAMES=names,OR_REFERENCE=root/'absent',
                  VAL_GT=[{**g,'stream_id':val_name(g['stream_id'])} for g in train_gt],
                  VAL_DURATIONS={val_name(s):v for s,v in durations.items()},
                  val_ids=sorted(val_name(s) for s in durations),or_contract={'synthetic':True})
        ns['events']=pd.DataFrame(ns['VAL_GT']).assign(fall_type='Chute04')
        ns['OR_VAL_POOL']=ns['or_pool'](ns['OR_VAL_PROB'],ns['decode_probabilities'])
        ns['OR_VAL_X'],_=ns['or_features'](ns['OR_VAL_POOL'],ns['OR_VAL_PROB'],ns['OR_VAL_CONTEXT'])
        joblib.dump(trained,root/'refiner.joblib')
        with redirect_stdout(io.StringIO()): exec(code[6],ns)
        assert json.loads((root/'completion.json').read_text())['status']=='COMPLETE'
        assert len(pd.read_csv(root/'all_results.csv'))==7
        assert (root/'recall_by_fall_type.csv').is_file()
        # Historical replay path, using a synthetic valid reference (no claimed score).
        ref=root/'historical'
        ref.mkdir()
        for name in ['pool_control.csv','pool_control_report.json']:
            shutil.copyfile(root/name,ref/name)
        ns['ign_json_save']({'status':'COMPLETE','selected':'pool_control'},ref/'completion.json')
        ns['ign_json_save']({'sha256':{n:ns['ign_file_sha'](ref/n) for n in ['pool_control.csv','pool_control_report.json']}},ref/'output_manifest.json')
        ns['OR_REFERENCE']=ref
        with redirect_stdout(io.StringIO()): exec(code[6],ns)
        assert len(pd.read_csv(root/'all_results.csv'))==8
        print('PASS complete report/export, reference checksum/replay, per-stream + subtype diagnostics')
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in protected.items())
    print('PASS notebook syntax/backup roundtrip, existing notebooks unchanged. No real GPU score claimed.')


if __name__=='__main__':main()
