"""Execute all notebook cells on synthetic artifacts/raw CIR, never train."""
import ast
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tmp/training08_testdeps'))
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
import pandas as pd
import h5py
import matplotlib
matplotlib.use('Agg')
from build_chute04_analysis import build
from append_main_winner_audit import audit_helpers


def main():
    if '--hypotheses' in sys.argv and '--deep' not in sys.argv:
        sys.argv.append('--deep')
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'notebooks/experiments/01_cnn_tcn_sweep.ipynb', ROOT/'notebooks/baselines/01_historical_072_train.ipynb']}
    nb = build()
    code = {c['id']: ''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'}
    for source in code.values():
        ast.parse(source)
    helper = {'np': np, 'pd': pd}
    exec(audit_helpers(), helper)
    spec = importlib.util.spec_from_file_location('eval_test', ROOT/'data/src/abc2027/evaluate.py')
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    with tempfile.TemporaryDirectory(prefix='chute04_test_') as tmp:
        drive = Path(tmp)/'drive/MyDrive'
        project = drive/'ABC2027'
        data = project/'data_abc'
        baseline = project/'training_reports/20261021T102934_656346Z/baseline_20261021T121809_411669Z'
        study = project/'training_studies/cnn_tcn_scratch_sweep_v1_7bb23c170d05b8e2'
        d1 = project/'training_studies/baseline_d1_a97330c1ab9dabec/D1_hard_negative'
        for p in [data/'src/abc2027', baseline, study, d1]:
            p.mkdir(parents=True, exist_ok=True)
        (data/'src/abc2027/evaluate.py').write_bytes((ROOT/'data/src/abc2027/evaluate.py').read_bytes())
        sids = ['train_00', 'val_00']
        n = 6000 if '--deep' in sys.argv else 4000
        rows, segments = [], []
        rng = np.random.default_rng(27)
        for sid in sids:
            for j, (a,b,kind,ignored) in enumerate([(10,12,'Chute04',False), (25,27,'Chute04',False), (40,42,'Chute02',False), (55,57,'Chute04',True)]):
                rows.append(dict(stream_id=sid,event_id=f'{sid}_{j}',t_start=a,t_end=b,fall_type=kind,
                    ignore=ignored,quality='normal',needs_review=False,dataset='Dataset 1'))
                segments.append(dict(stream_id=sid,segment_id=f'{sid}_{j}',kind='fall',path='synthetic',label=kind,
                                     dataset='Dataset 1',t_start=a-2,t_end=b+2,source_t0=0,source_t1=b-a+4))
            path = data/'streams'/sid.split('_')[0]/'stream_00.h5'
            path.parent.mkdir(parents=True)
            raw = rng.normal(0, .01, (3,n,368)).astype(np.float32)
            raw[:,500:600] *= 10
            raw[:,1250:1350] *= 5
            raw[:,1260:1270] = raw[:,1259:1260]
            with h5py.File(path, 'w') as f:
                f['cir'] = raw
                f['t'] = np.arange(n)/50
                f['radar_serials'] = [29171,29444,30722]
        if '--deep' in sys.argv:
            for sid in sids:
                for j,(a,b,kind) in enumerate([(84,86,'Chute01'),(98,100,'Chute03')]):
                    rows.append(dict(stream_id=sid,event_id=f'{sid}_extra{j}',t_start=a,t_end=b,fall_type=kind,
                        ignore=False,quality='normal',needs_review=False,dataset='Dataset 1'))
                    segments.append(dict(stream_id=sid,segment_id=f'{sid}_extra{j}',kind='fall',path='synthetic',label=kind,
                        dataset='Dataset 1',t_start=a-2,t_end=b+2,source_t0=0,source_t1=b-a+4))
        pd.DataFrame(rows).to_csv(data/'streams_events.csv',index=False)
        pd.DataFrame(segments).to_csv(data/'streams_composition.csv',index=False)
        sha = {s:hashlib.sha256((data/s).read_bytes()).hexdigest() for s in ['streams_events.csv','streams_composition.csv','src/abc2027/evaluate.py']}
        prep = {'rate_hz':50.,'ema_tau_s':3.,'radar_serials':[29171,29444,30722],
                'channels':['ema_residual','frame_difference'],'state_reset':'stream_start_only','normalization':'asinh'}
        manifest = {'metadata':{'streams':[{'stream_id':s,'split':s.split('_')[0],'frames':n} for s in sids],
                    'source_sha256':sha,'preprocess':prep,'train_rms':[[.01,.01]]*3}}
        ground = [g for g in ev.load_ground_truth(data/'streams_events.csv',ignore_flagged=True) if g['stream_id']=='val_00']
        dec = dict(high_threshold=.35,low_threshold=.2,merge_gap_s=.2,min_duration_s=.6,score='mean_probability_over_final_interval')
        def dump(p,x):
            p.write_text(json.dumps(x),encoding='utf-8')
        def artifact(folder,p,csv='best_val_predictions.csv'):
            folder.mkdir(exist_ok=True,parents=True)
            dump(folder/'manifest.json',manifest)
            np.savez_compressed(folder/'best_val_probabilities.npz',**p)
            pred = helper['ma_decode'](p['val_00'],'val_00',50,dec)
            pd.DataFrame(pred,columns=['stream_id','t_start','t_end','score']).to_csv(folder/csv,index=False)
            report = ev.evaluate(ground,ev.validate_predictions(folder/csv,{'val_00':n/50}),{'val_00':n/50})
            dump(folder/'best_val_report.json',report)
            dump(folder/'summary.json',{'decoder':dec})
            return report
        p = np.full(n,.001,np.float32)
        p[500:600]=.95
        p[1260:1270]=.8
        p[2000:2100]=.9
        p[2750:2850]=.9
        if '--deep' in sys.argv:
            p[3500:3540]=.95
        base = {'val_00':p}
        artifact(baseline,base)
        artifact(d1,base)
        for member in ['single_a','single_b']:
            artifact(study/member,base)
        for name in ['ensemble_05','ensemble_35']:
            folder=study/'decoder_ensemble_search'/name
            report=artifact(folder,base,'val_predictions.csv')
            dump(folder/'best.json',{'members':['single_a','single_b'],'weights':[.5,.5],'decoder':dec,'report':report})
        fake_ip=types.ModuleType('IPython')
        fake_ip.get_ipython=lambda:None
        fake_ip.version_info=(8,0)
        display=types.ModuleType('IPython.display')
        display.display=lambda *args,**kwargs:None
        ns={}
        with patch.dict(sys.modules,{'IPython':fake_ip,'IPython.display':display}), redirect_stdout(io.StringIO()):
            for name, source in code.items():
                source=source.replace('/content/drive/MyDrive',drive.as_posix()).replace('DISPLAY_CASES = 4','DISPLAY_CASES = 0')
                exec(compile(source,name,'exec'),ns)
            assert len(ns['candidates'])==5
            assert (ns['OUT']/'analysis_manifest.json').is_file()
            assert len(list((ns['OUT']/'figures').glob('*.png')))==3
            c=ns['chute']
            removed=c.loc[c.gt_id.eq('gt_0005')]
            assert removed.status.eq('FN').all() and removed.duration_filter_overlap_removed.all()
            # Ignored events are inventoried but never in scored GT.
            assert 'gt_0007' not in set(c.gt_id)
            assert len(ns['inventory'])==6
            # Control has no inherited fall label; full context clear of padded GT.
            controls=[w for w in ns['windows'] if w['kind']=='control']
            assert controls
            for w in controls:
                assert all(min(w['hi']/50,g['t_end']+2)<=max(w['lo']/50,g['t_start']-2)
                           for g in ns['ground'] if g['stream_id']==w['stream_id'])
            # Continuous streaming equals a single pass, including chunk boundary.
            sid='train_00'
            with h5py.File(ns['source_path'](sid),'r') as h:
                raw=np.asarray(h['cir'])
            expected,_,_=ns['feature_chunk'](raw)
            for w in ns['windows']:
                if w['stream_id']==sid:
                    z=ns['load_window'](w['window_id'])
                    np.testing.assert_array_equal(z['features'],expected[w['lo']:w['hi']])
            selected=[w for w in ns['windows'] if w['stream_id']==sid]
            folder,state=ns['extract_stream'](sid,selected,ns['ROOT_OUT']/'signal_cache')
            assert state=='cached'
            # Changing validation signals cannot change fitted activity/color limits.
            thresholds=ns['activity_threshold'].copy()
            limits=ns['color_limits'].copy()
            original_load=ns['load_window']
            val_ids={w['window_id'] for w in ns['windows'] if w['split']=='val'}
            def changed_val(wid):
                z=original_load(wid)
                if wid in val_ids:
                    z['features']*=100
                    z['raw']*=100
                return z
            ns['load_window']=changed_val
            exec(compile(code['chute04-features'],'<no val leakage>','exec'),ns)
            np.testing.assert_array_equal(ns['activity_threshold'],thresholds)
            np.testing.assert_array_equal(ns['color_limits'],limits)
            ns['load_window']=original_load
            if '--deep' in sys.argv:
                from append_all_falls_context import new_cells
                for cell in new_cells():
                    if cell['cell_type'] == 'code':
                        source=''.join(cell['source']).replace("'display_cases': 4", "'display_cases': 0")
                        exec(compile(source,cell['id'],'exec'),ns)
                assert (ns['DEEP_DIR']/'manifest.json').is_file()
                assert ns['deep_bundle'].is_file()
                assert set(ns['deep_gt'].fall_type)=={'Chute01','Chute02','Chute03','Chute04'}
                assert ns['deep_gt'].gt_id.nunique()==5
                assert len(ns['deep_fp_df'])==5
                assert ns['deep_all'].kind.eq('fp').sum()==1
                assert ns['deep_all'].loc[ns['deep_all'].kind.eq('control'),'clean_full_window'].all()
                # Grid anchors are independent of GT, all full cores, and never called evaluable events.
                grid=ns['deep_all'].loc[ns['deep_all'].kind.eq('grid')]
                assert (grid.b-grid.a).eq(200).all()
                assert (grid.a%100).eq(0).all()
                assert not grid.evaluable.any()
                # The compact trace is numerically equivalent to full original preprocessing.
                tr=ns['deep_load_trace']('train_00')
                expected_rms=np.sqrt(np.mean((expected[:,:,1].astype(float)/.01)**2,axis=-1))
                np.testing.assert_allclose(tr['delta_rms'],expected_rms,rtol=1e-6,atol=1e-7)
                assert np.isnan(ns['deep_corr'](np.zeros(30),np.zeros(30)))
                test_x=np.sin(np.arange(150)*.17)
                lag,corr=ns['deep_lag'](test_x,np.r_[np.zeros(10),test_x[:-10]])
                assert abs(lag-.2)<1e-8 and corr>.99, (lag,corr)
                _,state=ns['deep_build_trace']('train_00')
                assert state=='cached'
                old_loader=ns['deep_load_trace']
                original_threshold=ns['deep_activity'].copy()
                def perturb_validation(sid):
                    tr=old_loader(sid)
                    if sid.startswith('val_'):
                        tr['delta_rms']*=1000
                    return tr
                ns['deep_load_trace']=perturb_validation
                fitted,_=ns['deep_fit_activity']()
                np.testing.assert_array_equal(fitted,original_threshold)
                ns['deep_load_trace']=old_loader
                # Minimal/no eligible control case cannot accidentally sample through padded labels.
                labels=ns['deep_labels']('val_00')
                for w in ns['deep_windows']:
                    if w['kind']=='control' and w['stream_id']=='val_00':
                        assert not labels[2][w['lo']:w['hi']].any()
                if '--hypotheses' in sys.argv:
                    from append_all_falls_hypotheses import new_cells as hypothesis_cells
                    candidate_before={name:{sid:p.copy() for sid,p in c['p'].items()} for name,c in ns['candidates'].items()}
                    for cell in hypothesis_cells():
                        if cell['cell_type']=='code':
                            source=''.join(cell['source']).replace("'display_cases': 2", "'display_cases': 0")
                            exec(compile(source,cell['id'],'exec'),ns)
                    assert (ns['HX_DIR']/'manifest.json').is_file()
                    assert ns['hx_bundle'].is_file()
                    assert len(ns['hx_registry'])==12
                    assert len(ns['hx_auc_table'])==30
                    assert ns['hx_grid'].diagnostic_label.isin([-1,0,1]).all()
                    assert not set(ns['hx_stages'].gt_id)&{'gt_0007'}
                    for name,c in ns['candidates'].items():
                        for sid,p in c['p'].items():
                            np.testing.assert_array_equal(p,candidate_before[name][sid])
                    assert ns['hx_auc']([0,1],[.1,.9])[0]==1
                    assert ns['hx_auc']([0,1],[.9,.1])[0]==0
                    assert ns['hx_auc']([0,1],[.5,.5])[0]==.5
                    assert np.isnan(ns['hx_auc']([1,1],[0,1])[0])
                    assert ns['hx_stages'].loc[ns['hx_stages'].gt_id.eq('gt_0005'),'duration_removed_overlap'].all()
                    # Algebraic EMA reset is identical to explicit reprocessing after boundary.
                    reset_row=ns['hx_ema'].loc[ns['hx_ema'].reset_eligible].iloc[0]
                    z=ns['load_window'](reset_row.gt_id)
                    j=int(np.searchsorted(z['time'],reset_row.reset_time-1e-8))
                    new_f,_,_=ns['feature_chunk'](z['raw'][j:].transpose(1,0,2))
                    f=z['features'][j:,:,0].astype(float)
                    tail=(1-ns['EMA_ALPHA'])**np.arange(len(f))[:,None,None]*f[:1]
                    np.testing.assert_allclose(f-tail,new_f[:,:,0],rtol=2e-5,atol=2e-8)
                    # Feature computation must not depend on GT/labels, only trace and fixed bounds.
                    w=ns['deep_all'].loc[ns['deep_all'].kind.eq('grid')].iloc[0].to_dict()
                    tr=ns['deep_load_trace'](w['stream_id'])
                    a,_=ns['hx_describe'](w,tr)
                    b,_=ns['hx_describe']({**w,'gt_id':'fake','fall_type':'fake','core_positive_fraction':1},tr)
                    for key in a:
                        if key=='window_id':
                            assert a[key]==b[key]
                        else:
                            np.testing.assert_equal(a[key],b[key])
                    # Rank directions are fit only from train; support floor ignores validation.
                    old_trace=ns['deep_load_trace']
                    def val_modified(sid):
                        tr=old_trace(sid)
                        if sid.startswith('val_'):
                            tr['delta_rms']*=10000
                        return tr
                    ns['deep_load_trace']=val_modified
                    np.testing.assert_array_equal(ns['hx_fit_floor'](),ns['hx_floor'])
                    ns['deep_load_trace']=old_trace
                # Raw cached descriptor corruption must be rejected.
                trace_path=ns['deep_trace_paths']['train_00']
                trace_path.write_bytes(b'broken')
                try:
                    ns['deep_build_trace']('train_00')
                except ValueError:
                    pass
                else:
                    raise AssertionError('Corrupt compact trace accepted')
            # Cache corruption fails explicitly, never silently reused.
            target=folder/(selected[0]['window_id']+'.npz')
            target.write_bytes(b'corrupt')
            try:
                ns['extract_stream']('train_00',selected,ns['ROOT_OUT']/'signal_cache')
            except ValueError:
                pass
            else:
                raise AssertionError('Corrupt cache accepted')
    for p,sha in original.items():
        assert hashlib.sha256(p.read_bytes()).hexdigest()==sha, f'Changed existing notebook: {p}'
    print('PASS: all 7 notebook code cells run on synthetic raw CIR/artifacts; official metric/CSV parity')
    print('PASS: GT/ignored separation, duration-filter diagnosis, clean controls, continuous EMA exactness')
    print('PASS: plots/features/manifest, cache resume and corruption rejection; main/baseline unchanged')
    print('Not executed: real Colab/Drive data. No training or GPU inference.')
    if '--deep' in sys.argv:
        print('PASS: 6 extension cells; all-type GT joins, controls, fixed grid, full-stream trace parity, lag sign, train-only thresholds, resume/corruption, ZIP')
    if '--hypotheses' in sys.argv:
        print('PASS: 6 hypothesis cells; decoder stages, EMA reset algebra, member reconstruction, AUC/ties, GT-independent grid features, train-only floor, unchanged predictions, ZIP')


if __name__=='__main__':
    main()
