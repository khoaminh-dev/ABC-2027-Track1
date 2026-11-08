"""End-to-end audit test using synthetic artifacts, not real model results."""
import ast
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
import pandas as pd
from test_event_fusion import fixture, rejects, ROOT
from build_event_fusion import sources as fusion_sources
from build_proposal_audit import sources, DESTINATION


def main():
    code = sources()
    notebook = json.loads(DESTINATION.read_text(encoding='utf-8'))
    assert [''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']==code
    for source in code:
        ast.parse(source)
    protected = {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'notebooks').rglob('*.ipynb')}
    with tempfile.TemporaryDirectory(prefix='proposal_audit_test_') as tmp:
        fc = fusion_sources(); ns = fixture(Path(tmp), fc)
        # Add metadata source for join diagnostics; no raw source files consumed.
        composition = []
        for sid in ['val_00','val_01']:
            for j,(a,b,kind) in enumerate([(0,5,'adl'),(4.8,9,'fall'),(8.8,20,'other')]):
                composition.append(dict(stream_id=sid,segment_id=f'{sid}_{j}',kind=kind,t_start=a,t_end=b))
        pd.DataFrame(composition).to_csv(ns['DATA_ROOT']/'streams_composition.csv',index=False)
        with redirect_stdout(io.StringIO()):
            for source in fc[1:]:
                exec(source,ns)
        fusion = ns['AUDIT_DIR']; output = Path(tmp)/'deep_audit'; output.mkdir()
        original = {p:ns['audit_sha'](p) for root in [ns['DATA_ROOT'],ns['STUDY_DIR'],fusion] for p in root.rglob('*') if p.is_file()}
        tree = ast.parse(code[0])
        nodes = [n for n in tree.body if isinstance(n,ast.FunctionDef) or isinstance(n,ast.Assign) and any(
            isinstance(t,ast.Name) and (t.id.startswith('PA_') or t.id.startswith('EF_')) for t in n.targets)]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'audit_helpers','exec'),ns)
        ns.update(FUSION_RUN=fusion,AUDIT_DIR=output,BUNDLE_DIR=fusion/'selected_event_pipeline/base_models',MAX_CASE_FIGURES=3)
        # A real pipeline carries this parameter; fixture did not need it earlier.
        # Add it to BOTH trusted source bundles and reseal fixture manifests.
        for bundle in [ns['STUDY_DIR']/'selected_pipeline',ns['BUNDLE_DIR']]:
            p=json.loads((bundle/'pipeline.json').read_text()); p['preprocess']={'ema_tau_s':3.}
            ns['audit_json'](p,bundle/'pipeline.json')
            m=json.loads((bundle/'artifact_manifest.json').read_text()); m['sha256']['pipeline.json']=ns['audit_sha'](bundle/'pipeline.json')
            ns['audit_json'](m,bundle/'artifact_manifest.json')
        # Source hashes refreshed before audit, not during; this is synthetic preparation.
        m=json.loads((fusion/'output_manifest.json').read_text())
        for name in m['sha256']:
            m['sha256'][name]=ns['audit_sha'](fusion/name)
        ns['audit_json'](m,fusion/'output_manifest.json')
        original = {p:ns['audit_sha'](p) for root in [ns['DATA_ROOT'],ns['STUDY_DIR'],fusion] for p in root.rglob('*') if p.is_file()}
        with redirect_stdout(io.StringIO()):
            for source in code[1:]:
                exec(source,ns)
        assert json.loads((output/'completion.json').read_text())['status']=='COMPLETE'
        assert len(ns['PA_SELECTED_GT'])==4*4
        assert ns['PA_SELECTED_PRED'].status.eq('IGNORED').any()
        assert ns['PA_FEATURES_ONLY'].shape[0]==len(ns['PA_PROPOSALS'])
        assert all(not any(k in c for k in ['gt_', 'fall_type', 'near_join', 'status', 'dataset']) for c in ns['PA_FEATURES_ONLY'].columns)
        assert all(ns['audit_sha'](p)==digest for p,digest in original.items())
        assert (output/'REPORT.md').is_file() and len(list((output/'signal_traces').glob('*.npz')))==2
        assert ns['pa_union']([(-2,2),(1,4),(8,12)],10)==[[0.,4],[8,10]]
        assert ns['pa_in_intervals'](4,[[0,4]]) is False
        assert ns['pa_runs']([0,1,1,0,1])==[(1,3),(4,5)]
        assert ns['pa_subtract']([[0,10]],[[2,3],[5,8]])==[(0,2),(3,5),(8,10)]
        assert ns['pa_subtract']([[2,4]],[[0,5]])==[]
        assert ns['pa_subtract']([[0,2]],[[2,4]])==[(0,2)]
        for sid,duration in ns['VAL_DURATIONS'].items():
            z=ns['PA_JOIN_CONTROLS'].loc[ns['PA_JOIN_CONTROLS'].stream_id.eq(sid)]
            assert np.isclose(z.gross_exposure_s.sum(),duration)
        # Empty predictions preserve all GT as FN; evaluable-first beats ignore.
        gt=[dict(stream_id='val_00',t_start=2.,t_end=3.,ignore=False),dict(stream_id='val_00',t_start=2.,t_end=3.,ignore=True)]
        gr,pr=ns['pa_match_rows']([],gt,{'val_00':20.},ns['official_evaluator'],.3)
        assert len(gr)==1 and gr[0]['tp']==0 and pr==[]
        pred=[dict(stream_id='val_00',t_start=2.,t_end=3.,score=.9,t_alarm=None),dict(stream_id='val_00',t_start=2.,t_end=3.,score=.8,t_alarm=None)]
        gr,pr=ns['pa_match_rows'](pred,gt,{'val_00':20.},ns['official_evaluator'],.3)
        assert gr[0]['tp']==1 and [p['status'] for p in pr]==['TP','IGNORED']
        # Same interval features independent of labels; signals not fitted on val.
        sid='val_00'; members=[ns['MEMBERS'][k] for k in ns['context_ids']]
        before=ns['pa_probability_features'](sid,2,3,ns['PROBABILITIES'],members)
        ns['VAL_GT']=[]
        after=ns['pa_probability_features'](sid,2,3,ns['PROBABILITIES'],members)
        pd.testing.assert_series_equal(pd.Series(before),pd.Series(after))
        # Complementary activations have 0 joint support but both cover half.
        members=[{sid:np.r_[np.ones(50),np.zeros(50)]},{sid:np.r_[np.zeros(50),np.ones(50)]}]
        families={k:{sid:np.full(100,.5)} for k in ['old','context','blend']}
        features=ns['pa_probability_features'](sid,0,2,families,members)
        assert features['joint_fraction']==0 and features['member0_fraction']==features['member1_fraction']==.5
        assert features['exclusive_fraction']==1
        # Signal reductions agree across arbitrary chunks; continuous EMA is external.
        rng=np.random.default_rng(17); raw=rng.normal(size=(3,120,368)); f=rng.normal(size=(120,3,2,368)); rms=np.ones((3,2))
        whole=ns['pa_signal_reduce'](raw,f,rms)
        first=ns['pa_signal_reduce'](raw[:,:55],f[:55],rms); second=ns['pa_signal_reduce'](raw[:,55:],f[55:],rms)
        for key in whole:
            np.testing.assert_allclose(whole[key],np.concatenate([first[key],second[key]]))
        signal=ns['pa_signal_features'](whole,0,1)
        assert signal['pre_coverage']==0 and np.isnan(signal['r0_profile_pre_post_change'])
        zero=ns['pa_signal_reduce'](np.zeros((3,50,368)),np.zeros((50,3,2,368)),rms)
        assert np.isnan(zero['motion_centroid']).all()
        rejects(lambda:ns['pa_signal_features'](zero,1,1))
        preview=ROOT/'tmp/proposal_audit_preview.png'; preview.parent.mkdir(exist_ok=True,parents=True)
        cases=sorted(output.glob('case_*.png'))
        shutil.copyfile(cases[0] if cases else output/'02_support_and_boundaries.png',preview)
        # Fail closed on changes to a completed source artifact.
        (fusion/'all_9_candidates.csv').write_text('corrupted',encoding='utf-8')
        with redirect_stdout(io.StringIO()):
            rejects(lambda:exec((ROOT/'notebooks/cells/proposal_audit_load.py').read_text(encoding='utf-8'),ns),IOError)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==digest for p,digest in protected.items())
    print('PASS: standalone notebook parity; fixed source replay/reports; existing notebooks and source artifacts unchanged')
    print('PASS: GT/FP/ignore geometry, member support, label-free features, chunk reductions, edge/zero signal, join unions')
    print('PASS: full synthetic pipeline, source corruption rejection, Drive-style tables/figures/report/manifests')
    print('NOT RUN: real Drive audit or real-data conclusions; use Colab Run all')


if __name__=='__main__':
    main()
