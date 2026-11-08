"""Synthetic end-to-end checks. Does not modify executed/user notebooks."""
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
from build_proposal_audit import sources as deep_sources
from build_pool_completion import sources, DESTINATION


def helpers(source,ns):
    tree=ast.parse(source)
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) or isinstance(n,ast.Assign) and any(
        isinstance(t,ast.Name) and t.id.startswith(('PA_','PC_','EF_')) for t in n.targets)]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'helpers','exec'),ns)


def main():
    code=sources();nb=json.loads(DESTINATION.read_text(encoding='utf-8'))
    assert [''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']==code
    for s in code:ast.parse(s)
    # Another task is actively editing this unrelated notebook. It is never
    # read/written/imported here; restrict the preservation assertion accordingly.
    unrelated_active=ROOT/'notebooks/baselines/04_latest_083204_train.ipynb'
    protected={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'notebooks').rglob('*.ipynb') if p!=unrelated_active}
    with tempfile.TemporaryDirectory(prefix='old_pool_audit_') as tmp:
        root=Path(tmp);fc=fusion_sources();dc=deep_sources();ns=fixture(root,fc)
        rows=[]
        for sid in ['val_00','val_01']:
            for i,(a,b,kind) in enumerate([(0,5,'adl'),(4.8,9,'fall'),(8.8,20,'other')]):
                rows.append(dict(stream_id=sid,segment_id=f'{sid}_{i}',kind=kind,t_start=a,t_end=b))
        pd.DataFrame(rows).to_csv(ns['DATA_ROOT']/'streams_composition.csv',index=False)
        bundle=ns['BUNDLE_DIR'];p=json.loads((bundle/'pipeline.json').read_text());p['preprocess']={'ema_tau_s':3.}
        ns['audit_json'](p,bundle/'pipeline.json');m=json.loads((bundle/'artifact_manifest.json').read_text())
        m['sha256']['pipeline.json']=ns['audit_sha'](bundle/'pipeline.json');ns['audit_json'](m,bundle/'artifact_manifest.json')
        with redirect_stdout(io.StringIO()):
            for idx,s in enumerate(fc[1:],1):
                exec(s,ns)
                if idx==3:
                    # Exercise a valid blend-policy source with a missing old-only
                    # event; fixture choice only, not a claim of best real score.
                    ns['EF_SELECTED']='blend_rescue_dual_moderate'
        fusion=ns['AUDIT_DIR'];deep=root/'deep';deep.mkdir()
        helpers(dc[0],ns)
        ns.update(FUSION_RUN=fusion,AUDIT_DIR=deep,BUNDLE_DIR=fusion/'selected_event_pipeline/base_models',MAX_CASE_FIGURES=1)
        with redirect_stdout(io.StringIO()):
            for s in dc[1:]:exec(s,ns)
        out=root/'completed_pool';out.mkdir();helpers(code[0],ns)
        ns.update(DEEP_RUN=deep,AUDIT_DIR=out,MAX_CASE_FIGURES=2)
        original={p:ns['audit_sha'](p) for d in [ns['DATA_ROOT'],ns['STUDY_DIR'],fusion,deep] for p in d.rglob('*') if p.is_file()}
        with redirect_stdout(io.StringIO()):
            for s in code[1:]:exec(s,ns)
        assert json.loads((out/'completion.json').read_text())['status']=='COMPLETE'
        assert ns['PC_COVERAGE'].shape[0]==16
        assert ns['PC_POOL'].shape[0]>=ns['PC_PREVIOUS'].shape[0]
        assert ns['PC_FN'].newly_eligible_by_old.any()
        assert np.all(ns['PC_COVERAGE'].best_after_tiou+1e-12>=ns['PC_COVERAGE'].best_before_tiou)
        assert (out/'REPORT.md').is_file() and (out/'join_controls_pooled_source_copy.csv').is_file()
        assert all(ns['audit_sha'](p)==h for p,h in original.items())
        # Independent edge cases: new old event rescues geometry, duplicate origin
        # is merged, and one proposal can be eligible for multiple GT.
        previous=pd.DataFrame([dict(stream_id='s',t_start=1.,t_end=2.,proposal_id='p0',origins='selected')])
        old=[dict(stream_id='s',t_start=1.,t_end=2.,score=.8),dict(stream_id='s',t_start=4.,t_end=6.,score=.9)]
        pool=ns['pc_extend_pool'](previous,old)
        assert len(pool)==2 and pool.existed_before.sum()==1 and 'old_E35' in pool.iloc[0].origins
        gt=pd.DataFrame([dict(stream_id='s',event_id=f'g{i}',t_start=a,t_end=b,tiou=.3,tp=0,pred_start=np.nan,pred_end=np.nan,matched_tiou=np.nan)
                         for i,(a,b) in enumerate([(4.,5.),(5.,6.),(8.,9.)])])
        cover=ns['pc_pool_coverage'](gt,pool)
        assert cover.newly_eligible_by_old.tolist()==[True,True,False]
        assert cover.pool_geometry_after.tolist()==['eligible','eligible','no_overlap']
        edges=ns['pc_alternatives'](gt,pool)
        assert len(edges)==2 and edges.proposal_id.nunique()==1 and edges.delta_vs_selected_matched_tiou.isna().all()
        empty=ns['pc_extend_pool'](previous.iloc[:0],[])
        assert empty.empty and ns['pc_pool_coverage'](gt,empty).best_after_tiou.eq(0).all()
        rejects(lambda:ns['pc_extend_pool'](pd.concat([previous,previous]),old))
        # The unchanged selected score is re-evaluated, never overwritten by pool geometry.
        assert ns['PA_REPORTS'][ns['PA_SELECTED']]==ns['PA_RULE']['report']
        preview=ROOT/'tmp/pool_completion_preview.png';preview.parent.mkdir(exist_ok=True,parents=True)
        if (out/'01_completed_pool_geometry.png').exists():
            shutil.copyfile(out/'01_completed_pool_geometry.png',preview)
        (deep/'join_controls_pooled.csv').write_text('corrupt',encoding='utf-8')
        with redirect_stdout(io.StringIO()):
            rejects(lambda:exec((ROOT/'notebooks/cells/pool_completion_load.py').read_text(encoding='utf-8'),ns),IOError)
    changed=[str(p) for p,h in protected.items() if hashlib.sha256(p.read_bytes()).hexdigest()!=h]
    assert not changed, f'Notebook changed during test (including external/editor writes): {changed}'
    print('PASS: notebook parity, full synthetic fusion -> deep audit -> pool completion, source files unchanged')
    print('PASS: old dedup/provenance, missing-pool correction, multi-GT competition, empty pool, fixed score')
    print('PASS: cached trace linkage, source corruption rejection, complete displayed tables/report/manifest')
    print('PRESERVATION SCOPE: existing notebooks except unrelated concurrently edited 04_latest_083204_train.ipynb')
    print('NOT RUN: real Drive results, training, new detector or independent test')


if __name__=='__main__':main()
