"""Synthetic tests of the delivered training/inference code; never a real score claim."""
import ast
import copy
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import platform
import shutil
import sys
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.dont_write_bytecode = True
import inference as lib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(i):
    return next((ROOT / 'training_steps').glob(f'{i:02d}_*.py')).read_text(encoding='utf-8')


def definitions(source, ns, assignments=()):
    nodes = [n for n in ast.parse(source).body if isinstance(n, (ast.FunctionDef,ast.ClassDef)) or
             isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in assignments for t in n.targets)]
    exec(compile(ast.Module(body=nodes,type_ignores=[]), '<portable definitions>', 'exec'), ns)


def main():
    torch.set_num_threads(2)
    spec = importlib.util.spec_from_file_location('official', ROOT / 'third_party/abc2027/evaluate.py')
    official = importlib.util.module_from_spec(spec); spec.loader.exec_module(official)
    checks = []
    with tempfile.TemporaryDirectory(prefix='abc_supplementary_smoke_') as temp:
        root = Path(temp)
        data, cache, session = root/'data', root/'cache', root/'session'
        for folder in [cache,session,data/'src/abc2027']: folder.mkdir(parents=True)
        shutil.copy2(ROOT/'third_party/abc2027/evaluate.py',data/'src/abc2027/evaluate.py')
        # Only synthetic fixture metadata, no official labels in the package.
        for name in ['streams_events.csv','streams_composition.csv']:
            (data/name).write_text('synthetic fixture\n')
        rows, ground = [], []
        for split,n in [('train',1050),('val',437)]:
            sid = split+'_00'; folder=data/'streams'/split; folder.mkdir(parents=True)
            raw=np.random.default_rng(11).normal(0,.01,(3,n,368)).astype(np.float32)
            raw[:,120:180]*=3
            with lib.h5py.File(folder/'stream_00.h5','w') as h:
                h['cir']=raw; h['t']=np.arange(n)/50; h['radar_serials']=[29171,29444,30722]
            rows.append({'stream_id':sid,'split':split,'frames':n})
            ground.extend([{'stream_id':sid,'t_start':2.4,'t_end':3.6,'ignore':False},
                           {'stream_id':sid,'t_start':6.,'t_end':6.6,'ignore':True}])
        ns=dict(Path=Path,np=np,pd=pd,torch=torch,nn=nn,F=F,Dataset=Dataset,DataLoader=DataLoader,
                math=math,copy=copy,hashlib=hashlib,json=json,platform=platform,h5py=lib.h5py,tempfile=tempfile,
                importlib=__import__('importlib'),plt=plt,DATA_ROOT=data,RUN_DIR=session,DEVICE=torch.device('cpu'),
                SEED=2027,stream_table=pd.DataFrame(rows),gt_records=ground,official_evaluator=official,
                display=lambda *_:None,PORTABLE_OUTPUT_ROOT=root,PORTABLE_CACHE_ROOT=cache,
                CTX_IMPLEMENTATION_SHA256='synthetic_smoke',RETRAIN_IMPLEMENTATION_SHA256='synthetic_smoke')
        with redirect_stdout(io.StringIO()):
            exec(read(2),ns)
            exec(read(7),ns)
        assert ns['CTX_SCALER']['train_frames']==1050
        definitions(read(3),ns,('MODEL_CONFIG','INPUT_FRAMES','CORE_FRAMES','CONTEXT'))
        definitions(read(4),ns,('DECODER_CONFIG',))
        cfg=copy.deepcopy(ns['MODEL_CONFIG'])
        assert sum(p.numel() for p in ns['FallTemporalNet'](cfg).parameters())==327213
        # Verify inference architecture is exactly the training architecture.
        torch.manual_seed(21); a=ns['FallTemporalNet'](cfg)
        torch.manual_seed(21); b=lib.ContextFallNet({**cfg,'use_context':False})
        assert lib.state_fingerprint(a)==lib.state_fingerprint(b)
        checks.append('327213-parameter backbone and exact training/inference state parity')
        # Use tiny channels only inside this synthetic test, not the production recipe.
        ns['MODEL_CONFIG'].update(range_channels=[2,3,4],hidden_channels=8,temporal_dilations=[1],pooled_range_bins=2)
        ns.update(model=None,val_loader=None,VAL_DURATIONS={'val_00':437/50},
                  VAL_GT=[g for g in ground if g['stream_id']=='val_00'],
                  PRED_COLUMNS=['stream_id','t_start','t_end','score'])
        exec(read(5).split('# Frozen members and ordering')[0],ns)
        decoders=[{**ns['DECODER_CONFIG'],'high_threshold':.35,'low_threshold':.2}]*2
        fit={**ns['FIT_CONFIG'],'epochs':2,'minimum_epochs':2,'samples_per_epoch':4,'batch_size':2,'warmup_epochs':1}
        for kind in ['base','context']:
            if kind=='context':
                exec(read(8).split('smoke_ds =')[0],ns)
                exec(read(9)[read(9).rindex('@torch.inference_mode()'):],ns)
                exec(read(10).split('LATEST_D08 =')[0],ns)
                ns['MODEL_CONFIG'].update(use_context=True,context_features=129,context_width=4)
                fit={**fit,'arm':'context','implementation':'synthetic_smoke'}
                fn=ns['fit_context']
            else:
                fn=ns['fit_baseline']
            dest=root/kind; dest.mkdir()
            with redirect_stdout(io.StringIO()): fn(fit,decoders,dest)
            reference=torch.load(dest/'last.pt',weights_only=True)
            interrupted=root/(kind+'_interrupted'); interrupted.mkdir()
            original_save=ns['atomic_torch_save']
            def save_and_interrupt(payload,path):
                original_save(payload,path)
                if Path(path).name=='last.pt' and payload['completed_epoch']==1: raise KeyboardInterrupt
            ns['atomic_torch_save']=save_and_interrupt
            try:
                with redirect_stdout(io.StringIO()): fn(fit,decoders,interrupted)
                raise AssertionError('Expected interruption')
            except KeyboardInterrupt:
                pass
            finally:
                ns['atomic_torch_save']=original_save
            with redirect_stdout(io.StringIO()): fn(fit,decoders,interrupted,interrupted/'last.pt')
            resumed=torch.load(interrupted/'last.pt',weights_only=True)
            assert reference['optimizer_steps']==resumed['optimizer_steps']==4
            for key in reference['model_state']:
                torch.testing.assert_close(reference['model_state'][key],resumed['model_state'][key],atol=0,rtol=0)
            checks.append(f'{kind}: real optimization, best/last export and exact interrupted CPU resume')
        logits=torch.zeros(1,400,requires_grad=True)
        y=torch.zeros(1,200,dtype=torch.long); y[:,50:80]=-1
        ns['masked_core_bce'](logits,y).backward()
        assert (logits.grad[:,:100]==0).all() and (logits.grad[:,150:180]==0).all() and (logits.grad[:,300:]==0).all()
        checks.append('train-only scaler, ignored mask, context margins excluded from direct loss')
        # Full six saved models, synthetic raw input, exact once-only frame coverage.
        bundle,rule,evaluator=lib.sub_load(ROOT/'checkpoints/best_083204','cpu')
        with redirect_stdout(io.StringIO()):
            _,_,_,_,members=lib.sub_infer_folder(bundle,data/'streams/val',root/'synthetic.csv',2)
        assert len(members)==6 and all(len(m['val_00'])==437 for m in members)
        checks.append('six saved networks: synthetic raw H5 to valid event CSV, 437 frames covered once')
        test_folder=data/'streams/test'; test_folder.mkdir()
        for i in range(5):
            shutil.copy2(data/'streams/val/stream_00.h5',test_folder/f'stream_{i:02d}.h5')
        result=subprocess.run([sys.executable,str(ROOT/'run.py'),'predict','--device','cpu',
                               '--streams',str(test_folder),'--output',str(root/'test_output')],
                              cwd=root,capture_output=True,text=True,encoding='utf-8')
        if result.returncode: raise AssertionError(result.stdout+result.stderr)
        submission=pd.read_csv(root/'test_output/test_submission.csv')
        assert list(submission)==['stream_id','t_start','t_end','score','t_alarm']
        completion=json.loads((root/'test_output/completion.json').read_text())
        assert completion['status']=='PASS' and completion['test_score'] is None
        coverage=pd.read_csv(root/'test_output/coverage.csv')
        assert set(coverage.stream_id)=={f'test_{i:02d}' for i in range(5)}
        checks.append('portable CLI: five synthetic test streams, five-column submission and official validator')
    for result in checks: print('PASS:',result)
    report=ROOT/'results/smoke_test.json'; report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps({'status':'PASS','scope':'synthetic contracts, not full scratch convergence','checks':checks},indent=2))


if __name__=='__main__':
    main()
