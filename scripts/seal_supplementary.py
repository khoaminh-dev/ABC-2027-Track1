"""Inventory, seal and ZIP only the reviewed portable deliverable."""
import ast
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import shutil
import zipfile

import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'supplementary'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')


def assignment(path, name, ns=None):
    node = next(n for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n,ast.Assign)
                and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
    return eval(compile(ast.Expression(node.value),str(path),'eval'), ns or {})


def main():
    versions = {d.metadata['Name'].lower().replace('_','-'):d.version for d in metadata.distributions()}
    # The venv contains only explicitly installed ML/test dependencies.
    lock = '\n'.join(
        f'{name}=={version}' for name,version in sorted(versions.items()) if name not in {'pip','uv','torch'}) + '\n'
    (PACKAGE/'requirements-lock.txt').write_text(lock,encoding='utf-8')
    (PACKAGE/'requirements-torch.txt').write_text('--index-url https://download.pytorch.org/whl/cu130\ntorch==2.11.0\n',encoding='utf-8')
    save(PACKAGE/'reference/environment.json',{'python':platform.python_version(),'os':platform.system(),
        'torch':str(torch.__version__),'cuda':torch.version.cuda,'packages':versions,
        'gpu':torch.cuda.get_device_name() if torch.cuda.is_available() else None})
    stages=PACKAGE/'training_steps'
    basefile=next(stages.glob('05_*.py')); modelfile=next(stages.glob('03_*.py'))
    fit=assignment(basefile,'FIT_CONFIG',{'SEED':2027})
    plan=assignment(basefile,'RETRAIN_PLAN')
    model=assignment(modelfile,'MODEL_CONFIG')
    save(PACKAGE/'configs/training.json',{
        'execution':'Fixed executable configs in training_steps; descriptive JSON, not silently overridden CLI flags.',
        'base_fit':fit,'base_plan':plan,'backbone_config':model,
        'context_fit_overrides':{'seeds':[2027,3407],'epochs':30,'minimum_epochs':30,'early_stop_patience':31,
                                 'checkpoint_selection':'D08'},
        'context_model_overrides':{'use_context':True,'context_features':129,'context_width':32},
        'base_checkpoint_decoders':[
            {'high':.35,'low':.2,'merge_s':.2,'min_s':.2},
            {'high':.5,'low':.3,'merge_s':.2,'min_s':.2},
            {'high':.65,'low':.4,'merge_s':.2,'min_s':.2},
            {'high':.35,'low':.2,'merge_s':.2,'min_s':.6}],
        'sampling':'2048 windows overrides architecture smoke-test default 1024',
        'full_scratch_run_performed_during_packaging':False})
    bundle=PACKAGE/'checkpoints/best_083204'
    pipeline=json.loads((bundle/'base_models/pipeline.json').read_text(encoding='utf-8'))
    rows=[]
    for i,member in enumerate(pipeline['members']):
        checkpoint=torch.load(bundle/'base_models'/member['checkpoint'],map_location='cpu',weights_only=True)
        rows.append({'index':i,'checkpoint':member['checkpoint'],'sha256':member['sha256'],
                     'weight':member['weight'],'epoch':checkpoint['epoch'],
                     'seed':plan[i]['seed'] if i<4 else checkpoint['fit_config']['seed'],
                     'seed_source':'fixed historical member plan' if i<4 else 'checkpoint fit_config',
                     'model_config':checkpoint['model_config'],
                     'fit_config_in_checkpoint':checkpoint.get('fit_config')})
    save(PACKAGE/'reference/checkpoint_inventory.json',rows)
    # Only small verification reports, not raw data/cache/per-frame arrays.
    target=PACKAGE/'reference/local_verification'; target.mkdir(exist_ok=True)
    source=PACKAGE/'results/validation_rtx3050'
    for name in ['validation_verification.json','validation_probability_errors.csv','runtime_contract.json','completion.json','coverage.csv']:
        shutil.copy2(source/name,target/name)
    shutil.copy2(PACKAGE/'results/smoke_test.json',target/'smoke_test.json')
    for path in PACKAGE.rglob('*.py'):
        compile(path.read_text(encoding='utf-8'),str(path),'exec')
    top_files={'README.md','DATA_SETUP.md','THIRD_PARTY_NOTICES.md','requirements-lock.txt','requirements-torch.txt','run.py','train.py','verify_package.py'}
    top_dirs={'src','training_steps','configs','checkpoints','notebooks','reference','third_party','tests'}
    files=[]
    for path in sorted(PACKAGE.rglob('*')):
        if not path.is_file(): continue
        rel=path.relative_to(PACKAGE)
        if rel.parts[0] not in top_dirs and rel.as_posix() not in top_files: continue
        if '__pycache__' in rel.parts and rel.parts[0]!='checkpoints': continue
        if path.suffix.lower() in {'.h5','.hdf5','.zip'}: raise ValueError(f'Forbidden release file: {rel}')
        files.append(path)
    manifest=PACKAGE/'MANIFEST.sha256'
    manifest.write_text(''.join(f'{sha(path)}  {path.relative_to(PACKAGE).as_posix()}\n' for path in files),encoding='utf-8')
    archive=ROOT/'releases/ABC2027_Supplementary_083204.zip'
    archive.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in files+[manifest]: z.write(path,'ABC2027_Supplementary/'+path.relative_to(PACKAGE).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len([n for n in z.namelist() if n.endswith('.pt')])==6
        assert not any(n.endswith(('.h5','.hdf5')) for n in z.namelist())
    (archive.with_suffix('.zip.sha256')).write_text(f'{sha(archive)}  {archive.name}\n',encoding='utf-8')
    print(json.dumps({'zip':str(archive),'files':len(files)+1,'bytes':archive.stat().st_size,'sha256':sha(archive)},indent=2))


if __name__=='__main__': main()
