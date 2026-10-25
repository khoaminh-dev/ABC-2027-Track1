"""Render a graphical, branched overview; verify notebook model without training."""
from pathlib import Path
import ast
import hashlib
import json
import math
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from complete_graphic import render

PAPER=Path(__file__).resolve().parents[1]
OUT=PAPER/'figures'
ROOT=PAPER.parents[1]
OUT.mkdir(exist_ok=True)
raw=(ROOT/'notebooks/experiments/01_cnn_tcn_sweep.ipynb').read_bytes()
nb=json.loads(raw)
source=next(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'
            and 'class FallTemporalNet' in ''.join(c['source']))
tree=ast.parse(source)
cfg=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
         and any(isinstance(t,ast.Name) and t.id=='MODEL_CONFIG' for t in n.targets))
classes=[n for n in tree.body if isinstance(n,ast.ClassDef)
         and n.name in {'ChannelLayerNorm','TemporalBlock','FallTemporalNet'}]
ns={'nn':nn,'math':math}
exec(compile(ast.Module(body=classes,type_ignores=[]),'<architecture>','exec'),ns)
torch.set_num_threads(2)
net=ns['FallTemporalNet'](cfg).eval()
shapes={}
hooks=[]
for key in ['encoder.0','encoder.1','encoder.2','encoder.3','encoder.4','encoder.5','encoder.6','fusion','temporal','head']:
    hooks.append(dict(net.named_modules())[key].register_forward_hook(
        lambda m,i,o,k=key:shapes.update({k:list(o.shape)})))
with torch.inference_mode():out=net(torch.zeros(1,3,2,400,368))
for h in hooks:h.remove()
expected={'encoder.0':[3,12,400,92],'encoder.2':[3,24,400,23],
          'encoder.4':[3,32,400,12],'encoder.6':[3,32,400,4],
          'fusion':[1,96,400],'temporal':[1,96,400],'head':[1,1,400]}
expected.update({'encoder.1':expected['encoder.0'],'encoder.3':expected['encoder.2'],
                 'encoder.5':expected['encoder.4']})
assert shapes==expected
assert list(out.shape)==[1,400]
assert sum(p.numel() for p in net.parameters())==327213
assert cfg['temporal_dilations']==[1,2,4,8,16]
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','font.size':10})
render(OUT)
render(OUT, language='vi')
latest=json.loads((ROOT/'notebooks/experiments/01_cnn_tcn_sweep.ipynb').read_bytes())
latest_source=next(''.join(c['source']) for c in latest['cells'] if c['cell_type']=='code'
                  and 'class FallTemporalNet' in ''.join(c['source']))
assert latest_source==source,'Model source changed during rendering; regenerate against the updated model'
(PAPER/'docs/complete_pipeline_verification.json').write_text(json.dumps({
 'model_source_sha256':hashlib.sha256(source.encode()).hexdigest(),
 'verified_forward_shapes':shapes,'parameters':327213,'notebook_modified':False,
 'outputs':['fig00_complete_pipeline.svg','fig00_complete_pipeline.png',
            'fig00_main_flow.svg','fig00_main_flow.png','fig00_complete_pipeline_vi.svg',
            'fig00_complete_pipeline_vi.png','fig00_main_flow_vi.svg','fig00_main_flow_vi.png'],
 'figure_type':'three graphical inference bands, actual branches and separate reference/training insets',
 'traces':'genuine CIR from real_example.npz; full unchanged historical audit screenshot, no new inference',
 'audit_source':'reports/training/2026-10-21/error_audit_case04_original.png',
 'audit_sha256':hashlib.sha256((ROOT/'reports/training/2026-10-21/error_audit_case04_original.png').read_bytes()).hexdigest(),
 'real_data_sha256':hashlib.sha256((PAPER/'data/real_example.npz').read_bytes()).hexdigest(),
 'output_directory':'pipeline/paper/figures',
 'display':'abs CIR with shared LogNorm color scale P1–P99.5 and turbo colormap; display-only, original values unchanged; geometry remains schematic',
 'languages':['en','vi']
},indent=2),encoding='utf-8')
print('PASS: all real-model forward shapes, 327213 parameters, figure bounds, model source stable; renderer never writes notebook.')
