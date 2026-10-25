"""Extract a real audit case with stream-continuous preprocessing and provenance."""
from pathlib import Path
import sys
import ast
import csv
import json
import hashlib
import numpy as np
from scipy.signal import lfilter
try:
    import h5py
except ModuleNotFoundError:
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'tmp/training08_testdeps'))
    import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PAPER=Path(__file__).resolve().parents[1]
OUT=PAPER/'data'
EXAMPLES=PAPER/'examples'
ROOT=PAPER.parents[1]
OUT.mkdir(exist_ok=True)
EXAMPLES.mkdir(exist_ok=True)
source=ROOT/'data/streams/val/stream_02.h5'
events=ROOT/'data/streams_events.csv'
archive=ROOT/'reports/training/2026-10-21/error_audit_case04_original.png'
capture=json.loads((archive.parent/'error_audit_capture_manifest.json').read_text(encoding='utf-8'))
entry=next(x for x in capture['images'] if x['archived_path'].endswith(archive.name))
assert hashlib.sha256(archive.read_bytes()).hexdigest()==entry['sha256']
with events.open(encoding='utf-8',newline='') as f:
    records=list(csv.DictReader(f))
gt=next(r for r in records if r['stream_id']=='val_02' and r['event_id']=='val_02_0106')
assert float(gt['t_start'])==1302.84 and float(gt['t_end'])==1304.84
assert gt['quality']=='normal' and gt['ignore']=='false' and gt['needs_review']=='false'
lo,hi=1299.84,1307.84
first,last=round(lo*50),round(hi*50)
alpha=-np.expm1(-1/(50*3.0))
raw=np.empty((3,last-first,368),dtype=np.float32)
residual=np.empty_like(raw); difference=np.empty_like(raw)
state=previous=None
with h5py.File(source,'r') as f:
    serials=f['radar_serials'][:]
    assert serials.tolist()==[29171,29444,30722]
    times=f['t'][first:last]
    np.testing.assert_allclose(times,np.arange(first,last)/50,rtol=0,atol=1e-9)
    for a in range(0,last,2048):
        b=min(a+2048,last)
        x=np.asarray(f['cir'][:,a:b,:],dtype=np.float32)
        if state is None:state=(1-alpha)*x[:,:1,:].astype(np.float64)
        background,state=lfilter([alpha],[1,-(1-alpha)],x,axis=1,zi=state)
        delta=np.empty_like(x)
        delta[:,0,:]=0 if previous is None else x[:,0,:]-previous
        delta[:,1:,:]=x[:,1:,:]-x[:,:-1,:]
        previous=x[:,-1,:].copy()
        left=max(a,first)
        if left<b:
            src=slice(left-a,b-a);dst=slice(left-first,b-first)
            raw[:,dst,:]=x[:,src,:]
            residual[:,dst,:]=(x-background).astype(np.float32)[:,src,:]
            difference[:,dst,:]=delta[:,src,:]
    np.testing.assert_array_equal(raw,f['cir'][:,first:last,:])
    fullshape=list(f['cir'].shape)
assert np.isfinite(raw).all() and np.isfinite(residual).all() and np.isfinite(difference).all()
np.testing.assert_array_equal(difference[:,1:,:],raw[:,1:,:]-raw[:,:-1,:])

# Verify the extraction against the exact current cache function, not a rewrite.
cache_source=(ROOT/'notebooks/cells/training02_prepare_cache.py').read_text(encoding='utf-8')
fn=next(n for n in ast.parse(cache_source).body if isinstance(n,ast.FunctionDef) and n.name=='feature_chunk')
notebook=json.loads((ROOT/'notebooks/experiments/01_cnn_tcn_sweep.ipynb').read_text(encoding='utf-8'))
notebook_source=next(''.join(c['source']) for c in notebook['cells']
                     if c['cell_type']=='code' and 'def feature_chunk(' in ''.join(c['source']))
notebook_fn=next(n for n in ast.parse(notebook_source).body
                 if isinstance(n,ast.FunctionDef) and n.name=='feature_chunk')
assert ast.dump(fn)==ast.dump(notebook_fn),'Current notebook preprocessing differs from extraction reference'
env={'np':np,'lfilter':lfilter,'EMA_ALPHA':alpha}
exec(compile(ast.Module(body=[fn],type_ignores=[]),'<cache-function>','exec'),env)
ema=prev=None
with h5py.File(source,'r') as f:
    for a in range(0,last,3071):
        b=min(last,a+3071)
        block,ema,prev=env['feature_chunk'](f['cir'][:,a:b,:],ema,prev)
        left=max(a,first)
        if left<b:
            np.testing.assert_array_equal(residual[:,left-first:b-first,:],block[left-a:,:,0,:].transpose(1,0,2))
            np.testing.assert_array_equal(difference[:,left-first:b-first,:],block[left-a:,:,1,:].transpose(1,0,2))
np.savez_compressed(OUT/'real_example.npz',times=times,cir=raw,residual=residual,
                    difference=difference,radar_serials=serials,gt=np.array([1302.84,1304.84]))
manifest={
 'stream_id':'val_02','event_id':gt['event_id'],'audit_gt_id':'gt_0444','fall_type':gt['fall_type'],
 'source_hdf5':str(source),'hdf5_shape':fullshape,'source_size_bytes':source.stat().st_size,
 'window_seconds':[lo,hi],'frame_interval_half_open':[first,last],'rate_hz':50,
 'ground_truth_seconds':[1302.84,1304.84],'radar_serials':serials.tolist(),
 'raw_crop_sha256':hashlib.sha256(raw.tobytes()).hexdigest(),
 'events_csv_sha256':hashlib.sha256(events.read_bytes()).hexdigest(),
 'feature_definition':'EMA residual tau3s and first difference; state carried from frame0, not window0',
 'feature_check':'array-exact match to existing feature_chunk with different chunk size3071',
 'notebook_feature_function_check':'AST identical to current main.ipynb feature_chunk',
 'normalization':'Displayed fields are native CIR/feature units, NOT normalized model input and NOT SNR',
 'audit_image':str(archive),'audit_image_sha256':entry['sha256'],
 'audit_origin':'Original user-supplied archived Colab output; no plot digitization or new inference',
 'checkpoint_epoch':12,'audit_decoder':{'high':.35,'low':.2,'merge_gap_s':.2,'min_duration_s':.2},
 'audit_mean_event_f1':.72,'audit_case_status':'FN at tIoU0.3; prediction overlaps GT with insufficient IoU',
 'not_claimed':'Not the current sweep winner; not D08; not independently re-inferred locally',
 'selection':'Same archived error-audit example deliberately chosen for traceability; not representative performance',
 'probability_arrays_available':False,
}
(OUT/'real_example_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')

plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','font.size':10})
for lang in ['en','vi']:
    vi=lang=='vi'
    fig,axes=plt.subplots(3,3,figsize=(15,9),sharex=True,sharey=True,layout='constrained')
    fields=[np.abs(raw),residual,difference]
    titles=(['|CIR gốc|','Residual: CIR − nền EMA','Sai phân giữa hai frame'] if vi
            else ['|Raw CIR|','Residual: CIR − EMA background','Frame-to-frame difference'])
    for col,field in enumerate(fields):
        limit=float(np.quantile(np.abs(field),.995))
        for row,radar in enumerate(serials):
            a=axes[row,col]
            im=a.imshow(field[row].T,origin='lower',aspect='auto',extent=[lo,hi,0,368],
                        cmap='magma' if col==0 else 'RdBu_r',vmin=0 if col==0 else -limit,vmax=limit)
            for boundary in [1302.84,1304.84]:a.axvline(boundary,color='#15F4CD',lw=1.6,ls='--')
            if row==0:a.set_title(titles[col],weight='bold')
            if col==0:a.set_ylabel(f'Radar {radar}\n'+('Ô range' if vi else 'Range bin'))
            if row==2:a.set_xlabel('Thời gian trong stream (s)' if vi else 'Stream time (s)')
        cb=fig.colorbar(im,ax=axes[:,col],shrink=.82,pad=.015)
        cb.set_label('Đơn vị CIR gốc' if vi else 'Native CIR units')
    fig.suptitle(('Dữ liệu thật' if vi else 'Real data')+' · val_02 · Chute04 · GT 1302.84–1304.84 s\n'+
                 ('Hai nét xanh: biên nhãn té; không phải dự đoán. Thang màu chung cho ba radar trong mỗi cột.' if vi else
                  'Cyan lines: fall-label boundaries, not predictions. Shared color scale across radars within each column.'),fontsize=13)
    fig.supxlabel(('Màu bão hòa tại P99.5 để hiển thị; không sửa giá trị dữ liệu. EMA chạy từ đầu stream. Đây là ví dụ lỗi được chọn có chủ đích.' if vi else
                   'Display saturation at P99.5 only; numeric data unchanged. EMA starts at stream origin. Deliberately selected error example.'),fontsize=9)
    fig.savefig(EXAMPLES/f'real_signal_example_{lang}.png',dpi=200)
    fig.savefig(EXAMPLES/f'real_signal_example_{lang}.svg')
    plt.close(fig)
print('PASS: real CIR/timestamp/GT, archive hash, exact original preprocessing across different chunks; exported bilingual real data panels.')
