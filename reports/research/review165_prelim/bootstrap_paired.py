import sys, numpy as np, pandas as pd, json
import types; sys.modules.setdefault("h5py", types.ModuleType("h5py"))
R='C:/workspace/project/ABC2027/'
sys.path.insert(0,R+'supplementary/checkpoints/best_083204'); sys.path.insert(0,R+'data/src')
import event_fusion as ef
from abc2027 import evaluate as ev
gt=ev.load_ground_truth(__import__('pathlib').Path(R+'data/streams_events.csv'),ignore_flagged=True)
gt=[g for g in gt if g['stream_id'].startswith('val')]
fam={'old':{}, 'context':{}, 'blend':{}}; cm=[{},{}]
for i in range(5):
    sid=f'val_{i:02d}'; d=np.load(R+f'supplementary/results/validation_rtx3050/members/{sid}.members.npz')
    m=[d[f'member_{k}'].astype(np.float64) for k in range(6)]
    fam['old'][sid]=np.mean(m[:4],0); fam['context'][sid]=np.mean(m[4:],0)
    fam['blend'][sid]=(sum(0.1875*x for x in m[:4])+sum(0.125*x for x in m[4:])).astype(np.float32).astype(np.float64)
    cm[0][sid]=m[4]; cm[1][sid]=m[5]
systems={}
for k in ['old__E35','context__D08','blend__E35']: systems[k]=ef.ef_apply_selected(fam,cm,k)[0]
for p in ef.ef_plan(): systems[p['id']]=ef.ef_predictions(fam,cm,p)[0]
BL=120.0
def items(preds,theta):
    out_tp=[];out_fp=[];out_fn=[]
    for sid in sorted(fam['old']):
        g=[x for x in gt if x['stream_id']==sid]; p=[x for x in preds if x['stream_id']==sid]
        r=ev._match_stream(g,p,theta)
        matched_gt={gi for _,gi,_ in r['pairs']}; matched_p={pi for pi,_,_ in r['pairs']}
        for gi,e in enumerate(r['scored']):
            b=(sid,int(e['t_start']//BL)); (out_tp if gi in matched_gt else out_fn).append(b)
        ign=[e for e in g if e['ignore']]
        for pi,q in enumerate(p):
            if pi in matched_p: continue
            if any(ev._intervals_overlap(q['t_start'],q['t_end'],e['t_start']-2,e['t_end']+2) for e in ign): continue
            out_fp.append((sid,int(q['t_start']//BL)))
    return out_tp,out_fp,out_fn
blocks=sorted({(sid,b) for sid in fam['old'] for b in range(int(len(fam['old'][sid])/50//BL)+1)})
bi={b:i for i,b in enumerate(blocks)}
def mat(preds):
    M=np.zeros((3,3,len(blocks)))
    for t,th in enumerate([.1,.3,.5]):
        for j,lst in enumerate(items(preds,th)):
            for b in lst: M[t,j,bi[b]]+=1
    return M
Ms={k:mat(v) for k,v in systems.items()}
def f1(M,w):
    s=(M*w).sum(-1); return np.mean(2*s[:,0]/(2*s[:,0]+s[:,1]+s[:,2]))
rng=np.random.default_rng(0); B=10000; n=len(blocks)
W=np.stack([np.bincount(rng.integers(0,n,n),minlength=n) for _ in range(B)])
base={k:f1(M,1) for k,M in Ms.items()}
for k in Ms: print(f'{k:32s} {base[k]:.4f}', [Ms[k][t].sum(-1).astype(int).tolist() for t in range(3)])
def ci(k):
    v=np.array([f1(Ms[k],w) for w in W]); return np.percentile(v,[2.5,97.5])
def pdiff(a,b):
    v=np.array([f1(Ms[a],w)-f1(Ms[b],w) for w in W]); return base[a]-base[b],np.percentile(v,[2.5,97.5]),(v<=0).mean()
for k in ['old__E35','blend__E35','blend_rescue_dual_moderate']: print('CI',k,ci(k))
for a,b in [('blend_rescue_dual_moderate','old__E35'),('blend_rescue_dual_moderate','blend__E35'),('blend_rescue_dual_moderate','blend_rescue_none'),('blend__E35','old__E35')]:
    print('diff',a,'-',b,pdiff(a,b))
print('n blocks',n)
