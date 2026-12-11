import numpy as np, pandas as pd
R='C:/workspace/project/ABC2027/'
comp=pd.read_csv(R+'data/streams_composition.csv'); comp=comp[comp.stream_id.str.startswith('val')]
ev=pd.read_csv(R+'data/streams_events.csv'); ev=ev[ev.stream_id.str.startswith('val')]
print(comp[comp.kind=='other'][['stream_id','path','label','t_start','t_end']].to_string())
agg={'adl':[], 'other':[], 'fall_margin_far':[], 'fall_margin_near':[], 'event':[]}
mx={'adl':[], 'other':[], 'fall_margin_far':[]}
for i in range(5):
    sid=f'val_{i:02d}'; d=np.load(R+f'supplementary/results/validation_rtx3050/members/{sid}.members.npz')
    m=[d[f'member_{k}'] for k in range(6)]
    pA=sum(0.1875*x for x in m[:4])+sum(0.125*x for x in m[4:]); pC=(m[4]+m[5])/2
    n=len(pA); t=np.arange(n)/50
    lab=np.full(n,'',dtype=object)
    for c in comp[comp.stream_id==sid].itertuples():
        a,b=int(c.t_start*50),int(c.t_end*50); lab[a:b]=c.kind
    evm=np.zeros(n,bool); near=np.zeros(n,bool)
    for e in ev[ev.stream_id==sid].itertuples():
        a,b=int(e.t_start*50),int(e.t_end*50); evm[a:b]=True; near[max(0,a-150):b+150]=True
    sel={'adl':(lab=='adl')&~near,'other':(lab=='other')&~near,'fall_margin_far':(lab=='fall')&~near,'fall_margin_near':(lab=='fall')&near&~evm,'event':evm}
    for k,s in sel.items(): agg[k].append(np.c_[pA[s],pC[s]])
for k,v in agg.items():
    v=np.concatenate(v); print(f'{k:18s} frames={len(v):7d} ({len(v)/50/60:.1f} min)  mean pA={v[:,0].mean():.4f} pC={v[:,1].mean():.4f}  frac pA>=.3={np.mean(v[:,0]>=.3):.4f} frac pC>=.2={np.mean(v[:,1]>=.2):.4f}')
