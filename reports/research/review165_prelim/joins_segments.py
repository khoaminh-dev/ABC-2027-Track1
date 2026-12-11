import sys,types; sys.modules.setdefault("h5py", types.ModuleType("h5py"))
import numpy as np, pandas as pd
R='C:/workspace/project/ABC2027/'
comp=pd.read_csv(R+'data/streams_composition.csv'); comp=comp[comp.stream_id.str.startswith('val')]
print(comp.kind.value_counts().to_dict())
pred=pd.read_csv(R+'supplementary/results/validation_rtx3050/validation_recomputed.csv')
ev=pd.read_csv(R+'data/streams_events.csv'); ev=ev[ev.stream_id.str.startswith('val')]
def tiou(a0,a1,b0,b1):
    i=max(0,min(a1,b1)-max(a0,b0)); u=max(a1,b1)-min(a0,b0); return i/u
rows=[]
for p in pred.itertuples():
    c=comp[comp.stream_id==p.stream_id].sort_values('t_start')
    e=ev[ev.stream_id==p.stream_id]
    best=max([tiou(p.t_start,p.t_end,x.t_start,x.t_end) for x in e.itertuples()]+[0])
    mid=(p.t_start+p.t_end)/2
    seg=c[(c.t_start<=mid)&(c.t_end>mid)].iloc[-1]
    # joins: segment starts (excluding 0)
    js=c.t_start.values[1:]; kinds=list(zip(c.kind.values[:-1],c.kind.values[1:]))
    dist=np.abs(js-mid); j=dist.argmin()
    rows.append(dict(sid=p.stream_id,s=p.t_start,e=p.t_end,best_tiou=round(best,2),seg_kind=seg.kind,near_join_s=round(dist[j],2),join=f'{kinds[j][0]}->{kinds[j][1]}'))
d=pd.DataFrame(rows)
d['status']=np.where(d.best_tiou>=0.3,'TP-ish','nonTP')
print(d[d.status=='nonTP'].to_string())
print(d.groupby(['status','seg_kind']).size())
# segment durations ADL
c=comp; print('n joins', len(c)-5, 'ADL-ADL joins', sum((c.kind.values[:-1]=='adl')&(c.kind.values[1:]=='adl')))
