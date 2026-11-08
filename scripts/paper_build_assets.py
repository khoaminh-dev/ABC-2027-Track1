"""Vector research figures and tables from recorded outputs + one real signal crop."""
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tmp/training08_testdeps'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PAPER=ROOT/'paper/abc2027_ieee'
FIG=PAPER/'figures'; TABLE=PAPER/'tables'; E=PAPER/'evidence'
BLUE='#1768AC'; TEAL='#008577'; ORANGE='#D66B18'; PURPLE='#7244A5'; RED='#B32942'; INK='#142B43'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,
    'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})


def records(name,index):
    rows=json.loads((E/(name+'.json')).read_text(encoding='utf-8'))['tables'][index]['rows']
    return [dict(zip(rows[0][1:],row[1:])) for row in rows[1:]]


def save(fig,name):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.04)
    fig.savefig(FIG/(name+'.png'),bbox_inches='tight',pad_inches=.04,dpi=210)
    plt.close(fig)


def box(ax,x,y,w,h,title,body,color=BLUE,size=8):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=0.06',
                              facecolor=color+'10',edgecolor=color,linewidth=1.25))
    title_text=ax.text(x+w/2,y+h*.82,title,ha='center',va='center',weight='bold',fontsize=size,color=color)
    body_text=ax.text(x+w/2,y+h*.36,body,ha='center',va='center',fontsize=size-.3,color=INK,linespacing=1.25)
    # Fit each text region to its own box, never into the arrow gutters.
    ax.figure.canvas.draw()
    renderer=ax.figure.canvas.get_renderer()
    for label,fraction in [(title_text,.27),(body_text,.59)]:
        bounds=label.get_window_extent(renderer)
        p0=ax.transData.transform((x,y)); p1=ax.transData.transform((x+w*.92,y+h*fraction))
        factor=min(1,(p1[0]-p0[0])/bounds.width,(p1[1]-p0[1])/bounds.height)
        label.set_fontsize(label.get_fontsize()*factor)


def arrow(ax,a,b,color=INK,via=None):
    if via:
        pts=[a]+via+[b]
        ax.plot(*zip(*pts[:-1]),color=color,lw=1.1)
        a=pts[-2]
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,lw=1.1,color=color))


def flow():
    fig,ax=plt.subplots(figsize=(7.16,4.45)); ax.set(xlim=(0,10),ylim=(0,5.6)); ax.axis('off')
    box(ax,.05,4.25,2.0,1.1,'ONE STREAM','3 radars · 50 Hz\n184 complex bins\n368 stored I/Q values')
    box(ax,2.45,4.25,2.2,1.1,'PREPROCESSING','EMA residual + difference\nTrain RMS → asinh')
    box(ax,5.05,4.25,2.25,1.1,'FRAME MODELS','4 base CNN–TCNs\n2 context CNN–TCNs',TEAL)
    box(ax,7.7,4.25,2.25,1.1,'FRAME FUSION','75% base + 25% context\nDirect six-model sum',TEAL)
    for a,b in [((2.05,4.8),(2.45,4.8)),((4.65,4.8),(5.05,4.8)),((7.3,4.8),(7.7,4.8))]: arrow(ax,a,b)
    box(ax,.05,2.35,2.35,1.25,'STATE CONTEXT','129 descriptors\nPast/future: 1, 2, 4 s\nSaved train scaler',PURPLE)
    arrow(ax,(1.05,4.25),(1.05,3.6),PURPLE)
    arrow(ax,(2.4,2.95),(5.05,4.45),PURPLE,[(4.85,2.95),(4.85,4.45)])
    box(ax,5.05,2.35,2.25,1.25,'PROPOSALS','2-model context mean\nD08: .35/.20\ngap .20 s; min .60 s',PURPLE)
    arrow(ax,(6.17,4.25),(6.17,3.6),PURPLE)
    box(ax,7.7,2.35,2.25,1.25,'ANCHORS','Decode fused probabilities\nE35: .80/.30\ngap .40 s; min .20 s',TEAL)
    arrow(ax,(8.8,4.25),(8.8,3.6),TEAL)
    box(ax,5.05,.25,4.9,1.4,'ANCHOR-PRESERVING EVENT RESCUE',
        'Keep every anchor unchanged\nAdd only non-overlapping proposals supported by BOTH models\nEach: p ≥ .35 on ≥ 20% of proposal frames\nAnchor scores > .5; added scores ≤ .49',ORANGE)
    arrow(ax,(6.17,2.35),(6.17,1.65),PURPLE); arrow(ax,(8.8,2.35),(8.8,1.65),TEAL)
    box(ax,.05,.25,3.55,1.4,'EVENT CSV','stream_id, t_start, t_end, score, t_alarm\nt_alarm = t_start (offline)\nProcess each stream independently',BLUE)
    arrow(ax,(5.05,.95),(3.6,.95),ORANGE)
    ax.text(.05,5.55,'(a) Signal → probabilities',weight='bold',color=INK)
    ax.text(.05,1.96,'(b) Fixed label-free decision rules',weight='bold',color=INK)
    save(fig,'fig01_pipeline')


def architecture():
    fig,ax=plt.subplots(figsize=(7.16,4.55)); ax.set(xlim=(0,10),ylim=(0,5.8)); ax.axis('off')
    box(ax,.05,4.3,1.65,1.15,'INPUT','B × 3 × 2\n× 400 × 368\n8 s window',size=7.6)
    box(ax,2.0,4.3,3.5,1.15,'SHARED RADAR ENCODER',
        'Conv2D 2→12: 3×9, stride 1×4\nConv2D 12→24: 3×7, stride 1×4\nConv2D 24→32: 1×5, stride 1×2',size=8)
    box(ax,5.85,4.3,1.65,1.15,'POOL / CONCAT','Component axis → 4\n3 × 32 × 4\n= 384 channels',size=7.6)
    box(ax,7.85,4.3,2.1,1.15,'RADAR FUSION','Conv1D 384→96, k=1\nGELU → B × 96 × 400',TEAL,size=7.6)
    for a,b in [((1.7,4.87),(2,4.87)),((5.5,4.87),(5.85,4.87)),((7.5,4.87),(7.85,4.87))]: arrow(ax,a,b)
    box(ax,.05,2.5,3.65,1.05,'CONTEXT BRANCH (OPTIONAL)',
        '129→32 pointwise conv + GELU\nResidual blocks d=1,2 → LN → 32→96',PURPLE,size=8)
    box(ax,4.15,2.5,1.3,1.05,'ADD','f + γg(c)\nγ initialized .1',PURPLE,size=8)
    arrow(ax,(3.7,3.02),(4.15,3.02),PURPLE)
    arrow(ax,(8.9,4.3),(4.8,3.55),TEAL,[(8.9,3.9),(4.8,3.9)])
    box(ax,5.95,2.5,4.,1.05,'TEMPORAL STACK + OUTPUT',
        '5 residual blocks: dilation 1, 2, 4, 8, 16\nLN → 96→1 pointwise conv → sigmoid\nRetain center frames [100,300): 4 s core',TEAL,size=8)
    arrow(ax,(5.45,3.02),(5.95,3.02),TEAL)
    ax.text(.05,2.1,'One temporal block (width 96; context branch width 32):',weight='bold',color=INK)
    box(ax,.6,.45,2.05,.95,'FIRST CONV','Channel LN → Conv1D k=3,d\nGELU → dropout .15',TEAL,size=7.6)
    box(ax,3.35,.45,2.05,.95,'SECOND CONV','Channel LN → Conv1D k=3,d\nGELU → dropout .15',TEAL,size=7.6)
    box(ax,6.05,.45,1.15,.95,'SUM','x + F(x)',ORANGE,size=8)
    arrow(ax,(.05,.92),(.6,.92)); arrow(ax,(2.65,.92),(3.35,.92)); arrow(ax,(5.4,.92),(6.05,.92)); arrow(ax,(7.2,.92),(7.65,.92))
    arrow(ax,(.28,.92),(6.6,1.4),ORANGE,[(.28,1.73),(6.6,1.73)])
    ax.text(7.85,.92,'No causal mask\nNo temporal downsampling',va='center',fontsize=7.5,color=INK)
    ax.text(.05,5.7,'Tensor dimensions and residual pathways',weight='bold',color=INK)
    save(fig,'fig02_architecture')


def charts():
    controls=records('04_event_level_fusion',1)
    final=records('08_six_member_oof_marginal_selector',6)[0]
    data=controls+[final]
    labels=['Base ensemble\nE35','Context mean\nD08','75/25 blend\nE35','Blend + gated\nevent rescue']
    colors=[BLUE,PURPLE,TEAL,ORANGE]
    fig,axs=plt.subplots(1,2,figsize=(7.16,2.65),layout='constrained')
    for i,(r,c) in enumerate(zip(data,colors)):
        axs[0].plot([.1,.3,.5,.7],[float(r[f'f1@{t}']) for t in ['0.1','0.3','0.5','0.7']],'-o',color=c,label=labels[i].replace('\n',' '),ms=4)
    axs[0].set(xlabel='Temporal IoU threshold',ylabel='Event F1',xticks=[.1,.3,.5,.7],ylim=(.35,1),title='(a) Localization sensitivity')
    axs[0].grid(alpha=.18); axs[0].legend(loc='lower left',fontsize=6.2)
    x=np.arange(4); width=.34
    axs[1].bar(x-width/2,[int(r['tp@0.3']) for r in data],width,color=TEAL,label='True positives')
    axs[1].bar(x+width/2,[int(r['fp@0.3']) for r in data],width,color=RED,label='False positives')
    for i,r in enumerate(data):
        for dx,k in [(-width/2,'tp@0.3'),(width/2,'fp@0.3')]:
            axs[1].text(i+dx,int(r[k])+1,r[k],ha='center',fontsize=7)
    axs[1].set(xticks=x,xticklabels=labels,ylabel='Events at tIoU 0.3',ylim=(0,73),title='(b) Sensitivity vs. false detections')
    axs[1].legend(loc='upper right',fontsize=6.5); axs[1].grid(axis='y',alpha=.15)
    save(fig,'fig03_results')
    recall=records('04_event_level_fusion',4)
    fig,ax=plt.subplots(figsize=(3.48,2.4),layout='constrained')
    for j,(method,label,color) in enumerate([('blend__E35','Blend',TEAL),('blend_rescue_dual_moderate','Rescue',ORANGE),('context__D08','Context',PURPLE)]):
        rows=[r for r in recall if r['candidate']==method and r['tiou']=='0.3']
        values=[int(r['tp'])/int(r['evaluable']) for r in rows]
        bars=ax.bar(np.arange(4)+(j-1)*.26,values,.25,label=label,color=color)
        for b,r in zip(bars,rows): ax.text(b.get_x()+b.get_width()/2,b.get_height()+.012,r['tp'],ha='center',fontsize=6)
    ax.set(xticks=range(4),xticklabels=['Chute01\n(n=14)','Chute02\n(n=19)','Chute03\n(n=20)','Chute04\n(n=14)'],
           ylim=(0,1.19),ylabel='Recall at tIoU 0.3')
    ax.legend(loc='upper center',ncol=3,fontsize=6.5); ax.grid(axis='y',alpha=.15)
    save(fig,'fig04_recall')
    a=np.load(ROOT/'pipeline/paper/data/real_example.npz',allow_pickle=False)
    t=a['times']-a['gt'][0]; gt=a['gt']-a['gt'][0]
    fig,axes=plt.subplots(2,1,figsize=(3.48,3.05),layout='constrained')
    amplitude=np.hypot(a['cir'][1,:,:184],a['cir'][1,:,184:])
    v=np.percentile(amplitude,[2,98])
    im=axes[0].imshow(amplitude.T,aspect='auto',origin='lower',extent=[t[0],t[-1]+.02,0,184],cmap='viridis',vmin=v[0],vmax=v[1],rasterized=True)
    axes[0].set(ylabel='Complex-bin index',title='(a) Radar 29444: CIR amplitude')
    cb=fig.colorbar(im,ax=axes[0],pad=.02); cb.set_label('Native units',fontsize=7)
    for i,c in enumerate([BLUE,ORANGE,PURPLE]):
        energy=np.sqrt(np.mean(a['difference'][i].astype(float)**2,axis=1))
        axes[1].plot(t,energy,color=c,lw=1,label=str(a['radar_serials'][i]))
    for ax in axes:
        ax.axvspan(*gt,color=RED,alpha=.13)
        for bound in gt: ax.axvline(bound,color=RED,lw=.8,ls='--')
    axes[1].set(xlabel='Seconds relative to annotated onset',ylabel='Difference RMS',title='(b) Motion differs across radars')
    axes[1].ticklabel_format(axis='y',style='sci',scilimits=(0,0)); axes[1].legend(ncol=3,fontsize=6,loc='upper left')
    save(fig,'fig05_real_signal')
    # Source values remain traceable; never digitize plots or invent test labels.
    (E/'figure_sources.json').write_text(json.dumps({'fig01':'current inference and event_fusion_core.py',
        'fig02':'training03_model_smoke.py and context_state_model.py',
        'fig03':['04_event_level_fusion:table1','08_six_member_oof_marginal_selector:table6'],
        'fig04':'04_event_level_fusion:table4','fig05':'pipeline/paper/data/real_example.npz; deliberately selected val_02 Chute04; no model predictions'},indent=2),encoding='utf-8')


def tables():
    controls=records('04_event_level_fusion',1); final=records('08_six_member_oof_marginal_selector',6)[0]
    baseline=records('08_six_member_oof_marginal_selector',2)[0]
    data=[baseline]+controls+[final]
    labels=['Official energy','Base ensemble (E35)','Context mean (D08)','75/25 blend (E35)','Blend + gated rescue']
    lines=[]
    for label,row in zip(labels,data):
        vals=[float(row[k]) for k in ['mean_event_f1','f1@0.1','f1@0.3','f1@0.5','f1@0.7']]
        lines.append(label+' & '+' & '.join(f'{v:.4f}' for v in vals)+' & '+' & '.join(row[k] for k in ['tp@0.3','fp@0.3','fn@0.3'])+' & '+f"{float(row['fa_per_hour@0.3']):.2f}"+r' \\')
    (TABLE/'main_results.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fusion=records('04_event_level_fusion',2)
    names={'old__E35':'Base only','context__D08':'Context only','blend__E35':'Blend only',
           'old_rescue_none':'Base + no gate','old_rescue_single_strong':'Base + one strong',
           'old_rescue_dual_moderate':'Base + dual moderate','blend_rescue_none':'Blend + no gate',
           'blend_rescue_single_strong':'Blend + one strong','blend_rescue_dual_moderate':'Blend + dual moderate'}
    (TABLE/'rescue_ablation.tex').write_text('\n'.join(names[r['candidate']]+' & '+f"{float(r['mean_event_f1']):.4f}"+' & '+
        '/'.join(r[k] for k in ['tp@0.3','fp@0.3','fn@0.3'])+r' \\' for r in fusion)+'\n',encoding='utf-8')
    rows=records('03_context_state_fusion',5)
    (TABLE/'paired_context.tex').write_text('\n'.join(' & '.join([r['seed'],r['arm'],r['best_epoch'],f"{float(r['mean_event_f1']):.4f}",r['tp@0.3'],r['fp@0.3']])+r' \\' for r in rows)+'\n',encoding='utf-8')


def parameters():
    import torch
    from build_context_state import inference_library
    ns={}; exec(inference_library(),ns)
    tree=ast.parse((ROOT/'notebooks/cells/training03_model_smoke.py').read_text(encoding='utf-8'))
    cfg=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='MODEL_CONFIG' for t in n.targets))
    counts=[]
    for context in [False,True]:
        net=ns['ContextFallNet']({**cfg,'use_context':context,'context_features':129,'context_width':32})
        counts.append(sum(p.numel() for p in net.parameters()))
    metrics={'base_parameters':counts[0],'context_parameters':counts[1],'six_model_parameters':4*counts[0]+2*counts[1],
             'note':'Code-derived parameter counts, no new training/inference benchmark'}
    (E/'architecture_counts.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(metrics)


def main():
    FIG.mkdir(exist_ok=True); TABLE.mkdir(exist_ok=True)
    flow(); architecture(); charts(); tables(); parameters()
    print('Built 5 vector PDFs + PNG previews and 3 traceable result tables')


if __name__=='__main__': main()
