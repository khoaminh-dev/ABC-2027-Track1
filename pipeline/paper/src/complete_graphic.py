"""Graphical, branched overview of the implemented radar pipeline."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle, Polygon, Circle, FancyArrowPatch
from matplotlib.transforms import Bbox
from encoder_graphic import draw_encoder
from pipeline_vietnamese import translate


def render(out, language='en'):
    W,H=1800,1600
    fig,ax=plt.subplots(figsize=(18,16),dpi=110)
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,W),ylim=(H,0)); ax.axis('off')
    INK='#132C41'; EDGE='#37556D'; BLUE='#2495E5'; PALE='#D8EDFF'
    GREEN='#36B99D'; PURPLE='#AB8EE4'; ORANGE='#FFAD42'; GRAY='#E5EBF1'
    texts=[]

    def text(x,y,s,size=10,ha='center',color=INK,weight='normal',rot=0):
        s=translate(s) if language=='vi' else s
        t=ax.text(x,y,s,fontsize=size,ha=ha,va='center',color=color,
                  weight=weight,rotation=rot,linespacing=1.3)
        texts.append(t);return t

    def arrow(points,color=EDGE,dashed=False,head=True,lw=1):
        for j,(a,b) in enumerate(zip(points[:-1],points[1:])):
            ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>' if head and j==len(points)-2 else '-',
                         mutation_scale=9,color=color,lw=lw,linestyle=(0,(3,3)) if dashed else '-',
                         shrinkA=0,shrinkB=0))

    def box(x,y,w,h,label,fill=GRAY,size=10):
        ax.add_patch(Rectangle((x,y),w,h,fc=fill,ec=EDGE,lw=.8))
        text(x+w/2,y+h/2,label,size)

    def band(y,n,title,subtitle=None):
        ax.plot([25,1775],[y,y],color='#D4DEE5',lw=.8)
        ax.add_patch(Circle((44,y+24),14,fc=INK,ec='none'))
        text(44,y+24,n,11,color='white',weight='bold')
        text(68,y+24,title,13,ha='left',weight='bold')
        if subtitle:text(1770,y+24,subtitle,9,ha='right',color=EDGE)

    def port(x,y,s):
        ax.add_patch(Circle((x,y),13,fc='white',ec=EDGE,lw=1))
        text(x,y,s,10,weight='bold')

    def tensor(x,y,h=40,depth=14,color=BLUE,n=5,skew=20):
        for d in np.linspace(depth,0,n):
            ax.add_patch(Polygon([(x+d,y-h/2),(x+d+skew,y-h/2-10),
                         (x+d+skew,y+h/2-10),(x+d,y+h/2)],fc=color,ec=EDGE,lw=.5,alpha=.45))

    def encoder(x,y):
        # Three compact Conv→GELU pairs, then pooled output; not a text box.
        for a,b in [(39,61),(109,132),(184,209)]:
            arrow([(x+a,y),(x+b,y)],lw=.6)
        for dx,h,d in [(0,53,10),(63,36,17),(134,24,23)]:
            tensor(x+dx,y,h,d,BLUE,6,22)
            tensor(x+dx+d+2,y,h,3,ORANGE,2,22)
        tensor(x+211,y,12,23,GREEN,7,22)
        arrow([(x-13,y),(x-2,y)])
        arrow([(x+258,y),(x+280,y)])

    text(28,33,'Multi-radar fall localization',22,ha='left',weight='bold')
    text(28,64,'Continuous signal → shared spatial encoding → temporal context → frame probabilities → fall intervals',11,ha='left',color=EDGE)
    text(1773,41,'IMPLEMENTED CNN–TCN\n327,213 trainable parameters',10,ha='right',weight='bold')

    # 1. The actual signal fork, independently applied to each radar.
    band(92,'1','Signal representation and windowing','Continuous-stream preprocessing; batch axis omitted throughout')
    real=np.load(out.parent/'data/real_example.npz')
    cir=np.abs(real['cir'])
    assert cir.shape==(3,400,368)
    vmax=float(np.quantile(cir,.995))
    vmin=float(np.quantile(cir[cir>0],.01))
    display_norm=LogNorm(vmin=vmin,vmax=vmax,clip=True)
    text(136,142,'time → · range ↓',7.5,color=EDGE)
    for j,radar in enumerate(['29171','29444','30722']):
        y=154+j*48
        ax.imshow(cir[j].T,extent=(62,211,y+34,y),cmap='turbo',norm=display_norm,
                  aspect='auto',interpolation='nearest')
        ax.add_patch(Rectangle((62,y),149,34,fc='none',ec=EDGE,lw=.6))
        text(52,y+17,radar,8,ha='right')
    text(136,306,'Real CIR · val_02 · 50 Hz',9,weight='bold')
    text(136,323,'1299.84–1307.84 s · |CIR|',8,color=EDGE)
    text(136,337,'Shared log colors · P1–P99.5',7.5,color=EDGE)
    for yy in [171,219,267]:arrow([(211,yy),(232,yy)],head=False,lw=.7)
    arrow([(232,171),(232,267)],head=False,lw=.7)
    arrow([(232,219),(259,219)])
    text(259,143,'3-radar tensor\nnot a sum',7,color=EDGE)
    ax.add_patch(Circle((259,219),2.8,fc=INK,ec='none'))
    arrow([(259,219),(281,219),(281,179),(311,179)])
    arrow([(259,219),(281,219),(281,262),(311,262)])
    box(311,151,184,56,'EMA residual\nC(t) − EMA(t)',PALE,11)
    box(311,234,184,56,'Frame difference\nC(t) − C(t−1)',PALE,10)
    text(404,138,'τ = 3 s',9,color=EDGE)
    arrow([(495,179),(527,179),(527,206),(560,206)])
    arrow([(495,262),(527,262),(527,231),(560,231)])
    tensor(563,224,66,13,BLUE,2,28)
    text(583,280,'Stack 2 channels',10,weight='bold')
    text(583,299,'for each radar',9,color=EDGE)
    arrow([(608,219),(649,219)])
    box(649,194,132,50,'÷ RMS\nfit on TRAIN only',PALE,10)
    arrow([(781,219),(811,219)])
    box(811,194,103,50,'asinh',PALE,12)
    text(780,279,'Per-radar / per-channel scaling',9,color=EDGE)
    arrow([(914,219),(965,219)])
    text(1125,163,'Slide a 400-frame window',11,weight='bold')
    for x,w,label,c in [(975,76,'100',GRAY),(1051,152,'200',GREEN),(1203,76,'100',GRAY)]:
        box(x,190,w,53,label,c,12)
    text(1127,260,'2 s context    |    4 s core    |    2 s context',9)
    text(1127,282,'Inference stride: 200 frames',9,color=EDGE)
    arrow([(1279,219),(1344,219)])
    for j in range(3):tensor(1370+j*28,227,77,7,BLUE,2,37)
    text(1432,292,'3 × 2 × 400 × 368',11,weight='bold')
    arrow([(1473,219),(1640,219)])
    port(1653,219,'A')
    text(1652,253,'Three radar paths',10)
    text(1770,324,'EMA and difference state continue across I/O chunks; reset only at stream boundaries.',9,ha='right',color=EDGE)

    # 2. Parallel radar paths, weight sharing, concat, actual five-block TCN.
    band(352,'2','Radar encoding, fixed-order fusion and temporal context','Noncausal convolutions · temporal length remains 400')
    port(49,534,'A')
    arrow([(62,534),(85,534)],head=False)
    arrow([(85,445),(85,623)],head=False)
    for j,radar in enumerate(['29171','29444','30722']):
        y=445+89*j
        arrow([(85,y),(110,y)])
        tensor(111,y,45,6,BLUE,2,17)
        text(131,y+32,radar,8)
        arrow([(138,y),(168,y)])
        encoder(182,y)
        tensor(469,y,17,24,GREEN,7,20)
        text(493,y+29,'128 / frame',8)
        arrow([(514,y),(586,y)])
    text(311,405,'Shared range encoder Eθ',11,weight='bold')
    # Dashed line denotes tied weights, not data dependencies.
    arrow([(164,414),(164,647)],color='#7D6994',dashed=True,head=False)
    for y in [445,534,623]:arrow([(164,y-26),(182,y-26)],color='#7D6994',dashed=True,head=False)
    text(300,672,'Same θ for all radars  ·  detail E below',9,color='#736084')
    ax.add_patch(Rectangle((586,424),40,220,fc='#E7F0EC',ec=EDGE,lw=.9))
    text(606,534,'∥',27,weight='bold')
    text(606,660,'Concatenate',10,weight='bold')
    text(606,680,'fixed radar order',8,color=EDGE)
    arrow([(626,534),(668,534)])
    tensor(673,534,70,35,GREEN,9,20)
    text(702,592,'384 × 400',10,weight='bold')
    arrow([(729,534),(764,534)])
    box(764,508,114,52,'1×1 Conv1D\n384 → 96','#E3EEE9',10)
    arrow([(878,534),(901,534)])
    box(901,508,68,52,'GELU','#FAECD9',10)
    arrow([(969,534),(1003,534)])
    text(870,592,'Learned feature fusion',10)
    text(870,614,'96 channels × 400 frames',9,color=EDGE)
    text(1274,421,'Five residual temporal blocks',11,weight='bold')
    for j,d in enumerate([1,2,4,8,16]):
        x=1003+j*106
        # A residual graph is visible inside every repeated block.
        ax.add_patch(Rectangle((x,480),83,109,fc='#F4F1F8',ec='#827297',lw=.9))
        box(x+13,512,42,45,'Fd',PURPLE,13)
        arrow([(x,534),(x+13,534)])
        ax.add_patch(Circle((x+68,534),7,fc='white',ec=EDGE,lw=.7))
        text(x+68,534,'+',9)
        arrow([(x+55,534),(x+61,534)])
        arrow([(x+6,534),(x+6,495),(x+68,495),(x+68,527)],lw=.7)
        arrow([(x+75,534),(x+83,534)])
        text(x+41,576,f'd = {d}',9,weight='bold')
        arrow([(x+83,534),(x+106,534)])
    text(1260,624,'129-frame convolutional receptive field ≈ 2.58 s',10,weight='bold')
    text(1260,646,'Each Fd contains two learned sublayers · detail R below',9,color=EDGE)
    arrow([(1533,534),(1565,534)])
    tensor(1565,534,65,28,PURPLE,8,21)
    text(1593,590,'96 × 400',10)
    arrow([(1616,534),(1696,534)])
    port(1709,534,'B')
    text(1709,570,'To frame head',9)

    # 3. Separate head operations, center crop, exact core stitching, decoder.
    band(712,'3','Frame prediction, stream reconstruction and event decoding','No action labels or source metadata enter the inference path')
    port(45,847,'B')
    arrow([(58,847),(82,847)])
    box(82,819,85,56,'LayerNorm',PURPLE,9)
    arrow([(167,847),(190,847)])
    box(190,819,105,56,'1×1 Conv1D\n96 → 1',PURPLE,10)
    arrow([(295,847),(318,847)])
    # Sigmoid is drawn as its curve, with operator label below.
    ax.add_patch(Rectangle((318,819),83,56,fc='#F5F2F8',ec=EDGE,lw=.8))
    ss=np.linspace(-4,4,80)
    ax.plot(329+(ss+4)*7.4,864-35/(1+np.exp(-ss)),color='#7B6696',lw=1.4)
    text(360,893,'Sigmoid',10,weight='bold')
    text(240,928,'400 logits → 400 probabilities',10)
    arrow([(401,847),(449,847)])
    text(568,786,'Keep the central 200',11,weight='bold')
    for x,w,label,c in [(449,57,'100',GRAY),(506,114,'200',GREEN),(620,57,'100',GRAY)]:
        box(x,817,w,51,label,c,11)
    arrow([(506,868),(506,899),(620,899),(620,868)],head=False,lw=.8)
    text(563,917,'valid core only',9,color='#46765F')
    text(563,943,'Discard context predictions',9,color=EDGE)
    arrow([(677,847),(729,847)])
    text(874,786,'Stitch cores on the stream timeline',11,weight='bold')
    for i in range(3):
        x=742+i*71;y=808+i*40
        # Full window ghost; only each valid center contributes.
        ax.add_patch(Rectangle((x-35,y),142,20,fc='#F4F6F8',ec='#CCD7DF',lw=.5))
        ax.add_patch(Rectangle((x,y),71,20,fc=GREEN,ec='#588E73',lw=.7))
        text(x+35,y+10,f'core {i+1}',8)
        arrow([(x+35,y+20),(x+35,947)],color='#9CB6A8',dashed=True,lw=.6)
    for i in range(3):box(742+i*71,948,71,23,str(i+1),GREEN,8)
    arrow([(732,982),(1030,982)],lw=.7)
    text(876,1001,'Time · stride 200 · no overlap averaging',9,color=EDGE)
    arrow([(955,959),(1042,959),(1042,1040),(1102,1040)])
    text(1430,778,'REAL ARCHIVED AUDIT · Chute04 · not new inference',10,weight='bold')
    # Whole, unchanged user-provided historical evidence. No digitization,
    # recoloring, inferred probabilities or newly fabricated event bars.
    audit_path=out.parents[2]/'reports/training/2026-10-21/error_audit_case04_original.png'
    audit=plt.imread(audit_path)
    ax.imshow(audit,extent=(1090,1770,1019,795),aspect='auto',interpolation='nearest')
    # The solid data path leads to decoder operations, NOT to the archived image.
    for i,(name,sub) in enumerate([('Low runs','p ≥ low'),('High support','max p ≥ high'),('Merge gaps','gap ≤ g'),('Duration','length ≥ m')]):
        x=1088+i*164
        ax.add_patch(Circle((x+24,1040),10,fc=ORANGE,ec='#9B570A',lw=.8))
        text(x+24,1040,str(i+1),9,weight='bold')
        text(x+24,1064,name,9,weight='bold')
        text(x+24,1081,sub,8,color=EDGE)
        if i<3:arrow([(x+36,1040),(x+176,1040)])
    arrow([(1614,1040),(1760,1040),(1760,1100),(1740,1100)])
    text(1400,1100,'CSV: stream_id | t_start | t_end | score = interval-mean p',8.5)
    text(28,1038,'Archived baseline: epoch 12; high/low .35/.20; gap/min .20/.20 s; mean F1 .720.',9,ha='left',color=EDGE)
    text(28,1058,'Original audit labels retained. Not D08, not a new sweep result. Geometry remains schematic.',9,ha='left',color=EDGE)
    text(28,1082,'Optional ensemble: average full-stream probabilities BEFORE decoding.',9,ha='left',color=EDGE)

    # Detail panels are reference insets, explicitly not additional branches.
    ax.plot([25,1775],[1115,1115],color='#D4DEE5',lw=.8)
    text(28,1138,'REFERENCE DETAILS',11,ha='left',weight='bold')
    text(1773,1138,'These insets expand the corresponding operations; they are not extra data-flow stages.',9,ha='right',color=EDGE)
    for x,w in [(25,773),(817,474),(1310,465)]:
        ax.add_patch(Rectangle((x,1164),w,346,fc='white',ec='#CDD9E1',lw=.8))
    text(45,1187,'E  Exact shared range encoder',12,ha='left',weight='bold')
    ea=fig.add_axes([35/W,1-((1210+236)/H),751/W,236/H])
    ea.set(xlim=(0,720),ylim=(225,0));ea.axis('off')
    def et(a,x,y,s,size=8,ha='center',weight='normal',rot=0,color=INK):
        s=translate(s) if language=='vi' else s
        t=a.text(x,y,s,fontsize=size,ha=ha,va='center',weight=weight,rotation=rot,color=color)
        texts.append(t);return t
    draw_encoder(ea,et,lambda *args,**kwargs:None)
    text(411,1471,'All numeric tensor dimensions are exact; perspective geometry is schematic.',9,color=EDGE)
    text(411,1491,'No pooling or dropout between the three Conv2D–GELU stages.',9,color=EDGE)

    text(837,1187,'R  One residual temporal block',12,ha='left',weight='bold')
    positions=[854,958,1062,1166]
    for y in [1234,1302]:
        for j,(x,label,col) in enumerate(zip(positions,['LayerNorm','Conv1D','GELU','Dropout'],[GRAY,PURPLE,ORANGE,GRAY])):
            box(x,y,82,34,label,col,8.5)
            if j<3:arrow([(x+82,y+17),(positions[j+1],y+17)])
    text(837,1214,'u',10,weight='bold')
    arrow([(840,1219),(840,1251),(854,1251)])
    arrow([(1248,1251),(1271,1251),(1271,1285),(842,1285),(842,1319),(854,1319)])
    ax.add_patch(Circle((1218,1380),11,fc='white',ec=EDGE,lw=.9));text(1218,1380,'+',14)
    arrow([(1248,1319),(1271,1319),(1271,1380),(1229,1380)])
    arrow([(840,1219),(829,1219),(829,1380),(1207,1380)])
    text(1020,1367,'Identity shortcut: u',9,color=EDGE)
    arrow([(1218,1391),(1218,1410)])
    text(1218,1425,'u + Fd(u)',10,weight='bold')
    text(1054,1456,'Conv1D: 96 → 96; k = 3; padding = dilation d.',9)
    text(1054,1476,'LayerNorm over channels; dropout only in training.',8.5)
    text(1054,1493,'Two distinct sublayers; no activation after addition.',8.5,color=EDGE)

    text(1330,1187,'T  Training only',12,ha='left',weight='bold')
    box(1330,1223,117,42,'TRAIN windows',PALE,9)
    box(1471,1223,111,42,'CNN–TCN',PURPLE,10)
    box(1610,1223,143,42,'Central logits\n200 frames',PURPLE,9)
    arrow([(1447,1244),(1471,1244)]);arrow([(1582,1244),(1610,1244)])
    box(1330,1300,117,47,'Targets + mask\nfall / background',ORANGE,8.5)
    box(1471,1300,146,47,'Masked weighted\nBCE loss',ORANGE,9)
    arrow([(1447,1324),(1471,1324)])
    arrow([(1681,1265),(1681,1324),(1617,1324)])
    box(1471,1381,146,40,'AdamW update θ',GREEN,9)
    arrow([(1544,1347),(1544,1381)])
    arrow([(1471,1401),(1458,1401),(1458,1206),(1526,1206),(1526,1223)],color='#8C729F',dashed=True)
    text(1680,1395,'Parameter\nupdate only',8,color='#7D6490')
    text(1542,1449,'Ignore padding / ignored-event regions.',9)
    text(1542,1470,'Validation selects checkpoint, decoder, optional ensemble.',8.5)
    text(1542,1491,'Development selection ≠ independent test.',9,weight='bold')

    # Compact, consistent shape grammar.
    tensor(35,1550,22,9,BLUE,3,16)
    text(75,1545,'tensor / feature maps',9,ha='left')
    box(277,1536,24,18,'',GRAY)
    text(311,1545,'operation',9,ha='left')
    text(425,1545,'∥',19,weight='bold');text(447,1545,'concatenate',9,ha='left')
    ax.add_patch(Circle((574,1545),9,fc='white',ec=EDGE,lw=.8));text(574,1545,'+',12)
    text(590,1545,'residual sum',9,ha='left')
    arrow([(735,1545),(774,1545)]);text(784,1545,'data dependency',9,ha='left')
    arrow([(965,1545),(1005,1545)],color='#7D6994',dashed=True,head=False)
    text(1016,1545,'shared weights / parameter update',9,ha='left')
    text(1775,1545,'A / B: same-flow continuation',9,ha='right')
    text(28,1580,'Source: current notebook model and preprocessing. EMA carries past raw-signal history beyond the convolutional receptive field.',9,ha='left',color=EDGE)

    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for t in texts:
        b=t.get_window_extent(renderer);f=fig.bbox
        assert b.x0>=f.x0 and b.y0>=f.y0 and b.x1<=f.x1 and b.y1<=f.y1,t.get_text()
    suffix='_vi' if language=='vi' else ''
    fig.savefig(out/f'fig00_complete_pipeline{suffix}.svg',facecolor='white')
    fig.savefig(out/f'fig00_complete_pipeline{suffix}.png',facecolor='white',dpi=260)
    # A separate, same-scale main flow is convenient for slides and inspection.
    crop=Bbox.from_extents(0,(H-1113)/100,18,16)
    fig.savefig(out/f'fig00_main_flow{suffix}.svg',facecolor='white',bbox_inches=crop)
    fig.savefig(out/f'fig00_main_flow{suffix}.png',facecolor='white',dpi=260,bbox_inches=crop)
    plt.close(fig)
