"""Paper-sized vector adaptation of the existing three-panel slide pipeline.

Design source: reports/slides/baseline_overview_latex/pipeline_overview_compact.tex.
Preserves signal preparation / feature learning / ensemble-and-events structure.
Detailed CNN layers are described in the paper to keep the overview readable.
"""
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'paper/abc2027_ieee/figures/fig01_pipeline_ijabc.pdf'
pdfmetrics.registerFont(TTFont('FigureSans', 'C:/Windows/Fonts/arial.ttf'))
pdfmetrics.registerFont(TTFont('FigureBold', 'C:/Windows/Fonts/arialbd.ttf'))
W, H = 345, 429
c = canvas.Canvas(str(DEST), pagesize=(W,H), invariant=1)
c.setTitle('Offline UWB fall-localization pipeline')
c.setAuthor('')
c.setSubject('Signal preparation, model inference and event fusion')
NAVY='#0B1F33'; BLUE='#1769AA'; PURPLE='#6757D9'; GREEN='#278453'

def text(x,y,s,size=8.5,bold=False,color=NAVY,center=True):
    font='FigureBold' if bold else 'FigureSans'
    c.setFont(font,size); c.setFillColor(HexColor(color))
    (c.drawCentredString if center else c.drawString)(x,H-y,s)

def box(x,y,w,h,lines,fill='#EAF3FB',edge=BLUE,dashed=False):
    c.saveState(); c.setStrokeColor(HexColor(edge)); c.setFillColor(HexColor(fill))
    c.setLineWidth(.7)
    if dashed: c.setDash(3,2)
    c.rect(x,H-y-h,w,h,stroke=1,fill=1); c.restoreState()
    step=11
    first=y+(h-step*(len(lines)-1))/2+3
    for i,line in enumerate(lines):
        assert pdfmetrics.stringWidth(line,'FigureBold' if i==0 else 'FigureSans',8.5) < w-7, line
        text(x+w/2,first+i*step,line,bold=i==0)

def arrow(points,color=NAVY,dashed=False):
    c.saveState(); c.setStrokeColor(HexColor(color)); c.setFillColor(HexColor(color)); c.setLineWidth(.75)
    if dashed:c.setDash(3,2)
    p=c.beginPath(); p.moveTo(points[0][0],H-points[0][1])
    for x,y in points[1:]:p.lineTo(x,H-y)
    c.drawPath(p)
    c.setDash()
    import math
    x,y=points[-1]; px,py=points[-2]; a=math.atan2(y-py,x-px)
    p=c.beginPath(); p.moveTo(x,H-y)
    for sign in [-1,1]:
        xx=x-4*math.cos(a)+sign*1.8*math.sin(a)
        yy=y-4*math.sin(a)-sign*1.8*math.cos(a)
        p.lineTo(xx,H-yy)
    p.close(); c.drawPath(p,fill=1,stroke=0); c.restoreState()

def heading(y,s):
    text(6,y,s,size=10,bold=True,center=False)

heading(12,'(A) SIGNAL PREPARATION')
box(6,25,92,44,['Continuous stream','3 radars / 50 Hz','368 stored I/Q values'],fill='#F3F5F7',edge=NAVY)
box(125,25,86,44,['Motion channels','EMA residual','Frame difference'])
box(238,25,101,44,['RMS + asinh','8-s input windows','Retain 4-s cores'])
arrow([(98,47),(125,47)]); arrow([(211,47),(238,47)])

heading(110,'(B) FEATURE LEARNING')
box(185,133,154,30,['129 context descriptors','CIR + motion; past/future 1, 2, 4 s'],fill='#F0EDFF',edge=PURPLE,dashed=True)
box(6,181,150,45,['4 base CNN–TCNs','Per-radar CNN → TCN','No context branch'],fill='#EAF6EF',edge=GREEN)
box(185,181,154,45,['2 context CNN–TCNs','CNN + learned context branch','Separate model weights'],fill='#F0EDFF',edge=PURPLE,dashed=True)
# Normalized windows feed each model family. Context descriptors use the
# uncompressed continuous CIR/motion stream, not the normalized window.
arrow([(288,69),(288,119),(81,119),(81,181)])
arrow([(175,119),(175,202),(185,202)])
arrow([(168,69),(168,148),(185,148)],PURPLE,True)
arrow([(262,163),(262,181)],PURPLE,True)

heading(247,'(C) ENSEMBLE AND EVENTS')
box(6,263,150,25,['Mean of 4: pB'],fill='#EAF6EF',edge=GREEN)
box(185,263,154,25,['Mean of 2: pC'],fill='#F0EDFF',edge=PURPLE,dashed=True)
arrow([(81,226),(81,235),(2,235),(2,275),(6,275)])
arrow([(262,226),(262,263)],PURPLE,True)
box(6,309,150,25,['Blend: 0.75 pB + 0.25 pC'],fill='#EAF6EF',edge=GREEN)
box(185,309,154,25,['D08 → context proposals'],fill='#FFF3D9',edge='#A66B0A')
arrow([(81,288),(81,309)])
arrow([(262,288),(262,309)],PURPLE,True)
arrow([(262,297),(168,297),(168,321),(156,321)],PURPLE,True)
box(6,350,150,25,['E35 → anchors'],fill='#FFF3D9',edge='#A66B0A')
box(185,350,154,25,['Support from BOTH models'],fill='#FFF3D9',edge='#A66B0A')
arrow([(81,334),(81,350)])
arrow([(262,334),(262,350)],PURPLE,True)
# Explicit individual-model input to the support gate, separate from pC.
arrow([(339,204),(343,204),(343,362),(339,362)],PURPLE,True)
box(47,394,251,30,['Keep anchors + accept non-overlapping proposals','Output event intervals and ranking scores'],fill='#EAF6EF',edge=GREEN)
arrow([(81,375),(81,384),(112,384),(112,394)])
arrow([(262,375),(262,384),(232,384),(232,394)],PURPLE,True)
c.showPage(); c.save()
print(DEST)
