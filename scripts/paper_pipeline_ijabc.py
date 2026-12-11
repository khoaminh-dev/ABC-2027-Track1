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
W, H = 345, 322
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
box(6,22,150,42,['3 UWB radars / 50 Hz','368 stored I/Q values','EMA residual + frame difference'],fill='#F3F5F7',edge=NAVY)
box(185,22,154,42,['Training RMS + asinh','8-s windows / 4-s output cores','Continuous stream preprocessing'])
arrow([(156,43),(185,43)])

heading(86,'(B) FEATURE LEARNING')
box(185,94,154,28,['129 context descriptors','CIR + motion; past/future 1, 2, 4 s'],fill='#F0EDFF',edge=PURPLE,dashed=True)
box(6,138,150,40,['4 base CNN-TCNs','Shared per-radar CNN + TCN','Mean probability: pB'],fill='#EAF6EF',edge=GREEN)
box(185,138,154,40,['2 context CNN-TCNs','CNN + context branch + TCN','Mean probability: pC'],fill='#F0EDFF',edge=PURPLE,dashed=True)
arrow([(230,64),(230,72),(81,72),(81,138)])
arrow([(81,129),(174,129),(174,153),(185,153)])
arrow([(140,64),(140,108),(185,108)],PURPLE,True)
arrow([(262,122),(262,138)],PURPLE,True)

heading(198,'(C) ENSEMBLE AND EVENTS')
box(6,208,150,24,['Blend: 0.75 pB + 0.25 pC'],fill='#EAF6EF',edge=GREEN)
box(185,208,154,24,['D08: context proposals'],fill='#FFF3D9',edge='#A66B0A')
arrow([(81,178),(81,184),(2,184),(2,220),(6,220)])
arrow([(262,178),(262,208)],PURPLE,True)
arrow([(262,185),(168,185),(168,220),(156,220)],PURPLE,True)
box(6,247,150,24,['E35: anchors'],fill='#FFF3D9',edge='#A66B0A')
box(185,247,154,24,['Support from BOTH models'],fill='#FFF3D9',edge='#A66B0A')
arrow([(81,232),(81,247)])
arrow([(262,232),(262,247)],PURPLE,True)
arrow([(339,158),(343,158),(343,259),(339,259)],PURPLE,True)
box(47,289,251,28,['Keep anchors + accept non-overlapping proposals','Output event intervals and ranking scores'],fill='#EAF6EF',edge=GREEN)
arrow([(81,271),(81,280),(112,280),(112,289)])
arrow([(262,271),(262,280),(232,280),(232,289)],PURPLE,True)
c.showPage(); c.save()
print(DEST)
