from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, black, white
from reportlab.pdfbase.pdfmetrics import stringWidth

ROOT = Path(r"C:/workspace/project/ABC2027")
OUT = ROOT / "paper/abc2027_ieee/figures/fig02_architecture_clean.pdf"
W, H = 504, 230
c = canvas.Canvas(str(OUT), pagesize=(W, H), invariant=1)
c.setTitle("CNN-TCN and context architecture")
c.setAuthor("")

BLUE = HexColor("#2F5F8F")
GREEN = HexColor("#3C7D70")
PURPLE = HexColor("#73559A")
ORANGE = HexColor("#B56B27")
GRAY = HexColor("#5A5A5A")
LIGHT_BLUE = HexColor("#F3F7FB")
LIGHT_GREEN = HexColor("#F2F8F6")
LIGHT_PURPLE = HexColor("#F7F3FB")

def fit_text(lines, x, y, w, h, size=7.2, color=black, bold_first=True):
    c.setFillColor(color)
    lead = size + 1.7
    top = y + h - (h - lead * len(lines)) / 2 - size
    for i, line in enumerate(lines):
        font = "Helvetica-Bold" if (bold_first and i == 0) else "Helvetica"
        c.setFont(font, size)
        c.drawCentredString(x + w / 2, top - i * lead, line)

def box(x, y, w, h, lines, edge=BLUE, fill=white, size=7.2, dashed=False):
    c.saveState()
    c.setLineWidth(0.75)
    c.setStrokeColor(edge)
    c.setFillColor(fill)
    if dashed:
        c.setDash(4, 2)
    c.rect(x, y, w, h, stroke=1, fill=1)
    c.restoreState()
    fit_text(lines, x, y, w, h, size=size, color=black)

def arrow(x1, y1, x2, y2, color=GRAY, dashed=False):
    c.saveState()
    c.setStrokeColor(color)
    c.setFillColor(color)
    c.setLineWidth(0.7)
    if dashed:
        c.setDash(4, 2)
    c.line(x1, y1, x2, y2)
    import math
    a = math.atan2(y2 - y1, x2 - x1)
    s = 4
    p = c.beginPath()
    p.moveTo(x2, y2)
    p.lineTo(x2 - s * math.cos(a - 0.45), y2 - s * math.sin(a - 0.45))
    p.lineTo(x2 - s * math.cos(a + 0.45), y2 - s * math.sin(a + 0.45))
    p.close()
    c.drawPath(p, stroke=0, fill=1)
    c.restoreState()

# Main signal path.
box(10, 151, 76, 42, ["Input", "B x 3 x 2 x 400 x 368", "8 s window"], edge=BLUE, fill=LIGHT_BLUE)
box(104, 151, 130, 42, ["Shared per-radar CNN", "Conv2D: 2 -> 12 -> 24 -> 32", "k=(3x9,3x7,1x5), s=(1x4,1x4,1x2)"], edge=BLUE, fill=LIGHT_BLUE, size=6.7)
box(252, 151, 82, 42, ["Pool / concat", "32 x 400 x 4 per radar", "384 x 400 channels"], edge=BLUE, fill=LIGHT_BLUE, size=6.9)
box(352, 151, 76, 42, ["Radar fusion", "1 x 1: 384 -> 96", "96 x 400"], edge=GREEN, fill=LIGHT_GREEN)
box(446, 151, 50, 42, ["TCN + head", "d=1,2,4,8,16", "sigmoid p(t)"], edge=GREEN, fill=LIGHT_GREEN, size=6.4)
for a, b in [(86, 175), (234, 175), (334, 175)]:
    arrow(a, b, a + 18, b)

# Context branch and residual addition.
box(104, 78, 104, 40, ["Context input", "C: 129 x 400", "label-free descriptors"], edge=PURPLE, fill=LIGHT_PURPLE, dashed=True)
box(226, 78, 104, 40, ["Context encoder", "1 x 1: 129 -> 32", "TCN d=1,2; 32 -> 96"], edge=PURPLE, fill=LIGHT_PURPLE, dashed=True, size=6.8)
box(348, 78, 72, 40, ["Learned gain", "gamma x g(C)", "96 x 400"], edge=PURPLE, fill=LIGHT_PURPLE, dashed=True)
box(435, 78, 61, 40, ["Add", "f + gamma g(C)"], edge=ORANGE, fill=HexColor("#FFF8EF"), size=6.5)
arrow(208, 98, 226, 98, color=PURPLE, dashed=True)
arrow(330, 98, 348, 98, color=PURPLE, dashed=True)
arrow(420, 98, 435, 98, color=PURPLE, dashed=True)
arrow(390, 151, 390, 135)
c.setStrokeColor(GRAY)
c.setLineWidth(0.7)
c.line(390, 135, 450, 135)
arrow(450, 135, 450, 118)
c.setFillColor(GRAY)
c.setFont('Helvetica', 7)
c.drawString(407, 138, 'f')
arrow(484, 118, 484, 151, color=ORANGE)

# Compact residual-block note.
c.setStrokeColor(GRAY)
c.setLineWidth(0.5)
c.line(10, 52, 496, 52)
c.setFillColor(GRAY)
c.setFont("Helvetica", 6.8)
c.drawString(10, 39, "Residual temporal block: channel LN -> Conv1D k=3,d -> GELU -> dropout, repeated twice; skip connection; no temporal downsampling.")
c.setFont("Helvetica-Oblique", 6.6)
c.drawRightString(496, 25, "Context models: f + gamma g(C) enters TCN. Base models: f enters TCN directly.")

c.showPage()
c.save()
print(OUT)
