from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from pypdf import PdfReader

root = Path(__file__).resolve().parents[3]
pages = sorted((root / 'tmp/pdfs/pages').glob('page-*.png'))
assert len(pages) == 29, f'Expected 29 pages, found {len(pages)}'
target = root / 'output/pdf/ABC2027_EDA_Report.pdf'
target.parent.mkdir(parents=True, exist_ok=True)
pdf = canvas.Canvas(str(target), pagesize=(960, 540), pageCompression=1)
pdf.setTitle('ABC2027 - Bao cao EDA')
pdf.setSubject('Khao sat du lieu UWB va ket qua EDA')
for page in pages:
    pdf.drawImage(ImageReader(str(page)), 0, 0, 960, 540)
    pdf.showPage()
pdf.save()
check = PdfReader(target)
assert len(check.pages) == 29
assert all(tuple(p.mediabox) == (0, 0, 960, 540) for p in check.pages)
print(f'PDF: {target}\nPages: {len(check.pages)}\nBytes: {target.stat().st_size}')
