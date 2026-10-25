from pathlib import Path
import json
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from pypdf import PdfReader


root = Path(__file__).resolve().parents[3]
pages = sorted((root / 'tmp/pdfs/rewrite_v4/pages').glob('page-*.png'))
assert len(pages) == 33, f'Expected 33 pages, found {len(pages)}'
copy = json.loads((root / 'reports/eda/slides_build/revised_copy_v4.json').read_text(encoding='utf-8'))
target = root / 'output/pdf/ABC2027_EDA_Report_Revised.pdf'
assert not target.exists(), 'Preserve an existing deliverable instead of overwriting it'
target.parent.mkdir(parents=True, exist_ok=True)
pdf = canvas.Canvas(str(target), pagesize=(960, 540), pageCompression=1)
pdf.setTitle('ABC2027 - Khảo sát dữ liệu UWB cho phát hiện té ngã')
pdf.setSubject('Bản diễn giải lại toàn bộ kết quả EDA, ngày 21/10/2026')
pdf.setAuthor('ABC2027 research workspace')
for index, page in enumerate(pages):
    key = f'page-{index + 1}'
    pdf.bookmarkPage(key)
    pdf.addOutlineEntry(copy[index]['text'][1], key, level=0, closed=False)
    pdf.drawImage(ImageReader(str(page)), 0, 0, 960, 540)
    pdf.showPage()
pdf.save()
check = PdfReader(target)
assert len(check.pages) == 33
assert all(tuple(page.mediabox) == (0, 0, 960, 540) for page in check.pages)
assert len(check.outline) == 33
print(f'PDF: {target}\nPages: {len(check.pages)}\nBytes: {target.stat().st_size}\nOutline entries: {len(check.outline)}')
