"""Package only approved manuscript assets; exclude data, weights and output logs."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper/abc2027_ieee'
OUT = ROOT / 'output/pdf'
OUT.mkdir(parents=True, exist_ok=True)
qa = json.loads((PAPER / 'evidence/paper_qa.json').read_text())
assert all(item['pass'] for item in qa['checks']), 'Resolve failed paper checks first'
assert hashlib.sha256((PAPER / 'main.pdf').read_bytes()).hexdigest() == qa['pdf_sha256']
pdf = OUT / 'ABC2027_IEEE_manuscript_draft.pdf'
shutil.copy2(PAPER / 'main.pdf', pdf)
archive = PAPER / 'ABC2027_IEEE_source.zip'
files = [PAPER / name for name in ['main.tex', 'references.bib', 'README.md', 'AUTHOR_CHECKLIST.md']]
files += sorted((PAPER / 'figures').glob('*.pdf'))
files += sorted((PAPER / 'tables').glob('*.tex'))
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
    for path in files:
        bundle.write(path, path.relative_to(PAPER).as_posix())
    for name in ['paper_extract_evidence.py', 'paper_build_assets.py', 'paper_verify.py', 'paper_package.py']:
        bundle.write(ROOT / 'scripts' / name, 'repository_tools/' + name)
with zipfile.ZipFile(archive) as bundle:
    assert bundle.testzip() is None
    print('Source ZIP entries:', len(bundle.infolist()))
print('PDF:', pdf)
print('Source:', archive)
