"""Read-only scientific checks; write a paper QA report, not experiment results."""
import hashlib
import json
import re
import subprocess
from pathlib import Path
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper/abc2027_ieee'
E = PAPER / 'evidence'


def records(name, index):
    rows = json.loads((E / (name + '.json')).read_text(encoding='utf-8'))['tables'][index]['rows']
    return [dict(zip(rows[0][1:], row[1:])) for row in rows[1:]]


checks = []


def check(name, passed):
    checks.append({'check': name, 'pass': bool(passed)})


manifest = json.loads((E / 'manifest.json').read_text(encoding='utf-8'))
for item in manifest:
    source = ROOT / item['source']
    check('Notebook hash: ' + item['source'], hashlib.sha256(source.read_bytes()).hexdigest() == item['sha256'])

rows = records('04_event_level_fusion', 1) + records('08_six_member_oof_marginal_selector', 6)[:1]
for row in rows:
    method = row.get('candidate', row.get('source', 'final'))
    mean = sum(float(row['f1@' + str(t)]) for t in [.1, .3, .5]) / 3
    check('Mean F1 consistency: ' + method, abs(mean - float(row['mean_event_f1'])) < 1e-5)
    tp, fp, fn = (int(row[k + '@0.3']) for k in ['tp', 'fp', 'fn'])
    check('67 evaluable GT: ' + method, tp + fn == 67)
    check('F1 count identity: ' + method, abs(2 * tp / (2 * tp + fp + fn) - float(row['f1@0.3'])) < 1e-5)
final = rows[-1]
check('Final score 0.83204', abs(float(final['mean_event_f1']) - .8320413436692506) < 1e-5)
check('Final TP/FP/FN 55/7/12', [int(final[k + '@0.3']) for k in ['tp', 'fp', 'fn']] == [55, 7, 12])
check('Nine rescue candidates included', len(records('04_event_level_fusion', 2)) == 9)
counts = json.loads((E / 'architecture_counts.json').read_text())
check('Six-model parameter accounting', counts['six_model_parameters'] == 4 * 327213 + 2 * 347278 == 2003408)

tex = (PAPER / 'main.tex').read_text(encoding='utf-8')
bib = (PAPER / 'references.bib').read_text(encoding='utf-8')
keys = set(re.findall(r'@\w+\{([^,]+),', bib))
cited = {k for group in re.findall(r'\\cite\{([^}]+)\}', tex) for k in group.split(',')}
check('All citation keys exist', cited <= keys)
abstract = tex.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0]
abstract_words = len(abstract.split())
check('Abstract at most 250 words', abstract_words <= 250)
check('No geometry/font-size compression', r'\usepackage{geometry}' not in tex and r'\documentclass[conference]{IEEEtran}' in tex)
check('Five figures / five tables', tex.count(r'\caption{') == 10 and len(list((PAPER / 'figures').glob('*.pdf'))) == 5)
log = (PAPER / 'main.log').read_text(encoding='utf-8', errors='replace')
check('No overfull boxes', 'Overfull' not in log)
check('No undefined references/citations', not re.search(r'(Citation|Reference).*undefined|There were undefined', log))
pdfinfo = subprocess.check_output(['pdfinfo', str(PAPER / 'main.pdf')], text=True)
pages = int(re.search(r'Pages:\s+(\d+)', pdfinfo).group(1))
check('8 to 10 pages including references (provisional venue overlap)', 8 <= pages <= 10)
font_rows = []
visited = set()


def inspect_resources(resources):
    if not resources:
        return
    resources = resources.get_object()
    for ref in resources.get('/Font', {}).get_object().values() if '/Font' in resources else []:
        font = ref.get_object()
        members = font.get('/DescendantFonts', [font])
        for member in members:
            member = member.get_object()
            desc = member.get('/FontDescriptor')
            embedded = bool(desc and any(k in desc.get_object() for k in ['/FontFile', '/FontFile2', '/FontFile3']))
            if member.get('/Subtype') == '/Type3':
                embedded = '/CharProcs' in member
            font_rows.append({'name': str(member.get('/BaseFont')), 'embedded': embedded})
    for ref in resources.get('/XObject', {}).get_object().values() if '/XObject' in resources else []:
        key = (getattr(ref, 'idnum', None), getattr(ref, 'generation', None))
        if key in visited:
            continue
        visited.add(key)
        inspect_resources(ref.get_object().get('/Resources'))


for page in PdfReader(PAPER / 'main.pdf').pages:
    inspect_resources(page.get('/Resources'))
check('All PDF fonts embedded', bool(font_rows) and all(row['embedded'] for row in font_rows))
report = {'checks': checks, 'pages': pages, 'abstract_words': abstract_words, 'fonts': font_rows,
          'pdf_sha256': hashlib.sha256((PAPER / 'main.pdf').read_bytes()).hexdigest(),
          'scope': 'Local evidence/layout checks only; not IEEE PDF eXpress or organizer acceptance.',
          'human_actions': 'AUTHOR_CHECKLIST.md: publication route, authors, mandatory references, ethics, disclosure approval, test results when released.'}
(E / 'paper_qa.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
for row in checks:
    print(('PASS' if row['pass'] else 'FAIL') + ' | ' + row['check'])
print(f'Pages={pages}; abstract words={abstract_words}')
if not all(row['pass'] for row in checks):
    raise SystemExit(1)
