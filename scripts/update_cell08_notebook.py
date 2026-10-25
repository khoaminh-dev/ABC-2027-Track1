"""Emit a patch for the unexecuted imbalance visualization cell."""
import copy
import json
from pathlib import Path
import sys
import re
from archive_cell03_images import apply_text_changes

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / 'notebooks/analysis/01_eda.ipynb'
old = path.read_text(encoding='utf-8')
nb = json.loads(old)
before = copy.deepcopy(nb['cells'])
source = (ROOT / 'notebooks/cells/cell08_class_imbalance.py').read_text(encoding='utf-8')
compile(source, '<Cell 8>', 'exec')
cell_id = 'eda-08-class-imbalance'
existing = next((c for c in nb['cells'] if c.get('id') == cell_id), None)
if existing is None:
    assert len(nb['cells']) == 7
    nb['cells'].append(dict(cell_type='code', execution_count=None, id=cell_id,
        metadata={}, outputs=[], source=source.splitlines(True)))
else:
    assert not existing['outputs'], 'Refusing to overwrite captured output.'
    existing['source'] = source.splitlines(True)
assert nb['cells'][:7] == before[:7]
decoder = json.JSONDecoder()
array_start = old.index('[', re.search(r'"cells"\s*:', old).end())
_, array_end = decoder.raw_decode(old, array_start)
indent = re.search(r'\n( +)\{', old[array_start:]).group(1)
cell_text = '\n'.join(indent + line for line in json.dumps(nb['cells'][-1], ensure_ascii=False, indent=2).splitlines())
if existing is None:
    head = old[:array_end - 1].rstrip()
    tail_space = old[len(head):array_end - 1]
    updated = head + ',\n' + cell_text + tail_space + old[array_end - 1:]
else:
    pos = array_start + 1
    for index in range(len(before)):
        while old[pos].isspace() or old[pos] == ',':
            pos += 1
        start = pos
        _, pos = decoder.raw_decode(old, pos)
        if index == len(before) - 1:
            updated = old[:start] + cell_text.lstrip() + old[pos:]
assert json.loads(updated) == nb
apply_text_changes([(path, old, updated)])
if '--verify-only' in sys.argv:
    print('Cell 8 matches; preceding seven cells and their evidence are preserved.')
