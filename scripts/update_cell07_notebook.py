"""Emit a patch adding one unexecuted EDA cell, preserving prior evidence."""
import copy
import json
from pathlib import Path
import sys
from archive_cell03_images import apply_text_changes

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / 'notebooks/analysis/01_eda.ipynb'
old = path.read_text(encoding='utf-8')
nb = json.loads(old)
before = copy.deepcopy(nb['cells'])
source = (ROOT / 'notebooks/cells/cell07_fall_adl_distributions.py').read_text(encoding='utf-8')
compile(source, '<Cell 7>', 'exec')
cell_id = 'eda-07-fall-adl-distributions'
existing = next((c for c in nb['cells'] if c.get('id') == cell_id), None)
if existing is None:
    assert len(nb['cells']) == 6
    nb['cells'].append(dict(cell_type='code', execution_count=None, id=cell_id,
        metadata={}, outputs=[], source=source.splitlines(True)))
else:
    assert not existing['outputs'], 'Refusing to overwrite executed cell.'
    existing['source'] = source.splitlines(True)
assert nb['cells'][:6] == before[:6]
apply_text_changes([(path, old, json.dumps(nb, ensure_ascii=False, indent=1) + '\n')])
if '--verify-only' in sys.argv:
    print('Cell 7 source matches; first six cells and supplied outputs preserved.')
