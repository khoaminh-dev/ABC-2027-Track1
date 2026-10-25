import copy
import json
from pathlib import Path
import sys

from archive_cell03_images import apply_text_changes

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "notebooks/02_Training_Colab.ipynb"
old = path.read_text(encoding="utf-8")
nb = json.loads(old)
before = copy.deepcopy(nb)
source = (ROOT / "notebooks/cells/training08_chute04_signal_audit.py").read_text(encoding="utf-8")
compile(source, "<training08>", "exec")
cell_id = "training-chute04-signal-audit"
existing = next((cell for cell in nb["cells"] if cell.get("id") == cell_id), None)
if existing is None:
    assert len(nb["cells"]) == 7
    nb["cells"].append(dict(cell_type="code", execution_count=None, id=cell_id, metadata={}, outputs=[], source=source.splitlines(True)))
else:
    assert not existing["outputs"], "Refusing to replace executed cell."
    existing["source"] = source.splitlines(True)
assert nb["cells"][:7] == before["cells"][:7]
assert all(cell["outputs"] for cell in nb["cells"][:7])
assert nb["metadata"] == before["metadata"]
apply_text_changes([(path, old, json.dumps(nb, ensure_ascii=False, indent=1) + "\n")])
if "--verify-only" in sys.argv:
    print("PASS: cell 8 synchronized; seven previous cells and outputs preserved.")
