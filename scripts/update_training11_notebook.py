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
source = (ROOT / "notebooks/cells/training11_fixed_ensemble.py").read_text(encoding="utf-8")
compile(source, "<training11>", "exec")
existing = next((c for c in nb["cells"] if c.get("id") == "training-fixed-ensemble"), None)
if existing is None:
    assert len(nb["cells"]) == 10
    nb["cells"].append(dict(cell_type="code", execution_count=None, id="training-fixed-ensemble", metadata={}, outputs=[], source=source.splitlines(True)))
else:
    assert not existing["outputs"]
    existing["source"] = source.splitlines(True)
assert nb["cells"][:10] == before["cells"][:10]
assert all(c["outputs"] for c in nb["cells"][:10])
assert nb["metadata"] == before["metadata"]
apply_text_changes([(path, old, json.dumps(nb, ensure_ascii=False, indent=1)+"\n")])
if "--verify-only" in sys.argv:
    print("PASS: cell 11 synchronized; ten previous cells and outputs preserved.")
