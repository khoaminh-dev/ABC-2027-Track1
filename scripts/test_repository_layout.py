"""Check navigation and notebook syntax without changing stored outputs."""
import ast
import json
from pathlib import Path
import re
from organize_repository import MOVES

ROOT = Path(__file__).resolve().parents[1]


def main():
    total = 0
    for old, new in MOVES.items():
        assert not (ROOT / old).exists(), old
        nb = json.loads((ROOT / new).read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                source = ''.join(cell["source"])
                if any(line.lstrip().startswith(("!", "%")) for line in source.splitlines()):
                    continue
                ast.parse(source, filename=new)
                total += 1
    for new_notebook in [ROOT / "notebooks/experiments/03_context_state_fusion.ipynb",
                         ROOT / "notebooks/baselines/03_ensemble_08177_train.ipynb"]:
        for cell in json.loads(new_notebook.read_text(encoding="utf-8"))["cells"]:
            if cell["cell_type"] == "code":
                ast.parse(''.join(cell["source"]), filename=str(new_notebook))
                total += 1
    for file in (ROOT / "scripts").glob("*.py"):
        source = file.read_text(encoding="utf-8")
        ast.parse(source, filename=str(file))
        if file.name != "organize_repository.py":
            for old in MOVES:
                assert old not in source, (file.name, old)
    for target in re.findall(r'\]\(([^)]+)\)', (ROOT / "README.md").read_text(encoding="utf-8")):
        if not target.startswith(("http:", "https:")):
            assert (ROOT / target.split('#')[0]).exists(), target
    print(f"PASS: 7 renamed notebooks + 2 new training notebooks, {total} Python cells, script syntax and README links")


if __name__ == "__main__":
    main()
