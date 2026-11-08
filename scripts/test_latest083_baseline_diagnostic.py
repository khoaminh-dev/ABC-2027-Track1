import ast
import json
from pathlib import Path

from build_latest083_baseline_diagnostic import DESTINATION, SECTIONS, sources


def test_sources_parse_and_lock_best_baseline():
    code = sources()
    assert len(code) == 7 == len(SECTIONS)
    for source in code:
        ast.parse(source)
    joined = "\n".join(code)
    assert "notebooks/baselines/04_latest_083204_train.ipynb" in joined
    assert "latest_blend_rescue_dual_moderate" in joined
    assert "optimizer_steps" in joined
    assert "FAMILY_PROBABILITIES" in joined
    assert "a83_build_trace" in joined
    assert "GT_AUDIT_03" in joined
    assert "2_003_408" in joined
    assert "hypothesis_not_proven" in joined


def test_built_notebook_contract():
    assert DESTINATION.is_file()
    notebook = json.loads(DESTINATION.read_text(encoding="utf-8"))
    assert notebook["metadata"]["latest083_input_signal_error_analysis"] == "v1"
    assert notebook["metadata"]["source_training_notebook"] == "notebooks/baselines/04_latest_083204_train.ipynb"
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) == 7
    assert all(cell["execution_count"] is None and cell["outputs"] == [] for cell in code_cells)
    assert all(cell["source"] for cell in code_cells)
    assert "0,83204" in "".join(notebook["cells"][0]["source"])


if __name__ == "__main__":
    test_sources_parse_and_lock_best_baseline()
    test_built_notebook_contract()
    print("PASS: latest083 baseline diagnostic notebook contract")
