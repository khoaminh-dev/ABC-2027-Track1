import ast
from copy import deepcopy
import json
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "notebooks/archive/03_run_all_legacy.ipynb"
notebook = json.loads(path.read_text(encoding="utf-8"))
code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
assert len(code) == 6
assert code[5] == (ROOT / 'notebooks/cells/training16_permutation_ensemble.py').read_text(encoding='utf-8')
for i, source in enumerate(code, 1):
    compile(source, f"runall_cell_{i}", "exec")
for cell in notebook["cells"]:
    if cell["cell_type"] == "code":
        assert cell["outputs"] == [] and cell["execution_count"] is None
assert code[1] == (ROOT / "notebooks/cells/training02_prepare_cache.py").read_text(encoding="utf-8")
assert "train_ds =" not in code[2] and "loss.backward()" not in code[2]
assert "restore_source = BASELINE_REFERENCE_DIR" in code[3]
assert "PERM15_RESUME_FROM = clean_select_permutation_checkpoint(" in code[4]
assert "fit_baseline(" not in "\n".join(code)
assert "context10_model" not in "\n".join(code)
assert "BASELINE_RESUME_FROM" not in "\n".join(code)


def definitions(source):
    return {n.name: ast.dump(n) for n in ast.parse(source).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


model_definitions = definitions((ROOT / "notebooks/cells/training03_model_smoke.py").read_text(encoding="utf-8"))
assert definitions(code[2]) == model_definitions
restore_definitions = definitions((ROOT / "notebooks/cells/training13_restore_baseline.py").read_text(encoding="utf-8"))
assert definitions(code[3]) == restore_definitions
training_definitions = definitions((ROOT / "notebooks/cells/training15_radar_permutation.py").read_text(encoding="utf-8"))
clean_definitions = definitions(code[4])
for name, node in training_definitions.items():
    assert clean_definitions[name] == node, name
print("PASS: six clean executable cells; identical preprocessing/model/restore/training functions; standalone ensemble appended")

namespace = {"Path": Path, "json": json}
node = next(n for n in ast.parse(code[4]).body if isinstance(n, ast.FunctionDef) and n.name == "clean_select_permutation_checkpoint")
exec(compile(ast.Module(body=[node], type_ignores=[]), "auto_resume", "exec"), namespace)
select = namespace["clean_select_permutation_checkpoint"]
expected = {"signature": "signature_A", "fit_config": {"epochs": 30},
            "decoders": [{"high_threshold": 0.35}], "initial_model_sha256": "init_A"}


def choose(project, policy="auto"):
    return select(project, policy, expected["signature"], expected["fit_config"],
                  expected["decoders"], expected["initial_model_sha256"])


with tempfile.TemporaryDirectory(prefix="abc_clean_resume_test_") as temporary:
    project = Path(temporary)
    assert choose(project) is None

    def candidate(stamp, manifest):
        folder = project / "training_reports/session" / f"radar_permutation15_{stamp}"
        folder.mkdir(parents=True, exist_ok=False)
        checkpoint = folder / "last.pt"
        checkpoint.touch()
        (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return checkpoint

    first = candidate("20261021T120000Z", expected)
    assert choose(project) == first
    second = candidate("20261022T120000Z", expected)
    different = deepcopy(expected)
    different["signature"] = "other_experiment"
    candidate("20261023T120000Z", different)
    assert choose(project) == second
    assert choose(project, str(first)) == first
    assert choose(project, None) is None
    for value in [project / "missing/last.pt", first.parent / "best.pt"]:
        try:
            choose(project, str(value))
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid explicit path must fail")
print("PASS: new run / same-run resume / latest compatible / incompatible ignored / explicit override")
print("Production checkpoint payload validation remains in the unchanged training cell; no Colab GPU run performed.")
