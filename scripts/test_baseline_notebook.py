"""Exercise the generated notebook using the existing synthetic resume test."""
import ast
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tmp/training08_testdeps"))
sys.path.insert(0, str(ROOT / "scripts"))
import verify_training06 as harness
from build_baseline_notebook import sources


def definitions(source):
    return {node.name: ast.dump(node, include_attributes=False)
            for node in ast.parse(source).body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}


def main():
    nb = json.loads((ROOT / "notebooks/baselines/01_historical_072_train.ipynb").read_text(encoding="utf-8"))
    code = ["".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"]
    assert len(code) == 6 and code == sources()
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["execution_count"] is None and cell["outputs"] == []
    try:
        import nbformat
    except ImportError:
        pass
    else:
        nbformat.validate(nbformat.from_dict(nb))
    main_nb = json.loads((ROOT / "notebooks/experiments/01_cnn_tcn_sweep.ipynb").read_text(encoding="utf-8"))
    main_definitions = definitions("\n".join("".join(c["source"]) for c in main_nb["cells"] if c["cell_type"] == "code"))
    for index, names in [(1, ["feature_chunk", "frame_targets"]),
                         (2, ["StreamWindowDataset", "FallTemporalNet", "masked_core_bce"]),
                         (3, ["decode_probabilities", "predict_full_streams", "write_and_score_events"])]:
        for name in names:
            assert definitions(code[index])[name] == main_definitions[name], name
    original_engine = (ROOT / "notebooks/cells/training06_baseline_fit.py").read_text(encoding="utf-8")
    class RemoveLogging(ast.NodeTransformer):
        def visit_Expr(self, node):
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "print":
                return None
            return self.generic_visit(node)

        def visit_If(self, node):
            self.generic_visit(node)
            return node if node.body else None

    def normalized_fit(source):
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "fit_baseline")
        return ast.dump(RemoveLogging().visit(node), include_attributes=False)
    assert normalized_fit(code[4]) == normalized_fit(original_engine)
    print("PASS: 6 clean code cells; cache/model/decoder parity with main; historical fit unchanged except logging")

    h = vars(harness)
    h["SOURCE"] = code[4]
    h["VERIFICATION_SOURCE"] = code[5]
    test_body = inspect.getsource(harness.main)
    old = '''    nb = json.loads((ROOT / "notebooks/02_Training_Colab.ipynb").read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 6
    assert "".join(nb["cells"][5]["source"]).rstrip() == SOURCE.rstrip()
    assert all(cell["outputs"] for cell in nb["cells"][:5])
'''
    assert old in test_body
    test_body = test_body.replace(old, "")
    marker = '        ns["FallTemporalNet"] = ToyFitNet\n'
    assert marker in test_body
    test_body = test_body.replace(marker, '''        real_net = ns["FallTemporalNet"](ns["MODEL_CONFIG"])
        assert sum(p.numel() for p in real_net.parameters()) == 327213
        output = real_net(torch.zeros(1, 3, 2, 400, 368))
        assert output.shape == (1, 400)
        real_loss = ns["masked_core_bce"](output, torch.zeros(1, 200, dtype=torch.int8))
        real_loss.backward()
        assert torch.isfinite(real_loss)
        del real_net, output, real_loss
        ns["FallTemporalNet"] = ToyFitNet
        assert ns["run_evaluation_contract_tests"](run)["status"].eq("PASS").all()
''')
    marker = '        interrupted_dir = run / "interrupted"\n'
    assert marker in test_body
    test_body = test_body.replace(marker, '''        verify_ds = ns["StreamWindowDataset"](index, ground, "val", ns["TRAIN_RMS"])
        ns["val_loader"] = torch.utils.data.DataLoader(verify_ds, batch_size=8)
        with redirect_stdout(io.StringIO()):
            exec(compile(VERIFICATION_SOURCE, "<final verification cell>", "exec"), ns)
        assert ns["comparison"].shape[0] == 3
        assert (ns["BASELINE_DIR"] / "verified_val_predictions.csv").is_file()
        for mapping in list(verify_ds.features.values()) + list(verify_ds.targets.values()):
            mapping._mmap.close()
        interrupted_dir = run / "interrupted"
''')
    test_body = test_body.replace('print("PASS: notebook/source parity, previous captures retained, no code comments")',
                                  'print("PASS: actual 327213-parameter forward/backward, evaluator contracts and final verification cell")')
    exec(compile(test_body, "<adapted historical training verification>", "exec"), h)
    h["main"]()


if __name__ == "__main__":
    main()
