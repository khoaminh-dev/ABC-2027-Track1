"""Static scientific-contract tests for notebook 08."""
import ast
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks/experiments/08_six_member_oof_marginal_selector.ipynb"


def main():
    notebook = json.loads(NB.read_text(encoding="utf-8"))
    assert notebook["metadata"]["six_member_oof"] == "v1"
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) == 9
    source = "\n".join("".join(cell["source"]) for cell in code_cells)
    for cell in code_cells:
        assert cell["execution_count"] is None and cell["outputs"] == []
        ast.parse("".join(cell["source"]))
    model_cell = "".join(code_cells[2]["source"])
    assert "def ctx_standardize" in model_cell
    assert model_cell.index("def ctx_standardize") < model_cell.index("class ContextWindowDataset")
    required = [
        "12 additional fold models", "S6_RECIPES", "old_s2027_pw1p5", "context_s3407_pw1",
        "blend_rescue_dual_moderate", "s6_features", "all_support_peak80",
        "mr_marginal_targets", "validation_accessed", "FROZEN", "anchor_matches_preserved_all_thresholds",
        "RUN_ALL_BACKUP.ipynb", "output_manifest.json", "development_only",
    ]
    for text in required:
        assert text in source, text
    freeze_position = source.index('"status": "FROZEN"')
    validation_position = source.index('VAL_MEMBERS = {"old": [], "context": []}')
    assert freeze_position < validation_position
    assert 'pos_weight=torch.tensor(float(positive_weight)' in source
    assert 'if lost:\n        raise AssertionError' in source
    feature_source = (ROOT / "notebooks/cells/six_oof_core.py").read_text(encoding="utf-8")
    forbidden_feature_fragments = ['row["stream_id"]', 'row["fall_type"]', 'row["source_key"]']
    assert not any(fragment in feature_source for fragment in forbidden_feature_fragments)
    namespace = {}
    exec(compile(feature_source, "six_oof_core.py", "exec"), namespace)
    n = 100
    old = [{"train_00": np.linspace(.1 + i * .01, .9, n)} for i in range(4)]
    context = [{"train_00": np.linspace(.2 + i * .02, .8, n)} for i in range(2)]
    members = {"old": old, "context": context}
    families = namespace["s6_families"](members)
    pool = [{"stream_id": "train_00", "t_start": .2, "t_end": 1.2, "score": .7,
             "from_old": 1, "from_context": 1, "from_blend": 1}]
    descriptors = {"train_00": np.zeros((n, 129))}
    def base(pool, probabilities, descriptors, rate):
        return np.ones((len(pool), 2)), ["base_a", "base_b"]
    x, names = namespace["s6_features"](pool, families, members, descriptors, base)
    reversed_members = {"old": list(reversed(old)), "context": list(reversed(context))}
    reversed_families = namespace["s6_families"](reversed_members)
    x_reversed, names_reversed = namespace["s6_features"](
        pool, reversed_families, reversed_members, descriptors, base)
    np.testing.assert_allclose(x, x_reversed, rtol=0, atol=1e-12)
    assert names == names_reversed and x.shape == (1, len(names))
    print("PASS notebook 08: syntax, six recipes, exact anchor, train-only freeze, Drive resume, anchor safety")


if __name__ == "__main__":
    main()
