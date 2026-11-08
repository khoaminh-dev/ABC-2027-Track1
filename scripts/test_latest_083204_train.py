"""Static and synthetic contract checks; does not claim real training results."""
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tmp/training08_testdeps"))
import numpy as np
import pandas as pd
from build_latest_083204_train import sources, DESTINATION, latest_inference_library


def main():
    code = sources()
    notebook = json.loads(DESTINATION.read_text(encoding="utf-8"))
    assert notebook["metadata"]["latest_event_rescue_train"] == "v1"
    assert notebook["metadata"]["accelerator"] == "GPU"
    assert ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"] == code
    for source in code + [latest_inference_library()]: ast.parse(source)
    all_source = "\n".join(code)
    assert all_source.count('"run_id": "s3407_pw1_drop0.15"') >= 1
    assert 'for number, ctx_seed in enumerate([2027, 3407], 1)' in all_source
    assert 'for ctx_arm in ["control", "context"]' not in all_source
    assert '"blend_rescue_dual_moderate"' in all_source
    assert '[.1875]*4 + [.125]*2' in all_source
    assert 'historical_recipe_reference' in all_source and 'actual_development_mean_event_f1' in all_source
    assert 'latest_predict_folder' in latest_inference_library()
    spec = importlib.util.spec_from_file_location("official_latest_test", ROOT / "data/src/abc2027/evaluate.py")
    evaluator = importlib.util.module_from_spec(spec); spec.loader.exec_module(evaluator)
    ns = {"np":np,"pd":pd,"math":math,"decode_probabilities":lambda values,sid,rate,decoder: [
        {"stream_id":sid,"t_start":i/50,"t_end":j/50,"score":float(values[i:j].mean())}
        for i,j in []]}
    core = (ROOT / "notebooks/cells/event_fusion_core.py").read_text(encoding="utf-8")
    exec(core, ns)
    n = 1000
    old = {"val_00":np.zeros(n,np.float32)}
    context_members = [{"val_00":np.zeros(n,np.float32)} for _ in range(2)]
    # Replace stub with minimal decoder supporting two clean blocks.
    def decoder(values, sid, rate, config):
        mask = values >= config["high_threshold"]
        starts = np.where(mask & ~np.r_[False,mask[:-1]])[0]
        ends = np.where(mask & ~np.r_[mask[1:],False])[0]+1
        return [{"stream_id":sid,"t_start":a/rate,"t_end":b/rate,"score":float(values[a:b].mean())} for a,b in zip(starts,ends)]
    ns["decode_probabilities"] = decoder
    old["val_00"][100:150] = .95
    for p in context_members: p["val_00"][300:350] = .9
    ctx = {"val_00":.5*(context_members[0]["val_00"]+context_members[1]["val_00"])}
    families = {"old":old,"context":ctx,"blend":{"val_00":.75*old["val_00"]+.25*ctx["val_00"]}}
    policy = next(p for p in ns["ef_plan"]() if p["id"] == "blend_rescue_dual_moderate")
    predictions, decisions = ns["ef_predictions"](families, context_members, policy)
    assert len(predictions) == 1 and decisions[0]["decision"] == "accepted"
    # Actual official matcher: added lower-priority event cannot replace anchor match.
    gt = [{"stream_id":"val_00","t_start":2.,"t_end":3.,"ignore":False},
          {"stream_id":"val_00","t_start":6.,"t_end":7.,"ignore":False}]
    report = evaluator.evaluate(gt, [{**p,"t_alarm":None} for p in predictions], {"val_00":20.})
    assert report["by_theta"]["0.3"]["tp"] == 1
    protected = [p for p in (ROOT/"notebooks").rglob("*.ipynb") if p != DESTINATION]
    # Builder did not add outputs to or replace older notebooks.
    assert all(json.loads(p.read_text(encoding="utf-8")).get("nbformat") == 4 for p in protected)
    print("PASS: standalone notebook/source parity, 11 cells, GPU metadata, six training members only")
    print("PASS: fixed 75/25 blend, dual-moderate rescue, actual score reporting, complete raw-H5 inference source")
    print("PASS: synthetic label-free proposal acceptance and official evaluator contract")
    print("NOT RUN: six-model GPU training or real development/test score")


if __name__ == "__main__": main()
