"""Synthetic software tests, not measured development results."""
import ast
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tmp/training08_testdeps"))
import h5py
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import lfilter
from build_event_fusion import sources, DESTINATION, postprocessing_library


def rejects(call, error=ValueError):
    try:
        call()
    except error:
        return
    raise AssertionError("Expected rejection")


def fixture(tmp, code):
    data, study, out = tmp / "data", tmp / "study", tmp / "output"
    bundle = study / "selected_pipeline"
    bundle.mkdir(parents=True); out.mkdir()
    (data / "src/abc2027").mkdir(parents=True)
    shutil.copyfile(ROOT / "data/src/abc2027/evaluate.py", data / "src/abc2027/evaluate.py")
    spec = importlib.util.spec_from_file_location("official_fusion_test", data / "src/abc2027/evaluate.py")
    evaluator = importlib.util.module_from_spec(spec); spec.loader.exec_module(evaluator)
    ns = dict(Path=Path, datetime=datetime, timezone=timezone, hashlib=hashlib, importlib=importlib,
              json=json, math=math, h5py=h5py, np=np, pd=pd, torch=torch, plt=plt, lfilter=lfilter,
              display=lambda _: None, DATA_ROOT=data, STUDY_DIR=study, BUNDLE_DIR=bundle, AUDIT_DIR=out,
              VERIFY_VAL_RAW_HASHES=True, MAX_CASE_FIGURES=4, RUN_ID="synthetic_test_not_real_results",
              PRED_COLUMNS=["stream_id", "t_start", "t_end", "score"], official_evaluator=evaluator)
    tree = ast.parse(code[0])
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) or isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id.startswith("EF_") for t in n.targets)]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "fusion_setup", "exec"), ns)
    counts, raw_hashes, ground = {}, {}, []
    for s in range(2):
        sid, n = f"val_{s:02d}", 1000
        counts[sid] = n
        (data / "streams/val").mkdir(parents=True, exist_ok=True)
        path = data / f"streams/val/stream_{s:02d}.h5"
        with h5py.File(path, "w") as h:
            h["cir"] = np.zeros((3, n, 368), np.float32)
            h["t"] = np.arange(n) / 50
            h["radar_serials"] = [29171, 29444, 30722]
        raw_hashes[sid] = ns["audit_sha"](path)
        for j, (a, b, low) in enumerate([(2., 3., False), (6., 7., False), (10., 11., True)]):
            ground.append(dict(stream_id=sid, event_id=f"{sid}_g{j}", t_start=a, t_end=b,
                               fall_type="Chute04" if j == 1 else "Chute01", dataset="synthetic",
                               ignore=False, quality="low" if low else "normal", needs_review=False))
    pd.DataFrame(ground).to_csv(data / "streams_events.csv", index=False)
    source_hashes = {name: ns["audit_sha"](data / name) for name in ["streams_events.csv", "src/abc2027/evaluate.py"]}
    ns["audit_json"]({"source_sha256": source_hashes, "raw_sha256": raw_hashes}, study / "study.json")
    members, arrays, rms = [], [], np.ones((3, 2)).tolist()
    for i in range(6):
        context = i >= 4
        prob = {sid: np.full(n, .01, np.float32) for sid, n in counts.items()}
        for sid, p in prob.items():
            p[100:150] = .95 if not context or sid == "val_01" else .10
            p[300:350] = .95 if context else .01
            p[0:40] = .01 if context else .95
            p[500:550] = .95
            p[800:850] = .95 if context else .01
        state = {"synthetic_weight": torch.tensor([float(i)])}
        digest = hashlib.sha256()
        for name, tensor in state.items():
            digest.update(name.encode()); digest.update(tensor.numpy().tobytes())
        ckpt = dict(model_state=state, model_sha256=digest.hexdigest(), model_config={"use_context": context},
                    train_rms=rms, epoch=i+12, context_scaler={"mean": [0.], "std": [1.]},
                    probabilities={sid: torch.from_numpy(p) for sid, p in prob.items()})
        path = bundle / f"member_{i:02d}.pt"; torch.save(ckpt, path)
        members.append(dict(checkpoint=path.name, weight=.125 if context else .1875,
                            model_sha256=digest.hexdigest(), sha256=ns["audit_sha"](path)))
        arrays.append(prob)
    families = {"old_ensemble35": ns["audit_average"](arrays[:4], [.25]*4),
                "context_mean": ns["audit_average"](arrays[4:], [.5]*2),
                "old_plus_context_0.25": ns["audit_average"](arrays, [.1875]*4+[.125]*2)}
    gt = evaluator.load_ground_truth(data / "streams_events.csv", ignore_flagged=True)
    durations = {sid: n/50 for sid, n in counts.items()}
    metrics = []
    for family, p in families.items():
        for label, decoder in ns["EF_DECODERS"].items():
            pred = [e for sid, values in sorted(p.items()) for e in ns["decode_probabilities"](values, sid, 50, decoder)]
            report = ns["write_and_score_events"](pred, gt, durations, tmp / "scratch.csv")
            metrics.append({"candidate": family, "decoder": label, **ns["metric_row"]("fixture", report)})
            if family == "old_plus_context_0.25" and label == "E35":
                selected = report
                shutil.copyfile(tmp / "scratch.csv", bundle / "validation_predictions.csv")
    pd.DataFrame(metrics).to_csv(study / "development_leaderboard.csv", index=False)
    np.savez_compressed(bundle / "validation_probabilities.npz", **families["old_plus_context_0.25"])
    pipeline = dict(version="context_state_bundle_v1", candidate="old_plus_context_0.25__E35", members=members,
                    evaluator_sha256=source_hashes["src/abc2027/evaluate.py"], train_rms=rms,
                    context_scaler={"mean": [0.], "std": [1.]}, decoder=ns["EF_DECODERS"]["E35"], report=selected)
    ns["audit_json"](pipeline, bundle / "pipeline.json")
    ns["audit_json"]({"sha256": {p.name: ns["audit_sha"](p) for p in bundle.iterdir()}}, bundle / "artifact_manifest.json")
    return ns


def core_tests(ns):
    f = ns["ef_predictions"]
    plan = ns["ef_plan"]()
    members = [{"val_00": np.zeros(1000, np.float32)} for _ in range(2)]
    # Context proposals: touching anchor, overlapping anchor, single strong,
    # dual moderate, and weak support rejected by both gates.
    old = np.zeros(1000, np.float32); old[50:100] = .95; old[250:300] = .95
    for member in members:
        member["val_00"][100:150] = .9       # touching interval, accepted
        member["val_00"][275:325] = .9       # overlap, rejected
        member["val_00"][600:650] = .4       # dual moderate, not single strong
    members[0]["val_00"][400:450] = .9       # single strong, not dual
    members[0]["val_00"][800:850] = .72      # mean .36, no strong/dual support
    ctx = {"val_00": .5*(members[0]["val_00"] + members[1]["val_00"])}
    families = {"old": {"val_00": old}, "context": ctx, "blend": {"val_00": .75*old+.25*ctx["val_00"]}}
    before = {k: p["val_00"].copy() for k, p in families.items()}
    none, d0 = f(families, members, plan[0]); strong, d1 = f(families, members, plan[1]); dual, d2 = f(families, members, plan[2])
    assert len(none) == 6 and len(strong) == 4 and len(dual) == 4, (len(none), len(strong), len(dual), d0, d1, d2)
    assert [r["decision"] for r in d0].count("anchor_overlap") == 1
    assert any(r["t_start"] == 2. and r["decision"] == "accepted" for r in d0)
    assert any(r["t_start"] == 8. and r["decision"] == "support_gate_failed" for r in d2)
    assert any(r["t_start"] == 12. and r["decision"] == "support_gate_failed" for r in d1)
    assert none[0]["score"] > none[1]["score"] > .5 > max(p["score"] for p in none[2:])
    assert all(np.array_equal(before[k], p["val_00"]) for k, p in families.items())
    rejects(lambda: f(families, members, {**plan[0], "strong_threshold": .7}))
    rejects(lambda: f(families, members, plan[0], 25))
    bad = {**families, "context": {"val_00": np.full(1000, np.nan)}}
    rejects(lambda: f(bad, members, plan[0]))
    rejects(lambda: ns["ef_apply_selected"](families, members, "unknown"))
    # 20% fraction is inclusive; 18% fails, measured on final proposal interval.
    for fraction_frames in [9, 10]:
        m0 = np.full(1000, 0., np.float32); m1 = m0.copy()
        m0[400:450] = .7; m0[400:400+fraction_frames] = .9
        ctx0 = .5*(m0+m1)
        test_fam = {"old": {"val_00": old}, "context": {"val_00": ctx0}, "blend": {"val_00": .75*old+.25*ctx0}}
        _, decisions = f(test_fam, [{"val_00": m0}, {"val_00": m1}], plan[1])
        assert decisions[0]["gate_pass"] == (fraction_frames == 10)
    # Dual support does not require simultaneous qualifying frames.
    m0 = np.zeros(1000, np.float32); m1 = m0.copy()
    m0[400:425] = .9; m1[425:450] = .9
    ctx0 = .5*(m0+m1)
    test_fam = {"old": {"val_00": old}, "context": {"val_00": ctx0}, "blend": {"val_00": .75*old+.25*ctx0}}
    _, decisions = f(test_fam, [{"val_00": m0}, {"val_00": m1}], plan[2])
    assert decisions[0]["gate_pass"] and not ((m0 >= .35) & (m1 >= .35)).any()
    # Overlapping GT + ignore: strict priority retains actual matched interval,
    # even when additional context could have matched the same long GT.
    gt = [dict(stream_id="val_00", t_start=1., t_end=3., ignore=False),
          dict(stream_id="val_00", t_start=2., t_end=3., ignore=False),
          dict(stream_id="val_00", t_start=2., t_end=3., ignore=True)]
    anchor = ns["decode_probabilities"](old, "val_00", 50, ns["EF_DECODERS"]["E35"])
    for theta in [.1, .3, .5, .7]:
        a = ns["official_evaluator"]._match_stream(gt, anchor, theta)
        b = ns["official_evaluator"]._match_stream(gt, none, theta)
        assert all(pair in b["pairs"] for pair in a["pairs"])
    # Added predictions may harm F1: control is explicitly permitted to win.
    good_gt = [dict(stream_id="val_00", t_start=1., t_end=2., ignore=False)]
    good_pred = [dict(stream_id="val_00", t_start=1., t_end=2., score=.9, t_alarm=None)]
    bad_pred = good_pred + [dict(stream_id="val_00", t_start=8., t_end=9., score=.4, t_alarm=None)]
    evaluator = ns["official_evaluator"]
    control = evaluator.evaluate(good_gt, good_pred, {"val_00": 20.})
    rescue = evaluator.evaluate(good_gt, bad_pred, {"val_00": 20.})
    assert ns["ef_official_order"](control) > ns["ef_official_order"](rescue)


def main():
    code = sources()
    nb = json.loads(DESTINATION.read_text(encoding="utf-8"))
    assert ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"] == code
    for source in code + [postprocessing_library()]:
        ast.parse(source)
    protected = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / "notebooks").rglob("*.ipynb")}
    with tempfile.TemporaryDirectory(prefix="event_fusion_test_") as tmp:
        ns = fixture(Path(tmp), code)
        core_tests(ns)
        original = {p: ns["audit_sha"](p) for root in [ns["DATA_ROOT"], ns["STUDY_DIR"]] for p in root.rglob("*") if p.is_file()}
        with redirect_stdout(io.StringIO()):
            for source in code[1:]:
                exec(source, ns)
        out = ns["AUDIT_DIR"]
        assert len(ns["EF_RESULTS"]) == 9 and len(ns["EF_GT"]) == 9*4*4
        assert set(ns["EF_OUTCOMES"].official_added_status.dropna()) == {"TP", "FP"}
        assert ns["EF_PRED_STATUS"].status.eq("IGNORED").any()
        assert ns["EF_TRANSITIONS"].transition.eq("gained_TP").any()
        assert (out / "REPORT.md").is_file() and json.loads((out / "completion.json").read_text())["status"] == "COMPLETE"
        assert all(ns["audit_sha"](p) == digest for p, digest in original.items())
        assert ns["EF_REPORTS"][ns["EF_SELECTED"]]["ranking_score"]["f1_mean"] >= ns["EF_REPORTS"]["blend__E35"]["ranking_score"]["f1_mean"]
        for name in ns["EF_REPORTS"]:
            p, _ = ns["ef_apply_selected"](ns["PROBABILITIES"], [ns["MEMBERS"][k] for k in ns["context_ids"]], name)
            report = ns["write_and_score_events"](p, ns["VAL_GT"], ns["VAL_DURATIONS"], out / "apply_test.csv")
            assert report == ns["EF_REPORTS"][name]
        # No predictions: schema-safe all-FN diagnostics, control selection/export.
        for p in ns["MEMBERS"].values():
            for a in p.values():
                a.fill(0)
        for p in ns["PROBABILITIES"].values():
            for a in p.values():
                a.fill(0)
        for name in ns["PREDICTIONS"]:
            ns["PREDICTIONS"][name] = []
            ns["REPORTS"][name] = ns["official_evaluator"].evaluate(ns["VAL_GT"], [], ns["VAL_DURATIONS"])
        empty = out / "empty"; empty.mkdir(); ns["AUDIT_DIR"] = empty
        with redirect_stdout(io.StringIO()):
            exec(code[3], ns); exec(code[4], ns)
        assert ns["EF_DECISION_TABLE"].empty and ns["EF_OUTCOMES"].empty and ns["EF_SELECTED"] == "old__E35"
        preview = ROOT / "tmp/event_fusion_preview.png"; preview.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out / "01_all_candidates.png", preview)
        cases = sorted(out.glob("case_*.png"))
        if cases:
            shutil.copyfile(cases[0], ROOT / "tmp/event_fusion_case_preview.png")
        # Corruption must fail closed; do not load damaged checkpoint content.
        bundle = out / "selected_event_pipeline"
        (bundle / "base_models/member_00.pt").write_bytes(b"invalid")
        rejects(lambda: ns["exported"].ef_replay(bundle, out / "must_not_exist.csv"), IOError)
        assert not (out / "must_not_exist.csv").exists()
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in protected.items())
    print("PASS: notebook/source parity; nine locked policies including controls; all existing notebooks unchanged")
    print("PASS: label-free gates, overlap/touching, priority scores, unchanged anchor matching, invalid input rejection")
    print("PASS: source artifacts read-only; official TP/FP/FN/ignore; all-FN empty predictions; complete report and figures")
    print("PASS: independent bundle cached replay + exact official report; corrupt bundle rejected")
    print("NOT RUN: real Drive results, raw H5 network inference, or independent test")


if __name__ == "__main__":
    main()
