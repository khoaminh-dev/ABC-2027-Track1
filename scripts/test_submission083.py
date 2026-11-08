"""Real six-network CPU inference on synthetic H5; not a claim of a real test score."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tmp/training08_testdeps"))
import h5py
import numpy as np
import torch
from build_submission083 import library, sources, DESTINATION


def rejects(fn):
    try:
        fn()
    except (ValueError, FileNotFoundError, AssertionError, OSError):
        return
    raise AssertionError("Expected rejection")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    torch.set_num_threads(2)
    ns = {}
    exec(library(), ns)
    nb = json.loads(DESTINATION.read_text(encoding="utf-8"))
    assert ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"] == sources()
    for source in sources():
        ast.parse(source)
    cfg_source = (ROOT / "notebooks/cells/training03_model_smoke.py").read_text(encoding="utf-8")
    cfg = next(ast.literal_eval(n.value) for n in ast.parse(cfg_source).body
               if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MODEL_CONFIG" for t in n.targets))
    with tempfile.TemporaryDirectory(prefix="submission083_test_") as temp:
        root = Path(temp)
        val = root / "data/streams/val"
        val.mkdir(parents=True)
        for i in range(5):
            n = 437 + i
            with h5py.File(val / f"stream_{i:02d}.h5", "w") as h:
                h["cir"] = np.random.default_rng(i).normal(0, .01, (3, n, 368)).astype(np.float32)
                h["t"] = np.arange(n) / 50
                h["radar_serials"] = [29171, 29444, 30722]
        ns["EMA_ALPHA"] = -np.expm1(-1/150)
        with h5py.File(val / "stream_00.h5") as h:
            raw = h["cir"][:]
        features, _, _ = ns["feature_chunk"](raw)
        bands, energies = ns["ctx_reduce"](raw, features, np.ones((3, 2))*.01)
        descriptors, names = ns["ctx_descriptors"](bands, energies)
        scaler = ns["ctx_fit_scaler"]([descriptors])
        base = root / "bundle/base_models"
        base.mkdir(parents=True)
        shutil.copy2(ROOT / "data/src/abc2027/evaluate.py", base / "evaluate.py")
        networks = []
        for i in range(6):
            torch.manual_seed(100+i)
            config = {**cfg, "use_context": i >= 4, "context_features": 129, "context_width": 32}
            net = ns["ContextFallNet"](config).eval()
            networks.append((net, .125 if i >= 4 else .1875))
        pipeline = {"version": "context_state_bundle_v1", "preprocess": {"rate_hz": 50, "ema_tau_s": 3},
                    "train_rms": (np.ones((3,2))*.01).tolist(), "context_names": names,
                    "context_scaler": scaler, "context_spec": ns["CTX_FEATURE_SPEC"],
                    "event_fusion": {"candidate": ns["SUB_CANDIDATE"]}, "decoder": ns["EF_DECODERS"]["E35"]}
        bundle = {"directory": base, "pipeline": pipeline, "networks": networks,
                  "device": torch.device("cpu"), "rms": np.asarray(pipeline["train_rms"])}
        # All five processed together vs individually: must be exactly identical.
        all_result = ns["sub_infer_folder"](bundle, val, root / "joint.csv", 8)
        member, durations, _ = ns["sub_predict_resume"](bundle, sorted(val.glob("*.h5")), root / "resume", {"fixture": 1})
        for i in range(6):
            for sid in durations:
                np.testing.assert_array_equal(member[i][sid], all_result[4][i][sid])
        # Independent pre-existing context inference must produce the same six-model blend.
        reference = ns["ctx_predict_folder"](bundle, val, root / "reference.csv", 8)
        for sid in durations:
            np.testing.assert_array_equal(reference[sid], all_result[0]["blend"][sid])
        pipeline["members"] = []
        for i, (net, weight) in enumerate(networks):
            path = base / f"member_{i:02d}.pt"
            config = {**cfg, "use_context": i >= 4, "context_features": 129, "context_width": 32}
            torch.save({"model_state": net.state_dict(), "model_config": config,
                        "train_rms": pipeline["train_rms"], "context_scaler": scaler,
                        "probabilities": {s: torch.from_numpy(p.copy()) for s,p in member[i].items()}}, path)
            pipeline["members"].append({"checkpoint": path.name, "sha256": ns["ign_file_sha"](path),
                                         "model_sha256": ns["state_fingerprint"](net), "weight": weight})
        ns["sub_json"](pipeline, base / "pipeline.json")
        def seal(folder):
            ns["sub_json"]({"sha256": {p.relative_to(folder).as_posix(): ns["ign_file_sha"](p)
                for p in folder.rglob("*") if p.is_file() and p != folder/"artifact_manifest.json"}}, folder/"artifact_manifest.json")
        seal(base)
        loaded = ns["ctx_load_bundle"](base, "cpu")
        assert len(loaded["networks"]) == 6
        rule = {"version": "event_fusion_rescue_v1", "candidate": ns["SUB_CANDIDATE"],
                "policy": next(p for p in ns["ef_plan"]() if p["id"] == ns["SUB_CANDIDATE"]),
                "report": {"ranking_score": {"f1_mean": .8320413436692506}}}
        ns["sub_json"](rule, base.parent/"selected_policy.json")
        ns["sub_json"]({"status": "PASS"}, base.parent/"export_verification.json")
        shutil.copy2(root/"joint.csv", base.parent/"validation_predictions.csv")
        shutil.copy2(base/"evaluate.py", base.parent/"evaluate.py")
        seal(base.parent)
        loaded, _, evaluator = ns["sub_load"](base.parent, "cpu")
        assert loaded["pipeline"]["event_fusion"]["candidate"] == ns["SUB_CANDIDATE"]
        # Resumption must not call any model; mismatched contracts must fail.
        original_infer = ns["sub_infer_folder"]
        ns["sub_infer_folder"] = lambda *a, **k: (_ for _ in ()).throw(AssertionError("Unexpected recompute"))
        again = ns["sub_predict_resume"](bundle, sorted(val.glob("*.h5")), root/"resume", {"fixture": 1})
        rejects(lambda: ns["sub_predict_resume"](bundle, sorted(val.glob("*.h5")), root/"resume", {"fixture": 2}))
        ns["sub_infer_folder"] = original_infer
        # Real official validator + actual saved-probability/GT verification path.
        data = root/"data"
        (data/"streams_events.csv").write_text("stream_id,t_start,t_end,ignore\nval_00,2,3,false\n", encoding="utf-8")
        ground = evaluator.load_ground_truth(data/"streams_events.csv", ignore_flagged=True)
        pred = evaluator.validate_predictions(root/"joint.csv", durations)
        actual_rule = {"report": evaluator.evaluate(ground, pred, durations)}
        ns["sub_verify_validation"](loaded, actual_rule, base.parent, member, durations, root, evaluator, data)
        bad = copy.deepcopy(member)
        bad[0]["val_00"][0] += .1
        rejects(lambda: ns["sub_verify_validation"](loaded, actual_rule, base.parent, bad, durations, root, evaluator, data))
        # Nested archive; safe extraction and verified reuse.
        archive = root/"abc2027_uwb_test_v1.zip"
        with zipfile.ZipFile(archive, "w") as z:
            for path in val.glob("*.h5"):
                z.write(path, "release/streams/test/"+path.name)
        folder, info = ns["sub_extract"](archive, root/"extract")
        assert ns["sub_extract"](archive, root/"extract")[1] == info
        # Simulate interruption after per-file commits but before aggregate manifest.
        (folder.parent/"extraction.json").unlink()
        assert ns["sub_extract"](archive, root/"extract")[1] == info
        for kind in ["traversal", "duplicate", "missing"]:
            path = root/(kind+".zip")
            with zipfile.ZipFile(path, "w") as z:
                if kind == "traversal": z.writestr("../evil.txt", "bad")
                if kind == "duplicate":
                    z.writestr("a/stream_00.h5", "bad"); z.writestr("b/stream_00.h5", "bad")
                if kind == "missing": z.writestr("README.txt", "no H5")
            rejects(lambda: ns["sub_extract"](path, root/"badextract"))
        # Full test execution, exact test IDs, empty event streams are valid.
        tm, td, rows = ns["sub_predict_resume"](loaded, sorted(folder.glob("*.h5")), root/"test_run", {"fixture": 1})
        pp, decisions = ns["sub_fuse"](loaded, tm)
        ns["sub_csv"](pp, root/"test_submission.csv", td, evaluator)
        assert set(td) == {f"test_{i:02d}" for i in range(5)} and len(rows) == 5
        ns["sub_csv"]([], root/"empty_submission.csv", td, evaluator)
        # Bad source finite check and source bundle tampering.
        with h5py.File(folder/"stream_00.h5", "r+") as h: h["cir"][0, 0, 0] = np.nan
        rejects(lambda: ns["sub_infer_folder"](loaded, folder, root/"bad.csv", 8, [folder/"stream_00.h5"]))
        with (base/"member_00.pt").open("ab") as f: f.write(b"tampered")
        rejects(lambda: ns["sub_load"](base.parent, "cpu"))
    print("PASS: notebook/source parity; six actual CNN-TCN networks; H5-to-CSV; blend parity")
    print("PASS: stream independence; validation parity; resume; ZIP safety; checksums; empty CSV")
    print("NOT RUN: real Drive artifacts, GPU/Colab execution or official test performance")


if __name__ == "__main__": main()
