import ast
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import types

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "notebooks/cells/training11_fixed_ensemble.py").read_text(encoding="utf-8")


def definitions(path, names, ns):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    keep = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(keep) == len(names)
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    nb = json.loads((ROOT / "notebooks/02_Training_Colab.ipynb").read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 11 and all(c["outputs"] for c in nb["cells"][:10])
    assert "".join(nb["cells"][-1]["source"]) == SOURCE
    assert not any(line.lstrip().startswith("#") for line in SOURCE.splitlines())
    tree = ast.parse(SOURCE)
    tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom) and n.module == "IPython.display")]
    executable = compile(tree, "<full ensemble cell, only display import omitted>", "exec")
    try:
        import h5py
    except ImportError:
        sys.modules["h5py"] = types.ModuleType("h5py")
    with tempfile.TemporaryDirectory(prefix="abc2027_training11_") as folder:
        root = Path(folder)
        data = root / "data"
        (data / "src/abc2027").mkdir(parents=True)
        shutil.copy2(ROOT / "data/src/abc2027/evaluate.py", data / "src/abc2027/evaluate.py")
        ground_rows = [
            dict(stream_id="val_00", t_start=1, t_end=2, ignore=False, fall_type="Chute01"),
            dict(stream_id="val_00", t_start=4, t_end=5, ignore=False, fall_type="Chute04"),
            dict(stream_id="val_00", t_start=7, t_end=8, ignore=False, fall_type="Chute04"),
            dict(stream_id="val_00", t_start=12, t_end=13, ignore=True, fall_type="Chute04"),
            dict(stream_id="val_01", t_start=1, t_end=2, ignore=False, fall_type="Chute02"),
        ]
        pd.DataFrame(ground_rows).to_csv(data / "streams_events.csv", index=False)
        spec = importlib.util.spec_from_file_location("verify11_evaluator", data / "src/abc2027/evaluate.py")
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
        ns = dict(np=np, pd=pd, Path=Path, math=math, DATA_ROOT=data, display=lambda value: None)
        definitions(ROOT / "notebooks/cells/training04_evaluation_pipeline.py", {"decode_probabilities"}, ns)
        definitions(ROOT / "notebooks/cells/training07_error_audit.py", {"audit7_assert_same"}, ns)
        definitions(ROOT / "notebooks/cells/training09_decoder_experiment.py", {"decoder9_row", "decoder9_rank"}, ns)
        decoder = dict(high_threshold=.35, low_threshold=.2, merge_gap_s=.2, min_duration_s=.6, score="mean_probability_over_final_interval")
        durations = {"val_00":20., "val_01":3.0}
        streams = [{"stream_id":sid,"split":"val","frames":int(t*50)} for sid,t in durations.items()]
        hashes = {name: hashlib.sha256((data/name).read_bytes()).hexdigest() for name in ["streams_events.csv","src/abc2027/evaluate.py"]}
        grounds = evaluator.load_ground_truth(data / "streams_events.csv", ignore_flagged=True)
        base = {sid:np.zeros(int(t*50),np.float32) for sid,t in durations.items()}
        wide = {sid:p.copy() for sid,p in base.items()}
        base["val_00"][50:100] = .9
        wide["val_00"][50:100] = .9
        base["val_00"][200:250] = .6
        wide["val_00"][350:400] = .9
        base["val_00"][600:650] = .9
        wide["val_00"][600:650] = .9
        base["val_00"][850:900] = .9
        for name, probs, dilations in [("baseline",base,[1,2,4,8,16]),("dilation_x2",wide,[2,4,8,16,32])]:
            run = root / name
            run.mkdir()
            np.savez_compressed(run/"best_val_probabilities.npz",**probs)
            pred = [p for sid in sorted(probs) for p in ns["decode_probabilities"](probs[sid],sid,50,decoder)]
            pd.DataFrame(pred,columns=["stream_id","t_start","t_end","score"]).to_csv(run/"best_val_predictions.csv", index=False)
            validated = evaluator.validate_predictions(run/"best_val_predictions.csv",durations)
            report = evaluator.evaluate(grounds,validated,durations)
            manifest = {"metadata":{"streams":streams,"preprocess":{"id":"toy"},"train_rms":[[1,1]]*3,
                                      "source_sha256":hashes,"model":{"temporal_dilations":dilations}}}
            summary = {"decoder":decoder,"report":report,"best_epoch":12 if name=="baseline" else 15,"best_model_sha256":"synthetic_not_weights"}
            for filename,payload in [("manifest.json",manifest),("summary.json",summary),("best_val_report.json",report)]:
                (run/filename).write_text(json.dumps(payload),encoding="utf-8")
            (run/"best.pt").write_bytes(b"synthetic fixture: this cell hashes but does not deserialize weights")
        ns.update(DECODER9_BASELINE_DIR=root/"baseline",CONTEXT10_DIR=root/"dilation_x2")
        plt.show=lambda:None
        before_rng=np.random.get_state()
        with redirect_stdout(io.StringIO()):
            exec(executable,ns)
        assert all(np.array_equal(a,b) if isinstance(a,np.ndarray) else a==b for a,b in zip(before_rng,np.random.get_state()))
        assert len(ns["ensemble11_metrics"])==3
        assert len(ns["ensemble11_streams"])==6
        assert len(ns["ensemble11_events_table"])==8
        for theta in [.3,.5]:
            overlap=ns["ensemble11_overlap"].query("tiou==@theta").set_index("group")["events"].to_dict()
            assert overlap==dict(both_single_models=1,baseline_only=1,dilation_x2_only=1,neither_single_model=1)
            transitions=ns["ensemble11_transitions"].query("tiou==@theta").set_index("transition")["events"].to_dict()
            assert transitions==dict(kept_TP=1,gained_TP=1,lost_TP=1,still_FN=1)
        for report in ns["ensemble11_reports"].values():
            assert report["by_theta"]["0.3"]["n_ignored_predictions"]==1
        average=ns["ensemble11_average"]
        copy_b={s:p.copy() for s,p in base.items()}
        averaged=average(base,wide)
        assert np.isclose(averaged["val_00"][210],.3)
        assert all(np.array_equal(p,copy_b[s]) for s,p in base.items())
        for sid in base:
            np.testing.assert_array_equal(average(base,base)[sid],base[sid])
        for bad in [{"wrong":np.zeros(1)}, {**wide,"val_00":np.zeros(3)}, {**wide,"val_00":np.full(1000,np.nan)}, {**wide,"val_00":np.full(1000,1.1)}]:
            try:
                average(base,bad)
            except ValueError:
                pass
            else:
                raise AssertionError("Bad probability not rejected")
        out=ns["ENSEMBLE11_DIR"]
        assert (out/"comparison_summary.json").exists()
        with np.load(out/"ensemble_val_probabilities.npz") as saved:
            for sid in base:
                np.testing.assert_array_equal(saved[sid],averaged[sid])
        rerun_metrics=ns["ensemble11_metrics"].copy()
        with redirect_stdout(io.StringIO()):
            exec(executable,ns)
        pd.testing.assert_frame_equal(rerun_metrics,ns["ensemble11_metrics"])
        assert ns["ENSEMBLE11_DIR"]!=out
        empty={sid:np.zeros_like(p) for sid,p in base.items()}
        assert all(not ns["decode_probabilities"](p,sid,50,decoder) for sid,p in average(empty,empty).items())
        matching=ns["ensemble11_matches"]
        gt=[dict(grounds[0],gt_id="one")]
        pred=[dict(stream_id="val_00",t_start=1.,t_end=2.,score=.9,t_alarm=None)]*2
        assert len(matching(evaluator,gt,pred,durations,.5))==1
        assert matching(evaluator,gt,[],durations,.3)=={}
        badpath=root/"dilation_x2/best_val_probabilities.npz"
        np.savez_compressed(badpath,**{**wide,"val_00":np.zeros(999,np.float32)})
        try:
            with redirect_stdout(io.StringIO()):
                exec(executable,ns)
        except ValueError as err:
            assert "shape" in str(err)
        else:
            raise AssertionError("Corrupt aligned stream not rejected")
        render=ROOT/"tmp/training11_verification"
        render.mkdir(parents=True,exist_ok=True)
        shutil.copy2(out/"ensemble_comparison.png",render/"ensemble_comparison.png")
    print("PASS: source/notebook parity; ten earlier evidence cells retained; no notebook code comments")
    print("PASS: complete CPU synthetic cell with official evaluator; saved reports/predictions reproduced")
    print("PASS: fixed probability mean; same frame alignment; NaN/range/shape/stream failures rejected")
    print("PASS: both/only/neither GT groups and kept/gained/lost/still FN exact at 0.3 and 0.5")
    print("PASS: ignore zones, one-to-one duplicate matching, empty predictions, idempotent blend, inputs/RNG preserved")
    print("PASS: artifacts/figure saved; rerun creates separate output with identical metrics")
    print("Not tested: real Colab artifacts or actual ensemble improvement")


if __name__=="__main__":
    main()
