"""Exercise full winner audit on synthetic saved artifacts, never real training."""
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tmp/training08_testdeps"))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from append_main_winner_audit import audit_source, audit_helpers


def main():
    spec = importlib.util.spec_from_file_location("eval_fixture", ROOT / "data/src/abc2027/evaluate.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    helper = {"np": np, "pd": pd}
    exec(audit_helpers(), helper)
    with tempfile.TemporaryDirectory(prefix="abc_winner_audit_") as temp:
        root = Path(temp)
        project = root / "drive/MyDrive/ABC2027"
        study, data, baseline = project / "study", project / "data", project / "baseline"
        selected, search = study / "selected_pipeline", study / "decoder_ensemble_search"
        for p in [study, data, baseline, selected, search]:
            p.mkdir(parents=True, exist_ok=True)
        (data / "src/abc2027").mkdir(parents=True)
        (data / "src/abc2027/evaluate.py").write_bytes((ROOT / "data/src/abc2027/evaluate.py").read_bytes())
        (data / "streams_composition.csv").write_text("fixture", encoding="utf-8")
        ground_rows = []
        for sid in ["val_00", "val_01"]:
            for j, (a,b,ignored) in enumerate([(4,6,False), (14,15.6,False), (9,10,True)]):
                ground_rows.append({"stream_id": sid, "event_id": f"{sid}_{j}", "t_start": a, "t_end": b,
                    "ignore": ignored, "quality": "normal", "needs_review": False,
                    "fall_type": "Chute04" if j==1 else "Chute01", "dataset": "Dataset 1"})
        pd.DataFrame(ground_rows).to_csv(data / "streams_events.csv", index=False)
        ground = evaluator.load_ground_truth(data / "streams_events.csv", ignore_flagged=True)
        durations = {"val_00":24., "val_01":24.}
        decoder = {"high_threshold": .35, "low_threshold": .2, "merge_gap_s": .2, "min_duration_s": .6,
                   "score": "mean_probability_over_final_interval", "status": "synthetic"}
        hashes = {name:hashlib.sha256((data / name).read_bytes()).hexdigest() for name in ["streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]}
        manifest = {"parameters":327213, "metadata":{"streams":[{"stream_id":s,"split":"val","frames":1200} for s in durations],"source_sha256":hashes}}
        def dump(path, value):
            path.write_text(json.dumps(value), encoding="utf-8")
        def score(p, dec, directory, filename="val_predictions.csv"):
            events = [e for sid, prob in sorted(p.items()) for e in helper["ma_decode"](prob,sid,50,dec)]
            path = directory / filename
            pd.DataFrame(events, columns=["stream_id","t_start","t_end","score"]).to_csv(path,index=False)
            pred = evaluator.validate_predictions(path,durations)
            return evaluator.evaluate(ground,pred,durations)
        runs = [f"single_{i}" for i in range(4)]
        probabilities = {}
        for i, name in enumerate(runs):
            folder = study / name
            folder.mkdir()
            p = np.full(1200,.02,np.float32)
            if i==0:
                p[200:300]=.9; p[701:740]=.8
            elif i==1:
                p[210:310]=.9; p[700:780]=.6; p[900:940]=.9
            elif i==2:
                p[200:300]=.1; p[700:775]=.9; p[950:980]=.85
            else:
                p[190:310]=.8; p[670:805]=.7; p[1100:1140]=.9
            p[450:490] = .9
            probabilities[name] = {sid:p.copy() for sid in durations}
            np.savez_compressed(folder / "best_val_probabilities.npz",**probabilities[name])
            dump(folder / "manifest.json",manifest)
            (folder / "best.pt").write_bytes(b"synthetic-no-model-load")
        dump(study / "study.json", {"plan":[{"run_id":r} for r in runs]})
        dump(search / "search_spec.json", {"decoders":[decoder]})
        leaderboard=[]
        for name,members,weights in [(r,[r],[1.]) for r in runs]+[("ensemble_34",runs[:3],[1/3]*3),("ensemble_35",runs,[.25]*4),("ensemble_05",runs[:2],[.9,.1])]:
            folder=search/name; folder.mkdir()
            p={sid:sum(w*probabilities[m][sid].astype(np.float64) for m,w in zip(members,weights)).astype(np.float32) for sid in durations}
            report=score(p,decoder,folder)
            dump(folder / "best.json",{"candidate":name,"members":members,"weights":weights,"decoder":decoder,"report":report})
            leaderboard.append({"candidate":name, "mean_event_f1":report["ranking_score"]["f1_mean"]})
            if name=="ensemble_35":
                dump(selected / "pipeline.json",{"candidate":name,"report":report})
                np.savez_compressed(selected / "validation_probabilities.npz",**p)
        pd.DataFrame(leaderboard).to_csv(search / "leaderboard.csv",index=False)
        dump(baseline / "manifest.json",manifest)
        base_decoder={**decoder,"min_duration_s":.2}
        report=score(probabilities[runs[0]],base_decoder,baseline,"best_val_predictions.csv")
        dump(baseline / "best_val_report.json",report)
        dump(baseline / "summary.json",{"decoder":base_decoder})
        np.savez_compressed(baseline / "best_val_probabilities.npz",**probabilities[runs[0]])
        original={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in project.rglob("*") if p.is_file()}
        fake=types.ModuleType("google.colab"); fake.drive=types.SimpleNamespace(mount=lambda p:None)
        fake_ip=types.ModuleType("IPython"); fake_ip.get_ipython=lambda:None; fake_ip.version_info=(8,0)
        fake_display=types.ModuleType("IPython.display"); fake_display.display=lambda value:None
        ns={"AUDIT_STUDY_DIR":study,"AUDIT_DATA_ROOT":data,"AUDIT_BASELINE_DIR":baseline,"AUDIT_OUTPUT_ROOT":project / "audit"}
        source=audit_source().replace("/content/drive/MyDrive",(root / "drive/MyDrive").as_posix())
        with patch.dict(sys.modules,{"google.colab":fake,"IPython":fake_ip,"IPython.display":fake_display}), redirect_stdout(io.StringIO()):
            exec(compile(source,"<standalone audit>","exec"),ns)
        assert len(ns["ma_metrics"]) == 6
        assert len(ns["ma_ablations"]) == 7
        assert (ns["ma_recall"].evaluable==2).all()
        assert set(ns["ma_pair"].tiou_threshold)=={.3,.5,.7}
        assert (ns["MA_DIR"] / "audit_manifest.json").is_file()
        assert len(list(ns["MA_DIR"].glob("*.png"))) >= 3
        for key,digest in original.items():
            assert hashlib.sha256(Path(key).read_bytes()).hexdigest()==digest
        for (name,theta),grp in ns["ma_g"].groupby(["candidate","tiou_threshold"]):
            expected=ns["ma_candidates"][name]["report"]["by_theta"][f"{theta:.1f}"]
            assert grp.status.eq("TP").sum()==expected["tp"]
            assert grp.status.eq("FN").sum()==expected["fn"]
        probs={sid:np.zeros(1200,np.float32) for sid in durations}
        g,p,pairs,streams=ns["ma_tables"](evaluator,ns["ma_ground"],[],durations,probs,decoder,50,.5)
        assert len(p)==0 and len(pairs)==0 and g.status.eq("FN").all()
        with patch.dict(sys.modules,{"google.colab":fake,"IPython":fake_ip,"IPython.display":fake_display}), redirect_stdout(io.StringIO()):
            path=search / "ensemble_35/best.json"
            tampered=json.loads(path.read_text()); tampered["report"]["ranking_score"]["f1_mean"]+=.01
            dump(path,tampered)
            try:
                exec(compile(source,"<tampered audit>","exec"),ns)
            except AssertionError:
                pass
            else:
                raise AssertionError("Tampered saved score not rejected")
    print("PASS: standalone audit runs from saved artifacts; no Torch/GPU/cache/training required")
    print("PASS: single/ensemble probability reconstruction, saved CSV and report verification; tamper rejection")
    print("PASS: official matching counts at 0.3/0.5/0.7, ignored predictions and empty predictions")
    print("PASS: decoder ablation, recall, stream metrics, paired boundaries, transitions and case figures")
    print("PASS: source artifacts unchanged; audit saved in distinct directory")
    print("Not tested: real Drive artifacts or actual model inference speed")


if __name__=="__main__":
    main()
