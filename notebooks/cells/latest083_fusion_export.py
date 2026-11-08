def latest_average(items, weights):
    if len(items) != len(weights) or not np.isclose(sum(weights), 1):
        raise ValueError("Invalid ensemble weights")
    keys = set(items[0])
    if any(set(item) != keys for item in items):
        raise ValueError("Member probability stream mismatch")
    return {sid: sum(w*item[sid].astype(np.float64) for item, w in zip(items, weights)).astype(np.float32) for sid in sorted(keys)}

old_items = [RETRAIN_PROBABILITIES[p["run_id"]] for p in RETRAIN_PLAN]
context_items = [LATEST_CONTEXT_RUNS[f"context_s{seed}"]["probabilities"] for seed in [2027, 3407]]
LATEST_FAMILIES = {"old": latest_average(old_items, [.25]*4),
                   "context": latest_average(context_items, [.5]*2),
                   "blend": latest_average(old_items + context_items, [.1875]*4 + [.125]*2)}
LATEST_POLICY = next(p for p in ef_plan() if p["id"] == "blend_rescue_dual_moderate")
LATEST_REPORTS, LATEST_PREDICTIONS = {}, {}
controls = {"old__E35": ("old", LATEST_E35), "context__D08": ("context", LATEST_D08), "blend__E35": ("blend", LATEST_E35)}
for name, (family, decoder) in controls.items():
    predictions_control = [e for sid, p in sorted(LATEST_FAMILIES[family].items()) for e in decode_probabilities(p, sid, RATE_HZ, decoder)]
    report_control = write_and_score_events(predictions_control, VAL_GT, VAL_DURATIONS, LATEST_DIR / f"{name}.csv")
    LATEST_REPORTS[name] = report_control
    LATEST_PREDICTIONS[name] = official_evaluator.validate_predictions(LATEST_DIR / f"{name}.csv", VAL_DURATIONS)
latest_predictions, LATEST_DECISIONS = ef_predictions(LATEST_FAMILIES, context_items, LATEST_POLICY)
LATEST_REPORT = write_and_score_events(latest_predictions, VAL_GT, VAL_DURATIONS, LATEST_DIR / "latest_validation_predictions.csv")
LATEST_VALIDATED = official_evaluator.validate_predictions(LATEST_DIR / "latest_validation_predictions.csv", VAL_DURATIONS)
LATEST_REPORTS["blend_rescue_dual_moderate"] = LATEST_REPORT
LATEST_PREDICTIONS["blend_rescue_dual_moderate"] = LATEST_VALIDATED

# Anchor events keep both their TP state and assigned interval at all official report thresholds.
for theta in [.1, .3, .5, .7]:
    for sid in sorted(VAL_DURATIONS):
        ground = [g for g in VAL_GT if g["stream_id"] == sid]
        anchor = [p for p in LATEST_PREDICTIONS["blend__E35"] if p["stream_id"] == sid]
        fused = [p for p in LATEST_VALIDATED if p["stream_id"] == sid]
        before = official_evaluator._match_stream(ground, anchor, theta)
        after = official_evaluator._match_stream(ground, fused, theta)
        def assignments(result):
            return {j: (result["predictions"][i]["t_start"], result["predictions"][i]["t_end"]) for i,j,_ in result["pairs"]}
        a, b = assignments(before), assignments(after)
        if any(b.get(gt_index) != interval for gt_index, interval in a.items()):
            raise AssertionError("Event rescue changed an anchor GT assignment")

rows = [metric_row(name, report) for name, report in LATEST_REPORTS.items()]
LATEST_RESULTS = pd.DataFrame(rows)
LATEST_RESULTS["delta_vs_historical_083204_pp"] = 100*(LATEST_RESULTS["mean_event_f1"] - .8320395738203957)
LATEST_RESULTS.to_csv(LATEST_DIR / "development_results.csv", index=False)
pd.DataFrame(LATEST_DECISIONS).to_csv(LATEST_DIR / "context_proposal_decisions.csv", index=False)
print("=== LATEST TRAIN-FROM-SCRATCH + EVENT RESCUE — DEVELOPMENT ===")
display(LATEST_RESULTS[["source","mean_event_f1","delta_vs_historical_083204_pp","f1@0.1","f1@0.3","f1@0.5","tp@0.3","fp@0.3","fn@0.3"]].round(5))
actual = LATEST_REPORT["ranking_score"]["f1_mean"]
print(f"Kết quả train lần này: {actual:.5f} | mốc recipe trước: 0.83204 | không ép điểm hoặc epoch.")

LATEST_BUNDLE = LATEST_DIR / "selected_pipeline"
LATEST_BUNDLE.mkdir(exist_ok=True)
export_members = []
sources = [(RETRAIN_DIR / p["run_id"] / "best.pt", "old", .1875) for p in RETRAIN_PLAN]
sources += [(LATEST_CONTEXT_RUNS[f"context_s{s}"]["path"], "context", .125) for s in [2027, 3407]]
for index, (source, family, weight) in enumerate(sources):
    target = LATEST_BUNDLE / f"member_{index:02d}.pt"
    pending = target.with_suffix(".pending")
    shutil.copyfile(source, pending)
    if ign_file_sha(pending) != ign_file_sha(source):
        raise IOError("Checkpoint export checksum mismatch")
    pending.replace(target)
    checkpoint = torch.load(target, map_location="cpu", weights_only=True)
    export_members.append({"checkpoint": target.name, "family": family, "weight": weight,
                           "epoch": checkpoint["epoch"], "model_sha256": checkpoint["model_sha256"],
                           "sha256": ign_file_sha(target)})

np.savez_compressed(LATEST_BUNDLE / "validation_family_probabilities.npz",
                    **{f"{family}__{sid}": p for family, values in LATEST_FAMILIES.items() for sid,p in values.items()})
shutil.copyfile(LATEST_DIR / "latest_validation_predictions.csv", LATEST_BUNDLE / "validation_predictions.csv")
shutil.copyfile(DATA_ROOT / "src/abc2027/evaluate.py", LATEST_BUNDLE / "evaluate.py")
(LATEST_BUNDLE / "inference.py").write_text(LATEST_INFERENCE_SOURCE, encoding="utf-8")
LATEST_PIPELINE = {"version": "context_state_bundle_v1", "candidate": "latest_blend_rescue_dual_moderate",
    "members": export_members, "decoder": LATEST_E35, "report": LATEST_REPORT,
    "event_fusion": {"candidate": "blend_rescue_dual_moderate", "policy": LATEST_POLICY,
                     "anchor": "75% old + 25% context, E35", "proposal": "context mean, D08"},
    "context_spec": CTX_FEATURE_SPEC, "context_scaler": CTX_SCALER, "context_names": CTX_NAMES,
    "train_rms": TRAIN_RMS.tolist(), "preprocess": {k:v for k,v in PREPROCESS.items() if k != "cache_dir"},
    "evaluator_sha256": ign_file_sha(DATA_ROOT / "src/abc2027/evaluate.py"),
    "implementation_sha256": LATEST_IMPLEMENTATION_SHA256, "optimizer_steps_event_fusion": 0,
    "development_only": True, "ignore_flagged": True, "historical_recipe_reference": .8320395738203957}
ign_json_save(LATEST_PIPELINE, LATEST_BUNDLE / "pipeline.json")
restore = '''from pathlib import Path
import importlib.util
from google.colab import drive
if not Path("/content/drive/MyDrive").is_dir(): drive.mount("/content/drive")
BUNDLE = Path(__BUNDLE__)
spec = importlib.util.spec_from_file_location("latest083", BUNDLE / "inference.py")
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
loaded = module.ctx_load_bundle(BUNDLE)
print("Loaded:", loaded["pipeline"]["candidate"], "| six checkpoints | no training")
# Khi test H5 chính thức tồn tại, bỏ comment; không cần GT và không tự gửi submission:
# module.latest_predict_folder(loaded, Path("/content/drive/MyDrive/ABC2027/data_abc/streams/test"), BUNDLE / "test_submission.csv")
'''.replace("__BUNDLE__", repr(str(LATEST_BUNDLE)))
ign_json_save({"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
               "cells":[{"cell_type":"markdown","id":"intro","metadata":{},"source":["# Restore latest 0.83 recipe\nNạp sáu checkpoint và inference hoàn chỉnh; không train.\n"]},
                        {"cell_type":"code","id":"restore","metadata":{},"execution_count":None,"outputs":[],"source":restore.splitlines(True)}]},
              LATEST_BUNDLE / "RESTORE_LATEST.ipynb")
ign_json_save({"sha256": {p.name: ign_file_sha(p) for p in sorted(LATEST_BUNDLE.iterdir())
                           if p.is_file() and p.name != "artifact_manifest.json"}}, LATEST_BUNDLE / "artifact_manifest.json")

# Independent loader verification (without another expensive H5 pass).
spec = importlib.util.spec_from_file_location("latest_export", LATEST_BUNDLE / "inference.py")
latest_export = importlib.util.module_from_spec(spec); spec.loader.exec_module(latest_export)
loaded = latest_export.ctx_load_bundle(LATEST_BUNDLE, device=str(DEVICE))
if len(loaded["networks"]) != 6 or sum(network.use_context for network, _ in loaded["networks"]) != 2:
    raise AssertionError("Exported six-member composition changed")
del loaded; torch.cuda.empty_cache()
report_md = f'''# Latest event-rescue training report

- Actual development mean event F1: **{actual:.8f}**.
- Historical same-recipe reference: **0.83203957**; delta: **{100*(actual-.8320395738203957):+.5f} pp**.
- Four old CNN–TCN + two context CNN–TCN were trained from random initialization/resumed only within this study.
- Final blend weights: old 4×0.1875, context 2×0.125. Anchor E35; independent context D08 proposals; dual-moderate gate.
- Validation was not used in loss, sampling or scaler, but was used for checkpoint selection and repeated development decisions.
- This is not independent test evidence. CUDA adaptive pooling may prevent exact bitwise/score reproduction.
- `development_results.csv`, member histories, proposal decisions, recipe, checkpoints, evaluator, inference and hashes are retained.
'''
(LATEST_DIR / "REPORT.md").write_text(report_md, encoding="utf-8")
ign_json_save({"status":"COMPLETE", "actual_development_mean_event_f1":actual,
               "historical_reference":.8320395738203957, "six_member_reload":"PASS",
               "raw_h5_test_inference_run":False, "submission_sent":False}, LATEST_DIR / "completion.json")
print("COMPLETE | bundle reload PASS | không gửi submission")
print("Report:", LATEST_DIR / "REPORT.md")
print("Restore:", LATEST_BUNDLE / "RESTORE_LATEST.ipynb")
