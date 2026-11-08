RETRAIN_ENSEMBLE = {
    sid: sum(.25 * RETRAIN_PROBABILITIES[m["run_id"]][sid].astype(np.float64) for m in RETRAIN_MEMBERS).astype(np.float32)
    for sid in sorted(VAL_DURATIONS)
}
export_dir = RETRAIN_DIR / "trained_pipeline"
export_dir.mkdir(parents=True, exist_ok=True)
predictions = [e for sid, p in sorted(RETRAIN_ENSEMBLE.items()) for e in decode_probabilities(p, sid, RATE_HZ, RETRAIN_FINAL_DECODER)]
ensemble_report = write_and_score_events(predictions, VAL_GT, VAL_DURATIONS, export_dir / "validation_predictions.csv")
np.savez_compressed(export_dir / "validation_probabilities.npz", **RETRAIN_ENSEMBLE)
comparison = pd.DataFrame([
    {"source": "historical_reference_only", "mean_event_f1": .8177083333333334,
     "f1@0.1": .875, "f1@0.3": .828125, "f1@0.5": .75, "tp@0.3": 53, "fp@0.3": 8, "fn@0.3": 14},
    metric_row("freshly_trained_fixed_ensemble", ensemble_report),
])
comparison.to_csv(RETRAIN_DIR / "historical_comparison.csv", index=False)
print("=== ENSEMBLE TRAIN MỚI — 4 MEMBER × 25%, DECODER CỐ ĐỊNH ===")
display(comparison.round(6))
delta = 100 * (ensemble_report["ranking_score"]["f1_mean"] - .8177083333333334)
print(f"Chênh lệch với mốc lịch sử: {delta:+.4f} điểm phần trăm F1. Không ép điểm/epoch bằng lần cũ.")

stream_rows, matched_rows = [], []
validated = official_evaluator.validate_predictions(export_dir / "validation_predictions.csv", VAL_DURATIONS)
for sid in sorted(VAL_DURATIONS):
    ground = [g for g in VAL_GT if g["stream_id"] == sid]
    pred = [p for p in validated if p["stream_id"] == sid]
    report = official_evaluator.evaluate(ground, pred, {sid: VAL_DURATIONS[sid]})
    stream_rows.append({"stream_id": sid, **metric_row(sid, report)})
    for theta in [.3, .5]:
        match = official_evaluator._match_stream(ground, pred, theta)
        used = {pair[1] for pair in match["pairs"]}
        for i, g in enumerate(match["scored"]):
            found = events.loc[events["stream_id"].eq(sid) & np.isclose(events["t_start"], g["t_start"], rtol=0, atol=1e-7)
                               & np.isclose(events["t_end"], g["t_end"], rtol=0, atol=1e-7)]
            if len(found) != 1:
                raise ValueError("Ambiguous GT metadata")
            matched_rows.append({"stream_id": sid, "tiou": theta, "t_start": g["t_start"], "t_end": g["t_end"],
                                 "fall_type": found.iloc[0].get("fall_type", "unknown"), "tp": int(i in used)})
pd.DataFrame(stream_rows).to_csv(RETRAIN_DIR / "validation_by_stream.csv", index=False)
matched = pd.DataFrame(matched_rows)
matched.to_csv(RETRAIN_DIR / "validation_gt_matches.csv", index=False)
if len(matched):
    recall = matched.groupby(["tiou", "fall_type"], as_index=False).agg(evaluable=("tp", "size"), tp=("tp", "sum"))
    recall["fn"] = recall["evaluable"] - recall["tp"]
    recall["recall"] = recall["tp"] / recall["evaluable"]
    recall.to_csv(RETRAIN_DIR / "validation_recall_by_type.csv", index=False)
    display(recall.round(4))

for member in RETRAIN_MEMBERS:
    source = RETRAIN_DIR / member["run_id"] / "best.pt"
    dest = export_dir / member["checkpoint"]
    pending = dest.with_suffix(".pending")
    shutil.copyfile(source, pending)
    if ign_file_sha(pending) != ign_file_sha(source):
        raise IOError("Checkpoint export copy mismatch")
    pending.replace(dest)
pipeline = {"kind": "ensemble35_retrained_v1", "candidate": "fixed_historical_recipe_retrained",
            "members": RETRAIN_MEMBERS, "decoder": RETRAIN_FINAL_DECODER, "report": ensemble_report,
            "preprocess": {k: v for k, v in PREPROCESS.items() if k != "cache_dir"}, "train_rms": TRAIN_RMS.tolist(),
            "implementation_sha256": RETRAIN_IMPLEMENTATION_SHA256, "study": str(RETRAIN_DIR),
            "historical_reference_only": .8177083333333334, "historical_checkpoint_loaded": False,
            "development_only": True, "ignore_flagged": True}
ign_json_save(pipeline, export_dir / "pipeline.json")
shutil.copyfile(DATA_ROOT / "src/abc2027/evaluate.py", export_dir / "evaluate.py")
(export_dir / "inference.py").write_text(RETRAIN_INFERENCE_SOURCE, encoding="utf-8")
restore_code = '''from pathlib import Path
import importlib.util
from google.colab import drive
if not Path("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")
BUNDLE_DIR = Path(__PATH__)
spec = importlib.util.spec_from_file_location("retrained_baseline", BUNDLE_DIR / "inference.py")
inference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference)
inference.load_retrained_pipeline(BUNDLE_DIR, project_dir=Path(__PROJECT__))
# When official test streams are available (no GT needed; no automatic submission):
# csv = inference.latest_predict_folder(Path(__TEST__), split_name="test")
'''.replace("__PATH__", repr(str(export_dir))).replace("__PROJECT__", repr(str(DATA_ROOT.parent))).replace("__TEST__", repr(str(DATA_ROOT / "streams/test")))
ign_json_save({"nbformat": 4, "nbformat_minor": 5,
              "metadata": {"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
              "cells": [{"cell_type": "markdown", "id": "intro", "metadata": {}, "source": [
                  "# Restore freshly trained ensemble\nNo training. Use only the trusted bundle exported by your training run.\n"]},
                  {"cell_type": "code", "id": "restore", "metadata": {}, "execution_count": None, "outputs": [],
                   "source": restore_code.splitlines(True)}]}, export_dir / "RESTORE_TRAINED_ENSEMBLE.ipynb")
ign_json_save({"sha256": {p.name: ign_file_sha(p) for p in sorted(export_dir.iterdir()) if p.is_file() and p.name != "artifact_manifest.json"}},
              export_dir / "artifact_manifest.json")
spec = importlib.util.spec_from_file_location("retrained_bundle", export_dir / "inference.py")
retrained_inference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retrained_inference)
retrained_inference.load_retrained_pipeline(export_dir, project_dir=DATA_ROOT.parent, device=str(DEVICE))
print("Drive:", export_dir)
print("Mất runtime: Run all cùng RETRAIN_TAG để resume; đổi RETRAIN_TAG để train mới hoàn toàn lần khác.")
print("Bộ cũ không bị thay đổi. Điểm mới là development, không phải test độc lập; chưa gửi submission.")
