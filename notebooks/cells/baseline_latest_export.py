if not globals().get("LATEST_VERIFIED", False):
    raise RuntimeError("Verify full validation before exporting.")
export_dir = LATEST_DIR / "selected_pipeline"
export_dir.mkdir(parents=True, exist_ok=True)
for member in PIPELINE["members"]:
    source = latest_child(SELECTED_DIR, member["checkpoint"])
    destination = latest_child(export_dir, member["checkpoint"])
    pending = destination.with_suffix(".pending")
    shutil.copyfile(source, pending)
    if latest_sha(pending) != LATEST_SOURCE_HASHES[str(source)]:
        raise IOError("Checkpoint export checksum mismatch.")
    pending.replace(destination)
latest_json(PIPELINE, export_dir / "pipeline.json")
for name in ["validation_probabilities.npz", "validation_predictions.csv"]:
    shutil.copyfile(LATEST_DIR / name, export_dir / name)
recipe_dir = LATEST_DIR / "historical_training_recipe"
recipe_dir.mkdir(exist_ok=True)
recipe_missing = []
recipe_sources = [(SELECTED_DIR.parent / "study.json", "study.json")]
recipe_sources += [(SELECTED_DIR.parent / m["run_id"] / "manifest.json", m["run_id"] + "_manifest.json") for m in PIPELINE["members"]]
for source, name in recipe_sources:
    if source.is_file():
        shutil.copyfile(source, recipe_dir / name)
    else:
        recipe_missing.append(str(source))
nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "cells": [{"cell_type": "markdown", "metadata": {}, "id": "restore-help", "source": ["# Baseline latest — restore/inference\nSet SELECTED_DIR to this run's selected_pipeline folder, then Run all. No training.\n"]}]}
for i, source in enumerate(LATEST_NOTEBOOK_SOURCES, 1):
    if i == 1:
        source = source.replace('SELECTED_DIR = Path("/content/drive/MyDrive/ABC2027/training_studies/cnn_tcn_scratch_sweep_v1_7bb23c170d05b8e2/selected_pipeline")', f'SELECTED_DIR = Path({str(export_dir)!r})')
        source = f'LATEST_NOTEBOOK_SOURCES = {LATEST_NOTEBOOK_SOURCES!r}\n' + source
    nb["cells"].append({"cell_type": "code", "id": f"restore-{i}", "metadata": {}, "source": source.splitlines(True), "outputs": [], "execution_count": None})
latest_json(nb, LATEST_DIR / "RESTORE_BASELINE_LATEST.ipynb")
(LATEST_DIR / "README.md").write_text(
    "# Baseline latest: ensemble_35\n\nFrozen four-member ensemble; validation F1 0.81770833 reproduced from CIR.\n"
    "Development score, not independent test. No ignored-supervision experiment included.\n"
    "No optimizer or training occurs in the restore notebook. Original artifacts remain unchanged.\n"
    "Inference needs the published stream schema, train-fitted RMS, and the fixed preprocessing/decoder.\n"
    "Source training manifests are provenance only, not a scratch-training notebook.\n", encoding="utf-8")
manifest = {"candidate": "ensemble_35", "verified_from_raw_validation": True, "report": FRESH_REPORT,
            "source_directory": str(SELECTED_DIR), "training_recipe_missing": recipe_missing,
            "files": {str(p.relative_to(LATEST_DIR)): {"bytes": p.stat().st_size, "sha256": latest_sha(p)}
                      for p in sorted(LATEST_DIR.rglob("*")) if p.is_file() and p.name != "artifact_manifest.json"}}
latest_json(manifest, LATEST_DIR / "artifact_manifest.json")


def latest_predict_folder(folder, split_name="test"):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", split_name):
        raise ValueError("Invalid split name.")
    paths = sorted(Path(folder).glob("stream_*.h5"))
    if not paths:
        raise FileNotFoundError("No stream_*.h5 files.")
    output = LATEST_DIR / ("inference_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    output.mkdir(exist_ok=False)
    predictions, durations, hashes = [], {}, {}
    for i, path in enumerate(paths, 1):
        sid = f"{split_name}_{int(path.stem.split('_')[-1]):02d}"
        if sid in durations:
            raise ValueError("Duplicate stream ID.")
        probability, _, raw_hash = latest_predict_h5(path)
        durations[sid] = len(probability) / RATE_HZ
        hashes[sid] = raw_hash
        np.save(output / f"{sid}_probability.npy", probability, allow_pickle=False)
        predictions.extend(decode_probabilities(probability, sid, RATE_HZ, DECODER))
        print(f"[{i}/{len(paths)}] {sid}", flush=True)
    destination = output / "predictions.csv"
    pd.DataFrame(predictions, columns=PRED_COLUMNS).to_csv(destination, index=False)
    official_evaluator.validate_predictions(destination, durations)
    latest_json({"stream_durations": durations, "raw_sha256": hashes, "decoder": DECODER,
                 "members": PIPELINE["members"], "preprocess": PREPROCESS, "score_evaluated": False,
                 "implementation_sha256": LATEST_IMPLEMENTATION_SHA256}, output / "inference_manifest.json")
    print("CSV ready; no labels used, no score computed, not submitted:", destination)
    return destination


print("Baseline latest lưu tại:", LATEST_DIR)
print("Mean event F1 development: 0.81771 | test inference chưa chạy | không train lại")
if recipe_missing:
    print("Thiếu một số manifest train nguồn; checkpoint/inference vẫn đã được kiểm tra:", recipe_missing)
