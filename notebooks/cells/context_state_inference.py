def ctx_load_bundle(bundle_dir, device=None):
    """Load ONLY a trusted local/Drive bundle; no training, labels or scaler fitting."""
    bundle_dir = Path(bundle_dir).resolve()
    manifest = json.loads((bundle_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["sha256"].items():
        path = (bundle_dir / name).resolve()
        if not path.is_relative_to(bundle_dir) or not path.is_file() or ign_file_sha(path) != digest:
            raise IOError(f"Bundle checksum mismatch: {name}")
    pipeline = json.loads((bundle_dir / "pipeline.json").read_text(encoding="utf-8"))
    if pipeline["version"] != "context_state_bundle_v1" or pipeline["context_spec"] != CTX_FEATURE_SPEC:
        raise ValueError("Unsupported pipeline/features version")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rms = np.asarray(pipeline["train_rms"], np.float64)
    if rms.shape != (3, 2) or not np.isfinite(rms).all() or (rms <= 0).any():
        raise ValueError("Invalid saved train RMS")
    if pipeline["preprocess"]["rate_hz"] != 50 or pipeline["preprocess"]["ema_tau_s"] != 3:
        raise ValueError("Unsupported preprocessing")
    networks = []
    for member in pipeline["members"]:
        path = (bundle_dir / member["checkpoint"]).resolve()
        if not path.is_relative_to(bundle_dir) or ign_file_sha(path) != member["sha256"]:
            raise ValueError("Member checksum mismatch")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        np.testing.assert_allclose(checkpoint["train_rms"], rms, rtol=1e-12, atol=0)
        config = checkpoint["model_config"]
        if (config["input_frames"], config["core_frames"], config["context_frames_each_side"]) != (400, 200, 100):
            raise ValueError("Unsupported inference window")
        if config.get("use_context") and checkpoint["context_scaler"] != pipeline["context_scaler"]:
            raise ValueError("Context scaler mismatch")
        network = ContextFallNet(config).to(device)
        network.load_state_dict(checkpoint["model_state"], strict=True)
        network.eval()
        if state_fingerprint(network) != member["model_sha256"]:
            raise ValueError("Member weights mismatch")
        networks.append((network, float(member["weight"])))
    if not networks or min(w for _, w in networks) < 0 or not np.isclose(sum(w for _, w in networks), 1):
        raise ValueError("Invalid pipeline weights")
    return {"directory": bundle_dir, "pipeline": pipeline, "networks": networks, "device": device, "rms": rms}


@torch.inference_mode()
def ctx_predict_folder(bundle, stream_folder, output_csv, batch_size=8):
    """No GT/composition arguments. CSV identifiers follow the folder split name."""
    global EMA_ALPHA
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    stream_folder, output_csv = Path(stream_folder), Path(output_csv)
    if output_csv.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_csv}")
    paths = sorted(stream_folder.glob("stream_*.h5"))
    if not paths or stream_folder.name not in {"train", "val", "test"}:
        raise ValueError("Use published streams/train, streams/val or streams/test folder")
    pipeline, device, rms = bundle["pipeline"], bundle["device"], bundle["rms"]
    EMA_ALPHA = -np.expm1(-1.0 / (50 * pipeline["preprocess"]["ema_tau_s"]))
    spec = importlib.util.spec_from_file_location("context_bundle_evaluator", bundle["directory"] / "evaluate.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    predictions, durations, all_probabilities = [], {}, {}
    seen_ids = set()
    for path in paths:
        suffix = path.stem.removeprefix("stream_")
        if not suffix.isdigit():
            raise ValueError(f"Invalid stream name: {path.name}")
        sid = f"{stream_folder.name}_{int(suffix):02d}"
        if sid in seen_ids:
            raise ValueError("Duplicate stream identifiers")
        seen_ids.add(sid)
        with h5py.File(path, "r") as handle, tempfile.TemporaryDirectory(prefix="abc_context_infer_") as temporary:
            shape = handle["cir"].shape
            if len(shape) != 3 or shape[0] != 3 or shape[2] != 368 or shape[1] < 1:
                raise ValueError(f"Invalid CIR schema: {sid}")
            n = shape[1]
            if np.asarray(handle["radar_serials"]).reshape(-1).tolist() != [29171, 29444, 30722]:
                raise ValueError("Radar order mismatch")
            timestamps = np.asarray(handle["t"], np.float64).reshape(-1)
            if timestamps.shape != (n,) or not np.isfinite(timestamps).all() or not np.allclose(timestamps, np.arange(n) / 50, rtol=0, atol=1e-5):
                raise ValueError("Expected published 50 Hz relative timestamp grid")
            file = Path(temporary) / "features.npy"
            features = np.lib.format.open_memmap(file, mode="w+", dtype=np.float32, shape=(n, 3, 2, 368))
            bands, energies = np.empty((n, 3, 4), np.float64), np.empty((n, 3, 2, 4), np.float64)
            ema = previous = None
            for start in range(0, n, 4096):
                stop = min(n, start + 4096)
                raw = handle["cir"][:, start:stop]
                block, ema, previous = feature_chunk(raw, ema, previous)
                features[start:stop] = block
                bands[start:stop], energies[start:stop] = ctx_reduce(raw, block, rms)
            descriptors, names = ctx_descriptors(bands, energies, 50, pipeline["context_spec"]["horizons_s"])
            if names != pipeline["context_names"]:
                raise ValueError("Context feature order mismatch")
            descriptors = ctx_standardize(descriptors, pipeline["context_scaler"])
            del bands, energies
            probabilities = np.full(n, np.nan, np.float32)
            coverage = np.zeros(n, np.uint8)
            starts = list(range(0, n, 200))
            for offset in range(0, len(starts), batch_size):
                selected = starts[offset:offset + batch_size]
                xs, cs = [], []
                for start in selected:
                    input_start = start - 100
                    left, right = max(0, input_start), min(n, input_start + 400)
                    x = np.zeros((400, 3, 2, 368), np.float32)
                    c = np.zeros((400, descriptors.shape[1]), np.float32)
                    x[left - input_start:right - input_start] = np.arcsinh(features[left:right] / rms.astype(np.float32)[None, :, :, None])
                    c[left - input_start:right - input_start] = descriptors[left:right]
                    xs.append(x.transpose(1, 2, 0, 3))
                    cs.append(c.T)
                x = torch.from_numpy(np.stack(xs)).to(device)
                c = torch.from_numpy(np.stack(cs)).to(device)
                # Match training/report arithmetic: sigmoid float32, weighted sum float64 on CPU.
                total = np.zeros((len(selected), 200), np.float64)
                for network, weight in bundle["networks"]:
                    total += weight * network(x, c)[:, 100:300].float().sigmoid().cpu().numpy().astype(np.float64)
                for i, start in enumerate(selected):
                    length = min(200, n - start)
                    probabilities[start:start + length] = total[i, :length].astype(np.float32)
                    coverage[start:start + length] += 1
                del x, c
            features.flush()
            features._mmap.close()
        if not (coverage == 1).all() or not np.isfinite(probabilities).all():
            raise ValueError("Incomplete inference coverage")
        durations[sid] = n / 50
        all_probabilities[sid] = probabilities
        predictions.extend(decode_probabilities(probabilities, sid, 50, pipeline["decoder"]))
        print(f"{sid}: {n:,} frames | {sum(p['stream_id'] == sid for p in predictions)} events")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pending = output_csv.with_suffix(".pending.csv")
    pd.DataFrame(predictions, columns=["stream_id", "t_start", "t_end", "score"]).to_csv(pending, index=False, float_format="%.10f")
    evaluator.validate_predictions(pending, durations)
    pending.replace(output_csv)
    np.savez_compressed(output_csv.with_suffix(".probabilities.npz"), **all_probabilities)
    print("CSV hợp lệ (chưa gửi BTC):", output_csv)
    return all_probabilities


if "CTX_SELECTED_DIR" in globals():
    # Export an independent inference module; restore does NOT need the training cells/data labels.
    (CTX_SELECTED_DIR / "context_inference.py").write_text(CTX_INFERENCE_LIBRARY, encoding="utf-8")
    restore_source = '''from pathlib import Path
import importlib.util
import torch
from google.colab import drive
if not Path("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")
BUNDLE_DIR = Path(__BUNDLE_PATH__)
spec = importlib.util.spec_from_file_location("context_inference", BUNDLE_DIR / "context_inference.py")
inference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference)
bundle = inference.ctx_load_bundle(BUNDLE_DIR)
print("Loaded", bundle["pipeline"]["candidate"], "| no training")
# Uncomment only when the official test streams exist:
# inference.ctx_predict_folder(bundle, Path("/content/drive/MyDrive/ABC2027/data_abc/streams/test"),
#                              BUNDLE_DIR / "test_submission.csv")
'''.replace("__BUNDLE_PATH__", repr(str(CTX_SELECTED_DIR)))
    restore_nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
        "cells": [{"cell_type": "markdown", "id": "restore-intro", "metadata": {}, "source": [
            "# Restore selected context study pipeline\nChỉ nạp mô hình và inference, không train. Bundle từ study tin cậy trên Drive; không chạy module tải từ nguồn lạ.\n"]},
            {"cell_type": "code", "id": "restore-code", "metadata": {}, "outputs": [], "execution_count": None, "source": restore_source.splitlines(True)}]}
    ign_json_save(restore_nb, CTX_SELECTED_DIR / "restore_inference.ipynb")
    ign_json_save({"sha256": {p.name: ign_file_sha(p) for p in sorted(CTX_SELECTED_DIR.iterdir())
                              if p.is_file() and p.name != "artifact_manifest.json"}}, CTX_SELECTED_DIR / "artifact_manifest.json")
    # Exercise the standalone exported module on validation, not the training globals.
    exported_spec = importlib.util.spec_from_file_location("ctx_exported", CTX_SELECTED_DIR / "context_inference.py")
    exported = importlib.util.module_from_spec(exported_spec)
    exported_spec.loader.exec_module(exported)
    loaded = exported.ctx_load_bundle(CTX_SELECTED_DIR, DEVICE)
    verification_csv = RUN_DIR / ("bundle_validation_" + datetime.now(timezone.utc).strftime("%H%M%S_%f") + ".csv")
    verified_probabilities = exported.ctx_predict_folder(loaded, DATA_ROOT / "streams/val", verification_csv)
    with np.load(CTX_SELECTED_DIR / "validation_probabilities.npz", allow_pickle=False) as saved:
        for sid, p in verified_probabilities.items():
            np.testing.assert_allclose(p, saved[sid], rtol=1e-5, atol=2e-6)
    verified_predictions = official_evaluator.validate_predictions(verification_csv, VAL_DURATIONS)
    stored_predictions = official_evaluator.validate_predictions(CTX_SELECTED_DIR / "validation_predictions.csv", VAL_DURATIONS)
    if len(verified_predictions) != len(stored_predictions) or any(
        any(a[k] != b[k] for k in ["stream_id", "t_start", "t_end"])
        for a, b in zip(verified_predictions, stored_predictions)
    ):
        raise AssertionError("Standalone export changed event boundaries")
    verified_report = official_evaluator.evaluate(VAL_GT, verified_predictions, VAL_DURATIONS)
    if official_order(verified_report) != official_order(CTX_PIPELINE["report"]):
        raise AssertionError("Standalone inference changed official ranking; inspect before using bundle")
    ign_json_save({"status": "PASS", "report": verified_report, "csv": str(verification_csv),
                   "standalone_raw_h5_inference": True}, CTX_SELECTED_DIR / "export_verification.json")
    ign_json_save({"sha256": {p.name: ign_file_sha(p) for p in sorted(CTX_SELECTED_DIR.iterdir())
                              if p.is_file() and p.name != "artifact_manifest.json"}}, CTX_SELECTED_DIR / "artifact_manifest.json")
    del loaded
    torch.cuda.empty_cache()
    print("Bundle checksum + model reload PASS. Lần sau mở restore_inference.ipynb trên Drive, không cần train lại.")
    print("Chưa inference test/chưa gửi submission. Mốc development không phải điểm test độc lập.")
