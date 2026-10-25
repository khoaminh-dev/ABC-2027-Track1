from pathlib import Path
from datetime import datetime, timezone
from contextlib import redirect_stdout
from itertools import permutations
import copy
import hashlib
import io
import json
import math
import random
import time

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from IPython.display import display

perm15_required = [
    "RESTORE_VERIFIED", "RESTORED_BASELINE_DIR", "RESTORED_D08", "MODEL_CONFIG",
    "PREPROCESS", "TRAIN_RMS", "cache_index", "gt_records", "DATA_ROOT", "RUN_DIR",
    "DEVICE", "RATE_HZ", "INPUT_FRAMES", "CORE_FRAMES", "CONTEXT", "model",
    "FallTemporalNet", "StreamWindowDataset", "masked_core_bce", "predict_full_streams",
    "decode_probabilities", "write_and_score_events", "metric_row", "state_fingerprint",
    "official_evaluator", "VAL_GT", "VAL_DURATIONS",
]
perm15_missing = [name for name in perm15_required if name not in globals()]
if perm15_missing:
    raise RuntimeError(f"Cần Cell 1–3 và Cell 13 khôi phục PASS: {perm15_missing}")
if DEVICE.type != "cuda":
    raise RuntimeError("Bật GPU trước khi training.")
if RESTORE_VERIFIED.get("status") != "passed" or state_fingerprint(model) != RESTORE_VERIFIED["model_sha256"]:
    raise ValueError("Baseline hiện tại không còn khớp Cell 13.")
if (INPUT_FRAMES, CORE_FRAMES, CONTEXT, float(RATE_HZ)) != (400, 200, 100, 50.0):
    raise ValueError("Cấu hình input/core/context/rate khác baseline.")
for perm15_column in ["feature_path", "target_path"]:
    if not cache_index[perm15_column].map(lambda path: Path(path).is_file()).all():
        raise FileNotFoundError("Cache đã mất; cần dựng lại trước khi training.")

PERM15_BASELINE_DIR = Path(RESTORED_BASELINE_DIR)
PERM15_BASELINE_MANIFEST = json.loads((PERM15_BASELINE_DIR / "manifest.json").read_text(encoding="utf-8"))
PERM15_BASELINE_SUMMARY = json.loads((PERM15_BASELINE_DIR / "summary.json").read_text(encoding="utf-8"))
PERM15_FIT_CONFIG = copy.deepcopy(PERM15_BASELINE_MANIFEST["fit_config"])
PERM15_SELECTION_DECODERS = copy.deepcopy(PERM15_BASELINE_MANIFEST["decoders"])
PERM15_D08 = copy.deepcopy(RESTORED_D08)
PERM15_ORDERS = list(permutations(range(3)))
PERM15_AUGMENTATION = {
    "name": "uniform_radar_axis_permutation_v1",
    "orders": [list(order) for order in PERM15_ORDERS],
    "seed_namespace": 1501, "when": "train_only_after_per_radar_normalization_and_asinh",
    "consistency": "same order for whole input window; EMA/delta channels move together",
    "identity_probability": 1 / 6, "label_time_range_unchanged": True,
    "extra_samples": 0, "radar_dropout": False,
}
if PERM15_BASELINE_SUMMARY["best_epoch"] != 12:
    raise ValueError("Baseline tham chiếu không phải epoch 12.")
if tuple(PERM15_D08[k] for k in ["high_threshold", "low_threshold", "merge_gap_s", "min_duration_s"]) != (0.35, 0.2, 0.2, 0.6):
    raise ValueError("Cần D08 cố định từ thí nghiệm trước.")


class Permutation15Dataset(StreamWindowDataset):
    def __getitem__(self, index):
        sample = super().__getitem__(index)
        if self.split != "train":
            return sample
        rng = np.random.default_rng(np.random.SeedSequence(
            [self.seed, self.epoch, int(index), PERM15_AUGMENTATION["seed_namespace"]]
        ))
        order = torch.tensor(PERM15_ORDERS[int(rng.integers(len(PERM15_ORDERS)))], dtype=torch.long)
        return {**sample, "x": sample["x"].index_select(0, order), "radar_permutation": order}


def perm15_file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def perm15_signature():
    base_signature, metadata = perm15_base_signature()
    if base_signature != PERM15_BASELINE_MANIFEST["signature"] or base_signature != RESTORE_VERIFIED["signature"]:
        raise ValueError("Dữ liệu/preprocessing/model config khác baseline.")
    metadata["augmentation"] = copy.deepcopy(PERM15_AUGMENTATION)
    encoded = json.dumps(metadata, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), metadata


def perm15_order(report):
    score = report["ranking_score"]
    start = score["start_error_median_abs"]
    alarms = score["false_alarms_per_hour"]
    return (float(score["f1_mean"]), -float(start if start is not None else math.inf),
            -float(alarms if alarms is not None else math.inf))

def perm15_learning_rate(epoch, config):
    if epoch <= config["warmup_epochs"]:
        return config["learning_rate"] * epoch / max(1, config["warmup_epochs"])
    progress = (epoch - config["warmup_epochs"] - 1) / max(1, config["epochs"] - config["warmup_epochs"] - 1)
    return config["minimum_learning_rate"] + 0.5 * (config["learning_rate"] - config["minimum_learning_rate"]) * (1 + math.cos(math.pi * progress))

def perm15_atomic_save(payload, path):
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    torch.save(payload, pending)
    pending.replace(path)

def perm15_capture_rng():
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if DEVICE.type == "cuda" else None,
    }

def perm15_restore_rng(state):
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    if DEVICE.type == "cuda" and state["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])

def perm15_cpu_state(network):
    return {name: value.detach().cpu().clone() for name, value in network.state_dict().items()}

def perm15_base_signature():
    preprocessing = {name: value for name, value in PREPROCESS.items() if name != "cache_dir"}
    metadata = {
        "model": MODEL_CONFIG, "preprocess": preprocessing,
        "train_rms": np.asarray(TRAIN_RMS).tolist(),
        "streams": cache_index[["stream_id", "split", "frames"]].sort_values("stream_id").to_dict("records"),
        "source_sha256": {name: hashlib.sha256((DATA_ROOT / name).read_bytes()).hexdigest()
                          for name in ["streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]},
    }
    encoded = json.dumps(metadata, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), metadata

def perm15_fit(config, decoders, destination, resume_from=None):
    destination = Path(destination)
    signature, metadata = perm15_signature()
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
    network = FallTemporalNet(MODEL_CONFIG).to(DEVICE)
    optimizer = torch.optim.AdamW(network.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    train_data = Permutation15Dataset(cache_index, gt_records, "train", TRAIN_RMS,
                                    samples_per_epoch=config["samples_per_epoch"], seed=config["seed"])
    val_data = StreamWindowDataset(cache_index, gt_records, "val", TRAIN_RMS, seed=config["seed"])
    train_batches = torch.utils.data.DataLoader(train_data, batch_size=config["batch_size"], shuffle=False,
                                               num_workers=config["num_workers"], pin_memory=DEVICE.type == "cuda")
    val_batches = torch.utils.data.DataLoader(val_data, batch_size=config["batch_size"], shuffle=False,
                                             num_workers=config["num_workers"], pin_memory=DEVICE.type == "cuda")
    history, decoder_history, best = [], [], None
    completed_epoch, optimizer_steps, bad_epochs = 0, 0, 0
    patience_reference = -math.inf
    stop_reason = "maximum_epochs"
    initial_hash = state_fingerprint(network)
    if initial_hash != PERM15_BASELINE_SUMMARY["initial_model_sha256"]:
        raise AssertionError("Khởi tạo khác baseline; không bắt đầu training.")

    def save_last(epoch):
        perm15_atomic_save({
            "kind": "abc2027_radar_permutation_resume_v1", "completed_epoch": epoch,
            "model_state": perm15_cpu_state(network), "optimizer_state": optimizer.state_dict(),
            "optimizer_steps": optimizer_steps, "rng": perm15_capture_rng(),
            "fit_config": config, "decoders": decoders, "signature": signature,
            "metadata": metadata, "history": history, "decoder_history": decoder_history,
            "best": best, "bad_epochs": bad_epochs, "patience_reference": patience_reference,
            "initial_model_sha256": initial_hash, "stop_reason": stop_reason,
        }, destination / "last.pt")

    try:
        if resume_from is not None:
            checkpoint = torch.load(Path(resume_from), map_location="cpu", weights_only=True)
            if checkpoint.get("kind") != "abc2027_radar_permutation_resume_v1":
                raise ValueError("Checkpoint không phải last.pt của thí nghiệm radar permutation.")
            if checkpoint["signature"] != signature or checkpoint["fit_config"] != config or checkpoint["decoders"] != decoders:
                raise ValueError("Config, dữ liệu hoặc preprocessing khác checkpoint; tạo run mới để so sánh.")
            network.load_state_dict(checkpoint["model_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            completed_epoch, optimizer_steps = checkpoint["completed_epoch"], checkpoint["optimizer_steps"]
            history, decoder_history, best = checkpoint["history"], checkpoint["decoder_history"], checkpoint["best"]
            bad_epochs, patience_reference = checkpoint["bad_epochs"], checkpoint["patience_reference"]
            initial_hash, stop_reason = checkpoint["initial_model_sha256"], checkpoint["stop_reason"]
            perm15_restore_rng(checkpoint["rng"])
            del checkpoint
            print(f"Resume: epoch {completed_epoch}, optimizer steps {optimizer_steps}", flush=True)
        else:
            manifest = {"fit_config": config, "decoders": decoders, "signature": signature, "metadata": metadata,
                        "initial_model_sha256": initial_hash, "parameters": sum(p.numel() for p in network.parameters()),
                        "torch": str(torch.__version__), "device": str(DEVICE),
                        "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None,
                        "ignore_flagged": True, "sampler": "50% event-centered, 50% uniform; new windows each epoch",
                        "bitwise_reproducibility_guaranteed": False, "selection_data": "official_validation",
                        "t_alarm": "not_provided; report latency is start offset, not measured online alarm time"}
            (destination / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            save_last(0)
        print(f"Train: {len(train_data):,} windows / {len(train_batches)} batches mỗi epoch | val: {len(val_batches)} batches | tối đa {config['epochs']} epochs", flush=True)
        if stop_reason == "early_stopping":
            epochs = []
        else:
            epochs = range(completed_epoch + 1, config["epochs"] + 1)
        for epoch in epochs:
            started = time.perf_counter()
            train_data.set_epoch(epoch - 1)
            network.train()
            learning_rate = perm15_learning_rate(epoch, config)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            loss_sum, valid_count, positives, negatives, masked = 0.0, 0, 0, 0, 0
            permutation_counts = {"".join(map(str, order)): 0 for order in PERM15_ORDERS}
            sampled_streams = set()
            event_windows = uniform_windows = 0
            for batch_index, batch in enumerate(train_batches, start=1):
                if not all(sid.startswith("train_") for sid in batch["stream_id"]):
                    raise AssertionError("Train batch chứa stream ngoài train.")
                x, y = batch["x"].to(DEVICE, non_blocking=True), batch["y"].to(DEVICE, non_blocking=True)
                valid_frames = int((y >= 0).sum().item())
                if valid_frames == 0:
                    raise ValueError("Train batch không có frame được tính loss.")
                optimizer.zero_grad(set_to_none=True)
                loss = masked_core_bce(network(x), y)
                if not torch.isfinite(loss):
                    raise ValueError(f"Loss không hữu hạn: epoch {epoch}, batch {batch_index}.")
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(network.parameters(), config["gradient_clip_norm"], error_if_nonfinite=True)
                optimizer.step()
                optimizer_steps += 1
                loss_sum += float(loss.item()) * valid_frames
                valid_count += valid_frames
                positives += int((y == 1).sum().item())
                negatives += int((y == 0).sum().item())
                masked += int((y == -1).sum().item())
                for order in batch["radar_permutation"].tolist():
                    permutation_counts["".join(map(str, order))] += 1
                sampled_streams.update(batch["stream_id"])
                event_windows += batch["sampling"].count("event")
                uniform_windows += batch["sampling"].count("uniform")
                if batch_index % config["progress_every_batches"] == 0 or batch_index == len(train_batches):
                    print(f"Epoch {epoch:02d}/{config['epochs']} | train {batch_index}/{len(train_batches)} | loss={loss_sum / valid_count:.4f}", flush=True)
                del x, y, loss, gradient_norm
            if sum(permutation_counts.values()) != len(train_data):
                raise AssertionError("Số cửa sổ permutation không khớp training budget.")
            train_seconds = time.perf_counter() - started
            print(f"Epoch {epoch:02d} | validation toàn bộ stream...", flush=True)
            with redirect_stdout(io.StringIO()):
                probabilities, val_seconds = predict_full_streams(network, val_batches, cache_index, DEVICE)
            epoch_rows, candidates = [], []
            for decoder_index, decoder in enumerate(decoders):
                predictions = [event for sid in sorted(probabilities)
                               for event in decode_probabilities(probabilities[sid], sid, float(RATE_HZ), decoder)]
                candidate_path = destination / f"epoch_{epoch:02d}_decoder_{decoder_index}_val.csv"
                report = write_and_score_events(predictions, VAL_GT, VAL_DURATIONS, candidate_path)
                epoch_rows.append({"epoch": epoch, "decoder_index": decoder_index,
                                   "high_threshold": decoder["high_threshold"], "low_threshold": decoder["low_threshold"],
                                   **metric_row("validation", report)})
                candidates.append((report, predictions))
            decoder_index = max(range(len(candidates)), key=lambda i: perm15_order(candidates[i][0]))
            report, predictions = candidates[decoder_index]
            decoder_history.extend(epoch_rows)
            selected_score = report["ranking_score"]["f1_mean"]
            improved = best is None or perm15_order(report) > perm15_order(best["report"])
            if selected_score > patience_reference + config["early_stop_min_delta"]:
                patience_reference, bad_epochs = selected_score, 0
            else:
                bad_epochs += 1
            record = {
                "epoch": epoch, "train_loss": loss_sum / valid_count, "learning_rate": learning_rate,
                "positive_pct_of_valid_sampled": 100 * positives / valid_count,
                "positive_frames_sampled": positives, "negative_frames_sampled": negatives, "masked_frames_sampled": masked,
                "train_streams_seen": len(sampled_streams), "event_windows": event_windows, "uniform_windows": uniform_windows,
                "permutation_counts": permutation_counts,
                "decoder_index": decoder_index, "high_threshold": decoders[decoder_index]["high_threshold"],
                "low_threshold": decoders[decoder_index]["low_threshold"],
                "fixed_decoder_mean_f1": epoch_rows[1]["mean_event_f1"],
                "train_seconds": train_seconds, "val_seconds": val_seconds,
                "epoch_seconds_before_checkpoint": time.perf_counter() - started,
                "optimizer_steps": optimizer_steps, "new_best": improved,
                **metric_row("validation_selected_decoder", report),
            }
            history.append(record)
            if improved:
                best = {
                    "kind": "abc2027_radar_permutation_best_v1", "epoch": epoch,
                    "model_state": perm15_cpu_state(network), "model_config": copy.deepcopy(MODEL_CONFIG),
                    "preprocess": metadata["preprocess"], "train_rms": np.asarray(TRAIN_RMS).tolist(),
                    "decoder": copy.deepcopy(decoders[decoder_index]), "decoder_index": decoder_index,
                    "report": copy.deepcopy(report), "predictions": predictions,
                    "probabilities": {sid: torch.from_numpy(value.copy()) for sid, value in probabilities.items()},
                    "signature": signature, "model_sha256": state_fingerprint(network),
                    "selection_scope": "official_validation_development_score",
                }
                perm15_atomic_save(best, destination / "best.pt")
            completed_epoch = epoch
            if epoch >= config["minimum_epochs"] and bad_epochs >= config["early_stop_patience"]:
                stop_reason = "early_stopping"
            save_last(completed_epoch)
            pd.DataFrame(history).to_csv(destination / "history.csv", index=False)
            pd.DataFrame(decoder_history).to_csv(destination / "decoder_history.csv", index=False)
            print(f"Epoch {epoch:02d} | mean F1={selected_score:.4f} | F1@0.5={report['by_theta']['0.5']['f1']:.4f} | FA/h={report['primary']['false_alarms_per_hour']:.2f} | best={best['report']['ranking_score']['f1_mean']:.4f} (epoch {best['epoch']}) | {record['epoch_seconds_before_checkpoint']:.1f} s" + (" *" if improved else ""), flush=True)
            if stop_reason == "early_stopping":
                break
        if best is None:
            raise RuntimeError("Chưa có epoch hoàn chỉnh; chạy lại từ last.pt.")
        network.load_state_dict(best["model_state"])
        network.eval()
        perm15_atomic_save(best, destination / "best.pt")
        best_report = write_and_score_events(best["predictions"], VAL_GT, VAL_DURATIONS, destination / "best_val_predictions.csv")
        np.savez_compressed(destination / "best_val_probabilities.npz", **{sid: value.numpy() for sid, value in best["probabilities"].items()})
        (destination / "best_val_report.json").write_text(json.dumps(best_report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        pd.DataFrame(history).to_csv(destination / "history.csv", index=False)
        pd.DataFrame(decoder_history).to_csv(destination / "decoder_history.csv", index=False)
        summary = {"best_epoch": best["epoch"], "completed_epoch": completed_epoch, "stop_reason": stop_reason,
                   "optimizer_steps": optimizer_steps, "decoder": best["decoder"], "report": best_report,
                   "best_model_sha256": state_fingerprint(network), "initial_model_sha256": initial_hash,
                   "run_directory": str(destination), "resume_checkpoint": str(destination / "last.pt")}
        (destination / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        return network, pd.DataFrame(history), summary
    finally:
        for dataset in [train_data, val_data]:
            for mapping in list(dataset.features.values()) + list(dataset.targets.values()):
                mapping._mmap.close()

def perm15_event_table(evaluator, ground, predictions, probabilities, theta, decoder, rate):
    rows = []
    for sid in sorted(probabilities):
        gs = [g for g in ground if g["stream_id"] == sid]
        ps = [p for p in predictions if p["stream_id"] == sid]
        matching = evaluator._match_stream(gs, ps, theta)
        matched = {gi: (pi, tiou) for pi, gi, tiou in matching["pairs"]}
        for gi, g in enumerate(matching["scored"]):
            overlaps = [evaluator.temporal_iou(g["t_start"], g["t_end"], p["t_start"], p["t_end"]) for p in ps]
            best_iou = max(overlaps, default=0.0)
            if gi in matched:
                status, reason = "TP", "Khớp prediction"
            elif best_iou >= theta:
                status, reason = "FN", "Cạnh tranh prediction trong one-to-one matching"
            elif best_iou > 0:
                status, reason = "FN", "Có prediction nhưng tIoU thấp"
            else:
                status, reason = "FN", "Không có prediction chồng GT"
            start = max(0, int(np.ceil(g["t_start"] * rate - 1e-8)))
            end = min(len(probabilities[sid]), int(np.ceil(g["t_end"] * rate - 1e-8)))
            values = probabilities[sid][start:end]
            if not len(values):
                raise ValueError(f"GT không có frame: {g['gt_id']}")
            pair = matched.get(gi)
            rows.append({
                "split": g["split"], "stream_id": sid, "gt_id": g["gt_id"],
                "event_id": g["event_id"], "fall_type": g["fall_type"], "dataset": g["dataset"],
                "t_start": g["t_start"], "t_end": g["t_end"], "tiou_threshold": theta,
                "status": status, "reason": reason, "best_tiou": best_iou,
                "matched_tiou": pair[1] if pair else np.nan,
                "pred_start": ps[pair[0]]["t_start"] if pair else np.nan,
                "pred_end": ps[pair[0]]["t_end"] if pair else np.nan,
                "p_max": float(values.max()), "p_mean": float(values.mean()),
                "fraction_ge_high": float((values >= decoder["high_threshold"]).mean()),
                "fraction_ge_low": float((values >= decoder["low_threshold"]).mean()),
            })
    return pd.DataFrame(rows)


perm15_base_signature0, _ = perm15_base_signature()
if perm15_base_signature0 != PERM15_BASELINE_MANIFEST["signature"]:
    raise ValueError("Signature đầu vào khác run baseline.")
perm15_signature()
perm15_original_hash = state_fingerprint(model)
perm15_original_config = copy.deepcopy(MODEL_CONFIG)
perm15_artifact_files = ["manifest.json", "summary.json", "best.pt", "best_val_probabilities.npz", "best_val_report.json"]
perm15_baseline_hashes = {name: perm15_file_hash(PERM15_BASELINE_DIR / name) for name in perm15_artifact_files}
perm15_rng_before = perm15_capture_rng()
perm15_smoke_base = None
perm15_smoke_aug = None
try:
    random.seed(PERM15_FIT_CONFIG["seed"])
    np.random.seed(PERM15_FIT_CONFIG["seed"])
    torch.manual_seed(PERM15_FIT_CONFIG["seed"])
    torch.cuda.manual_seed_all(PERM15_FIT_CONFIG["seed"])
    perm15_probe = FallTemporalNet(MODEL_CONFIG)
    if state_fingerprint(perm15_probe) != PERM15_BASELINE_SUMMARY["initial_model_sha256"]:
        raise AssertionError("Khởi tạo không giống baseline.")
    del perm15_probe
    perm15_smoke_base = StreamWindowDataset(cache_index, gt_records, "train", TRAIN_RMS,
                                           samples_per_epoch=PERM15_FIT_CONFIG["samples_per_epoch"],
                                           seed=PERM15_FIT_CONFIG["seed"])
    perm15_smoke_aug = Permutation15Dataset(cache_index, gt_records, "train", TRAIN_RMS,
                                           samples_per_epoch=PERM15_FIT_CONFIG["samples_per_epoch"],
                                           seed=PERM15_FIT_CONFIG["seed"])
    for epoch in [0, 1]:
        perm15_smoke_base.set_epoch(epoch)
        perm15_smoke_aug.set_epoch(epoch)
        for sample_index in range(8):
            original = perm15_smoke_base[sample_index]
            augmented = perm15_smoke_aug[sample_index]
            order = augmented["radar_permutation"]
            if sorted(order.tolist()) != [0, 1, 2]:
                raise AssertionError("Radar permutation không hợp lệ.")
            torch.testing.assert_close(augmented["x"], original["x"].index_select(0, order), rtol=0, atol=0)
            torch.testing.assert_close(augmented["y"], original["y"], rtol=0, atol=0)
            for key in ["stream_id", "core_start", "core_length", "sampling"]:
                if augmented[key] != original[key]:
                    raise AssertionError("Augmentation đã thay đổi cửa sổ/nhãn.")
    del original, augmented, order
finally:
    for dataset in [perm15_smoke_base, perm15_smoke_aug]:
        if dataset is not None:
            for mapping in list(dataset.features.values()) + list(dataset.targets.values()):
                mapping._mmap.close()
    perm15_restore_rng(perm15_rng_before)

perm15_resume = globals().get("PERM15_RESUME_FROM", None)
if perm15_resume is None:
    PERM15_DIR = Path(RUN_DIR) / ("radar_permutation15_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    PERM15_DIR.mkdir(parents=True, exist_ok=False)
else:
    perm15_resume = Path(perm15_resume)
    PERM15_DIR = perm15_resume.parent
    if not perm15_resume.is_file() or perm15_resume.name != "last.pt" or not PERM15_DIR.name.startswith("radar_permutation15_"):
        raise ValueError("Resume phải là last.pt của radar_permutation15, không phải baseline/context.")
if perm15_resume is not None:
    perm15_resume_check = torch.load(perm15_resume, map_location="cpu", weights_only=True)
    if (
        perm15_resume_check.get("kind") != "abc2027_radar_permutation_resume_v1"
        or perm15_resume_check.get("signature") != perm15_signature()[0]
        or perm15_resume_check.get("fit_config") != PERM15_FIT_CONFIG
        or perm15_resume_check.get("decoders") != PERM15_SELECTION_DECODERS
        or perm15_resume_check.get("initial_model_sha256") != PERM15_BASELINE_SUMMARY["initial_model_sha256"]
    ):
        raise ValueError("Checkpoint resume khác cấu hình thí nghiệm; chưa ghi vào run.")
    del perm15_resume_check
if PERM15_DIR.resolve() == PERM15_BASELINE_DIR.resolve() or PERM15_BASELINE_DIR.resolve() in PERM15_DIR.resolve().parents:
    raise ValueError("Không ghi thí nghiệm mới vào run baseline.")
PERM15_RESUME_FROM = PERM15_DIR / "last.pt"
perm15_plan = {
    "experiment": "radar_permutation_only_from_same_initialization",
    "augmentation": PERM15_AUGMENTATION, "fit_config": PERM15_FIT_CONFIG,
    "model_config": copy.deepcopy(MODEL_CONFIG), "selection_decoders": PERM15_SELECTION_DECODERS,
    "comparison_decoder": PERM15_D08, "baseline_directory": str(PERM15_BASELINE_DIR),
    "baseline_artifact_sha256": perm15_baseline_hashes, "baseline_signature": perm15_base_signature0,
    "initial_model_sha256": PERM15_BASELINE_SUMMARY["initial_model_sha256"],
    "protocol": "Original three decoders select checkpoint and early stopping; D08 only compares final checkpoints.",
    "changed": "Train radar-axis permutation only; same windows, labels, loss, optimizer, LR schedule and maximum budget.",
    "limitations": "Single seed; validation used repeatedly for development; not independent test. CUDA bitwise determinism not guaranteed.",
}
(PERM15_DIR / "experiment_plan.json").write_text(json.dumps(perm15_plan, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
print("=== RADAR PERMUTATION — KHỞI TẠO / CỬA SỔ / NHÃN: PASS ===")
print("Training run:", PERM15_DIR, flush=True)
print("Train: chọn đều 6 thứ tự radar, gồm thứ tự gốc; validation giữ nguyên.")
perm15_outer_rng = perm15_capture_rng()
try:
    PERM15_MODEL, perm15_history, perm15_summary = perm15_fit(
        PERM15_FIT_CONFIG, PERM15_SELECTION_DECODERS, PERM15_DIR, perm15_resume
    )
finally:
    perm15_restore_rng(perm15_outer_rng)
    if state_fingerprint(model) != perm15_original_hash or MODEL_CONFIG != perm15_original_config:
        raise AssertionError("Baseline model/config bị thay đổi.")
    if {name: perm15_file_hash(PERM15_BASELINE_DIR / name) for name in perm15_artifact_files} != perm15_baseline_hashes:
        raise AssertionError("Artifact baseline bị thay đổi.")

perm15_event_metadata = pd.read_csv(DATA_ROOT / "streams_events.csv")
perm15_ground_all = official_evaluator.load_ground_truth(DATA_ROOT / "streams_events.csv", ignore_flagged=True)
if len(perm15_event_metadata) != len(perm15_ground_all):
    raise ValueError("Metadata GT không khớp evaluator.")
perm15_ground = []
for i, (g, row) in enumerate(zip(perm15_ground_all, perm15_event_metadata.to_dict("records"))):
    if g["stream_id"] != row["stream_id"] or not np.allclose(
        [g["t_start"], g["t_end"]], [row["t_start"], row["t_end"]], rtol=0, atol=1e-9
    ):
        raise ValueError("Thứ tự GT không khớp metadata.")
    if g["stream_id"] in VAL_DURATIONS:
        perm15_ground.append(dict(g, gt_id=f"gt_{i:04d}", event_id=row["event_id"],
                                  fall_type=row["fall_type"], dataset=row["dataset"], split="val"))
perm15_comparisons, perm15_events, perm15_reports = [], [], {}
for label, directory in [("baseline", PERM15_BASELINE_DIR), ("radar_permutation", PERM15_DIR)]:
    with np.load(directory / "best_val_probabilities.npz", allow_pickle=False) as saved:
        probabilities = {sid: saved[sid].copy() for sid in saved.files}
    if set(probabilities) != set(VAL_DURATIONS):
        raise ValueError("Danh sách validation không khớp.")
    for sid, p in probabilities.items():
        if p.shape != (int(round(VAL_DURATIONS[sid] * RATE_HZ)),):
            raise ValueError(f"Sai số frame: {sid}")
    predictions = [event for sid in sorted(probabilities)
                   for event in decode_probabilities(probabilities[sid], sid, RATE_HZ, PERM15_D08)]
    prediction_file = PERM15_DIR / f"comparison_{label}_D08_predictions.csv"
    report = write_and_score_events(predictions, perm15_ground, VAL_DURATIONS, prediction_file)
    predictions = official_evaluator.validate_predictions(prediction_file, VAL_DURATIONS)
    perm15_reports[label] = report
    perm15_comparisons.append({"model": label, "epoch": 12 if label == "baseline" else perm15_summary["best_epoch"],
                               **metric_row(label, report)})
    for theta in [0.3, 0.5]:
        table = perm15_event_table(official_evaluator, perm15_ground, predictions, probabilities,
                                   theta, PERM15_D08, RATE_HZ)
        actual = report["by_theta"][str(theta)]
        if (int(table["status"].eq("TP").sum()), int(table["status"].eq("FN").sum())) != (actual["tp"], actual["fn"]):
            raise AssertionError("Event audit không khớp evaluator.")
        perm15_events.append(table.assign(model=label))
np.testing.assert_allclose(perm15_reports["baseline"]["ranking_score"]["f1_mean"], 0.75058, rtol=0, atol=5e-6)
perm15_comparison = pd.DataFrame(perm15_comparisons)
perm15_comparison["delta_mean_f1_pp"] = 100 * (
    perm15_comparison["mean_event_f1"] - perm15_comparison.loc[0, "mean_event_f1"]
)
perm15_event_audit = pd.concat(perm15_events, ignore_index=True)
perm15_recall = perm15_event_audit.assign(tp=perm15_event_audit["status"].eq("TP").astype(int)).groupby(
    ["model", "tiou_threshold", "fall_type"], as_index=False
).agg(evaluable=("gt_id", "size"), tp=("tp", "sum"))
perm15_recall["fn"] = perm15_recall["evaluable"] - perm15_recall["tp"]
perm15_recall["recall"] = perm15_recall["tp"] / perm15_recall["evaluable"]
perm15_transitions = perm15_event_audit.loc[perm15_event_audit["model"].eq("baseline")].merge(
    perm15_event_audit.loc[perm15_event_audit["model"].eq("radar_permutation")][
        ["gt_id", "tiou_threshold", "status", "matched_tiou", "p_max", "fraction_ge_high"]
    ], on=["gt_id", "tiou_threshold"], how="inner", validate="one_to_one", suffixes=("_baseline", "_permutation")
)
perm15_transitions["transition"] = [
    "kept_TP" if a == "TP" and b == "TP" else "gained_TP" if b == "TP" else "lost_TP" if a == "TP" else "still_FN"
    for a, b in zip(perm15_transitions["status_baseline"], perm15_transitions["status_permutation"])
]
perm15_transition_counts = perm15_transitions.groupby(["tiou_threshold", "transition"]).size().rename("events").reset_index()
perm15_permutation_counts = pd.DataFrame([
    {"epoch": int(row["epoch"]), **row["permutation_counts"]} for row in perm15_history.to_dict("records")
])
for name, table in {
    "comparison_D08": perm15_comparison, "recall_by_type_D08": perm15_recall,
    "event_audit_D08": perm15_event_audit, "event_transitions_D08": perm15_transitions,
    "transition_counts_D08": perm15_transition_counts, "permutation_counts": perm15_permutation_counts,
}.items():
    table.to_csv(PERM15_DIR / f"{name}.csv", index=False)
(PERM15_DIR / "comparison_reports_D08.json").write_text(
    json.dumps(perm15_reports, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
)
print("\n=== CHECKPOINT ĐƯỢC CHỌN THEO PROTOCOL BASELINE ===")
display(pd.DataFrame([{"best_epoch": perm15_summary["best_epoch"], "completed_epochs": perm15_summary["completed_epoch"],
                       "optimizer_steps": perm15_summary["optimizer_steps"],
                       **metric_row("selection_decoder", perm15_summary["report"])}]).round(5))
print("\n=== BASELINE VÀ RADAR PERMUTATION — D08 CỐ ĐỊNH ===")
display(perm15_comparison.round(5))
print("\n=== RECALL THEO LOẠI TÉ — VALIDATION ===")
display(perm15_recall.round(4))
print("\n=== EVENT ĐƯỢC / MẤT MATCH SO VỚI BASELINE ===")
display(perm15_transition_counts)
display(perm15_transitions.loc[perm15_transitions["transition"].isin(["gained_TP", "lost_TP"]), [
    "tiou_threshold", "gt_id", "stream_id", "fall_type", "transition",
    "matched_tiou_baseline", "matched_tiou_permutation", "p_max_baseline", "p_max_permutation",
]].round(5))
print("\n=== SỐ CỬA SỔ THEO THỨ TỰ RADAR QUA TOÀN BỘ EPOCH ===")
display(perm15_permutation_counts.drop(columns="epoch").sum().rename("windows").to_frame())

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
axes[0].plot(perm15_history["epoch"], perm15_history["train_loss"], "o-")
axes[0].set(xlabel="Epoch", ylabel="Sampled masked BCE", title="Permutation training loss")
axes[1].plot(perm15_history["epoch"], perm15_history["mean_event_f1"], "o-", label="Permutation: selection metric")
axes[1].axhline(PERM15_BASELINE_SUMMARY["report"]["ranking_score"]["f1_mean"], color="gray", linestyle="--", label="Baseline best: original decoder")
axes[1].axvline(perm15_summary["best_epoch"], color="green", alpha=0.4)
axes[1].set(xlabel="Epoch", ylabel="Mean event F1", ylim=(0, 1), title="Original checkpoint-selection protocol")
axes[1].legend(fontsize=8)
for label, color in [("baseline", "#2878B5"), ("radar_permutation", "#E28E2C")]:
    axes[2].plot([0.1, 0.3, 0.5, 0.7], [perm15_reports[label]["by_theta"][str(t)]["f1"] for t in [0.1, 0.3, 0.5, 0.7]],
                 "o-", label=label, color=color)
axes[2].set(xlabel="tIoU", ylabel="Event F1", ylim=(0, 1), title="Selected checkpoints + fixed D08")
axes[2].legend(fontsize=8)
for ax in axes:
    ax.grid(alpha=0.2)
fig.savefig(PERM15_DIR / "training_and_D08_comparison.png", dpi=180)
plt.show()
plt.close(fig)
print("Một seed, validation development; chưa đổi baseline, ensemble hoặc submission.")
