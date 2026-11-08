import gc
import copy
import hashlib
import io
import math
import random
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone

import matplotlib.pyplot as plt

required = ["FallTemporalNet", "StreamWindowDataset", "cache_index", "gt_records", "TRAIN_RMS", "DATA_ROOT", "RUN_DIR", "DEVICE", "SEED", "MODEL_CONFIG", "PREPROCESS", "masked_core_bce", "predict_full_streams", "decode_probabilities", "write_and_score_events", "metric_row", "state_fingerprint", "VAL_GT", "VAL_DURATIONS", "DECODER_CONFIG"]
if not all(name in globals() for name in required):
    raise RuntimeError("Chạy các cell trước trong cùng runtime.")
if not cache_index["feature_path"].map(lambda value: Path(value).is_file()).all():
    raise FileNotFoundError("Cache runtime không còn; chạy lại phần chuẩn bị cache.")

FIT_CONFIG = {
    "seed": int(SEED),
    "epochs": 30,
    "samples_per_epoch": 2048,
    "batch_size": 8,
    "learning_rate": 0.0003,
    "minimum_learning_rate": 0.00003,
    "warmup_epochs": 2,
    "weight_decay": 0.0001,
    "gradient_clip_norm": 5.0,
    "minimum_epochs": 10,
    "positive_weight": 1.0,
    "early_stop_patience": 8,
    "early_stop_min_delta": 0.0001,
    "precision": "float32",
    "num_workers": 0,
    "progress_every_batches": 128,
    "checkpoint_scope": "completed_epochs",
    "selection": "official_mean_event_f1_then_start_median_then_false_alarms",
}
FIT_DECODERS = [{
    **DECODER_CONFIG, "high_threshold": high, "low_threshold": low,
    "status": "predefined_three_candidates",
} for high, low in [(0.35, 0.20), (0.50, 0.30), (0.65, 0.40)]]
BASELINE_RESUME_FROM = globals().get("BASELINE_RESUME_FROM", None)

def official_order(report):
    score = report["ranking_score"]
    start = score["start_error_median_abs"]
    alarms = score["false_alarms_per_hour"]
    return (float(score["f1_mean"]), -float(start if start is not None else math.inf),
            -float(alarms if alarms is not None else math.inf))

def fit_learning_rate(epoch, config):
    if epoch <= config["warmup_epochs"]:
        return config["learning_rate"] * epoch / max(1, config["warmup_epochs"])
    progress = (epoch - config["warmup_epochs"] - 1) / max(1, config["epochs"] - config["warmup_epochs"] - 1)
    return config["minimum_learning_rate"] + 0.5 * (config["learning_rate"] - config["minimum_learning_rate"]) * (1 + math.cos(math.pi * progress))

def atomic_torch_save(payload, path):
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    torch.save(payload, pending)
    pending.replace(path)

def capture_fit_rng():
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if DEVICE.type == "cuda" else None,
    }

def restore_fit_rng(state):
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    if DEVICE.type == "cuda" and state["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])

def cpu_model_state(network):
    return {name: value.detach().cpu().clone() for name, value in network.state_dict().items()}

def fit_signature():
    preprocessing = {name: value for name, value in PREPROCESS.items() if name != "cache_dir"}
    metadata = {
        "model": MODEL_CONFIG, "preprocess": preprocessing,
        "train_rms": np.asarray(TRAIN_RMS).tolist(),
        "streams": cache_index[["stream_id", "split", "frames"]].sort_values("stream_id").to_dict("records"),
        "raw_sha256": IGN_RAW_HASHES, "implementation": RETRAIN_IMPLEMENTATION_SHA256,
        "source_sha256": {name: hashlib.sha256((DATA_ROOT / name).read_bytes()).hexdigest()
                          for name in ["streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]},
    }
    encoded = json.dumps(metadata, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), metadata

def fit_baseline(config, decoders, destination, resume_from=None):
    destination = Path(destination)
    signature, metadata = fit_signature()
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
    network = FallTemporalNet(MODEL_CONFIG).to(DEVICE)
    optimizer = torch.optim.AdamW(network.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    train_data = StreamWindowDataset(cache_index, gt_records, "train", TRAIN_RMS,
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

    def save_last(epoch):
        atomic_torch_save({
            "kind": "abc2027_baseline_resume_v1", "completed_epoch": epoch,
            "model_state": cpu_model_state(network), "optimizer_state": optimizer.state_dict(),
            "optimizer_steps": optimizer_steps, "rng": capture_fit_rng(),
            "fit_config": config, "decoders": decoders, "signature": signature,
            "metadata": metadata, "history": history, "decoder_history": decoder_history,
            "best": best, "bad_epochs": bad_epochs, "patience_reference": patience_reference,
            "initial_model_sha256": initial_hash, "stop_reason": stop_reason,
        }, destination / "last.pt")

    try:
        if resume_from is not None:
            checkpoint = torch.load(Path(resume_from), map_location="cpu", weights_only=True)
            if checkpoint.get("kind") != "abc2027_baseline_resume_v1":
                raise ValueError("Checkpoint không phải last.pt của baseline training.")
            if checkpoint["signature"] != signature or checkpoint["fit_config"] != config or checkpoint["decoders"] != decoders:
                raise ValueError("Config, dữ liệu hoặc preprocessing khác checkpoint; tạo run mới để so sánh.")
            network.load_state_dict(checkpoint["model_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            completed_epoch, optimizer_steps = checkpoint["completed_epoch"], checkpoint["optimizer_steps"]
            history, decoder_history, best = checkpoint["history"], checkpoint["decoder_history"], checkpoint["best"]
            bad_epochs, patience_reference = checkpoint["bad_epochs"], checkpoint["patience_reference"]
            initial_hash, stop_reason = checkpoint["initial_model_sha256"], checkpoint["stop_reason"]
            restore_fit_rng(checkpoint["rng"])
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
            learning_rate = fit_learning_rate(epoch, config)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            loss_sum, valid_count, positives, negatives, masked = 0.0, 0, 0, 0, 0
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
                logits = network(x)[:, CONTEXT:CONTEXT + CORE_FRAMES]
                valid = y >= 0
                element_loss = F.binary_cross_entropy_with_logits(
                    logits.float(), y.clamp_min(0).float(), reduction="none",
                    pos_weight=torch.tensor(config["positive_weight"], device=DEVICE),
                )
                loss = (element_loss * valid).sum() / valid.sum().clamp_min(1)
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
                sampled_streams.update(batch["stream_id"])
                event_windows += batch["sampling"].count("event")
                uniform_windows += batch["sampling"].count("uniform")
                del x, y, loss, gradient_norm, logits, valid, element_loss
            train_seconds = time.perf_counter() - started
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
            decoder_index = max(range(len(candidates)), key=lambda i: official_order(candidates[i][0]))
            report, predictions = candidates[decoder_index]
            decoder_history.extend(epoch_rows)
            selected_score = report["ranking_score"]["f1_mean"]
            improved = best is None or official_order(report) > official_order(best["report"])
            if selected_score > patience_reference + config["early_stop_min_delta"]:
                patience_reference, bad_epochs = selected_score, 0
            else:
                bad_epochs += 1
            record = {
                "epoch": epoch, "train_loss": loss_sum / valid_count, "learning_rate": learning_rate,
                "positive_pct_of_valid_sampled": 100 * positives / valid_count,
                "positive_frames_sampled": positives, "negative_frames_sampled": negatives, "masked_frames_sampled": masked,
                "train_streams_seen": len(sampled_streams), "event_windows": event_windows, "uniform_windows": uniform_windows,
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
                    "kind": "abc2027_baseline_best_v1", "epoch": epoch,
                    "model_state": cpu_model_state(network), "model_config": copy.deepcopy(MODEL_CONFIG),
                    "preprocess": metadata["preprocess"], "train_rms": np.asarray(TRAIN_RMS).tolist(),
                    "decoder": copy.deepcopy(decoders[decoder_index]), "decoder_index": decoder_index,
                    "report": copy.deepcopy(report), "predictions": predictions,
                    "probabilities": {sid: torch.from_numpy(value.copy()) for sid, value in probabilities.items()},
                    "signature": signature, "model_sha256": state_fingerprint(network),
                    "selection_scope": "official_validation_development_score",
                }
                atomic_torch_save(best, destination / "best.pt")
            completed_epoch = epoch
            if epoch >= config["minimum_epochs"] and bad_epochs >= config["early_stop_patience"]:
                stop_reason = "early_stopping"
            save_last(completed_epoch)
            pd.DataFrame(history).to_csv(destination / "history.csv", index=False)
            pd.DataFrame(decoder_history).to_csv(destination / "decoder_history.csv", index=False)
            print(f"Epoch {epoch:02d} | loss={loss_sum / valid_count:.4f} | mean F1={selected_score:.4f} | F1@0.5={report['by_theta']['0.5']['f1']:.4f} | FA/h={report['primary']['false_alarms_per_hour']:.2f} | best={best['report']['ranking_score']['f1_mean']:.4f} (epoch {best['epoch']}) | {record['epoch_seconds_before_checkpoint']:.1f} s" + (" *" if improved else ""), flush=True)
            if stop_reason == "early_stopping":
                break
        if best is None:
            raise RuntimeError("Chưa có epoch hoàn chỉnh; chạy lại từ last.pt.")
        network.load_state_dict(best["model_state"])
        network.eval()
        atomic_torch_save(best, destination / "best.pt")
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

# Frozen members and ordering from the historical ensemble_35, not a new sweep.
RETRAIN_PLAN = [
    {"run_id": "s3407_pw1_drop0.15", "seed": 3407, "positive_weight": 1.0, "dropout": .15},
    {"run_id": "s2027_pw1.5_drop0.15", "seed": 2027, "positive_weight": 1.5, "dropout": .15},
    {"run_id": "s3407_pw2_drop0.15", "seed": 3407, "positive_weight": 2.0, "dropout": .15},
    {"run_id": "s2027_pw1_drop0.15", "seed": 2027, "positive_weight": 1.0, "dropout": .15},
]
RETRAIN_BASE_MODEL = copy.deepcopy(MODEL_CONFIG)
# Keep ALL FOUR checkpoint-selection decoders from the original training study.
# The final .80/.30 decoder was selected AFTER training, not used to pick epochs.
RETRAIN_DECODERS = copy.deepcopy(FIT_DECODERS) + [{
    **DECODER_CONFIG, "high_threshold": .35, "low_threshold": .20,
    "merge_gap_s": .20, "min_duration_s": .60, "status": "fixed_D08_from_previous_development",
}]
RETRAIN_FINAL_DECODER = {**DECODER_CONFIG, "high_threshold": .80, "low_threshold": .30,
                         "merge_gap_s": .40, "min_duration_s": .20, "status": "frozen_ensemble35"}
retrain_spec = {
    "name": "ensemble35_scratch_reproduction_v1", "tag": RETRAIN_TAG,
    "implementation": RETRAIN_IMPLEMENTATION_SHA256, "data_signature": fit_signature()[0],
    "plan": RETRAIN_PLAN, "fit": FIT_CONFIG, "checkpoint_decoders": RETRAIN_DECODERS,
    "ensemble_weights": [.25, .25, .25, .25], "final_decoder": RETRAIN_FINAL_DECODER,
    "initialization": "random per member; never load historical best.pt",
}
retrain_key = hashlib.sha256(json.dumps(retrain_spec, sort_keys=True).encode()).hexdigest()[:20]
RETRAIN_DIR = PORTABLE_OUTPUT_ROOT / "training_studies" / ("ensemble35_retrain_" + retrain_key)
RETRAIN_DIR.mkdir(parents=True, exist_ok=True)
if (RETRAIN_DIR / "study.json").exists() and json.loads((RETRAIN_DIR / "study.json").read_text()) != retrain_spec:
    raise ValueError("Study mismatch; refusing to overwrite")
ign_json_save(retrain_spec, RETRAIN_DIR / "study.json")
ign_json_save({"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
               "cuda": torch.version.cuda, "device": str(DEVICE),
               "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None,
               "cache_drive": str(IGN_CACHE_DRIVE)}, RUN_DIR / "retrain_runtime.json")
(RETRAIN_DIR / "reproduce_training.py").write_text(RETRAIN_REPRODUCTION_SOURCE, encoding="utf-8")
ign_json_save({"nbformat": 4, "nbformat_minor": 5,
              "metadata": {"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
              "cells": [{"cell_type": "code", "id": "train-all", "metadata": {}, "outputs": [], "execution_count": None,
                         "source": RETRAIN_REPRODUCTION_SOURCE.splitlines(True)}]}, RETRAIN_DIR / "RUN_ALL_TRAIN.ipynb")
print("Train từ đầu — không đọc checkpoint lịch sử:", RETRAIN_DIR)
display(pd.DataFrame(RETRAIN_PLAN))
print("4 runs | tối đa 30 epochs/run | early stopping như study gốc | final ensemble/decoder cố định")

RETRAIN_RESULTS, RETRAIN_PROBABILITIES, RETRAIN_MEMBERS = [], {}, []
for number, plan in enumerate(RETRAIN_PLAN, 1):
    MODEL_CONFIG = {**RETRAIN_BASE_MODEL, "dropout": plan["dropout"], "pos_weight": plan["positive_weight"]}
    config = {**FIT_CONFIG, "seed": plan["seed"], "positive_weight": plan["positive_weight"]}
    destination = RETRAIN_DIR / plan["run_id"]
    destination.mkdir(parents=True, exist_ok=True)
    last = destination / "last.pt"
    print(f"[{number}/4] {plan['run_id']} | {'resume this study' if last.exists() else 'random initialization'}", flush=True)
    network, history, summary = fit_baseline(config, RETRAIN_DECODERS, destination, last if last.exists() else None)
    try:
        best = torch.load(destination / "best.pt", map_location="cpu", weights_only=True)
        if best["signature"] != fit_signature()[0] or state_fingerprint(network) != best["model_sha256"]:
            raise AssertionError("Best checkpoint mismatch")
        with redirect_stdout(io.StringIO()):
            fresh, seconds = predict_full_streams(network, val_loader, cache_index, DEVICE)
        saved = {sid: p.numpy() for sid, p in best["probabilities"].items()}
        if set(fresh) != set(saved):
            raise ValueError("Validation stream mismatch")
        for sid in fresh:
            np.testing.assert_allclose(fresh[sid], saved[sid], atol=2e-6, rtol=1e-5)
        fresh_events = [e for sid, p in sorted(fresh.items()) for e in decode_probabilities(p, sid, RATE_HZ, best["decoder"])]
        fresh_report = write_and_score_events(fresh_events, VAL_GT, VAL_DURATIONS, destination / "verified_val.csv")
        if official_order(fresh_report) != official_order(best["report"]):
            raise AssertionError("Fresh inference changed official ranking")
        if len(fresh_events) != len(best["predictions"]) or any(
            any(a[k] != b[k] for k in ["stream_id", "t_start", "t_end"])
            for a, b in zip(fresh_events, best["predictions"])
        ):
            raise AssertionError("Fresh inference changed event boundaries")
        # Reproduce original arithmetic using the probabilities saved at the selected epoch.
        RETRAIN_PROBABILITIES[plan["run_id"]] = saved
        RETRAIN_MEMBERS.append({"run_id": plan["run_id"], "weight": .25, "epoch": best["epoch"],
                                "checkpoint": plan["run_id"] + ".pt", "model_sha256": best["model_sha256"]})
        RETRAIN_RESULTS.append({**plan, "best_epoch": summary["best_epoch"], "completed_epoch": summary["completed_epoch"],
                                "optimizer_steps": summary["optimizer_steps"], **metric_row(plan["run_id"], best["report"])})
        pd.DataFrame(RETRAIN_RESULTS).to_csv(RETRAIN_DIR / "member_results.csv", index=False)
        ign_json_save({"status": "PASS", "fresh_inference_seconds": seconds,
                       "model_sha256": best["model_sha256"], "signature": best["signature"]}, destination / "verification.json")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        axes[0].plot(history["epoch"], history["train_loss"], color="#0072B2")
        axes[0].set(xlabel="Epoch", ylabel="Weighted BCE", title=plan["run_id"])
        axes[1].plot(history["epoch"], history["mean_event_f1"], color="#D55E00")
        axes[1].axvline(best["epoch"], color="black", linestyle="--")
        axes[1].set(xlabel="Epoch", ylabel="Best of original 4 decoders", ylim=(0, 1))
        fig.savefig(destination / "training_curves.png", dpi=180)
        plt.close(fig)
        del best
    finally:
        del network
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
MODEL_CONFIG = copy.deepcopy(RETRAIN_BASE_MODEL)
display(pd.DataFrame(RETRAIN_RESULTS).round(5))
