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
                sampled_streams.update(batch["stream_id"])
                event_windows += batch["sampling"].count("event")
                uniform_windows += batch["sampling"].count("uniform")
                if batch_index % config["progress_every_batches"] == 0 or batch_index == len(train_batches):
                    print(f"Epoch {epoch:02d}/{config['epochs']} | train {batch_index}/{len(train_batches)} | loss={loss_sum / valid_count:.4f}", flush=True)
                del x, y, loss, gradient_norm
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
            print(f"Epoch {epoch:02d} | mean F1={selected_score:.4f} | F1@0.5={report['by_theta']['0.5']['f1']:.4f} | FA/h={report['primary']['false_alarms_per_hour']:.2f} | best={best['report']['ranking_score']['f1_mean']:.4f} (epoch {best['epoch']}) | {record['epoch_seconds_before_checkpoint']:.1f} s" + (" *" if improved else ""), flush=True)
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

if BASELINE_RESUME_FROM is None:
    BASELINE_DIR = RUN_DIR / ("baseline_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    BASELINE_DIR.mkdir(parents=True, exist_ok=False)
    resume_source = None
else:
    resume_source = Path(BASELINE_RESUME_FROM)
    if not resume_source.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {resume_source}")
    BASELINE_DIR = resume_source.parent
BASELINE_RESUME_FROM = BASELINE_DIR / "last.pt"
print("Training run:", BASELINE_DIR, flush=True)
model, baseline_history, baseline_summary = fit_baseline(FIT_CONFIG, FIT_DECODERS, BASELINE_DIR, resume_source)
print("\n=== CHECKPOINT TỐT NHẤT — VALIDATION ===")
display(pd.DataFrame([{"best_epoch": baseline_summary["best_epoch"], **metric_row("trained_baseline", baseline_summary["report"])}]).round(5))
print("Decoder:", baseline_summary["decoder"])
print(f"Completed epochs: {baseline_summary['completed_epoch']} | optimizer steps: {baseline_summary['optimizer_steps']} | {baseline_summary['stop_reason']}")

fig, axes = plt.subplots(1, 3, figsize=(16, 4), constrained_layout=True)
axes[0].plot(baseline_history["epoch"], baseline_history["train_loss"], "o-")
axes[0].set(xlabel="Epoch", ylabel="Masked BCE", title="Sampled training loss")
axes[1].plot(baseline_history["epoch"], baseline_history["mean_event_f1"], "o-", label="Selected of 3 decoders")
axes[1].plot(baseline_history["epoch"], baseline_history["fixed_decoder_mean_f1"], "--", label="Fixed high=0.50, low=0.30")
axes[1].axhline(0.3150912106135987, color="gray", linestyle=":", label="Official energy sample")
axes[1].axvline(baseline_summary["best_epoch"], color="tab:green", alpha=0.5)
axes[1].set(xlabel="Epoch", ylabel="Mean event F1", ylim=(0, 1), title="Full validation streams")
axes[1].legend(fontsize=8)
axes[2].plot(baseline_history["epoch"], baseline_history["fa_per_hour@0.3"], "o-", color="tab:orange")
axes[2].set(xlabel="Epoch", ylabel="False alarms / hour", title="Validation false alarms at tIoU 0.3")
for ax in axes:
    ax.grid(alpha=0.2)
fig.savefig(BASELINE_DIR / "training_curves.png", dpi=160)
plt.show()
plt.close(fig)
