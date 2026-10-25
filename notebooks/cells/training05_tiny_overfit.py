import copy
import random
import time
from datetime import datetime, timezone

import matplotlib.pyplot as plt

required = ["model", "StreamWindowDataset", "cache_index", "gt_records", "TRAIN_RMS", "RUN_DIR", "DEVICE", "SEED", "RATE_HZ", "INPUT_FRAMES", "CORE_FRAMES", "CONTEXT", "MODEL_CONFIG", "masked_core_bce", "state_fingerprint"]
if not all(name in globals() for name in required):
    raise RuntimeError("Chạy bốn cell trước trong cùng runtime.")

TINY_CONFIG = {
    "seed": int(SEED) + 5,
    "positive_windows": 4,
    "negative_windows": 4,
    "max_steps": 200,
    "evaluate_every": 20,
    "minimum_steps": 40,
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "gradient_clip_norm": 5.0,
    "probability_threshold": 0.5,
    "target_loss": 0.04,
    "target_frame_f1": 0.98,
    "target_negative_frame_fpr": 0.01,
    "consecutive_checks": 2,
    "dropout_enabled": False,
    "purpose": "train_only_memorization_diagnostic_not_validation",
}
TINY_DIR = RUN_DIR / ("tiny_overfit_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
TINY_DIR.mkdir(parents=True, exist_ok=False)

def select_tiny_windows(config):
    dataset = StreamWindowDataset(cache_index, gt_records, "train", TRAIN_RMS, seed=config["seed"])
    rng = np.random.default_rng(config["seed"])
    chosen, records, occupied, positive_streams = [], [], {}, set()

    def available(sid, start):
        return not any(start < end and start + INPUT_FRAMES > left for left, end in occupied.get(sid, []))

    def keep(sid, core_start, kind, event=None):
        input_start = core_start - CONTEXT
        sample = dataset._window(sid, input_start, CORE_FRAMES, kind)
        chosen.append(sample)
        occupied.setdefault(sid, []).append((input_start, input_start + INPUT_FRAMES))
        labels = sample["y"].numpy()
        records.append({
            "window": len(chosen) - 1, "kind": kind, "stream_id": sid,
            "core_start_frame": core_start, "core_start_s": core_start / RATE_HZ,
            "core_end_s": (core_start + CORE_FRAMES) / RATE_HZ,
            "gt_start_s": event["t_start"] if event else None,
            "gt_end_s": event["t_end"] if event else None,
            "positive_frames": int((labels == 1).sum()),
            "negative_frames": int((labels == 0).sum()),
            "masked_frames": int((labels == -1).sum()),
        })

    try:
        for event_index in rng.permutation(len(dataset.events)):
            event = dataset.events[int(event_index)]
            sid = event["stream_id"]
            if sid in positive_streams:
                continue
            row = dataset.by_id[sid]
            core_start = int(round(0.5 * (event["t_start"] + event["t_end"]) * RATE_HZ)) - CORE_FRAMES // 2
            start = core_start - CONTEXT
            if start < 0 or start + INPUT_FRAMES > int(row["frames"]) or not available(sid, start):
                continue
            if event["t_start"] < core_start / RATE_HZ or event["t_end"] > (core_start + CORE_FRAMES) / RATE_HZ:
                continue
            _, targets = dataset._maps(sid)
            labels = np.asarray(targets[core_start:core_start + CORE_FRAMES])
            if (labels == 1).sum() < 25 or (labels == 0).sum() < 25:
                continue
            keep(sid, core_start, "fall", event)
            positive_streams.add(sid)
            if len(positive_streams) == config["positive_windows"]:
                break
        if len(chosen) != config["positive_windows"]:
            raise RuntimeError("Không chọn đủ fall windows hoàn chỉnh từ các stream train khác nhau.")
        negatives = 0
        for _ in range(2000):
            row = dataset.rows[int(rng.integers(len(dataset.rows)))]
            sid = row["stream_id"]
            start = int(rng.integers(int(row["frames"]) - INPUT_FRAMES + 1))
            if not available(sid, start):
                continue
            _, targets = dataset._maps(sid)
            if not np.all(targets[start:start + INPUT_FRAMES] == 0):
                continue
            keep(sid, start + CONTEXT, "background")
            negatives += 1
            if negatives == config["negative_windows"]:
                break
        if negatives != config["negative_windows"]:
            raise RuntimeError("Không chọn đủ background windows ngoài vùng positive/masked.")
        return torch.stack([item["x"] for item in chosen]), torch.stack([item["y"] for item in chosen]), pd.DataFrame(records)
    finally:
        for mapping in list(dataset.features.values()) + list(dataset.targets.values()):
            mapping._mmap.close()

@torch.inference_mode()
def tiny_measure(network, x, y):
    logits = network(x)
    loss = masked_core_bce(logits, y)
    probability = logits[:, CONTEXT:CONTEXT + CORE_FRAMES].float().sigmoid()
    if not torch.isfinite(loss) or not torch.isfinite(probability).all():
        raise ValueError("Loss/probability không hữu hạn.")
    valid, positive, negative = y >= 0, y == 1, y == 0
    predicted = probability >= TINY_CONFIG["probability_threshold"]
    tp = int((predicted & positive).sum().item())
    fp = int((predicted & negative).sum().item())
    fn = int((~predicted & positive).sum().item())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    metrics = {
        "loss": float(loss.item()), "frame_precision": precision, "frame_recall": recall,
        "frame_f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "negative_frame_fpr": fp / max(1, int(negative.sum().item())),
        "positive_probability_mean": float(probability[positive].mean().item()),
        "negative_probability_mean": float(probability[negative].mean().item()),
        "tp_frames": tp, "fp_frames": fp, "fn_frames": fn,
        "valid_frames": int(valid.sum().item()),
    }
    return metrics, probability.cpu().numpy()

def run_tiny_overfit(config, destination):
    original_hash = state_fingerprint(model)
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if DEVICE.type == "cuda" else None
    probe = optimizer = x = y = logits = loss = None
    try:
        torch.manual_seed(config["seed"])
        if DEVICE.type == "cuda":
            torch.cuda.manual_seed_all(config["seed"])
        x_cpu, y_cpu, windows = select_tiny_windows(config)
        if not windows["stream_id"].str.startswith("train_").all():
            raise AssertionError("Tiny diagnostic phải chỉ dùng train.")
        windows.to_csv(destination / "selected_windows.csv", index=False)
        print("=== CỬA SỔ TRAIN CỐ ĐỊNH — CHỈ KIỂM TRA KHẢ NĂNG HỌC ===")
        display(windows)
        probe = copy.deepcopy(model).to(DEVICE)
        probe.eval()
        x, y = x_cpu.to(DEVICE), y_cpu.to(DEVICE)
        optimizer = torch.optim.Adam(probe.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
        before, before_probability = tiny_measure(probe, x, y)
        measurements = [{"step": 0, **before}]
        history, streak, status = [], 0, "inspect_learning_curve"
        started = time.perf_counter()
        for step in range(1, config["max_steps"] + 1):
            optimizer.zero_grad(set_to_none=True)
            logits = probe(x)
            loss = masked_core_bce(logits, y)
            if not torch.isfinite(loss):
                raise ValueError(f"Loss không hữu hạn tại step {step}.")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(probe.parameters(), config["gradient_clip_norm"], error_if_nonfinite=True)
            if float(gradient_norm) <= 0:
                raise ValueError(f"Gradient bằng 0 tại step {step}.")
            optimizer.step()
            history.append({"step": step, "loss_before_update": float(loss.item()), "gradient_norm_before_clip": float(gradient_norm)})
            del logits, loss
            logits = loss = None
            if step % config["evaluate_every"] == 0 or step == config["max_steps"]:
                metrics, after_probability = tiny_measure(probe, x, y)
                measurements.append({"step": step, **metrics})
                reached = metrics["loss"] <= config["target_loss"] and metrics["frame_f1"] >= config["target_frame_f1"] and metrics["negative_frame_fpr"] <= config["target_negative_frame_fpr"]
                streak = streak + 1 if reached and step >= config["minimum_steps"] else 0
                print(f"Step {step:03d}/{config['max_steps']} | train loss={metrics['loss']:.4f} | frame F1={metrics['frame_f1']:.4f} | negative FPR={metrics['negative_frame_fpr']:.4f}", flush=True)
                pd.DataFrame(history).to_csv(destination / "optimization_history.csv", index=False)
                pd.DataFrame(measurements).to_csv(destination / "measurement_history.csv", index=False)
                if streak >= config["consecutive_checks"]:
                    status = "memorization_targets_met"
                    break
        after, after_probability = tiny_measure(probe, x, y)
        if state_fingerprint(probe) == original_hash:
            raise AssertionError("Bản sao mô hình không thay đổi sau optimizer steps.")
        if state_fingerprint(model) != original_hash:
            raise AssertionError("Model gốc bị thay đổi.")
        elapsed = time.perf_counter() - started
        summary = {
            "status": status, "optimizer_steps_on_copy": step, "optimizer_steps_on_original": 0,
            "elapsed_training_s": elapsed, "initial": before, "final": after,
            "original_model_sha256": original_hash, "probe_model_sha256": state_fingerprint(probe),
            "config": config, "model_config": MODEL_CONFIG,
            "split": "train", "validation_used": False,
            "model_eval_mode_with_gradients": True,
            "metric_scope": "frame_metrics_on_same_eight_training_windows_not_official_event_F1",
            "checkpoint_use": "diagnostic_only_do_not_resume_as_main_training",
            "deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "bitwise_reproducibility_guaranteed": False,
        }
        torch.save({"model_state": {name: value.detach().cpu().clone() for name, value in probe.state_dict().items()},
                    "summary": summary}, destination / "diagnostic_only_model.pt")
        np.savez_compressed(destination / "before_after_probabilities.npz", before=before_probability, after=after_probability, labels=y_cpu.numpy())
        (destination / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        return windows, pd.DataFrame(history), pd.DataFrame(measurements), before_probability, after_probability, y_cpu.numpy(), summary
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        del optimizer, probe, x, y, logits, loss
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

tiny_windows, tiny_history, tiny_measurements, tiny_before, tiny_after, tiny_labels, tiny_summary = run_tiny_overfit(TINY_CONFIG, TINY_DIR)
print("\n=== TRƯỚC / SAU — ĐO TRÊN CHÍNH CÁC CỬA SỔ TRAIN ĐÃ HỌC ===")
display(pd.DataFrame([{"stage": "before", **tiny_summary["initial"]}, {"stage": "after", **tiny_summary["final"]}]).round(5))
print(f"Status: {tiny_summary['status']} | updates trên bản sao: {tiny_summary['optimizer_steps_on_copy']} | model gốc: 0 updates | {tiny_summary['elapsed_training_s']:.1f} s")

fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
axes[0].plot(tiny_history["step"], tiny_history["loss_before_update"], alpha=0.6, label="Before each update")
axes[0].plot(tiny_measurements["step"], tiny_measurements["loss"], "o-", label="Measured after update")
axes[0].set(xlabel="Optimizer step", ylabel="Masked BCE", title="Memorization loss - train only")
axes[0].legend()
axes[1].plot(tiny_measurements["step"], tiny_measurements["frame_f1"], "o-", label="Frame F1")
axes[1].plot(tiny_measurements["step"], tiny_measurements["negative_frame_fpr"], "o-", label="Negative-frame FPR")
axes[1].set(xlabel="Optimizer step", ylim=(-0.03, 1.03), title="Training-window metrics, not challenge score")
axes[1].legend()
for ax in axes:
    ax.grid(alpha=0.2)
fig.savefig(TINY_DIR / "learning_curves.png", dpi=160)
plt.show()
plt.close(fig)

fig, axes = plt.subplots(4, 2, figsize=(14, 11), sharex=True, sharey=True, constrained_layout=True)
relative_time = np.arange(CORE_FRAMES) / RATE_HZ
for i, ax in enumerate(axes.flat):
    row = tiny_windows.iloc[i]
    labels = tiny_labels[i]
    for value, color, label in [(1, "tab:red", "Fall label"), (-1, "gray", "Masked")]:
        edges = np.diff(np.r_[False, labels == value, False].astype(np.int8))
        for j, (start, end) in enumerate(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))):
            ax.axvspan(start / RATE_HZ, end / RATE_HZ, color=color, alpha=0.14, label=label if j == 0 else None)
    ax.plot(relative_time, tiny_before[i], color="gray", linestyle="--", label="Before")
    ax.plot(relative_time, tiny_after[i], color="tab:blue", label="After")
    ax.axhline(TINY_CONFIG["probability_threshold"], color="black", linestyle=":", linewidth=0.8)
    ax.set(title=f"{row['kind']} | {row['stream_id']} | core starts {row['core_start_s']:.2f} s", ylim=(-0.03, 1.03), xlim=(0, CORE_FRAMES / RATE_HZ))
    ax.grid(alpha=0.2)
    if i % 2 == 0:
        ax.set_ylabel("P(fall)")
    if i >= 6:
        ax.set_xlabel("Seconds within training core")
axes[0, 0].legend(loc="upper right", fontsize=8)
fig.suptitle("Eight memorized training windows - not validation performance", fontsize=14)
fig.savefig(TINY_DIR / "training_windows_before_after.png", dpi=160)
plt.show()
plt.close(fig)
