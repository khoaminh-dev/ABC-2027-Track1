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
RETRAIN_DIR = DATA_ROOT.parent / "training_studies" / ("ensemble35_retrain_" + retrain_key)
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
