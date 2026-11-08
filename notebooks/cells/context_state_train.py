CTX_D08 = {**DECODER_CONFIG, "high_threshold": .35, "low_threshold": .20,
           "merge_gap_s": .20, "min_duration_s": .60, "status": "fixed_D08"}
CTX_E35_DECODER = {**DECODER_CONFIG, "high_threshold": .80, "low_threshold": .30,
                   "merge_gap_s": .40, "min_duration_s": .20, "status": "frozen_ensemble35_decoder"}
CTX_FIT = {**FIT_CONFIG, "epochs": CTX_EPOCHS, "minimum_epochs": CTX_EPOCHS,
           "early_stop_patience": CTX_EPOCHS + 1, "selection": "fixed_D08_official_order"}
CTX_MODEL_CONFIGS = {
    "control": {**CTX_BASE_MODEL_CONFIG, "use_context": False},
    "context": {**CTX_BASE_MODEL_CONFIG, "use_context": True,
                "context_features": len(CTX_NAMES), "context_width": 32},
}
ctx_contract = {
    "version": "context_state_fusion_v1", "implementation": CTX_IMPLEMENTATION_SHA256,
    "raw_sha256": IGN_RAW_HASHES, "model_configs": CTX_MODEL_CONFIGS,
    "source_sha256": {name: ign_file_sha(DATA_ROOT / name) for name in
                      ["streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]},
    "preprocess": {k: v for k, v in PREPROCESS.items() if k != "cache_dir"},
    "scaler": CTX_SCALER, "features": CTX_FEATURE_SPEC, "seeds": CTX_SEEDS, "fit": CTX_FIT,
    "checkpoint_decoder": CTX_D08, "final_decoders": [CTX_D08, CTX_E35_DECODER],
    "final_plan": "4 singles + mean of two seeds per arm; optionally frozen E35 and E35/context blends .25/.50; no further search",
}
ctx_key = hashlib.sha256(json.dumps(ctx_contract, sort_keys=True).encode()).hexdigest()[:20]
CTX_STUDY_DIR = DATA_ROOT.parent / "training_studies" / ("context_state_" + ctx_key)
CTX_STUDY_DIR.mkdir(parents=True, exist_ok=True)
if (CTX_STUDY_DIR / "study.json").exists() and json.loads((CTX_STUDY_DIR / "study.json").read_text()) != ctx_contract:
    raise ValueError("Study contract changed")
ign_json_save(ctx_contract, CTX_STUDY_DIR / "study.json")
ign_json_save({"scaler": CTX_SCALER, "names": CTX_NAMES, "spec": CTX_FEATURE_SPEC}, CTX_STUDY_DIR / "context_features.json")
(CTX_STUDY_DIR / "reproduce_study.py").write_text(CTX_REPRODUCTION_SOURCE, encoding="utf-8")
# A run-able notebook backup lives on Drive too (without captured outputs).
ctx_backup = {"nbformat": 4, "nbformat_minor": 5,
              "metadata": {"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
              "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                         "source": CTX_REPRODUCTION_SOURCE.splitlines(True), "id": "context-run-all"}]}
ign_json_save(ctx_backup, CTX_STUDY_DIR / "run_all_backup.ipynb")
ign_json_save({"python": platform.python_version(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
               "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None, "base_cache_drive": str(IGN_CACHE_DRIVE),
               "context_cache_drive": str(CTX_CACHE_DRIVE), "session_artifacts": str(RUN_DIR)}, RUN_DIR / "context_runtime.json")
print("Study:", CTX_STUDY_DIR)
print(f"2 architectures × {len(CTX_SEEDS)} seeds × {CTX_EPOCHS} epochs; D08 fixed; 1 log/epoch")

CTX_RUNS = {}
ctx_sampling_by_seed = {}
for ctx_seed in CTX_SEEDS:
    for ctx_arm in ["control", "context"]:
        MODEL_CONFIG = copy.deepcopy(CTX_MODEL_CONFIGS[ctx_arm])
        ctx_name = f"{ctx_arm}_s{ctx_seed}"
        ctx_dir = CTX_STUDY_DIR / ctx_name
        ctx_dir.mkdir(parents=True, exist_ok=True)
        ctx_fit = {**CTX_FIT, "seed": int(ctx_seed), "arm": ctx_arm, "implementation": CTX_IMPLEMENTATION_SHA256}
        ctx_last = ctx_dir / "last.pt"
        network, history, summary = fit_context(ctx_fit, [CTX_D08], ctx_dir, ctx_last if ctx_last.is_file() else None)
        try:
            hashes = history["sampling_sha256"].tolist()
            if ctx_seed in ctx_sampling_by_seed:
                assert ctx_sampling_by_seed[ctx_seed] == hashes, "Paired runs used different windows"
            else:
                ctx_sampling_by_seed[ctx_seed] = hashes
            assert summary["completed_epoch"] == CTX_EPOCHS
            assert summary["optimizer_steps"] == CTX_EPOCHS * math.ceil(ctx_fit["samples_per_epoch"] / ctx_fit["batch_size"])
            best = torch.load(ctx_dir / "best.pt", map_location="cpu", weights_only=True)
            assert best["model_sha256"] == state_fingerprint(network)
            val_data = ContextWindowDataset(cache_index, gt_records, "val", TRAIN_RMS)
            loader = DataLoader(val_data, batch_size=ctx_fit["batch_size"], shuffle=False)
            with redirect_stdout(io.StringIO()):
                fresh, seconds = predict_full_streams(network, loader, cache_index, DEVICE)
            errors = {}
            for sid, p in fresh.items():
                old = best["probabilities"][sid].numpy()
                np.testing.assert_allclose(p, old, rtol=1e-5, atol=2e-6)
                errors[sid] = float(np.max(np.abs(p - old)))
            preds = [e for sid, p in sorted(fresh.items()) for e in decode_probabilities(p, sid, RATE_HZ, CTX_D08)]
            if len(preds) != len(best["predictions"]) or any(
                any(a[k] != b[k] for k in ["stream_id", "t_start", "t_end"])
                for a, b in zip(preds, best["predictions"])
            ):
                raise AssertionError("Re-inference changed event boundaries")
            report = write_and_score_events(preds, VAL_GT, VAL_DURATIONS, ctx_dir / "verified_val.csv")
            # GPU probability roundoff allowed; event decisions must still agree.
            if official_order(report) != official_order(best["report"]):
                raise AssertionError("Fresh inference changed event ranking; inspect before selecting")
            ign_json_save({"status": "PASS", "max_abs_probability_errors": errors,
                           "sampling_verified": True, "best_epoch": best["epoch"], "seconds": seconds}, ctx_dir / "verification.json")
            CTX_RUNS[ctx_name] = {"directory": ctx_dir, "seed": ctx_seed, "arm": ctx_arm,
                                  "best_epoch": best["epoch"], "probabilities": fresh,
                                  "members": [{"path": str(ctx_dir / "best.pt"), "weight": 1.0,
                                               "model_sha256": best["model_sha256"]}]}
            fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
            axes[0].plot(history["epoch"], history["train_loss"], color="#0072B2")
            axes[0].set(xlabel="Epoch", ylabel="Masked BCE", title=ctx_name)
            axes[1].plot(history["epoch"], history["mean_event_f1"], color="#D55E00")
            axes[1].set(xlabel="Epoch", ylabel="Development event F1 (D08)", ylim=(0, 1))
            axes[1].axvline(best["epoch"], linestyle="--", color="black")
            fig.savefig(ctx_dir / "training.png", dpi=180)
            plt.close(fig)
            for mapping in list(val_data.features.values()) + list(val_data.targets.values()):
                mapping._mmap.close()
            del val_data, loader, best
            print(f"{ctx_name}: best E{summary['best_epoch']} | F1={report['ranking_score']['f1_mean']:.5f} | verified")
        finally:
            del network
            gc.collect()
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
