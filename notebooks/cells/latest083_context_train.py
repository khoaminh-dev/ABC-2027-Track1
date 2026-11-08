LATEST_D08 = {**DECODER_CONFIG, "high_threshold": .35, "low_threshold": .20,
              "merge_gap_s": .20, "min_duration_s": .60, "status": "fixed_D08"}
LATEST_E35 = {**DECODER_CONFIG, "high_threshold": .80, "low_threshold": .30,
              "merge_gap_s": .40, "min_duration_s": .20, "status": "fixed_E35"}
LATEST_CTX_FIT = {**FIT_CONFIG, "epochs": 30, "minimum_epochs": 30,
                  "early_stop_patience": 31, "selection": "fixed_D08_official_order"}
LATEST_CTX_MODEL_CONFIG = {**CTX_BASE_MODEL_CONFIG, "use_context": True,
                           "context_features": len(CTX_NAMES), "context_width": 32}
LATEST_RECIPE = {
    "version": "latest_event_rescue_train_v1", "implementation": LATEST_IMPLEMENTATION_SHA256,
    "old_training": "four fixed ensemble35 recipes trained from random initialization",
    "context_training": "two context members, seeds 2027/3407, 30 epochs, D08 checkpoint selection",
    "old_study": str(RETRAIN_DIR), "context_seeds": [2027, 3407], "context_fit": LATEST_CTX_FIT,
    "blend_weights": {"each_old": .1875, "each_context": .125},
    "anchor_decoder": LATEST_E35, "proposal_decoder": LATEST_D08,
    "event_rule": "blend_rescue_dual_moderate; each context member >=.35 on >=20% proposal frames",
    "raw_sha256": IGN_RAW_HASHES, "context_spec": CTX_FEATURE_SPEC, "context_scaler": CTX_SCALER,
    "validation_use": "checkpoint selection and development evaluation only; never loss/scaler/sampling",
}
LATEST_KEY = hashlib.sha256(json.dumps(LATEST_RECIPE, sort_keys=True).encode()).hexdigest()[:20]
LATEST_DIR = DATA_ROOT.parent / "training_studies" / ("latest_event_rescue_" + LATEST_KEY)
LATEST_DIR.mkdir(parents=True, exist_ok=True)
recipe_path = LATEST_DIR / "recipe.json"
if recipe_path.exists() and json.loads(recipe_path.read_text(encoding="utf-8")) != LATEST_RECIPE:
    raise ValueError("Latest study recipe changed; refusing to mix runs")
ign_json_save(LATEST_RECIPE, recipe_path)
(LATEST_DIR / "reproduce_training.py").write_text(LATEST_REPRODUCTION_SOURCE, encoding="utf-8")
ign_json_save({"python": platform.python_version(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
               "gpu": torch.cuda.get_device_name(0), "old_study": str(RETRAIN_DIR),
               "base_cache": str(IGN_CACHE_DRIVE), "context_cache": str(CTX_CACHE_DRIVE)}, LATEST_DIR / "runtime.json")
print("Latest study:", LATEST_DIR)
print("Old members: 4 đã train/xác minh | context members còn train: 2 × 30 epochs")

LATEST_CONTEXT_RUNS = {}
for number, ctx_seed in enumerate([2027, 3407], 1):
    MODEL_CONFIG = copy.deepcopy(LATEST_CTX_MODEL_CONFIG)
    ctx_name = f"context_s{ctx_seed}"
    ctx_dir = LATEST_DIR / ctx_name
    ctx_dir.mkdir(parents=True, exist_ok=True)
    ctx_fit = {**LATEST_CTX_FIT, "seed": ctx_seed, "arm": "context", "implementation": LATEST_IMPLEMENTATION_SHA256}
    last = ctx_dir / "last.pt"
    print(f"[context {number}/2] seed {ctx_seed} | {'resume' if last.is_file() else 'random initialization'}", flush=True)
    network, history, summary = fit_context(ctx_fit, [LATEST_D08], ctx_dir, last if last.is_file() else None)
    try:
        if summary["completed_epoch"] != 30 or summary["optimizer_steps"] != 30 * math.ceil(ctx_fit["samples_per_epoch"] / ctx_fit["batch_size"]):
            raise AssertionError("Context run incomplete")
        best = torch.load(ctx_dir / "best.pt", map_location="cpu", weights_only=True)
        if best["model_sha256"] != state_fingerprint(network):
            raise AssertionError("Context checkpoint/model mismatch")
        val_data_ctx = ContextWindowDataset(cache_index, gt_records, "val", TRAIN_RMS)
        loader_ctx = DataLoader(val_data_ctx, batch_size=ctx_fit["batch_size"], shuffle=False)
        with redirect_stdout(io.StringIO()):
            fresh, seconds = predict_full_streams(network, loader_ctx, cache_index, DEVICE)
        errors = {}
        for sid, probability in fresh.items():
            stored = best["probabilities"][sid].numpy()
            np.testing.assert_allclose(probability, stored, rtol=1e-5, atol=2e-6)
            errors[sid] = float(np.max(np.abs(probability - stored)))
        events_ctx = [e for sid, p in sorted(fresh.items()) for e in decode_probabilities(p, sid, RATE_HZ, LATEST_D08)]
        report_ctx = write_and_score_events(events_ctx, VAL_GT, VAL_DURATIONS, ctx_dir / "verified_validation.csv")
        if official_order(report_ctx) != official_order(best["report"]):
            raise AssertionError("Context fresh inference changed ranking")
        LATEST_CONTEXT_RUNS[ctx_name] = {"path": ctx_dir / "best.pt", "seed": ctx_seed,
                                         "epoch": best["epoch"], "model_sha256": best["model_sha256"],
                                         "probabilities": {sid: p.copy() for sid, p in fresh.items()},
                                         "report": report_ctx}
        ign_json_save({"status": "PASS", "best_epoch": best["epoch"], "inference_seconds": seconds,
                       "max_abs_probability_errors": errors}, ctx_dir / "verification.json")
        pd.DataFrame(history).to_csv(ctx_dir / "history.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        axes[0].plot(history["epoch"], history["train_loss"], color="#2563eb")
        axes[0].set(xlabel="Epoch", ylabel="Masked BCE", title=ctx_name)
        axes[1].plot(history["epoch"], history["mean_event_f1"], color="#ea580c")
        axes[1].axvline(best["epoch"], color="black", linestyle="--")
        axes[1].set(xlabel="Epoch", ylabel="Development event F1 (D08)", ylim=(0, 1))
        fig.savefig(ctx_dir / "training_curves.png", dpi=170); plt.close(fig)
        for mapping in list(val_data_ctx.features.values()) + list(val_data_ctx.targets.values()):
            mapping._mmap.close()
        del val_data_ctx, loader_ctx, best
        print(f"{ctx_name}: E{summary['best_epoch']} | mean F1={report_ctx['ranking_score']['f1_mean']:.5f} | PASS")
    finally:
        del network
        gc.collect(); torch.cuda.empty_cache()
MODEL_CONFIG = copy.deepcopy(CTX_BASE_MODEL_CONFIG)
print("Hai context member hoàn tất; chưa áp dụng event rescue.")
