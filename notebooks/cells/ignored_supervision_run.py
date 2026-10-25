def ign_run_one(seed, weight):
    name = f"s{int(seed)}_iw{float(weight):g}"
    directory = IGN_STUDY_DIR / name
    directory.mkdir(parents=True, exist_ok=True)
    config = {**IGN_FIT, "seed": int(seed), "ignored_weight": float(weight),
              "implementation_sha256": IGN_IMPLEMENTATION_SHA256}
    last = directory / "last.pt"
    network, history, summary = fit_ignored(config, [IGN_DECODER], directory, last if last.is_file() else None)
    try:
        planned = IGN_SCHEDULE.loc[IGN_SCHEDULE["seed"].eq(seed)].set_index("epoch")["sampling_sha256"]
        if not all(row.sampling_sha256 == planned.loc[row.epoch] for row in history.itertuples()):
            raise AssertionError("Actual sampling does not match the fixed plan.")
        best = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        if best["model_sha256"] != state_fingerprint(network):
            raise AssertionError("Best weights mismatch.")
        with redirect_stdout(io.StringIO()):
            probability, seconds = predict_full_streams(network, val_loader, cache_index, DEVICE)
        for sid, p in probability.items():
            np.testing.assert_allclose(p, best["probabilities"][sid].numpy(), atol=2e-6, rtol=1e-5)
        predictions = [event for sid, p in sorted(probability.items()) for event in decode_probabilities(p, sid, RATE_HZ, IGN_DECODER)]
        report = write_and_score_events(predictions, VAL_GT, VAL_DURATIONS, directory / "verified_val.csv")
        if report != best["report"]:
            raise AssertionError("Re-inference evaluator mismatch.")
        ign_json_save({"status": "PASS", "inference_seconds": seconds, "best_epoch": best["epoch"],
                       "model_sha256": best["model_sha256"], "signature": best["signature"],
                       "sampling_sha256_verified": True}, directory / "verification.json")
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), constrained_layout=True)
        axes[0].plot(history["epoch"], history["train_loss"])
        axes[0].set(xlabel="Epoch", ylabel="Weighted BCE", title=name)
        axes[1].plot(history["epoch"], history["mean_event_f1"])
        axes[1].axvline(best["epoch"], color="tab:orange", linestyle="--")
        axes[1].set(xlabel="Epoch", ylabel="Development event F1", ylim=(0, 1))
        fig.savefig(directory / "training.png", dpi=160)
        plt.close(fig)
        print(f"{name} | best E{best['epoch']:02d} | mean F1={report['ranking_score']['f1_mean']:.5f} | verify PASS")
        return directory
    finally:
        del network
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()


IGN_RUN_DIRS = []
for ign_seed in IGN_SEEDS:
    for ign_weight in IGN_WEIGHTS:
        IGN_RUN_DIRS.append(ign_run_one(ign_seed, ign_weight))
