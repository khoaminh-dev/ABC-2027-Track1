import gc
import itertools

STUDY_NAME = "cnn_tcn_scratch_sweep_v1"
STUDY_RUNTIME = {
    "torch": str(torch.__version__), "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0), "numpy": np.__version__,
}
BASE_MODEL_CONFIG = copy.deepcopy(MODEL_CONFIG)
TRAIN_PLAN = [
    {"run_id": f"s{seed}_pw{pw:g}_drop{drop:g}", "seed": seed,
     "positive_weight": pw, "dropout": drop}
    for seed, pw, drop in itertools.product([2027, 3407], [1.0, 1.5, 2.0], [0.15, 0.30])
]
STUDY_DECODERS = copy.deepcopy(FIT_DECODERS)
STUDY_D08 = {**DECODER_CONFIG, "high_threshold": 0.35, "low_threshold": 0.20,
             "merge_gap_s": 0.20, "min_duration_s": 0.60,
             "status": "fixed_D08_from_previous_development"}
STUDY_DECODERS.append(STUDY_D08)
base_signature, base_metadata = fit_signature()
study_spec = {
    "name": STUDY_NAME, "implementation": SWEEP_IMPLEMENTATION_SHA256,
    "base_signature": base_signature, "plan": TRAIN_PLAN,
    "fit": FIT_CONFIG, "decoders": STUDY_DECODERS,
    "initialization": "random_per_run; resume_only_same_study",
    "selection_scope": "validation_development_not_unbiased_test",
}
study_key = hashlib.sha256(json.dumps(study_spec, sort_keys=True).encode()).hexdigest()[:16]
STUDY_DIR = PROJECT_DIR / "training_studies" / f"{STUDY_NAME}_{study_key}"
STUDY_DIR.mkdir(parents=True, exist_ok=True)
spec_path = STUDY_DIR / "study.json"
if spec_path.exists():
    if json.loads(spec_path.read_text(encoding="utf-8")) != study_spec:
        raise ValueError("Study config khác bản đã lưu; đổi STUDY_NAME.")
else:
    spec_path.write_text(json.dumps(study_spec, ensure_ascii=False, indent=2), encoding="utf-8")
display(pd.DataFrame(TRAIN_PLAN))
print(f"Study: {STUDY_DIR}\n{len(TRAIN_PLAN)} runs | tối đa {FIT_CONFIG['epochs']} epochs/run | 2048 windows/epoch")
print("Run mới bắt đầu ngẫu nhiên; run dở tiếp tục last.pt của chính study này.")

study_results = []
for run_number, plan in enumerate(TRAIN_PLAN, 1):
    MODEL_CONFIG = {**BASE_MODEL_CONFIG, "dropout": plan["dropout"],
                    "pos_weight": plan["positive_weight"]}
    config = {**FIT_CONFIG, "seed": plan["seed"], "positive_weight": plan["positive_weight"]}
    destination = STUDY_DIR / plan["run_id"]
    destination.mkdir(parents=True, exist_ok=True)
    resume_file = destination / "last.pt"
    summary_file = destination / "summary.json"
    expected_signature, _ = fit_signature()
    print(f"\n[{run_number:02d}/{len(TRAIN_PLAN)}] {plan['run_id']}", flush=True)
    if summary_file.exists() and resume_file.exists():
        saved = torch.load(resume_file, map_location="cpu", weights_only=True)
        if saved["signature"] != expected_signature or saved["fit_config"] != config or saved["decoders"] != STUDY_DECODERS:
            raise ValueError(f"Checkpoint không khớp cấu hình: {destination}")
        if not (saved["completed_epoch"] >= config["epochs"] or saved["stop_reason"] == "early_stopping"):
            raise ValueError("Summary tồn tại nhưng checkpoint chưa hoàn tất.")
        best_saved = torch.load(destination / "best.pt", map_location="cpu", weights_only=True)
        if best_saved["signature"] != expected_signature or best_saved["model_sha256"] != saved["best"]["model_sha256"]:
            raise ValueError("best.pt và last.pt không khớp.")
        with np.load(destination / "best_val_probabilities.npz", allow_pickle=False) as data:
            if set(data.files) != set(best_saved["probabilities"]):
                raise ValueError("Thiếu probability đã lưu.")
            for sid in data.files:
                np.testing.assert_array_equal(data[sid], best_saved["probabilities"][sid].numpy())
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        if summary["best_model_sha256"] != best_saved["model_sha256"]:
            raise ValueError("Summary và best.pt không khớp.")
        print(f"Đã hoàn tất | epoch {summary['best_epoch']} | F1={summary['report']['ranking_score']['f1_mean']:.5f}")
        del saved, best_saved
    else:
        network, history, summary = fit_baseline(
            config, STUDY_DECODERS, destination, resume_file if resume_file.exists() else None,
        )
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), constrained_layout=True)
        axes[0].plot(history["epoch"], history["train_loss"])
        axes[0].set(xlabel="Epoch", ylabel="Sampled weighted BCE")
        axes[1].plot(history["epoch"], history["mean_event_f1"])
        axes[1].set(xlabel="Epoch", ylabel="Development mean event F1", ylim=(0, 1))
        fig.savefig(destination / "training_curves.png", dpi=160)
        plt.close(fig)
        del network, history
    study_results.append({**plan, "best_epoch": summary["best_epoch"],
                          "completed_epoch": summary["completed_epoch"],
                          **metric_row(plan["run_id"], summary["report"])})
    pd.DataFrame(study_results).to_csv(STUDY_DIR / "training_leaderboard.csv", index=False)
    gc.collect()
    torch.cuda.empty_cache()
MODEL_CONFIG = copy.deepcopy(BASE_MODEL_CONFIG)
display(pd.DataFrame(study_results).sort_values("mean_event_f1", ascending=False).round(5))
