best_checkpoint = torch.load(BASELINE_DIR / "best.pt", map_location="cpu", weights_only=True)
signature, _ = fit_signature()
if signature != best_checkpoint["signature"]:
    raise ValueError("Config/data/RMS khác checkpoint.")
verified_model = FallTemporalNet(best_checkpoint["model_config"]).to(DEVICE)
verified_model.load_state_dict(best_checkpoint["model_state"], strict=True)
verified_model.eval()
if state_fingerprint(verified_model) != best_checkpoint["model_sha256"]:
    raise AssertionError("Weights không khớp best.pt.")
with redirect_stdout(io.StringIO()):
    verified_probabilities, verification_seconds = predict_full_streams(verified_model, val_loader, cache_index, DEVICE)
if state_fingerprint(verified_model) != best_checkpoint["model_sha256"]:
    raise AssertionError("Inference làm thay đổi weights.")
verification_rows = []
with np.load(BASELINE_DIR / "best_val_probabilities.npz", allow_pickle=False) as saved:
    if set(saved.files) != set(verified_probabilities):
        raise AssertionError("Danh sách stream không khớp artifact.")
    for sid, probability in sorted(verified_probabilities.items()):
        expected = saved[sid]
        np.testing.assert_allclose(probability, expected, rtol=1e-5, atol=2e-6)
        np.testing.assert_array_equal(expected, best_checkpoint["probabilities"][sid].numpy())
        verification_rows.append({"stream_id": sid, "frames": len(probability),
                                  "max_abs_probability_error": float(np.max(np.abs(probability - expected)))})
selected_decoder = best_checkpoint["decoder"]
verified_events = [event for sid, probability in sorted(verified_probabilities.items())
                   for event in decode_probabilities(probability, sid, RATE_HZ, selected_decoder)]
verified_report = write_and_score_events(verified_events, VAL_GT, VAL_DURATIONS, BASELINE_DIR / "verified_val_predictions.csv")
np.testing.assert_allclose(verified_report["ranking_score"]["f1_mean"], best_checkpoint["report"]["ranking_score"]["f1_mean"], rtol=0, atol=1e-12)
for theta in ["0.1", "0.3", "0.5", "0.7"]:
    for key in ["tp", "fp", "fn"]:
        if verified_report["by_theta"][theta][key] != best_checkpoint["report"]["by_theta"][theta][key]:
            raise AssertionError(f"Event counts khác artifact: {theta}/{key}")
historical_decoder = {**selected_decoder, "high_threshold": 0.35, "low_threshold": 0.20,
                      "merge_gap_s": 0.20, "min_duration_s": 0.20}
historical_decoder_events = [event for sid, probability in sorted(verified_probabilities.items())
                            for event in decode_probabilities(probability, sid, RATE_HZ, historical_decoder)]
fixed_report = write_and_score_events(historical_decoder_events, VAL_GT, VAL_DURATIONS,
                                     BASELINE_DIR / "fixed_old_decoder_val_predictions.csv")
comparison = pd.DataFrame([
    {"source": "historical_reference_not_rerun", "epoch": 12, "mean_event_f1": 0.72,
     "f1@0.1": 0.7866666666666666, "f1@0.3": 0.7333333333333333, "f1@0.5": 0.64,
     "tp@0.3": 55, "fp@0.3": 28, "fn@0.3": 12},
    {"epoch": best_checkpoint["epoch"], **metric_row("this_run_selected_decoder", verified_report)},
    {"epoch": best_checkpoint["epoch"], **metric_row("this_run_fixed_old_decoder", fixed_report)},
])
comparison["delta_vs_historical_pp"] = (comparison["mean_event_f1"] - 0.72) * 100
pd.DataFrame(verification_rows).to_csv(BASELINE_DIR / "verification_probabilities.csv", index=False)
comparison.to_csv(BASELINE_DIR / "historical_comparison.csv", index=False)
for name, payload in [("verified_val_report.json", verified_report), ("fixed_old_decoder_val_report.json", fixed_report)]:
    (BASELINE_DIR / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
print(f"Best epoch {best_checkpoint['epoch']} | weights/probabilities/event counts: PASS | inference {verification_seconds:.1f} s")
display(comparison[["source", "epoch", "mean_event_f1", "f1@0.1", "f1@0.3", "f1@0.5",
                    "tp@0.3", "fp@0.3", "fn@0.3", "delta_vs_historical_pp"]].round(5))
print("Selected decoder:", {key: selected_decoder[key] for key in ["high_threshold", "low_threshold", "merge_gap_s", "min_duration_s"]})
print("Artifacts:", BASELINE_DIR)
model = verified_model
VAL_PROBABILITIES = verified_probabilities
