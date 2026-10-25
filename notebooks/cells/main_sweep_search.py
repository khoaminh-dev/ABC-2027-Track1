import itertools
import gc

if not all(name in globals() for name in ["STUDY_DIR", "TRAIN_PLAN", "STUDY_D08", "official_order"]):
    raise RuntimeError("Chạy phần train study trước.")
SEARCH_DIR = STUDY_DIR / "decoder_ensemble_search"
SEARCH_DIR.mkdir(parents=True, exist_ok=True)
DECODER_GRID = [
    {**STUDY_D08, "high_threshold": high, "low_threshold": low,
     "merge_gap_s": gap, "min_duration_s": minimum, "status": "development_grid"}
    for high, low, gap, minimum in itertools.product(
        [0.20, 0.30, 0.35, 0.50, 0.65, 0.80], [0.05, 0.10, 0.20, 0.30],
        [0.0, 0.20, 0.40], [0.20, 0.40, 0.60, 0.80],
    ) if low <= high
]
PAIR_WEIGHTS = [0.10, 0.25, 0.50, 0.75, 0.90]
search_spec = {"decoders": DECODER_GRID, "top_models_for_ensemble": 4,
               "pair_weights": PAIR_WEIGHTS, "uniform_triples_and_quad": True,
               "study_key": study_key}
search_key = hashlib.sha256(json.dumps(search_spec, sort_keys=True).encode()).hexdigest()
(SEARCH_DIR / "search_spec.json").write_text(json.dumps(search_spec, indent=2), encoding="utf-8")

def study_probabilities(run_id):
    with np.load(STUDY_DIR / run_id / "best_val_probabilities.npz", allow_pickle=False) as saved:
        values = {sid: saved[sid].copy() for sid in saved.files}
    expected = {r.stream_id: int(r.frames) for r in stream_table.itertuples() if r.split == "val"}
    if set(values) != set(expected):
        raise ValueError(f"Sai stream probabilities: {run_id}")
    for sid, count in expected.items():
        if values[sid].shape != (count,) or not np.isfinite(values[sid]).all() or np.any((values[sid] < 0) | (values[sid] > 1)):
            raise ValueError(f"Sai probabilities {run_id}/{sid}")
    return values

def search_candidate(candidate, probabilities, members, weights):
    if len(members) != len(weights) or not np.isclose(sum(weights), 1) or min(weights) < 0:
        raise ValueError("Ensemble weights không hợp lệ.")
    probability_hash = hashlib.sha256()
    for sid in sorted(probabilities):
        probability_hash.update(sid.encode())
        probability_hash.update(probabilities[sid].tobytes())
    key = hashlib.sha256(json.dumps({"search": search_key, "p": probability_hash.hexdigest(),
                                    "members": members, "weights": weights}, sort_keys=True).encode()).hexdigest()
    candidate_dir = SEARCH_DIR / candidate
    candidate_dir.mkdir(parents=True, exist_ok=True)
    result_path = candidate_dir / "best.json"
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result["key"] == key:
            return result
    rows, best, best_predictions = [], None, None
    started = time.perf_counter()
    for i, decoder in enumerate(DECODER_GRID):
        predictions = [dict(event, t_alarm=None) for sid in sorted(probabilities)
                       for event in decode_probabilities(probabilities[sid], sid, RATE_HZ, decoder)]
        report = official_evaluator.evaluate(VAL_GT, predictions, VAL_DURATIONS)
        rows.append({"decoder_index": i, **decoder, **metric_row(candidate, report)})
        if best is None or official_order(report) > official_order(best["report"]):
            best = {"key": key, "candidate": candidate, "members": members, "weights": weights,
                    "decoder": decoder, "report": report, "decoder_index": i}
            best_predictions = predictions
        if (i + 1) % 92 == 0:
            print(f"{candidate} | decoder {i+1}/{len(DECODER_GRID)} | best={best['report']['ranking_score']['f1_mean']:.5f}", flush=True)
    validated_report = write_and_score_events(best_predictions, VAL_GT, VAL_DURATIONS,
                                               candidate_dir / "val_predictions.csv")
    if validated_report != best["report"]:
        raise AssertionError("Evaluator in-memory khác evaluator qua CSV.")
    pd.DataFrame(rows).to_csv(candidate_dir / "all_decoder_metrics.csv", index=False)
    best["seconds"] = time.perf_counter() - started
    pending = result_path.with_suffix(".pending")
    pending.write_text(json.dumps(best, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(result_path)
    return best

print(f"{len(TRAIN_PLAN)} single models × {len(DECODER_GRID)} decoders; ensemble từ top 4 sau đó.")
search_results = []
for plan in TRAIN_PLAN:
    run_id = plan["run_id"]
    probs = study_probabilities(run_id)
    search_results.append(search_candidate(run_id, probs, [run_id], [1.0]))
    del probs
ranked_singles = sorted(search_results, key=lambda x: official_order(x["report"]), reverse=True)
top_ids = [x["candidate"] for x in ranked_singles[:4]]
top_probabilities = {name: study_probabilities(name) for name in top_ids}
ensemble_plans = []
for a, b in itertools.combinations(top_ids, 2):
    for weight in PAIR_WEIGHTS:
        ensemble_plans.append(([a, b], [weight, 1 - weight]))
for size in [3, 4]:
    for members in itertools.combinations(top_ids, size):
        ensemble_plans.append((list(members), [1.0 / size] * size))
for i, (members, weights) in enumerate(ensemble_plans, 1):
    probs = {sid: sum(w * top_probabilities[m][sid].astype(np.float64) for m, w in zip(members, weights)).astype(np.float32)
             for sid in VAL_DURATIONS}
    search_results.append(search_candidate(f"ensemble_{i:02d}", probs, members, weights))
    del probs
    gc.collect()
winner = max(search_results, key=lambda x: official_order(x["report"]))
leaderboard = pd.DataFrame([
    {"candidate": r["candidate"], "members": "+".join(r["members"]),
     "weights": json.dumps(r["weights"]), **metric_row(r["candidate"], r["report"])} for r in search_results
]).sort_values(["mean_event_f1", "start_median_abs_s@0.3", "fa_per_hour@0.3"], ascending=[False, True, True])
leaderboard.to_csv(SEARCH_DIR / "leaderboard.csv", index=False)
FINAL_DIR = STUDY_DIR / "selected_pipeline"
FINAL_DIR.mkdir(parents=True, exist_ok=True)
selected_probabilities = {sid: np.zeros(int(round(duration * RATE_HZ)), dtype=np.float64)
                          for sid, duration in VAL_DURATIONS.items()}
members_manifest = []
for member, weight in zip(winner["members"], winner["weights"]):
    member_probs = study_probabilities(member)
    checkpoint = torch.load(STUDY_DIR / member / "best.pt", map_location="cpu", weights_only=True)
    verified_network = FallTemporalNet(checkpoint["model_config"]).to(DEVICE)
    verified_network.load_state_dict(checkpoint["model_state"], strict=True)
    if state_fingerprint(verified_network) != checkpoint["model_sha256"]:
        raise AssertionError("Hash checkpoint sai.")
    with redirect_stdout(io.StringIO()):
        fresh, _ = predict_full_streams(verified_network, val_loader, cache_index, DEVICE)
    for sid in member_probs:
        np.testing.assert_allclose(fresh[sid], member_probs[sid], rtol=1e-5, atol=2e-6)
        selected_probabilities[sid] += weight * member_probs[sid].astype(np.float64)
    shutil.copy2(STUDY_DIR / member / "best.pt", FINAL_DIR / f"{member}.pt")
    members_manifest.append({"run_id": member, "weight": weight, "epoch": checkpoint["epoch"],
                             "checkpoint": f"{member}.pt", "model_sha256": checkpoint["model_sha256"]})
    del verified_network, checkpoint, fresh, member_probs
    torch.cuda.empty_cache()
selected_probabilities = {sid: p.astype(np.float32) for sid, p in selected_probabilities.items()}
selected_predictions = [event for sid in sorted(selected_probabilities)
                       for event in decode_probabilities(selected_probabilities[sid], sid, RATE_HZ, winner["decoder"])]
selected_report = write_and_score_events(selected_predictions, VAL_GT, VAL_DURATIONS, FINAL_DIR / "validation_predictions.csv")
if selected_report != winner["report"]:
    raise AssertionError("Export winner không khớp search.")
np.savez_compressed(FINAL_DIR / "validation_probabilities.npz", **selected_probabilities)
export = {"members": members_manifest, "decoder": winner["decoder"], "report": selected_report,
          "preprocess": {k: v for k, v in PREPROCESS.items() if k != "cache_dir"},
          "study": str(STUDY_DIR), "candidate": winner["candidate"],
          "validation_candidates_tested": len(search_results) * len(DECODER_GRID),
          "generalization_warning": "Development validation selected repeatedly; not independent test performance.",
          "historical_reference_only": 0.75058, "test_submission_created": False}
(FINAL_DIR / "pipeline.json").write_text(json.dumps(export, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
display(leaderboard.head(15).round(5))
print(f"Selected: {winner['candidate']} | mean event F1={selected_report['ranking_score']['f1_mean']:.5f}")
print(f"Pipeline + checkpoints + validation CSV: {FINAL_DIR}")
print("Đây là điểm development sau chọn cấu hình, không phải điểm test độc lập.")
