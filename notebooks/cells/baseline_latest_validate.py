LATEST_VERIFIED = False
FRESH_VAL_PROBABILITIES = {}
fresh_checks = []
raw_hashes = {}
started = time.perf_counter()
for i, (sid, n) in enumerate(sorted(VAL_FRAMES.items()), 1):
    path = DATA_ROOT / "streams/val" / f"stream_{sid.rsplit('_', 1)[1]}.h5"
    probability, members, raw_hash = latest_predict_h5(path)
    if len(probability) != n:
        raise AssertionError("Validation frame count mismatch.")
    for name, values in members.items():
        np.testing.assert_allclose(values, LATEST_CHECKPOINTS[name]["probabilities"][sid].numpy(), rtol=1e-5, atol=2e-6)
    reference = SAVED_VAL_PROBABILITIES[sid]
    np.testing.assert_allclose(probability, reference, rtol=1e-5, atol=2e-6)
    FRESH_VAL_PROBABILITIES[sid] = probability
    raw_hashes[sid] = raw_hash
    fresh_checks.append({"stream_id": sid, "frames": n, "max_abs_probability_error": float(np.abs(probability - reference).max()),
                         "mean_abs_probability_error": float(np.abs(probability - reference).mean())})
    print(f"[{i}/{len(VAL_FRAMES)}] {sid} | 4 members + ensemble probability: PASS", flush=True)
fresh_predictions = [event for sid, p in sorted(FRESH_VAL_PROBABILITIES.items()) for event in decode_probabilities(p, sid, RATE_HZ, DECODER)]
FRESH_REPORT = write_and_score_events(fresh_predictions, VAL_GT, VAL_DURATIONS, LATEST_DIR / "validation_predictions.csv")
if FRESH_REPORT != PIPELINE["report"]:
    latest_json(FRESH_REPORT, LATEST_DIR / "validation_report_mismatch.json")
    raise AssertionError("Fresh inference does not reproduce the exact historical report; inspect numeric/decoder differences.")
fresh_validated = official_evaluator.validate_predictions(LATEST_DIR / "validation_predictions.csv", VAL_DURATIONS)
if len(fresh_validated) != len(old_csv):
    raise AssertionError("CSV event count mismatch.")
for old, new in zip(old_csv, fresh_validated):
    if (old["stream_id"], old["t_start"], old["t_end"]) != (new["stream_id"], new["t_start"], new["t_end"]):
        raise AssertionError("Predicted event intervals changed.")
    np.testing.assert_allclose(old["score"], new["score"], rtol=1e-5, atol=2e-6)
np.savez_compressed(LATEST_DIR / "validation_probabilities.npz", **FRESH_VAL_PROBABILITIES)
latest_json(FRESH_REPORT, LATEST_DIR / "validation_report.json")
latest_json(raw_hashes, LATEST_DIR / "validation_raw_hashes.json")
pd.DataFrame(fresh_checks).to_csv(LATEST_DIR / "probability_parity.csv", index=False)
events = pd.read_csv(DATA_ROOT / "streams_events.csv")
type_rows = []
stream_rows = []
for sid in sorted(VAL_DURATIONS):
    ground = [g for g in VAL_GT if g["stream_id"] == sid]
    pred = [p for p in fresh_validated if p["stream_id"] == sid]
    stream_rows.append({"stream_id": sid, **metric_row("ensemble35", official_evaluator.evaluate(ground, pred, {sid: VAL_DURATIONS[sid]}))})
    for theta in [.3, .5]:
        matched = official_evaluator._match_stream(ground, pred, theta)
        used = {pair[1] for pair in matched["pairs"]}
        for i, g in enumerate(matched["scored"]):
            found = events.loc[events["stream_id"].eq(sid) & np.isclose(events["t_start"], g["t_start"], rtol=0, atol=1e-7) &
                               np.isclose(events["t_end"], g["t_end"], rtol=0, atol=1e-7)]
            if len(found) != 1:
                raise ValueError("Ambiguous type metadata.")
            type_rows.append({"tiou": theta, "fall_type": found.iloc[0]["fall_type"], "tp": int(i in used)})
recall = pd.DataFrame(type_rows).groupby(["tiou", "fall_type"], as_index=False).agg(evaluable=("tp", "size"), tp=("tp", "sum"))
recall["fn"] = recall["evaluable"] - recall["tp"]
recall["recall"] = recall["tp"] / recall["evaluable"]
recall.to_csv(LATEST_DIR / "recall_by_type.csv", index=False)
pd.DataFrame(stream_rows).to_csv(LATEST_DIR / "metrics_by_stream.csv", index=False)
LATEST_VERIFIED = True
display(pd.DataFrame(fresh_checks))
display(pd.DataFrame([metric_row("baseline_latest_ensemble35", FRESH_REPORT)]).round(5))
print(recall.round(4).to_string(index=False))
print(f"FULL VALIDATION PASS | {time.perf_counter() - started:.1f} s including cache | optimizer steps: 0")
