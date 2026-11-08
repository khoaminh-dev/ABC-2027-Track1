"""Official development comparison, post-hoc diagnostics and immutable manifest."""
ARMS = {
    "anchor_083204": (mr_rank_anchors(ANCHORS), []),
    "anchor_plus_all_six_oof_rescue": mr_apply(ANCHORS, VAL_RESCUES, VAL_UTILITY, float("-inf")),
    "anchor_plus_selected_six_oof_rescue": mr_apply(ANCHORS, VAL_RESCUES, VAL_UTILITY, S6_THRESHOLD),
}
REPORTS, rows = {}, []
for name, (predictions, decisions) in ARMS.items():
    path = S6_DIR / f"{name}.csv"
    pd.DataFrame(predictions, columns=["stream_id", "t_start", "t_end", "score"]).to_csv(path, index=False)
    validated = official_evaluator.validate_predictions(path, VAL_DURATIONS)
    report = official_evaluator.evaluate(VAL_GT, validated, VAL_DURATIONS)
    REPORTS[name] = report
    ign_json_save(report, S6_DIR / f"{name}_report.json")
    if decisions:
        pd.DataFrame(decisions).to_csv(S6_DIR / f"{name}_decisions.csv", index=False)
    rows.append({**mr_result_row(name, report), "events": len(predictions),
                 "accepted_rescues": sum(d.get("decision") == "accepted" for d in decisions)})
if REPORTS["anchor_083204"] != ANCHOR_REPORT:
    raise AssertionError("Anchor score changed")

def s6_gt_status(predictions):
    rows, _ = ef_gt_status(predictions, VAL_GT, VAL_DURATIONS, official_evaluator)
    return {(r["stream_id"], r["tiou"], r["t_start"], r["t_end"]): r["tp"] for r in rows}

anchor_status = s6_gt_status(ARMS["anchor_083204"][0])
transitions = []
for name, (predictions, _) in ARMS.items():
    status = s6_gt_status(predictions)
    lost = [key for key, value in anchor_status.items() if value and not status[key]]
    if lost:
        raise AssertionError(f"{name} lost anchor TP")
    for key, before in anchor_status.items():
        after = status[key]
        transitions.append({"candidate": name, "stream_id": key[0], "tiou": key[1],
                            "t_start": key[2], "t_end": key[3], "anchor_tp": before,
                            "candidate_tp": after,
                            "transition": "gained_TP" if after > before else
                                          "kept_TP" if after else "still_FN"})
TRANSITIONS = pd.DataFrame(transitions)
TRANSITIONS.to_csv(S6_DIR / "all_gt_transitions.csv", index=False)
RESULTS = pd.DataFrame(rows)
anchor_score = ANCHOR_REPORT["ranking_score"]["f1_mean"]
RESULTS["delta_vs_anchor_pp"] = 100 * (RESULTS.mean_event_f1 - anchor_score)
RESULTS.to_csv(S6_DIR / "all_results.csv", index=False)
print("=== DEVELOPMENT — SIX-MEMBER OOF SELECTOR ===")
display(RESULTS.round(5))
display(TRANSITIONS.groupby(["candidate", "tiou", "transition"]).size().rename("events").reset_index())

# Labels below are revealed only after every prediction/config is frozen: diagnostic, never tuning.
VAL_MARGINAL = mr_marginal_targets(ANCHORS, VAL_RESCUES, VAL_GT, VAL_DURATIONS, official_evaluator)
decision_map = {d["proposal"]: d for d in ARMS["anchor_plus_selected_six_oof_rescue"][1]}
posthoc = pd.DataFrame([{**event, **target, "predicted_gain": VAL_GAIN[i],
                         "predicted_fp": VAL_FP[i], "marginal_utility": VAL_UTILITY[i],
                         "decision": decision_map[i]["decision"]}
                        for i, (event, target) in enumerate(zip(VAL_RESCUES, VAL_MARGINAL))])
posthoc.to_csv(S6_DIR / "validation_candidate_outcomes_POSTHOC.csv", index=False)
display(posthoc.groupby("decision").agg(proposals=("stream_id", "size"),
    tp_at_03=("gain@0.3", "sum"), fp_at_03=("fp@0.3", "sum"),
    predicted_gain=("predicted_gain", "mean"), predicted_fp=("predicted_fp", "mean")).reset_index().round(4))

best_new = max([name for name in ARMS if name != "anchor_083204"],
               key=lambda name: mr_official_key(REPORTS[name]))
best_overall = max(ARMS, key=lambda name: mr_official_key(REPORTS[name]))
verdict = ("Development improved; do not claim independent test improvement."
           if REPORTS[best_new]["ranking_score"]["f1_mean"] > anchor_score
           else "Did not beat the frozen 0.83204 anchor; keep the anchor.")
report_text = f"""# Six-member OOF marginal selector

Status COMPLETE. Frozen anchor **{anchor_score:.8f}**. Best new `{best_new}` =
**{REPORTS[best_new]['ranking_score']['f1_mean']:.8f}**. Best overall `{best_overall}`.

## Protocol
- Four old and two context members per train fold; 12 new models plus six reused notebook-05 models.
- Fixed epoch 20, no held-fold/validation checkpoint selection.
- Exact `blend_rescue_dual_moderate` OOF anchor; marginal official TP/FP/ignored targets.
- Symmetric six-member agreement/disagreement features; no source, subtype, stream ID or absolute time.
- Selector/config serialized before validation probabilities were loaded.

## Development results
```
{RESULTS.round(5).to_string(index=False)}
```

## Verdict and limits
{verdict}
All original anchor TP at .1/.3/.5/.7 are preserved by construction. Stream OOF is not
source-disjoint; repeated source recordings can cross folds. Epoch-20 OOF models approximate but do
not exactly reproduce validation-selected epochs of the historical members. Validation has been
inspected repeatedly, so this remains development evidence, not an independent test estimate.
One split, one fold assignment, 186 train and 67 validation evaluable events; no significance claim.
Offline/noncausal; boundary offset is not online alarm latency. No automatic promotion/submission.
"""
(S6_DIR / "REPORT.md").write_text(report_text, encoding="utf-8")
ign_json_save({"status": "COMPLETE", "anchor_mean_event_f1": anchor_score,
               "best_new": best_new,
               "best_new_mean_event_f1": REPORTS[best_new]["ranking_score"]["f1_mean"],
               "best_overall": best_overall, "anchor_matches_preserved_all_thresholds": True,
               "development_only": True, "automatic_promotion": False}, S6_DIR / "completion.json")
ign_json_save({"sha256": {path.relative_to(S6_DIR).as_posix(): ign_file_sha(path)
                           for path in sorted(S6_DIR.rglob("*"))
                           if path.is_file() and path.name != "output_manifest.json"}},
              S6_DIR / "output_manifest.json")
print("COMPLETE | anchor", anchor_score, "| best new", best_new,
      REPORTS[best_new]["ranking_score"]["f1_mean"])
print(verdict)
print("Artifacts:", S6_DIR)
