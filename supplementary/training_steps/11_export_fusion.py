"""Label-free event fusion. No GT, fall type or source metadata is accepted."""
EF_DECODERS = {
    "D08": {"high_threshold": .35, "low_threshold": .2, "merge_gap_s": .2, "min_duration_s": .6,
            "score": "mean_probability_over_final_interval"},
    "E35": {"high_threshold": .8, "low_threshold": .3, "merge_gap_s": .4, "min_duration_s": .2,
            "score": "mean_probability_over_final_interval"},
}
EF_DECISION_COLUMNS = ["candidate", "stream_id", "proposal_index", "t_start", "t_end", "duration_s",
    "raw_context_score", "ranking_score", "decision", "anchor_overlap", "gate_pass",
    "member0_pmax", "member1_pmax", "member0_fraction_strong", "member1_fraction_strong",
    "member0_fraction_moderate", "member1_fraction_moderate"]


def ef_apply_selected(families, context_members, selected, rate=50.):
    """Deployment postprocessor: accepts probabilities only, never labels."""
    ef_validate_inputs(families, context_members)
    if rate != 50.:
        raise ValueError("Expected 50 Hz")
    controls = {"old__E35": ("old", "E35"), "context__D08": ("context", "D08"), "blend__E35": ("blend", "E35")}
    if selected in controls:
        family, decoder = controls[selected]
        return [e for sid, p in sorted(families[family].items())
                for e in decode_probabilities(p, sid, rate, EF_DECODERS[decoder])], []
    plan = [policy for policy in ef_plan() if policy["id"] == selected]
    if len(plan) != 1:
        raise ValueError("Unknown selected candidate")
    return ef_predictions(families, context_members, plan[0], rate)


def ef_plan():
    return [{"id": f"{anchor}_rescue_{gate}", "anchor": anchor, "gate": gate,
             "strong_threshold": .8, "moderate_threshold": .35, "min_member_fraction": .2,
             "overlap_rule": "reject_any_positive_overlap_with_anchor_or_accepted_context",
             "anchor_decoder": "E35", "context_decoder": "D08", "score_rule": "anchor_rank_above_context"}
            for anchor in ["old", "blend"] for gate in ["none", "single_strong", "dual_moderate"]]


def ef_validate_inputs(families, context_members):
    if set(families) != {"old", "context", "blend"} or len(context_members) != 2:
        raise ValueError("Expected old/context/blend and exactly two context members")
    keys = set(families["old"])
    if not keys or any(set(p) != keys for p in list(families.values()) + list(context_members)):
        raise ValueError("Probability stream keys mismatch")
    for sid in keys:
        n = len(families["old"][sid])
        for p in list(families.values()) + list(context_members):
            a = np.asarray(p[sid])
            if n < 1 or a.shape != (n,) or not np.isfinite(a).all() or ((a < 0) | (a > 1)).any():
                raise ValueError("Invalid probability array")


def ef_predictions(families, context_members, policy, rate=50.):
    ef_validate_inputs(families, context_members)
    if policy not in ef_plan():
        raise ValueError("Policy is not in the locked plan")
    if rate != 50.:
        raise ValueError("Expected 50 Hz")
    predictions, decisions = [], []
    for sid in sorted(families["old"]):
        anchor = decode_probabilities(families[policy["anchor"]][sid], sid, rate, EF_DECODERS["E35"])
        proposals = decode_probabilities(families["context"][sid], sid, rate, EF_DECODERS["D08"])
        # Distinct ranking scores preserve the original stable descending order,
        # including ties, and always outrank new context events. NOT calibrated p.
        order = sorted(range(len(anchor)), key=lambda i: anchor[i]["score"], reverse=True)
        rank_score = {idx: .5 + .5 * (len(anchor) - rank) / (len(anchor) + 1) for rank, idx in enumerate(order)}
        for i, event in enumerate(anchor):
            predictions.append({**event, "score": rank_score[i]})
        accepted = []
        for proposal_index in sorted(range(len(proposals)), key=lambda i: proposals[i]["score"], reverse=True):
            event = proposals[proposal_index]
            a = max(0, math.ceil(event["t_start"] * rate - 1e-7))
            b = min(len(families["context"][sid]), math.ceil(event["t_end"] * rate - 1e-7))
            if b <= a:
                raise ValueError("Empty proposal interval")
            max_p = [float(p[sid][a:b].max()) for p in context_members]
            strong = [float((p[sid][a:b] >= policy["strong_threshold"]).mean()) for p in context_members]
            moderate = [float((p[sid][a:b] >= policy["moderate_threshold"]).mean()) for p in context_members]
            overlap_anchor = any(min(event["t_end"], q["t_end"]) > max(event["t_start"], q["t_start"]) for q in anchor)
            overlap_added = any(min(event["t_end"], q["t_end"]) > max(event["t_start"], q["t_start"]) for q in accepted)
            gate_pass = (policy["gate"] == "none" or
                         policy["gate"] == "single_strong" and max(strong) >= policy["min_member_fraction"] or
                         policy["gate"] == "dual_moderate" and min(moderate) >= policy["min_member_fraction"])
            reason = "anchor_overlap" if overlap_anchor else "added_context_overlap" if overlap_added else "support_gate_failed" if not gate_pass else "accepted"
            decision = {"candidate": policy["id"], "stream_id": sid, "proposal_index": proposal_index,
                        "t_start": event["t_start"], "t_end": event["t_end"], "duration_s": event["t_end"] - event["t_start"],
                        "raw_context_score": event["score"], "ranking_score": .49 * event["score"], "decision": reason,
                        "anchor_overlap": overlap_anchor, "gate_pass": bool(gate_pass),
                        "member0_pmax": max_p[0], "member1_pmax": max_p[1],
                        "member0_fraction_strong": strong[0], "member1_fraction_strong": strong[1],
                        "member0_fraction_moderate": moderate[0], "member1_fraction_moderate": moderate[1]}
            decisions.append(decision)
            if reason == "accepted":
                accepted.append(event)
                predictions.append({**event, "score": decision["ranking_score"]})
    return predictions, decisions


def ef_official_order(report):
    r = report["ranking_score"]
    return (r["f1_mean"], -float(r["start_error_median_abs"] if r["start_error_median_abs"] is not None else math.inf),
            -float(r["false_alarms_per_hour"] if r["false_alarms_per_hour"] is not None else math.inf))


def ef_gt_status(predictions, ground, durations, evaluator):
    rows, boundary_rows = [], []
    for sid in sorted(durations):
        gt = [g for g in ground if g["stream_id"] == sid]
        pred = [p for p in predictions if p["stream_id"] == sid]
        for theta in [.1, .3, .5, .7]:
            matched = evaluator._match_stream(gt, pred, theta)
            pairs = {j: (i, tiou) for i, j, tiou in matched["pairs"]}
            for j, g in enumerate(matched["scored"]):
                p = matched["predictions"][pairs[j][0]] if j in pairs else None
                rows.append({"stream_id": sid, "tiou": theta, "t_start": g["t_start"], "t_end": g["t_end"], "tp": int(j in pairs)})
                if p is not None:
                    boundary_rows.append({"stream_id": sid, "tiou": theta, "t_start": g["t_start"], "t_end": g["t_end"],
                                          "pred_start": p["t_start"], "pred_end": p["t_end"], "matched_tiou": pairs[j][1]})
    return rows, boundary_rows

def latest_average(items, weights):
    if len(items) != len(weights) or not np.isclose(sum(weights), 1):
        raise ValueError("Invalid ensemble weights")
    keys = set(items[0])
    if any(set(item) != keys for item in items):
        raise ValueError("Member probability stream mismatch")
    return {sid: sum(w*item[sid].astype(np.float64) for item, w in zip(items, weights)).astype(np.float32) for sid in sorted(keys)}

old_items = [RETRAIN_PROBABILITIES[p["run_id"]] for p in RETRAIN_PLAN]
context_items = [LATEST_CONTEXT_RUNS[f"context_s{seed}"]["probabilities"] for seed in [2027, 3407]]
LATEST_FAMILIES = {"old": latest_average(old_items, [.25]*4),
                   "context": latest_average(context_items, [.5]*2),
                   "blend": latest_average(old_items + context_items, [.1875]*4 + [.125]*2)}
LATEST_POLICY = next(p for p in ef_plan() if p["id"] == "blend_rescue_dual_moderate")
LATEST_REPORTS, LATEST_PREDICTIONS = {}, {}
controls = {"old__E35": ("old", LATEST_E35), "context__D08": ("context", LATEST_D08), "blend__E35": ("blend", LATEST_E35)}
for name, (family, decoder) in controls.items():
    predictions_control = [e for sid, p in sorted(LATEST_FAMILIES[family].items()) for e in decode_probabilities(p, sid, RATE_HZ, decoder)]
    report_control = write_and_score_events(predictions_control, VAL_GT, VAL_DURATIONS, LATEST_DIR / f"{name}.csv")
    LATEST_REPORTS[name] = report_control
    LATEST_PREDICTIONS[name] = official_evaluator.validate_predictions(LATEST_DIR / f"{name}.csv", VAL_DURATIONS)
latest_predictions, LATEST_DECISIONS = ef_predictions(LATEST_FAMILIES, context_items, LATEST_POLICY)
LATEST_REPORT = write_and_score_events(latest_predictions, VAL_GT, VAL_DURATIONS, LATEST_DIR / "latest_validation_predictions.csv")
LATEST_VALIDATED = official_evaluator.validate_predictions(LATEST_DIR / "latest_validation_predictions.csv", VAL_DURATIONS)
LATEST_REPORTS["blend_rescue_dual_moderate"] = LATEST_REPORT
LATEST_PREDICTIONS["blend_rescue_dual_moderate"] = LATEST_VALIDATED

# Anchor events keep both their TP state and assigned interval at all official report thresholds.
for theta in [.1, .3, .5, .7]:
    for sid in sorted(VAL_DURATIONS):
        ground = [g for g in VAL_GT if g["stream_id"] == sid]
        anchor = [p for p in LATEST_PREDICTIONS["blend__E35"] if p["stream_id"] == sid]
        fused = [p for p in LATEST_VALIDATED if p["stream_id"] == sid]
        before = official_evaluator._match_stream(ground, anchor, theta)
        after = official_evaluator._match_stream(ground, fused, theta)
        def assignments(result):
            return {j: (result["predictions"][i]["t_start"], result["predictions"][i]["t_end"]) for i,j,_ in result["pairs"]}
        a, b = assignments(before), assignments(after)
        if any(b.get(gt_index) != interval for gt_index, interval in a.items()):
            raise AssertionError("Event rescue changed an anchor GT assignment")

rows = [metric_row(name, report) for name, report in LATEST_REPORTS.items()]
LATEST_RESULTS = pd.DataFrame(rows)
LATEST_RESULTS["delta_vs_historical_083204_pp"] = 100*(LATEST_RESULTS["mean_event_f1"] - .8320395738203957)
LATEST_RESULTS.to_csv(LATEST_DIR / "development_results.csv", index=False)
pd.DataFrame(LATEST_DECISIONS).to_csv(LATEST_DIR / "context_proposal_decisions.csv", index=False)
print("=== LATEST TRAIN-FROM-SCRATCH + EVENT RESCUE — DEVELOPMENT ===")
display(LATEST_RESULTS[["source","mean_event_f1","delta_vs_historical_083204_pp","f1@0.1","f1@0.3","f1@0.5","tp@0.3","fp@0.3","fn@0.3"]].round(5))
actual = LATEST_REPORT["ranking_score"]["f1_mean"]
print(f"Kết quả train lần này: {actual:.5f} | mốc recipe trước: 0.83204 | không ép điểm hoặc epoch.")

LATEST_BUNDLE = LATEST_DIR / "selected_pipeline"
LATEST_BUNDLE.mkdir(exist_ok=True)
export_members = []
sources = [(RETRAIN_DIR / p["run_id"] / "best.pt", "old", .1875) for p in RETRAIN_PLAN]
sources += [(LATEST_CONTEXT_RUNS[f"context_s{s}"]["path"], "context", .125) for s in [2027, 3407]]
for index, (source, family, weight) in enumerate(sources):
    target = LATEST_BUNDLE / f"member_{index:02d}.pt"
    pending = target.with_suffix(".pending")
    shutil.copyfile(source, pending)
    if ign_file_sha(pending) != ign_file_sha(source):
        raise IOError("Checkpoint export checksum mismatch")
    pending.replace(target)
    checkpoint = torch.load(target, map_location="cpu", weights_only=True)
    export_members.append({"checkpoint": target.name, "family": family, "weight": weight,
                           "epoch": checkpoint["epoch"], "model_sha256": checkpoint["model_sha256"],
                           "sha256": ign_file_sha(target)})

np.savez_compressed(LATEST_BUNDLE / "validation_family_probabilities.npz",
                    **{f"{family}__{sid}": p for family, values in LATEST_FAMILIES.items() for sid,p in values.items()})
shutil.copyfile(LATEST_DIR / "latest_validation_predictions.csv", LATEST_BUNDLE / "validation_predictions.csv")
shutil.copyfile(DATA_ROOT / "src/abc2027/evaluate.py", LATEST_BUNDLE / "evaluate.py")
(LATEST_BUNDLE / "inference.py").write_text(LATEST_INFERENCE_SOURCE, encoding="utf-8")
LATEST_PIPELINE = {"version": "context_state_bundle_v1", "candidate": "latest_blend_rescue_dual_moderate",
    "members": export_members, "decoder": LATEST_E35, "report": LATEST_REPORT,
    "event_fusion": {"candidate": "blend_rescue_dual_moderate", "policy": LATEST_POLICY,
                     "anchor": "75% old + 25% context, E35", "proposal": "context mean, D08"},
    "context_spec": CTX_FEATURE_SPEC, "context_scaler": CTX_SCALER, "context_names": CTX_NAMES,
    "train_rms": TRAIN_RMS.tolist(), "preprocess": {k:v for k,v in PREPROCESS.items() if k != "cache_dir"},
    "evaluator_sha256": ign_file_sha(DATA_ROOT / "src/abc2027/evaluate.py"),
    "implementation_sha256": LATEST_IMPLEMENTATION_SHA256, "optimizer_steps_event_fusion": 0,
    "development_only": True, "ignore_flagged": True, "historical_recipe_reference": .8320413436692506}
ign_json_save(LATEST_PIPELINE, LATEST_BUNDLE / "pipeline.json")
restore = '''from pathlib import Path
import importlib.util
BUNDLE = Path(__BUNDLE__)
spec = importlib.util.spec_from_file_location("latest083", BUNDLE / "inference.py")
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
loaded = module.ctx_load_bundle(BUNDLE)
print("Loaded:", loaded["pipeline"]["candidate"], "| six checkpoints | no training")
# Khi test H5 chính thức tồn tại, bỏ comment; không cần GT và không tự gửi submission:
# module.latest_predict_folder(loaded, Path("/content/drive/MyDrive/ABC2027/data_abc/streams/test"), BUNDLE / "test_submission.csv")
'''.replace("__BUNDLE__", repr(str(LATEST_BUNDLE)))
ign_json_save({"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
               "cells":[{"cell_type":"markdown","id":"intro","metadata":{},"source":["# Restore latest 0.83 recipe\nNạp sáu checkpoint và inference hoàn chỉnh; không train.\n"]},
                        {"cell_type":"code","id":"restore","metadata":{},"execution_count":None,"outputs":[],"source":restore.splitlines(True)}]},
              LATEST_BUNDLE / "RESTORE_LATEST.ipynb")
ign_json_save({"sha256": {p.name: ign_file_sha(p) for p in sorted(LATEST_BUNDLE.iterdir())
                           if p.is_file() and p.name != "artifact_manifest.json"}}, LATEST_BUNDLE / "artifact_manifest.json")

# Independent loader verification (without another expensive H5 pass).
spec = importlib.util.spec_from_file_location("latest_export", LATEST_BUNDLE / "inference.py")
latest_export = importlib.util.module_from_spec(spec); spec.loader.exec_module(latest_export)
loaded = latest_export.ctx_load_bundle(LATEST_BUNDLE, device=str(DEVICE))
if len(loaded["networks"]) != 6 or sum(network.use_context for network, _ in loaded["networks"]) != 2:
    raise AssertionError("Exported six-member composition changed")
del loaded; torch.cuda.empty_cache()
report_md = f'''# Latest event-rescue training report

- Actual development mean event F1: **{actual:.8f}**.
- Historical same-recipe reference: **0.83203957**; delta: **{100*(actual-.8320395738203957):+.5f} pp**.
- Four old CNN–TCN + two context CNN–TCN were trained from random initialization/resumed only within this study.
- Final blend weights: old 4×0.1875, context 2×0.125. Anchor E35; independent context D08 proposals; dual-moderate gate.
- Validation was not used in loss, sampling or scaler, but was used for checkpoint selection and repeated development decisions.
- This is not independent test evidence. CUDA adaptive pooling may prevent exact bitwise/score reproduction.
- `development_results.csv`, member histories, proposal decisions, recipe, checkpoints, evaluator, inference and hashes are retained.
'''
(LATEST_DIR / "REPORT.md").write_text(report_md, encoding="utf-8")
ign_json_save({"status":"COMPLETE", "actual_development_mean_event_f1":actual,
               "historical_reference":.8320395738203957, "six_member_reload":"PASS",
               "raw_h5_test_inference_run":False, "submission_sent":False}, LATEST_DIR / "completion.json")
print("COMPLETE | bundle reload PASS | không gửi submission")
print("Report:", LATEST_DIR / "REPORT.md")
print("Restore:", LATEST_BUNDLE / "RESTORE_LATEST.ipynb")
