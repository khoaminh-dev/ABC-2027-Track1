from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from google.colab import drive

if not Path("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")
AUDIT_STUDY_DIR = Path(globals().get("AUDIT_STUDY_DIR", globals().get("STUDY_DIR",
    "/content/drive/MyDrive/ABC2027/training_studies/cnn_tcn_scratch_sweep_v1_7bb23c170d05b8e2")))
AUDIT_DATA_ROOT = Path(globals().get("AUDIT_DATA_ROOT", "/content/drive/MyDrive/ABC2027/data_abc"))
AUDIT_BASELINE_DIR = Path(globals().get("AUDIT_BASELINE_DIR", globals().get("BASELINE_REFERENCE_DIR",
    "/content/drive/MyDrive/ABC2027/training_reports/20261021T102934_656346Z/baseline_20261021T121809_411669Z")))
AUDIT_OUTPUT_ROOT = Path(globals().get("AUDIT_OUTPUT_ROOT", "/content/drive/MyDrive/ABC2027/audit_reports"))
if not AUDIT_OUTPUT_ROOT.resolve().is_relative_to(Path("/content/drive/MyDrive").resolve()):
    raise ValueError("Audit output phải nằm trên Drive.")
MA_DIR = AUDIT_OUTPUT_ROOT / ("winner_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
MA_DIR.mkdir(parents=True, exist_ok=False)
ma_sources = {}


def ma_track(path):
    path = Path(path)
    ma_sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def ma_json(path):
    return json.loads(ma_track(path).read_text(encoding="utf-8"))


def ma_child(root, name):
    path = (Path(root) / name).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Artifact path nằm ngoài thư mục được chỉ định.")
    return path


ma_spec = importlib.util.spec_from_file_location("winner_audit_evaluator", ma_track(AUDIT_DATA_ROOT / "src/abc2027/evaluate.py"))
ma_eval = importlib.util.module_from_spec(ma_spec)
ma_spec.loader.exec_module(ma_eval)
ma_rate = float(ma_eval.RATE_HZ)
ma_study_spec = ma_json(AUDIT_STUDY_DIR / "study.json")
ma_export = ma_json(AUDIT_STUDY_DIR / "selected_pipeline/pipeline.json")
ma_search_dir = AUDIT_STUDY_DIR / "decoder_ensemble_search"
ma_search_spec = ma_json(ma_search_dir / "search_spec.json")
ma_leaderboard = pd.read_csv(ma_track(ma_search_dir / "leaderboard.csv"))
ma_runs = [row["run_id"] for row in ma_study_spec["plan"]]
ma_manifests = {name: ma_json(ma_child(AUDIT_STUDY_DIR, name) / "manifest.json") for name in ma_runs}
ma_reference_manifest = ma_json(AUDIT_BASELINE_DIR / "manifest.json")
ma_frames = {r["stream_id"]: int(r["frames"]) for r in ma_reference_manifest["metadata"]["streams"] if r["split"] == "val"}
ma_durations = {sid: n / ma_rate for sid, n in ma_frames.items()}
for ma_manifest in [ma_reference_manifest, *ma_manifests.values()]:
    for ma_name, ma_digest in ma_manifest["metadata"]["source_sha256"].items():
        if hashlib.sha256(ma_child(AUDIT_DATA_ROOT, ma_name).read_bytes()).hexdigest() != ma_digest:
            raise ValueError(f"Data/evaluator không khớp artifact: {ma_name}")
    ma_current_frames = {r["stream_id"]: int(r["frames"]) for r in ma_manifest["metadata"]["streams"] if r["split"] == "val"}
    if ma_current_frames != ma_frames:
        raise ValueError("Validation stream/frame counts khác nhau.")
ma_events = pd.read_csv(ma_track(AUDIT_DATA_ROOT / "streams_events.csv"))
ma_ground_all = ma_eval.load_ground_truth(AUDIT_DATA_ROOT / "streams_events.csv", ignore_flagged=True)
if len(ma_events) != len(ma_ground_all):
    raise AssertionError("GT row count mismatch.")
ma_ground = []
for ma_i, ma_gt in enumerate(ma_ground_all):
    ma_row = ma_events.iloc[ma_i]
    if ma_row["stream_id"] != ma_gt["stream_id"] or not np.allclose([ma_row["t_start"], ma_row["t_end"]], [ma_gt["t_start"], ma_gt["t_end"]], rtol=0, atol=1e-8):
        raise AssertionError("Metadata GT không cùng thứ tự evaluator.")
    if ma_gt["stream_id"] in ma_frames:
        ma_ground.append({**ma_gt, "gt_id": f"gt_{ma_i:04d}", "event_id": str(ma_row.get("event_id", "")),
                          "fall_type": str(ma_row.get("fall_type", "unknown")), "dataset": str(ma_row.get("dataset", "unknown"))})
ma_gt_meta = pd.DataFrame(ma_ground)[["gt_id", "event_id", "fall_type", "dataset"]]
ma_d08 = {"high_threshold": .35, "low_threshold": .20, "merge_gap_s": .20, "min_duration_s": .60,
          "score": "mean_probability_over_final_interval", "status": "audit_fixed_D08"}


def ma_probs(path):
    with np.load(ma_track(path), allow_pickle=False) as saved:
        if set(saved.files) != set(ma_frames):
            raise ValueError("Probability streams mismatch.")
        values = {sid: saved[sid].copy() for sid in sorted(saved.files)}
    for sid, p in values.items():
        if p.shape != (ma_frames[sid],) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError(f"Probability không hợp lệ: {sid}")
    return values


def ma_order(report):
    r = report["ranking_score"]
    return (r["f1_mean"], -(r["start_error_median_abs"] if r["start_error_median_abs"] is not None else float("inf")),
            -(r["false_alarms_per_hour"] if r["false_alarms_per_hour"] is not None else float("inf")))


def ma_score(name, probabilities, decoder, expected=None, saved_csv=None):
    predictions = [p for sid, values in sorted(probabilities.items()) for p in ma_decode(values, sid, ma_rate, decoder)]
    path = MA_DIR / f"{name}_predictions.csv"
    pd.DataFrame(predictions, columns=["stream_id", "t_start", "t_end", "score"]).to_csv(path, index=False)
    predictions = ma_eval.validate_predictions(path, ma_durations)
    report = ma_eval.evaluate(ma_ground, predictions, ma_durations)
    if expected is not None:
        ma_assert_same(report, expected)
    if saved_csv is not None:
        old = ma_eval.validate_predictions(ma_track(saved_csv), ma_durations)
        ma_assert_same(predictions, old, "prediction_csv")
    for i, p in enumerate(predictions):
        p["pred_id"] = f"pred_{i:04d}"
    (MA_DIR / f"{name}_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return {"probabilities": probabilities, "decoder": decoder, "predictions": predictions, "report": report}


ma_run_probs = {name: ma_probs(ma_child(AUDIT_STUDY_DIR, name) / "best_val_probabilities.npz") for name in ma_runs}
ma_singles = {name: ma_json(ma_child(ma_search_dir, name) / "best.json") for name in ma_runs}
ma_best_single = max(ma_runs, key=lambda name: ma_order(ma_singles[name]["report"]))
ma_names = list(dict.fromkeys([ma_export["candidate"], "ensemble_34", "ensemble_35", "ensemble_05", ma_best_single]))
ma_candidates, ma_ablations, ma_config_rows, ma_cost_rows = {}, [], [], []
ma_base_p = ma_probs(AUDIT_BASELINE_DIR / "best_val_probabilities.npz")
ma_base_summary = ma_json(AUDIT_BASELINE_DIR / "summary.json")
ma_candidates["baseline_D00"] = ma_score("baseline_D00", ma_base_p, ma_base_summary["decoder"],
    ma_json(AUDIT_BASELINE_DIR / "best_val_report.json"), AUDIT_BASELINE_DIR / "best_val_predictions.csv")
ma_candidates["baseline_D08"] = ma_score("baseline_D08", ma_base_p, ma_d08)
for ma_name, ma_p in ma_run_probs.items():
    ma_fixed = ma_score(ma_name + "_D08", ma_p, ma_d08)
    ma_best = ma_score(ma_name + "_tuned", ma_p, ma_singles[ma_name]["decoder"], ma_singles[ma_name]["report"],
                       ma_search_dir / ma_name / "val_predictions.csv")
    ma_ablations.append({"candidate": ma_name, "kind": "single", "D08_mean_f1": ma_fixed["report"]["ranking_score"]["f1_mean"],
        "tuned_mean_f1": ma_best["report"]["ranking_score"]["f1_mean"],
        "decoder_gain_pp": 100 * (ma_best["report"]["ranking_score"]["f1_mean"] - ma_fixed["report"]["ranking_score"]["f1_mean"])})
for ma_name in ma_names:
    ma_best = ma_json(ma_child(ma_search_dir, ma_name) / "best.json")
    ma_members, ma_weights = ma_best["members"], ma_best["weights"]
    if len(ma_members) != len(ma_weights) or len(set(ma_members)) != len(ma_members) or not np.isfinite(ma_weights).all() or min(ma_weights) < 0 or not np.isclose(sum(ma_weights), 1):
        raise ValueError("Ensemble weights/members không hợp lệ.")
    ma_p = {sid: sum(w * ma_run_probs[m][sid].astype(np.float64) for m, w in zip(ma_members, ma_weights)).astype(np.float32) for sid in ma_frames}
    ma_candidates[ma_name] = ma_score(ma_name, ma_p, ma_best["decoder"], ma_best["report"], ma_search_dir / ma_name / "val_predictions.csv")
    if ma_name == ma_export["candidate"]:
        ma_assert_same(ma_best["report"], ma_export["report"], "export_report")
        ma_export_p = ma_probs(AUDIT_STUDY_DIR / "selected_pipeline/validation_probabilities.npz")
        for sid in ma_frames:
            np.testing.assert_array_equal(ma_p[sid], ma_export_p[sid])
    if ma_name not in ma_runs:
        ma_fixed = ma_score(ma_name + "_D08", ma_p, ma_d08)
        ma_ablations.append({"candidate": ma_name, "kind": "ensemble", "D08_mean_f1": ma_fixed["report"]["ranking_score"]["f1_mean"],
            "tuned_mean_f1": ma_best["report"]["ranking_score"]["f1_mean"],
            "decoder_gain_pp": 100 * (ma_best["report"]["ranking_score"]["f1_mean"] - ma_fixed["report"]["ranking_score"]["f1_mean"])})
    ma_config_rows.append({"candidate": ma_name, "members": "+".join(ma_members), "weights": json.dumps(ma_weights),
        **{k: ma_best["decoder"][k] for k in ["high_threshold", "low_threshold", "merge_gap_s", "min_duration_s"]},
        "f1_full_precision": repr(ma_best["report"]["ranking_score"]["f1_mean"]),
        "start_median_full_precision": repr(ma_best["report"]["ranking_score"]["start_error_median_abs"]),
        "fa_hour_full_precision": repr(ma_best["report"]["ranking_score"]["false_alarms_per_hour"])})
    ma_cost_rows.append({"candidate": ma_name, "n_models": len(ma_members),
        "total_parameters": sum(int(ma_manifests[m]["parameters"]) for m in ma_members),
        "checkpoint_mib": sum((AUDIT_STUDY_DIR / m / "best.pt").stat().st_size for m in ma_members) / 2**20,
        "measured_inference_seconds": None, "measured_peak_vram_mib": None})
print("Artifact audit: PASS | không train, không inference CIR, không tuning decoder mới")

ma_metrics = pd.DataFrame([ma_metric(name, c["report"]) for name, c in ma_candidates.items()])
ma_gt_tables, ma_pred_tables, ma_pairs, ma_stream_tables = [], [], [], []
for ma_name, ma_c in ma_candidates.items():
    for ma_theta in [.3, .5, .7]:
        g, p, pairs, streams = ma_tables(ma_eval, ma_ground, ma_c["predictions"], ma_durations, ma_c["probabilities"], ma_c["decoder"], ma_rate, ma_theta)
        g = g.merge(ma_gt_meta, on="gt_id", validate="many_to_one")
        for table, collection in [(g, ma_gt_tables), (p, ma_pred_tables), (pairs, ma_pairs), (streams, ma_stream_tables)]:
            collection.append(table.assign(candidate=ma_name, tiou_threshold=ma_theta))
ma_g = pd.concat(ma_gt_tables, ignore_index=True)
ma_p = pd.concat(ma_pred_tables, ignore_index=True)
ma_pair = pd.concat(ma_pairs, ignore_index=True)
ma_stream = pd.concat(ma_stream_tables, ignore_index=True)
ma_recall = ma_g.assign(tp=ma_g.status.eq("TP").astype(int)).groupby(["candidate", "tiou_threshold", "fall_type"], as_index=False).agg(evaluable=("tp", "size"), tp=("tp", "sum"))
ma_recall["fn"] = ma_recall.evaluable - ma_recall.tp
ma_recall["recall"] = ma_recall.tp / ma_recall.evaluable
ma_reasons = pd.concat([ma_g.loc[ma_g.status.eq("FN"), ["candidate", "tiou_threshold", "status", "reason"]],
                        ma_p.loc[ma_p.status.eq("FP"), ["candidate", "tiou_threshold", "status", "reason"]]]).groupby(["candidate", "tiou_threshold", "status", "reason"]).size().reset_index(name="events")
ma_boundary_rows = []
for (name, theta), group in ma_pair.groupby(["candidate", "tiou_threshold"]):
    for measure in ["start_error_s", "end_error_s", "duration_error_s"]:
        values = group[measure]
        ma_boundary_rows.append({"candidate": name, "tiou_threshold": theta, "measurement": measure,
            "matched_events": len(values), "mean_signed_s": values.mean(), "median_signed_s": values.median(),
            "mae_s": values.abs().mean(), "p90_abs_s": values.abs().quantile(.9)})
ma_boundaries = pd.DataFrame(ma_boundary_rows)
ma_transitions, ma_paired_boundaries = [], []
for ma_a, ma_b in [("baseline_D08", "ensemble_35"), ("ensemble_05", "ensemble_35"), ("ensemble_34", "ensemble_35")]:
    for ma_theta in [.3, .5, .7]:
        a = ma_g.loc[ma_g.candidate.eq(ma_a) & ma_g.tiou_threshold.eq(ma_theta)]
        b = ma_g.loc[ma_g.candidate.eq(ma_b) & ma_g.tiou_threshold.eq(ma_theta)]
        joined = a.merge(b[["gt_id", "status", "best_tiou", "p_max", "reason"]], on="gt_id", suffixes=("_a", "_b"), validate="one_to_one")
        joined["transition"] = np.select([joined.status_a.eq("TP") & joined.status_b.eq("TP"), joined.status_a.eq("FN") & joined.status_b.eq("TP"), joined.status_a.eq("TP") & joined.status_b.eq("FN")], ["kept_TP", "gained_TP", "lost_TP"], default="still_FN")
        ma_transitions.append(joined.assign(reference=ma_a, compared=ma_b))
        pa = ma_pair.loc[ma_pair.candidate.eq(ma_a) & ma_pair.tiou_threshold.eq(ma_theta)]
        pb = ma_pair.loc[ma_pair.candidate.eq(ma_b) & ma_pair.tiou_threshold.eq(ma_theta)]
        paired = pa.merge(pb, on="gt_id", suffixes=("_a", "_b"), validate="one_to_one")
        for measure in ["start_error_s", "end_error_s", "duration_error_s"]:
            ma_paired_boundaries.append({"reference": ma_a, "compared": ma_b, "tiou_threshold": ma_theta,
                "measurement": measure, "common_matched_events": len(paired),
                "reference_mae_s": paired[measure+"_a"].abs().mean(), "compared_mae_s": paired[measure+"_b"].abs().mean()})
ma_transition = pd.concat(ma_transitions, ignore_index=True)
ma_transition_counts = ma_transition.groupby(["reference", "compared", "tiou_threshold", "transition"]).size().reset_index(name="events")
ma_fp_rows = []
for ma_reference in ["baseline_D08", "ensemble_05", "ensemble_34"]:
    for row in ma_p.loc[ma_p.candidate.eq(ma_reference) & ma_p.tiou_threshold.eq(.3) & ma_p.status.eq("FP")].itertuples():
        current = ma_p.loc[ma_p.candidate.eq("ensemble_35") & ma_p.tiou_threshold.eq(.3) & ma_p.stream_id.eq(row.stream_id)].copy()
        overlaps = current.apply(lambda p: ma_eval.temporal_iou(row.t_start, row.t_end, p.t_start, p.t_end), axis=1) if len(current) else pd.Series(dtype=float)
        best = current.loc[overlaps.idxmax()] if len(overlaps) and overlaps.max() > 0 else None
        ma_fp_rows.append({"reference": ma_reference, "stream_id": row.stream_id, "pred_id": row.pred_id,
            "t_start": row.t_start, "t_end": row.t_end, "reference_reason": row.reason,
            "winner_overlap_status": best["status"] if best is not None else "NO_OVERLAP",
            "winner_pred_id": best["pred_id"] if best is not None else "", "best_overlap_tiou": float(overlaps.max()) if len(overlaps) else 0.})
ma_fp_overlap = pd.DataFrame(ma_fp_rows)
ma_status_matrix = ma_g.loc[ma_g.tiou_threshold.eq(.3)].pivot(index="gt_id", columns="candidate", values="status")
ma_common_fn_ids = ma_status_matrix.index[ma_status_matrix[["ensemble_35", "ensemble_34", "ensemble_05"]].eq("FN").all(axis=1)]
ma_common_fn = ma_g.loc[ma_g.candidate.eq("ensemble_35") & ma_g.tiou_threshold.eq(.3) & ma_g.gt_id.isin(ma_common_fn_ids)].sort_values("p_max")
ma_tie = {"candidate_34_order": list(ma_order(ma_candidates["ensemble_34"]["report"])),
          "candidate_35_order": list(ma_order(ma_candidates["ensemble_35"]["report"])),
          "same_official_order": ma_order(ma_candidates["ensemble_34"]["report"]) == ma_order(ma_candidates["ensemble_35"]["report"]),
          "same_prediction_intervals_and_scores": [{k:v for k,v in p.items() if k != "pred_id"} for p in ma_candidates["ensemble_34"]["predictions"]] == [{k:v for k,v in p.items() if k != "pred_id"} for p in ma_candidates["ensemble_35"]["predictions"]],
          "exported_candidate": ma_export["candidate"]}
ma_result_tables = {"metrics": ma_metrics, "decoder_ablation": pd.DataFrame(ma_ablations), "candidate_configs": pd.DataFrame(ma_config_rows),
    "cost_proxy_not_benchmark": pd.DataFrame(ma_cost_rows), "recall_by_type": ma_recall, "by_stream": ma_stream,
    "gt_audit": ma_g, "prediction_audit": ma_p, "matched_pairs": ma_pair, "error_reasons": ma_reasons,
    "boundaries_matched_only": ma_boundaries, "boundaries_paired_common_gt": pd.DataFrame(ma_paired_boundaries),
    "gt_transitions": ma_transition, "transition_counts": ma_transition_counts, "fp_overlap_not_identity": ma_fp_overlap,
    "common_fn": ma_common_fn}
for name, table in ma_result_tables.items():
    table.to_csv(MA_DIR / f"{name}.csv", index=False)
(MA_DIR / "tie_break.json").write_text(json.dumps(ma_tie, indent=2), encoding="utf-8")
print("=== ĐIỂM TỔNG / DECODER / CHI PHÍ CẤU TRÚC ===")
display(ma_metrics.round(5))
display(pd.DataFrame(ma_config_rows))
display(pd.DataFrame(ma_cost_rows).round(3))
print("Tie-break đầy đủ:", ma_tie)
print("=== CÙNG CHECKPOINT: D08 → DECODER ĐÃ TỐI ƯU ===")
display(pd.DataFrame(ma_ablations).sort_values("D08_mean_f1", ascending=False).round(5))
print("=== RECALL THEO LOẠI TÉ / STREAM — tIoU 0.3 ===")
display(ma_recall.loc[ma_recall.tiou_threshold.eq(.3)].round(4))
display(ma_stream.loc[ma_stream.tiou_threshold.eq(.3)].round(4))
print("=== LỖI VÀ EVENT ĐỔI TRẠNG THÁI ===")
display(ma_reasons.loc[ma_reasons.tiou_threshold.eq(.3)])
display(ma_transition_counts.loc[ma_transition_counts.tiou_threshold.isin([.3, .5])])
display(ma_common_fn[["gt_id", "stream_id", "fall_type", "t_start", "t_end", "reason", "p_max", "best_tiou"]].round(5))
display(ma_transition.loc[ma_transition.reference.eq("ensemble_05") & ma_transition.tiou_threshold.eq(.3) & ma_transition.transition.isin(["gained_TP", "lost_TP"]),
    ["gt_id", "stream_id", "fall_type", "t_start", "t_end", "transition", "reason_a", "reason_b", "p_max_a", "p_max_b"]].round(5))
display(pd.DataFrame(ma_paired_boundaries).loc[lambda t: t.tiou_threshold.eq(.3)].round(4))

ma_focus = ["baseline_D08", "ensemble_05", "ensemble_34", "ensemble_35"]
ma_colors = {"baseline_D08": "#64748b", "ensemble_05": "#d97706", "ensemble_34": "#7c3aed", "ensemble_35": "#0284c7"}
fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
for name in ma_focus:
    r = ma_candidates[name]["report"]
    axes[0].plot([.1,.3,.5,.7], [r["by_theta"][str(t)]["f1"] for t in [.1,.3,.5,.7]], "o-", label=name, color=ma_colors[name])
    axes[1].scatter(r["primary"]["false_alarms_per_hour"], r["primary"]["recall"], color=ma_colors[name], s=90)
    axes[1].annotate(name, (r["primary"]["false_alarms_per_hour"], r["primary"]["recall"]), xytext=(4,5), textcoords="offset points", fontsize=8)
axes[0].set(xlabel="tIoU", ylabel="Event F1", ylim=(0,1)); axes[0].legend(fontsize=8)
axes[1].set(xlabel="False alarms/hour @0.3", ylabel="Recall @0.3", ylim=(0,1))
fig.savefig(MA_DIR / "overview.png", dpi=170); plt.show(); plt.close(fig)
fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
ma_heat = ma_recall.loc[ma_recall.tiou_threshold.eq(.3) & ma_recall.candidate.isin(ma_focus)].pivot(index="candidate", columns="fall_type", values="recall").reindex(ma_focus)
im = ax.imshow(ma_heat.to_numpy(), vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
ax.set_xticks(range(len(ma_heat.columns)), ma_heat.columns); ax.set_yticks(range(len(ma_focus)), ma_focus)
for i, name in enumerate(ma_focus):
    for j, kind in enumerate(ma_heat.columns):
        row = ma_recall.loc[ma_recall.candidate.eq(name) & ma_recall.tiou_threshold.eq(.3) & ma_recall.fall_type.eq(kind)].iloc[0]
        ax.text(j, i, f"{int(row.tp)}/{int(row.evaluable)}", ha="center", va="center", color="white" if row.recall>.65 else "black")
ax.set_title("Recall by fall type @tIoU 0.3 (TP / evaluable)"); fig.colorbar(im, ax=ax)
fig.savefig(MA_DIR / "recall_by_type.png", dpi=170); plt.show(); plt.close(fig)

ma_cases, ma_seen = [], set()
def ma_add_case(row, reason):
    key = (row["stream_id"], float(row["t_start"]), float(row["t_end"]))
    if key not in ma_seen:
        ma_cases.append({"stream_id": key[0], "t_start": key[1], "t_end": key[2], "selection": reason})
        ma_seen.add(key)
if len(ma_common_fn):
    ma_add_case(ma_common_fn.iloc[0], "Common FN; lowest winner p_max")
ma_lost = ma_transition.loc[ma_transition.reference.eq("ensemble_05") & ma_transition.tiou_threshold.eq(.3) & ma_transition.transition.eq("lost_TP")].sort_values("p_max_b")
if len(ma_lost):
    ma_add_case(ma_lost.iloc[0], "Found by ensemble_05; lost by ensemble_35")
ma_fp_case = ma_p.loc[ma_p.candidate.eq("ensemble_35") & ma_p.tiou_threshold.eq(.3) & ma_p.status.eq("FP")].sort_values("score", ascending=False)
if len(ma_fp_case):
    ma_add_case(ma_fp_case.iloc[0], "Winner FP; highest event score")
ma_boundary_case = ma_pair.loc[ma_pair.candidate.eq("ensemble_35") & ma_pair.tiou_threshold.eq(.3)].copy()
if len(ma_boundary_case):
    row = ma_boundary_case.assign(error=ma_boundary_case.start_error_s.abs()+ma_boundary_case.end_error_s.abs()).sort_values("error", ascending=False).iloc[0]
    ma_add_case({"stream_id": row.stream_id, "t_start": row.gt_start, "t_end": row.gt_end}, "Winner TP; largest sum of boundary errors")
pd.DataFrame(ma_cases).to_csv(MA_DIR / "selected_cases.csv", index=False)
for case_i, case in enumerate(ma_cases, 1):
    sid = case["stream_id"]
    center = (case["t_start"] + case["t_end"]) / 2
    left, right = max(0., case["t_start"]-3), min(ma_durations[sid], case["t_end"]+3)
    if right-left > 24:
        left, right = max(0., center-12), min(ma_durations[sid], center+12)
    a, b = int(np.floor(left*ma_rate)), int(np.ceil(right*ma_rate))
    fig, axes = plt.subplots(2, 1, figsize=(13, 5), sharex=True, gridspec_kw={"height_ratios": [2,1]}, constrained_layout=True)
    for g in ma_ground:
        if g["stream_id"] == sid:
            start, end = g["t_start"]-(ma_eval.IGNORE_MARGIN_S if g["ignore"] else 0), g["t_end"]+(ma_eval.IGNORE_MARGIN_S if g["ignore"] else 0)
            if min(right,end)>max(left,start):
                for ax in axes:
                    ax.axvspan(max(left,start), min(right,end), color="#9ca3af" if g["ignore"] else "#ef4444", alpha=.15)
    for row_i, name in enumerate(ma_focus):
        axes[0].plot(np.arange(a,b)/ma_rate, ma_candidates[name]["probabilities"][sid][a:b], label=name, color=ma_colors[name], linewidth=1.5)
        intervals = [(max(left,p["t_start"]), min(right,p["t_end"])-max(left,p["t_start"])) for p in ma_candidates[name]["predictions"] if p["stream_id"]==sid and min(right,p["t_end"])>max(left,p["t_start"])]
        axes[1].broken_barh(intervals, (row_i-.25,.5), facecolors=ma_colors[name])
    axes[0].set(ylim=(0,1), ylabel="Fall probability", title=f"{sid} | {case['selection']}"); axes[0].legend(fontsize=8, ncol=4)
    axes[1].set_yticks(range(len(ma_focus)), ma_focus); axes[1].set(xlim=(left,right), xlabel="Stream time (s)")
    fig.savefig(MA_DIR / f"case_{case_i:02d}.png", dpi=170); plt.show(); plt.close(fig)
ma_notes = {
    "status": "completed", "optimizer_steps": 0, "new_decoder_search": False, "input_sha256": ma_sources,
    "study": str(AUDIT_STUDY_DIR), "baseline": str(AUDIT_BASELINE_DIR), "data_root": str(AUDIT_DATA_ROOT),
    "candidate_names": list(ma_candidates), "tie_break": ma_tie,
    "limitations": ["Development validation repeatedly selected; no independent test or new seeds.",
        "Probability audit, not raw CIR audit or causality proof.", "FP cross-candidate overlap is geometric, not one-to-one event identity.",
        "Boundary errors conditional on matched TP; paired comparisons use common matched GT.",
        "Fixed-decoder ablation holds checkpoint fixed, not checkpoint selection protocol.",
        "Cost table counts model parameters and checkpoint bytes, not measured runtime/VRAM.",
        "Case plots selected deliberately, not representative error rates."]}
(MA_DIR / "audit_manifest.json").write_text(json.dumps(ma_notes, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
print("Đỏ: GT evaluable; xám: ignored ±2 s. Hình chọn có chủ đích; sai lệch biên không phải độ trễ online.")
print("Đối chiếu D08 giữ nguyên checkpoint; chưa loại ảnh hưởng chọn checkpoint trên val. Chi phí mới là số tham số/file, chưa benchmark GPU.")
print("Audit saved on Drive:", MA_DIR)
