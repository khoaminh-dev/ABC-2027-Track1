from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from IPython.display import display

if not all(name in globals() for name in ["DATA_ROOT", "decode_probabilities"]):
    raise RuntimeError("Cần DATA_ROOT và hàm decode_probabilities từ notebook training.")
AUDIT7_BASELINE_DIR = globals().get("AUDIT7_BASELINE_DIR", globals().get("BASELINE_DIR"))
if AUDIT7_BASELINE_DIR is None:
    raise RuntimeError("Đặt AUDIT7_BASELINE_DIR = Path('đường dẫn baseline đã train').")
AUDIT7_BASELINE_DIR = Path(AUDIT7_BASELINE_DIR)
AUDIT7_CONFIG = {"theta": 0.3, "max_cases": 6, "context_s": 3.0, "max_window_s": 24.0}


def audit7_assert_same(actual, expected, path="report"):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise AssertionError(f"Khác cấu trúc: {path}")
        for key in expected:
            audit7_assert_same(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            raise AssertionError(f"Khác số phần tử: {path}")
        for i, (a, b) in enumerate(zip(actual, expected)):
            audit7_assert_same(a, b, f"{path}[{i}]")
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if actual is None or not np.isclose(actual, expected, rtol=1e-9, atol=1e-9):
            raise AssertionError(f"Không khớp {path}: {actual} != {expected}")
    elif actual != expected:
        raise AssertionError(f"Không khớp {path}: {actual} != {expected}")


def audit7_tables(evaluator, ground, predictions, durations, probabilities, decoder, rate):
    gt_columns = ["stream_id", "gt_id", "t_start", "t_end", "status", "reason", "matched_pred_id", "best_pred_id", "best_tiou", "overlapping_predictions", "p_max", "p_mean", "fraction_ge_high", "fraction_ge_low"]
    pred_columns = ["stream_id", "pred_id", "t_start", "t_end", "score", "status", "reason", "matched_gt_id", "best_gt_id", "best_tiou", "overlapping_gt"]
    pair_columns = ["stream_id", "pred_id", "gt_id", "tiou", "gt_start", "gt_end", "pred_start", "pred_end", "start_error_s", "end_error_s", "gt_duration_s", "pred_duration_s", "duration_error_s"]
    gt_rows, pred_rows, pair_rows, stream_rows = [], [], [], []
    for sid in sorted(durations):
        gs = [g for g in ground if g["stream_id"] == sid]
        ps = [p for p in predictions if p["stream_id"] == sid]
        result = evaluator._match_stream(gs, ps, AUDIT7_CONFIG["theta"])
        scored = result["scored"]
        pred_match = {pi: gi for pi, gi, _ in result["pairs"]}
        gt_match = {gi: pi for pi, gi, _ in result["pairs"]}
        overlaps = np.zeros((len(ps), len(scored)), dtype=np.float64)
        for pi, p in enumerate(ps):
            for gi, g in enumerate(scored):
                overlaps[pi, gi] = evaluator.temporal_iou(p["t_start"], p["t_end"], g["t_start"], g["t_end"])
        for pi, p in enumerate(ps):
            best_gi = int(overlaps[pi].argmax()) if scored else None
            best_iou = float(overlaps[pi, best_gi]) if scored else 0.0
            hits_ignore = any(g["ignore"] and min(p["t_end"], g["t_end"] + evaluator.IGNORE_MARGIN_S) > max(p["t_start"], g["t_start"] - evaluator.IGNORE_MARGIN_S) for g in gs)
            if pi in pred_match:
                status, reason = "TP", "Khớp evaluable"
            elif hits_ignore:
                status, reason = "IGNORED", "Chồng vùng ignored ±2 s"
            elif best_iou >= AUDIT7_CONFIG["theta"]:
                status, reason = "FP", "Cạnh tranh GT đã được ghép"
            elif best_iou > 0:
                status, reason = "FP", "Chồng GT nhưng tIoU thấp"
            else:
                status, reason = "FP", "Không chồng nhãn evaluable"
            pred_rows.append({"stream_id": sid, "pred_id": p["pred_id"], "t_start": p["t_start"], "t_end": p["t_end"], "score": p["score"], "status": status, "reason": reason,
                              "matched_gt_id": scored[pred_match[pi]]["gt_id"] if pi in pred_match else "",
                              "best_gt_id": scored[best_gi]["gt_id"] if best_iou > 0 else "", "best_tiou": best_iou, "overlapping_gt": int((overlaps[pi] > 0).sum())})
        for gi, g in enumerate(scored):
            best_pi = int(overlaps[:, gi].argmax()) if ps else None
            best_iou = float(overlaps[best_pi, gi]) if ps else 0.0
            if gi in gt_match:
                status, reason = "TP", "Khớp prediction"
            elif best_iou >= AUDIT7_CONFIG["theta"]:
                status, reason = "FN", "Cạnh tranh prediction đã được ghép"
            elif best_iou > 0:
                status, reason = "FN", "Có prediction nhưng tIoU thấp"
            else:
                status, reason = "FN", "Không có prediction chồng GT"
            start = max(0, int(np.ceil(g["t_start"] * rate - 1e-8)))
            end = min(len(probabilities[sid]), int(np.ceil(g["t_end"] * rate - 1e-8)))
            values = probabilities[sid][start:end]
            if not len(values):
                raise ValueError(f"GT không có frame: {g['gt_id']}")
            gt_rows.append({"stream_id": sid, "gt_id": g["gt_id"], "t_start": g["t_start"], "t_end": g["t_end"], "status": status, "reason": reason,
                            "matched_pred_id": ps[gt_match[gi]]["pred_id"] if gi in gt_match else "",
                            "best_pred_id": ps[best_pi]["pred_id"] if best_iou > 0 else "", "best_tiou": best_iou, "overlapping_predictions": int((overlaps[:, gi] > 0).sum()),
                            "p_max": float(values.max()), "p_mean": float(values.mean()), "fraction_ge_high": float((values >= decoder["high_threshold"]).mean()), "fraction_ge_low": float((values >= decoder["low_threshold"]).mean())})
        for pi, gi, iou in result["pairs"]:
            p, g = ps[pi], scored[gi]
            pdur, gdur = p["t_end"] - p["t_start"], g["t_end"] - g["t_start"]
            pair_rows.append({"stream_id": sid, "pred_id": p["pred_id"], "gt_id": g["gt_id"], "tiou": iou, "gt_start": g["t_start"], "gt_end": g["t_end"], "pred_start": p["t_start"], "pred_end": p["t_end"],
                              "start_error_s": p["t_start"] - g["t_start"], "end_error_s": p["t_end"] - g["t_end"], "gt_duration_s": gdur, "pred_duration_s": pdur, "duration_error_s": pdur - gdur})
        stream_report = evaluator.evaluate(gs, ps, {sid: durations[sid]})
        main = stream_report["by_theta"]["0.3"]
        local_rows = [r for r in pred_rows if r["stream_id"] == sid]
        if (sum(r["status"] == "TP" for r in local_rows), sum(r["status"] == "FP" for r in local_rows), sum(r["status"] == "IGNORED" for r in local_rows), len(scored) - len(gt_match)) != (main["tp"], main["fp"], main["n_ignored_predictions"], main["fn"]):
            raise AssertionError(f"Phân loại khác evaluator: {sid}")
        stream_rows.append({"stream_id": sid, "hours": durations[sid] / 3600, "evaluable": len(scored), "mean_event_f1": stream_report["ranking_score"]["f1_mean"],
                            **{key: main[key] for key in ["tp", "fp", "fn", "precision", "recall", "false_alarms_per_hour"]}, "ignored_predictions": main["n_ignored_predictions"]})
    return (pd.DataFrame(gt_rows, columns=gt_columns), pd.DataFrame(pred_rows, columns=pred_columns), pd.DataFrame(pair_rows, columns=pair_columns), pd.DataFrame(stream_rows))


def audit7_choose_cases(gt_table, pred_table, pairs):
    selected, used = [], set()

    def add(row, kind, title):
        key = (kind, row["pred_id"] if kind == "prediction" else row["gt_id"])
        if key in used or len(selected) >= AUDIT7_CONFIG["max_cases"]:
            return
        used.add(key)
        selected.append({"case_id": len(selected) + 1, "kind": kind, "item_id": key[1], "title": title, "stream_id": row["stream_id"], "t_start": row["t_start"], "t_end": row["t_end"]})

    fp = pred_table.loc[pred_table["status"].eq("FP")].sort_values(["score", "pred_id"], ascending=[False, True])
    fn = gt_table.loc[gt_table["status"].eq("FN")].sort_values(["p_max", "gt_id"])
    for reason in ["Không chồng nhãn evaluable", "Chồng GT nhưng tIoU thấp", "Cạnh tranh GT đã được ghép"]:
        subset = fp.loc[fp["reason"].eq(reason)]
        if len(subset):
            add(subset.iloc[0], "prediction", "FP: " + reason)
    for reason in ["Không có prediction chồng GT", "Có prediction nhưng tIoU thấp", "Cạnh tranh prediction đã được ghép"]:
        subset = fn.loc[fn["reason"].eq(reason)]
        if len(subset) and len(selected) < AUDIT7_CONFIG["max_cases"] - 1:
            add(subset.iloc[0], "ground_truth", "FN: " + reason)
    if len(pairs):
        worst = pairs.assign(boundary_error=pairs["start_error_s"].abs() + pairs["end_error_s"].abs()).sort_values(["boundary_error", "gt_id"], ascending=[False, True]).iloc[0]
        row = gt_table.loc[gt_table["gt_id"].eq(worst["gt_id"])].iloc[0]
        add(row, "ground_truth", "TP: tổng sai lệch hai biên lớn nhất")
    for _, row in fn.iterrows():
        add(row, "ground_truth", "FN: " + row["reason"])
    for _, row in fp.iterrows():
        add(row, "prediction", "FP: " + row["reason"])
    return pd.DataFrame(selected, columns=["case_id", "kind", "item_id", "title", "stream_id", "t_start", "t_end"])


audit7_files = {name: AUDIT7_BASELINE_DIR / name for name in ["manifest.json", "summary.json", "best_val_report.json", "best_val_predictions.csv", "best_val_probabilities.npz"]}
for path in audit7_files.values():
    if not path.is_file():
        raise FileNotFoundError(path)
audit7_manifest = json.loads(audit7_files["manifest.json"].read_text(encoding="utf-8"))
audit7_summary = json.loads(audit7_files["summary.json"].read_text(encoding="utf-8"))
audit7_saved_report = json.loads(audit7_files["best_val_report.json"].read_text(encoding="utf-8"))
for name, digest in audit7_manifest["metadata"]["source_sha256"].items():
    if hashlib.sha256((Path(DATA_ROOT) / name).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Dữ liệu/evaluator đã đổi so với training: {name}")
audit7_spec = importlib.util.spec_from_file_location("audit7_official_evaluator", Path(DATA_ROOT) / "src/abc2027/evaluate.py")
audit7_evaluator = importlib.util.module_from_spec(audit7_spec)
audit7_spec.loader.exec_module(audit7_evaluator)
audit7_rate = float(audit7_evaluator.RATE_HZ)
audit7_frames = {r["stream_id"]: int(r["frames"]) for r in audit7_manifest["metadata"]["streams"] if r["split"] == "val"}
if not audit7_frames or any(not sid.startswith("val_") for sid in audit7_frames):
    raise ValueError("Manifest không chứa validation hợp lệ.")
audit7_durations = {sid: frames / audit7_rate for sid, frames in audit7_frames.items()}
with np.load(audit7_files["best_val_probabilities.npz"], allow_pickle=False) as saved:
    if set(saved.files) != set(audit7_frames):
        raise ValueError("Probability không khớp danh sách validation.")
    audit7_probabilities = {sid: saved[sid].copy() for sid in sorted(saved.files)}
audit7_decoder = audit7_summary["decoder"]
audit7_redecoded = []
for sid, values in audit7_probabilities.items():
    if values.shape != (audit7_frames[sid],) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError(f"Probability lỗi: {sid}")
    audit7_redecoded.extend(decode_probabilities(values, sid, audit7_rate, audit7_decoder))
audit7_predictions = audit7_evaluator.validate_predictions(audit7_files["best_val_predictions.csv"], audit7_durations)
if len(audit7_predictions) != len(audit7_redecoded):
    raise AssertionError("CSV khác kết quả decode probability đã lưu.")
for row, decoded in zip(audit7_predictions, audit7_redecoded):
    audit7_assert_same({key: row[key] for key in decoded}, decoded, "prediction")
audit7_ground = [dict(g, gt_id=f"gt_{i:04d}") for i, g in enumerate(audit7_evaluator.load_ground_truth(Path(DATA_ROOT) / "streams_events.csv", ignore_flagged=True)) if g["stream_id"] in audit7_durations]
audit7_predictions = [dict(p, pred_id=f"pred_{i:04d}") for i, p in enumerate(audit7_predictions)]
audit7_report = audit7_evaluator.evaluate(audit7_ground, audit7_predictions, audit7_durations)
audit7_assert_same(audit7_report, audit7_saved_report)
audit7_assert_same(audit7_report, audit7_summary["report"])
audit7_gt, audit7_pred, audit7_pairs, audit7_streams = audit7_tables(audit7_evaluator, audit7_ground, audit7_predictions, audit7_durations, audit7_probabilities, audit7_decoder, audit7_rate)
audit7_metrics = pd.DataFrame([{"tiou": float(theta), **{key: row[key] for key in ["tp", "fp", "fn", "precision", "recall", "f1", "false_alarms_per_hour", "n_ignored_predictions"]}} for theta, row in audit7_report["by_theta"].items()])
audit7_errors = pd.concat([audit7_pred.loc[audit7_pred["status"].eq("FP"), ["status", "reason"]], audit7_gt.loc[audit7_gt["status"].eq("FN"), ["status", "reason"]]], ignore_index=True).groupby(["status", "reason"]).size().rename("count").reset_index()
audit7_boundary_rows = []
for column in ["start_error_s", "end_error_s", "duration_error_s"]:
    values = audit7_pairs[column]
    audit7_boundary_rows.append({"measurement": column, "matched_events": len(values), "mean_signed_s": values.mean(), "median_signed_s": values.median(), "mean_absolute_s": values.abs().mean(), "p90_absolute_s": values.abs().quantile(0.9), "negative_count": int((values < -1e-8).sum()), "positive_count": int((values > 1e-8).sum())})
audit7_boundaries = pd.DataFrame(audit7_boundary_rows)
audit7_cases = audit7_choose_cases(audit7_gt, audit7_pred, audit7_pairs)
AUDIT7_DIR = AUDIT7_BASELINE_DIR / ("error_audit_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
AUDIT7_DIR.mkdir(parents=True, exist_ok=False)
for name, table in {"metrics_by_tiou": audit7_metrics, "per_stream": audit7_streams, "ground_truth_audit": audit7_gt, "prediction_audit": audit7_pred, "matched_pairs": audit7_pairs, "error_categories": audit7_errors, "boundary_summary": audit7_boundaries, "selected_cases": audit7_cases, "ground_truth_with_ignored": pd.DataFrame(audit7_ground)}.items():
    table.to_csv(AUDIT7_DIR / f"{name}.csv", index=False)

print(f"=== CHECKPOINT EPOCH {audit7_summary['best_epoch']} — ĐỐI CHIẾU ARTIFACTS: PASS ===")
print(f"Mean event F1: {audit7_report['ranking_score']['f1_mean']:.5f} | giữ nguyên decoder | không cập nhật trọng số")
display(audit7_metrics.round(5))
print("\n=== THEO STREAM — TP/FP/FN TẠI tIoU 0.3 ===")
display(audit7_streams.round(4))
print("\n=== PHÂN LOẠI HÌNH HỌC LỖI — CHƯA KẾT LUẬN NGUYÊN NHÂN TÍN HIỆU ===")
display(audit7_errors)
print("\n=== SAI LỆCH BIÊN — CHỈ CÁC TP TẠI tIoU 0.3 ===")
display(audit7_boundaries.round(4))
print("Sai lệch = dự đoán − GT. Biên âm/dương: sớm/muộn; thời lượng âm/dương: ngắn/dài hơn GT.")
print("\n=== CÁC FN — P_MAX ĐO TRONG KHOẢNG GT, KHÔNG PHẢI SCORE EVENT ===")
display(audit7_gt.loc[audit7_gt["status"].eq("FN"), ["gt_id", "stream_id", "t_start", "t_end", "reason", "best_tiou", "p_max", "fraction_ge_high"]].sort_values("p_max").round(4))

fig, axes = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
audit7_streams.set_index("stream_id")[["tp", "fp", "fn"]].plot.bar(ax=axes[0], color=["seagreen", "darkorange", "firebrick"], rot=0)
axes[0].set(title="Số sự kiện theo stream — tIoU 0.3", xlabel="", ylabel="Số sự kiện")
axes[1].plot(audit7_metrics["tiou"], audit7_metrics["f1"], marker="o")
axes[1].set(title="F1 khi yêu cầu khớp thời gian chặt hơn", xlabel="tIoU", ylabel="Event F1", ylim=(0, 1), xticks=audit7_metrics["tiou"])
axes[1].grid(alpha=0.2)
fig.savefig(AUDIT7_DIR / "stream_and_tiou.png", dpi=160, bbox_inches="tight")
plt.show()
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
for ax, column, title in zip(axes[:2], ["start_error_s", "end_error_s"], ["Sai lệch bắt đầu", "Sai lệch kết thúc"]):
    ax.hist(audit7_pairs[column], bins=15, color="steelblue", edgecolor="white")
    ax.axvline(0, color="black", ls="--", lw=1)
    ax.set(title=title, xlabel="Dự đoán − GT (giây)", ylabel="Số TP")
axes[2].scatter(audit7_pairs["gt_duration_s"], audit7_pairs["pred_duration_s"], alpha=0.7)
audit7_limit = max(1.0, float(audit7_pairs[["gt_duration_s", "pred_duration_s"]].max().max())) if len(audit7_pairs) else 1.0
axes[2].plot([0, audit7_limit], [0, audit7_limit], "k--", lw=1)
axes[2].set(title="Thời lượng của các TP", xlabel="GT (giây)", ylabel="Dự đoán (giây)")
fig.savefig(AUDIT7_DIR / "boundary_errors.png", dpi=160, bbox_inches="tight")
plt.show()
plt.close(fig)

audit7_colors = {"TP": "seagreen", "FP": "darkorange", "IGNORED": "slategray"}
audit7_plot_windows = []
for case in audit7_cases.to_dict("records"):
    sid = case["stream_id"]
    lo = max(0.0, case["t_start"] - AUDIT7_CONFIG["context_s"])
    hi = min(audit7_durations[sid], case["t_end"] + AUDIT7_CONFIG["context_s"])
    cropped = hi - lo > AUDIT7_CONFIG["max_window_s"]
    if cropped:
        midpoint = (case["t_start"] + case["t_end"]) / 2
        lo = max(0.0, midpoint - AUDIT7_CONFIG["max_window_s"] / 2)
        hi = min(audit7_durations[sid], lo + AUDIT7_CONFIG["max_window_s"])
    audit7_plot_windows.append({**case, "window_start_s": lo, "window_end_s": hi, "cropped": cropped})
    a, b = max(0, int(np.floor(lo * audit7_rate))), min(audit7_frames[sid], int(np.ceil(hi * audit7_rate)))
    fig, axes = plt.subplots(2, 1, figsize=(13, 4.2), sharex=True, height_ratios=[3, 1.4], constrained_layout=True)
    axes[0].plot(np.arange(a, b) / audit7_rate, audit7_probabilities[sid][a:b], color="navy", lw=1.3, label="P(fall)")
    axes[0].axhline(audit7_decoder["high_threshold"], color="crimson", ls="--", lw=1, label="High")
    axes[0].axhline(audit7_decoder["low_threshold"], color="darkgoldenrod", ls=":", lw=1, label="Low")
    for g in audit7_ground:
        if g["stream_id"] != sid:
            continue
        margin = audit7_evaluator.IGNORE_MARGIN_S if g["ignore"] else 0
        if g["t_end"] + margin <= lo or g["t_start"] - margin >= hi:
            continue
        if g["ignore"]:
            axes[0].axvspan(max(lo, g["t_start"] - margin), min(hi, g["t_end"] + margin), color="gray", alpha=0.13)
        else:
            axes[0].axvspan(max(lo, g["t_start"]), min(hi, g["t_end"]), color="crimson", alpha=0.12)
        left, right = max(lo, g["t_start"]), min(hi, g["t_end"])
        if left < right:
            axes[1].broken_barh([(left, right - left)], (1.1, 0.65), facecolors="slategray" if g["ignore"] else "crimson")
    for p in audit7_pred.loc[audit7_pred["stream_id"].eq(sid)].to_dict("records"):
        left, right = max(lo, p["t_start"]), min(hi, p["t_end"])
        if left < right:
            axes[1].broken_barh([(left, right - left)], (0.1, 0.65), facecolors=audit7_colors[p["status"]])
    for ax in axes:
        ax.axvline(case["t_start"], color="black", ls=":", lw=0.8)
        ax.axvline(case["t_end"], color="black", ls=":", lw=0.8)
        ax.set_xlim(lo, hi)
    axes[0].set(ylim=(-0.03, 1.03), ylabel="Xác suất", title=f"{case['case_id']:02d} | {sid} | {case['item_id']} | {case['title']}" + (" — cửa sổ đã cắt" if cropped else ""))
    axes[0].legend(loc="upper right", ncol=3, fontsize=9)
    axes[1].set(ylim=(0, 2), yticks=[0.425, 1.425], yticklabels=["Dự đoán", "GT"], xlabel="Thời gian trong stream (giây)")
    axes[1].legend(handles=[Patch(color="crimson", label="GT evaluable"), *[Patch(color=color, label=name) for name, color in audit7_colors.items()]], loc="upper center", bbox_to_anchor=(0.5, -0.5), ncol=4, fontsize=9)
    fig.savefig(AUDIT7_DIR / f"case_{case['case_id']:02d}.png", dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)
pd.DataFrame(audit7_plot_windows).to_csv(AUDIT7_DIR / "plot_windows.csv", index=False)
audit7_settings = {"config": AUDIT7_CONFIG, "baseline_directory": str(AUDIT7_BASELINE_DIR), "best_epoch": audit7_summary["best_epoch"], "model_sha256": audit7_summary["best_model_sha256"], "decoder": audit7_decoder,
                   "source_sha256": audit7_manifest["metadata"]["source_sha256"], "artifact_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in audit7_files.items()},
                   "verification": "saved probabilities redecoded; CSV, full report and summary agree", "ignore_flagged": True, "matching": "official _match_stream; evaluable first; unmatched ignore margin 2 s", "optimizer_steps": 0, "new_inference": False,
                   "gt_id": "zero-based row index in streams_events.csv", "pred_id": "zero-based row index in saved prediction CSV", "boundary_sign": "prediction minus ground truth; matched pairs only at theta 0.3",
                   "diagnostic_scope": "interval geometry, not established signal causes; evaluable GT only; no metadata features", "case_selection": "purposeful: highest score FP per category, lowest in-GT p_max FN per category, largest combined boundary error TP; fill with FN then FP", "development_only": True, "online_alarm_latency_measured": False}
(AUDIT7_DIR / "settings.json").write_text(json.dumps(audit7_settings, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
print("Hình được chọn có chủ đích, không đại diện tỷ lệ lỗi. Vùng đỏ: GT evaluable; xám nhạt: ignored ±2 s; nét dọc: khoảng đang xem xét.")
print("Không chồng nhãn không tự chứng minh nhầm ADL; sai lệch biên không phải độ trễ cảnh báo online.")
