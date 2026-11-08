gt03 = GT_AUDIT_03.copy()
gt05_status = GT_AUDIT_05[["stream_id", "event_id", "status", "reason", "matched_tiou"]].rename(
    columns={"status": "status_at_05", "reason": "reason_at_05", "matched_tiou": "matched_tiou_at_05"}
)
gt03 = gt03.merge(gt05_status, on=["stream_id", "event_id"], validate="one_to_one")
gt03["duration_bin"] = pd.cut(gt03.duration_s, [0, 1, 2, 3, np.inf], right=False, labels=["<1 s", "1–2 s", "2–3 s", "≥3 s"])
gt03["boundary_failure_03_to_05"] = gt03.status.eq("TP") & gt03.status_at_05.eq("FN")
gt03 = gt03.merge(
    event_radar[["event_id", "stream_id", "active_radar_count", "dominant_radar", "weakest_radar"]],
    on=["event_id", "stream_id"], how="left", validate="one_to_one",
)

ERROR_BY_TYPE = gt03.groupby(["fall_type", "status"], as_index=False).size().pivot(index="fall_type", columns="status", values="size").fillna(0).astype(int).reset_index()
for column in ["TP", "FN"]:
    if column not in ERROR_BY_TYPE:
        ERROR_BY_TYPE[column] = 0
ERROR_BY_TYPE["evaluable"] = ERROR_BY_TYPE.TP + ERROR_BY_TYPE.FN
ERROR_BY_TYPE["recall_at_03"] = ERROR_BY_TYPE.TP / ERROR_BY_TYPE.evaluable

ERROR_BY_DURATION = gt03.groupby(["duration_bin", "status"], observed=False).size().unstack(fill_value=0).reset_index()
for column in ["TP", "FN"]:
    if column not in ERROR_BY_DURATION:
        ERROR_BY_DURATION[column] = 0
ERROR_BY_DURATION["evaluable"] = ERROR_BY_DURATION.TP + ERROR_BY_DURATION.FN
ERROR_BY_DURATION["recall_at_03"] = ERROR_BY_DURATION.TP / ERROR_BY_DURATION.evaluable.replace(0, np.nan)

BOUNDARY_SUMMARY = gt03.loc[gt03.status.eq("TP")].groupby("fall_type", as_index=False).agg(
    matched_events=("event_id", "size"),
    start_mae_s=("start_error_s", lambda x: float(np.mean(np.abs(x)))),
    end_mae_s=("end_error_s", lambda x: float(np.mean(np.abs(x)))),
    p90_start_abs_s=("start_error_s", lambda x: float(np.quantile(np.abs(x), .9))),
    p90_end_abs_s=("end_error_s", lambda x: float(np.quantile(np.abs(x), .9))),
    lost_at_tiou05=("boundary_failure_03_to_05", "sum"),
)

ERROR_BY_TYPE.to_csv(AUDIT_DIR / "errors_by_fall_type.csv", index=False)
ERROR_BY_DURATION.to_csv(AUDIT_DIR / "errors_by_duration.csv", index=False)
BOUNDARY_SUMMARY.to_csv(AUDIT_DIR / "boundary_errors_by_type.csv", index=False)


def a83_plot_case(case, kind, destination):
    sid = case.stream_id
    trace = TRACES[sid]
    if kind == "GT":
        focus_start, focus_end = float(case.t_start), float(case.t_end)
        case_id = str(case.event_id)
    else:
        focus_start, focus_end = float(case.t_start), float(case.t_end)
        case_id = f"FP_{sid}_{int(case.pred_index)}"
    view_start = max(0.0, focus_start - 4.0)
    view_end = min(len(trace["t"]) / RATE_HZ, focus_end + 5.0)
    left, right = a83_bounds(view_start, view_end, len(trace["t"]))
    time = trace["t"][left:right]
    fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True, constrained_layout=True)
    colors = ["#0072B2", "#E69F00", "#009E73"]
    for radar, (serial, color) in enumerate(zip(RADAR_SERIALS, colors)):
        axes[radar].plot(time, trace["difference_rms"][left:right, radar], color=color, lw=1.1)
        axes[radar].set_ylabel(f"ΔRMS\n{serial}")
    axes[3].plot(time, FAMILY_PROBABILITIES["blend"][sid][left:right], color="#6C5CE7", lw=1.4, label="blend")
    axes[3].plot(time, FAMILY_PROBABILITIES["context"][sid][left:right], color="#D55E00", lw=1.2, label="context")
    axes[3].set_ylabel("P(fall)")
    axes[3].set_ylim(-.03, 1.03)
    axes[3].legend(loc="upper right")
    for axis in axes:
        for gt in [g for g in VAL_GT if g["stream_id"] == sid and not g["ignore"]]:
            if min(view_end, gt["t_end"]) > max(view_start, gt["t_start"]):
                axis.axvspan(gt["t_start"], gt["t_end"], color="#D62728", alpha=.16)
        for gt in [g for g in VAL_GT if g["stream_id"] == sid and g["ignore"]]:
            start = gt["t_start"] - official_evaluator.IGNORE_MARGIN_S
            end = gt["t_end"] + official_evaluator.IGNORE_MARGIN_S
            if min(view_end, end) > max(view_start, start):
                axis.axvspan(start, end, color="#7F8C8D", alpha=.12)
        for prediction in [p for p in FINAL_PREDICTIONS if p["stream_id"] == sid]:
            if min(view_end, prediction["t_end"]) > max(view_start, prediction["t_start"]):
                axis.axvspan(prediction["t_start"], prediction["t_end"], color="#2CA02C", alpha=.13)
        axis.grid(alpha=.16)
    axes[-1].set_xlabel("Thời gian trong stream (s)")
    if kind == "GT":
        title = f"{case_id} · {case.fall_type} · {case.status}/{case.reason} · best tIoU={case.best_tiou:.3f}"
    else:
        title = f"{case_id} · FP/{case.reason} · best evaluable tIoU={case.best_evaluable_tiou:.3f}"
    fig.suptitle(title + "\nĐỏ: GT evaluable, xám: ignore ±2 s, xanh lá: prediction", fontsize=13)
    fig.savefig(destination, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return view_start, view_end


case_rows = []
selected_gt = pd.concat([
    gt03.loc[gt03.status.eq("FN")].sort_values(["blend_pmax_gt", "best_tiou"]).head(6),
    gt03.loc[gt03.boundary_failure_03_to_05].sort_values("matched_tiou", ascending=False).head(3),
]).drop_duplicates(["stream_id", "event_id"]).head(9)
selected_fp = PRED_AUDIT_03.loc[PRED_AUDIT_03.status.eq("FP")].sort_values("score", ascending=False).head(3)

for index, case in enumerate(selected_gt.itertuples(index=False), 1):
    output = AUDIT_DIR / "cases" / f"{index:02d}_GT_{case.event_id}.png"
    view_start, view_end = a83_plot_case(case, "GT", output)
    case_rows.append({
        "case_id": index, "kind": "GT", "event_id": case.event_id, "stream_id": case.stream_id,
        "fall_type": case.fall_type, "status": case.status, "reason_evidence": case.reason,
        "best_tiou": case.best_tiou, "blend_pmax_gt": case.blend_pmax_gt,
        "context_pmax_gt": case.context_pmax_gt, "active_radar_count": case.active_radar_count,
        "hypothesis_not_proven": "occlusion/domain shift/ADL confusion require controlled tests",
        "view_start_s": view_start, "view_end_s": view_end, "figure": output.name,
    })
offset = len(case_rows)
for order, case in enumerate(selected_fp.itertuples(index=False), 1):
    index = offset + order
    output = AUDIT_DIR / "cases" / f"{index:02d}_FP_{case.stream_id}_{case.pred_index}.png"
    view_start, view_end = a83_plot_case(case, "FP", output)
    midpoint = .5 * (case.t_start + case.t_end)
    case_rows.append({
        "case_id": index, "kind": "FP", "event_id": f"FP_{case.stream_id}_{case.pred_index}",
        "stream_id": case.stream_id, "fall_type": a83_segment_label(case.stream_id, midpoint),
        "status": "FP", "reason_evidence": case.reason, "best_tiou": case.best_evaluable_tiou,
        "blend_pmax_gt": np.nan, "context_pmax_gt": np.nan, "active_radar_count": np.nan,
        "hypothesis_not_proven": "similar motion/junction artifact require exposure-controlled tests",
        "view_start_s": view_start, "view_end_s": view_end, "figure": output.name,
    })
CASE_INDEX = pd.DataFrame(case_rows)
CASE_INDEX.to_csv(AUDIT_DIR / "case_index.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
ERROR_BY_TYPE.set_index("fall_type")[["TP", "FN"]].plot(kind="bar", stacked=True, ax=axes[0], color=["#2E8B57", "#D64545"])
axes[0].set_title("TP/FN @ tIoU 0.3 theo loại té")
axes[0].set_ylabel("Số event")
axes[0].grid(axis="y", alpha=.2)
ERROR_BY_DURATION.set_index("duration_bin")[["TP", "FN"]].plot(kind="bar", stacked=True, ax=axes[1], color=["#2E8B57", "#D64545"])
axes[1].set_title("TP/FN @ tIoU 0.3 theo thời lượng")
axes[1].set_ylabel("Số event")
axes[1].grid(axis="y", alpha=.2)
error_figure = AUDIT_DIR / "figures" / "05_error_distribution.png"
fig.savefig(error_figure, dpi=180, bbox_inches="tight")
plt.show()

print("=== LỖI THEO LOẠI TÉ ===")
display(ERROR_BY_TYPE.round(4))
print("=== LỖI THEO THỜI LƯỢNG ===")
display(ERROR_BY_DURATION.round(4))
print("=== SAI SỐ BIÊN TRÊN CÁC TP @0.3 ===")
display(BOUNDARY_SUMMARY.round(4))
print("=== CÁC CA ĐÃ XUẤT HÌNH ===")
display(CASE_INDEX.round(4))
print("Mỗi hình hiển thị ba radar, probability, GT, ignore và prediction. Hình chọn có chủ đích, không đại diện tỷ lệ lỗi.")
print("Bằng chứng là reason/tIoU/pmax/active radar; các cột hypothesis_not_proven chưa được coi là kết luận.")
print("Hình tổng hợp:", error_figure)
