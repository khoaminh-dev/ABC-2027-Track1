TRACES = {sid: a83_build_trace(sid) for sid in sorted(VAL_FRAMES)}


def a83_region_stats(values, start, end):
    left, right = a83_bounds(start, end, len(values))
    if right <= left:
        return {"mean": np.nan, "max": np.nan, "p90": np.nan, "std": np.nan}
    selected = np.asarray(values[left:right], dtype=np.float64)
    return {
        "mean": float(np.mean(selected)), "max": float(np.max(selected)),
        "p90": float(np.quantile(selected, .90)), "std": float(np.std(selected)),
    }


def a83_segment_label(sid, t):
    rows = COMPOSITION.loc[
        COMPOSITION.stream_id.eq(sid)
        & COMPOSITION.t_start.le(t)
        & COMPOSITION.t_end.ge(t)
    ]
    if rows.empty:
        return "outside_composition"
    row = rows.iloc[0]
    for key in ["label", "activity", "action", "kind"]:
        if key in rows.columns and not pd.isna(row.get(key)):
            return str(row[key])
    return str(row.get("kind", "unknown"))


feature_rows = []
for gt in GT_AUDIT_03.itertuples(index=False):
    trace = TRACES[gt.stream_id]
    for radar, serial in enumerate(RADAR_SERIALS):
        for channel in ["residual_rms", "difference_rms", "amplitude_rms", "range_centroid_bin"]:
            values = trace[channel][:, radar]
            regions = {
                "pre": (gt.t_start - 2.0, gt.t_start),
                "during": (gt.t_start, gt.t_end),
                "post": (gt.t_end, gt.t_end + 2.0),
            }
            row = {
                "case_kind": "GT", "event_id": gt.event_id, "stream_id": gt.stream_id,
                "fall_type": gt.fall_type, "dataset": gt.dataset, "status": gt.status,
                "reason": gt.reason, "radar": serial, "channel": channel,
                "t_start": gt.t_start, "t_end": gt.t_end, "duration_s": gt.duration_s,
            }
            for region, (start, end) in regions.items():
                for statistic, value in a83_region_stats(values, start, end).items():
                    row[f"{region}_{statistic}"] = value
            row["during_pre_ratio"] = row["during_mean"] / (row["pre_mean"] + 1e-9)
            row["post_pre_ratio"] = row["post_mean"] / (row["pre_mean"] + 1e-9)
            feature_rows.append(row)

# FP là đối chứng hành động gây nhầm trực tiếp hơn so với cửa sổ âm ngẫu nhiên.
for prediction in PRED_AUDIT_03.loc[PRED_AUDIT_03.status.eq("FP")].itertuples(index=False):
    trace = TRACES[prediction.stream_id]
    midpoint = .5 * (prediction.t_start + prediction.t_end)
    label = a83_segment_label(prediction.stream_id, midpoint)
    for radar, serial in enumerate(RADAR_SERIALS):
        for channel in ["residual_rms", "difference_rms", "amplitude_rms", "range_centroid_bin"]:
            values = trace[channel][:, radar]
            regions = {
                "pre": (prediction.t_start - 2.0, prediction.t_start),
                "during": (prediction.t_start, prediction.t_end),
                "post": (prediction.t_end, prediction.t_end + 2.0),
            }
            row = {
                "case_kind": "FP", "event_id": f"FP_{prediction.stream_id}_{prediction.pred_index}",
                "stream_id": prediction.stream_id, "fall_type": label, "dataset": "audit_only",
                "status": "FP", "reason": prediction.reason, "radar": serial, "channel": channel,
                "t_start": prediction.t_start, "t_end": prediction.t_end, "duration_s": prediction.duration_s,
            }
            for region, (start, end) in regions.items():
                for statistic, value in a83_region_stats(values, start, end).items():
                    row[f"{region}_{statistic}"] = value
            row["during_pre_ratio"] = row["during_mean"] / (row["pre_mean"] + 1e-9)
            row["post_pre_ratio"] = row["post_mean"] / (row["pre_mean"] + 1e-9)
            feature_rows.append(row)

SIGNAL_FEATURES = pd.DataFrame(feature_rows)
SIGNAL_FEATURES.to_csv(AUDIT_DIR / "signal_features_pre_during_post.csv", index=False)

pattern = SIGNAL_FEATURES.loc[SIGNAL_FEATURES.channel.eq("difference_rms")].copy()
PATTERN_SUMMARY = pattern.groupby(["status", "radar"], as_index=False).agg(
    cases=("event_id", "nunique"),
    during_pre_ratio_median=("during_pre_ratio", "median"),
    post_pre_ratio_median=("post_pre_ratio", "median"),
    during_peak_median=("during_max", "median"),
)
PATTERN_SUMMARY.to_csv(AUDIT_DIR / "pattern_summary_by_status_radar.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
groups = ["TP", "FN", "FP"]
for axis, field, title in [
    (axes[0], "during_pre_ratio", "Mức thay đổi trong event so với 2 s trước"),
    (axes[1], "post_pre_ratio", "Mức còn kéo dài 2 s sau event"),
]:
    values = [pattern.loc[pattern.status.eq(group), field].replace([np.inf, -np.inf], np.nan).dropna() for group in groups]
    axis.boxplot(values, labels=groups, showfliers=False)
    axis.axhline(1.0, color="black", ls="--", lw=1)
    axis.set_yscale("log")
    axis.set_ylabel("Tỷ lệ RMS, log scale")
    axis.set_title(title)
    axis.grid(alpha=.2)
fig.suptitle("Pattern frame-difference: TP, FN và false alarm", fontsize=14)
pattern_figure = AUDIT_DIR / "figures" / "02_patterns_pre_during_post.png"
fig.savefig(pattern_figure, dpi=180, bbox_inches="tight")
plt.show()

FP_ACTIONS = (
    pattern.loc[pattern.status.eq("FP")]
    .groupby("fall_type", as_index=False)
    .agg(false_alarm_events=("event_id", "nunique"), median_difference_ratio=("during_pre_ratio", "median"))
    .sort_values(["false_alarm_events", "median_difference_ratio"], ascending=False)
)
FP_ACTIONS.to_csv(AUDIT_DIR / "false_alarm_actions_AUDIT_ONLY.csv", index=False)

print("=== PATTERN TRƯỚC / TRONG / SAU TÉ ===")
display(PATTERN_SUMMARY.round(4))
print("=== HÀNH ĐỘNG/SEGMENT GẮN VỚI FALSE ALARM — METADATA CHỈ DÙNG AUDIT ===")
display(FP_ACTIONS.head(15).round(4))
print("Bằng chứng: bảng trên đo trực tiếp từ CIR thật và prediction đã chốt.")
print("Chưa được kết luận: một hành động có cùng pattern không có nghĩa nó là nguyên nhân model nhầm.")
print("Hình:", pattern_figure)
