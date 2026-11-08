diff_rows = SIGNAL_FEATURES.loc[
    SIGNAL_FEATURES.channel.eq("difference_rms") & SIGNAL_FEATURES.case_kind.eq("GT")
].copy()

# Nền diagnostic: ngoài mọi evaluable/ignored event ±2 s. Chỉ để tạo thang tham chiếu, không fit model.
background_threshold = {}
for sid, trace in TRACES.items():
    keep = np.ones(len(trace["t"]), dtype=bool)
    for event in [g for g in VAL_GT if g["stream_id"] == sid]:
        left, right = a83_bounds(event["t_start"] - 2.0, event["t_end"] + 2.0, len(keep))
        keep[left:right] = False
    if not keep.any():
        raise ValueError(f"Không còn frame nền diagnostic: {sid}")
    for radar, serial in enumerate(RADAR_SERIALS):
        background_threshold.setdefault(serial, []).append(trace["difference_rms"][keep, radar])
background_threshold = {
    serial: float(np.quantile(np.concatenate(values), .95))
    for serial, values in background_threshold.items()
}

event_radar = diff_rows.pivot_table(
    index=["event_id", "stream_id", "fall_type", "status", "reason", "t_start", "t_end"],
    columns="radar", values=["during_max", "during_pre_ratio"], aggfunc="first"
).reset_index()
event_radar.columns = [
    "_".join(str(part) for part in col if str(part) != "") if isinstance(col, tuple) else str(col)
    for col in event_radar.columns
]
for serial in RADAR_SERIALS:
    event_radar[f"active_{serial}"] = event_radar[f"during_max_{serial}"] > background_threshold[serial]
event_radar["active_radar_count"] = event_radar[[f"active_{s}" for s in RADAR_SERIALS]].sum(axis=1)
event_radar["dominant_radar"] = event_radar[[f"during_max_{s}" for s in RADAR_SERIALS]].idxmax(axis=1).str.rsplit("_", n=1).str[-1]
event_radar["weakest_radar"] = event_radar[[f"during_max_{s}" for s in RADAR_SERIALS]].idxmin(axis=1).str.rsplit("_", n=1).str[-1]


def a83_best_lag(x, y, max_lag_frames=50, step=5):
    best_lag, best_corr = 0, np.nan
    for lag in range(-max_lag_frames, max_lag_frames + 1, step):
        if lag < 0:
            a, b = x[-lag:], y[:len(y) + lag]
        elif lag > 0:
            a, b = x[:-lag], y[lag:]
        else:
            a, b = x, y
        if len(a) < 10 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
            continue
        corr = float(np.corrcoef(a, b)[0, 1])
        if not np.isfinite(best_corr) or corr > best_corr:
            best_lag, best_corr = lag, corr
    return best_lag / RATE_HZ, best_corr


corr_rows = []
for gt in GT_AUDIT_03.itertuples(index=False):
    trace = TRACES[gt.stream_id]["difference_rms"]
    left, right = a83_bounds(gt.t_start - 2.0, gt.t_end + 2.0, len(trace))
    for first, second in [(0, 1), (0, 2), (1, 2)]:
        x, y = trace[left:right, first], trace[left:right, second]
        zero_corr = float(np.corrcoef(x, y)[0, 1]) if len(x) >= 10 and np.std(x) > 1e-9 and np.std(y) > 1e-9 else np.nan
        lag_s, best_corr = a83_best_lag(x, y)
        corr_rows.append({
            "event_id": gt.event_id, "stream_id": gt.stream_id, "fall_type": gt.fall_type,
            "status": gt.status, "radar_pair": f"{RADAR_SERIALS[first]}–{RADAR_SERIALS[second]}",
            "corr_zero_lag": zero_corr, "best_lag_s": lag_s, "best_lag_corr": best_corr,
        })
RADAR_CORRELATION = pd.DataFrame(corr_rows)

RADAR_BY_TYPE = diff_rows.groupby(["fall_type", "status", "radar"], as_index=False).agg(
    events=("event_id", "nunique"),
    difference_ratio_median=("during_pre_ratio", "median"),
    difference_peak_median=("during_max", "median"),
    difference_post_ratio_median=("post_pre_ratio", "median"),
)
RADAR_DOMINANCE = event_radar.groupby(["fall_type", "status", "dominant_radar"], as_index=False).size()
RADAR_ACTIVATION = event_radar.groupby(["fall_type", "status", "active_radar_count"], as_index=False).size()
RADAR_CORR_SUMMARY = RADAR_CORRELATION.groupby(["status", "radar_pair"], as_index=False).agg(
    events=("event_id", "nunique"),
    zero_lag_corr_median=("corr_zero_lag", "median"),
    best_corr_median=("best_lag_corr", "median"),
    abs_best_lag_median_s=("best_lag_s", lambda x: float(np.nanmedian(np.abs(x)))),
)

event_radar.to_csv(AUDIT_DIR / "event_radar_activation.csv", index=False)
RADAR_BY_TYPE.to_csv(AUDIT_DIR / "radar_by_fall_type.csv", index=False)
RADAR_DOMINANCE.to_csv(AUDIT_DIR / "radar_dominance.csv", index=False)
RADAR_ACTIVATION.to_csv(AUDIT_DIR / "radar_activation_count.csv", index=False)
RADAR_CORRELATION.to_csv(AUDIT_DIR / "radar_pair_correlation.csv", index=False)
RADAR_CORR_SUMMARY.to_csv(AUDIT_DIR / "radar_pair_correlation_summary.csv", index=False)

fall_types = sorted(diff_rows.fall_type.unique())
matrix = np.full((len(fall_types), len(RADAR_SERIALS)), np.nan)
for i, fall_type in enumerate(fall_types):
    for j, serial in enumerate(RADAR_SERIALS):
        values = diff_rows.loc[(diff_rows.fall_type == fall_type) & (diff_rows.radar == serial), "during_pre_ratio"]
        matrix[i, j] = values.median()
fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
image = axes[0].imshow(matrix, aspect="auto", cmap="viridis")
axes[0].set_xticks(range(3), RADAR_SERIALS)
axes[0].set_yticks(range(len(fall_types)), fall_types)
axes[0].set_title("Median ΔRMS trong té / 2 s trước")
for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        axes[0].text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", color="white" if matrix[i,j] > np.nanmedian(matrix) else "black")
fig.colorbar(image, ax=axes[0], shrink=.8)
dominance_matrix = pd.crosstab(event_radar.fall_type, event_radar.dominant_radar).reindex(index=fall_types, columns=[str(s) for s in RADAR_SERIALS], fill_value=0)
dominance_matrix.plot(kind="bar", stacked=True, ax=axes[1], color=["#0072B2", "#E69F00", "#009E73"])
axes[1].set_title("Radar có peak ΔRMS lớn nhất trong từng GT")
axes[1].set_xlabel("Loại té")
axes[1].set_ylabel("Số event")
axes[1].legend(title="Radar")
axes[1].grid(axis="y", alpha=.2)
radar_figure = AUDIT_DIR / "figures" / "03_radar_complementarity.png"
fig.savefig(radar_figure, dpi=180, bbox_inches="tight")
plt.show()

print("=== MỨC THAY ĐỔI THEO RADAR VÀ LOẠI TÉ ===")
display(RADAR_BY_TYPE.round(4))
print("=== TƯƠNG QUAN CẶP RADAR TRONG [GT−2 s, GT+2 s] ===")
display(RADAR_CORR_SUMMARY.round(4))
print("=== SỐ RADAR VƯỢT NGƯỠNG P95 NỀN DIAGNOSTIC ===")
display(RADAR_ACTIVATION)
print("Bằng chứng: peak/ratio/correlation được đo trực tiếp từ CIR validation.")
print("Giới hạn: mức năng lượng, radar dominant và correlation không phải causal importance của model.")
print("Muốn kết luận radar nào thật sự hữu ích phải làm ablation cố định recipe trên train/OOF.")
print("Hình:", radar_figure)
