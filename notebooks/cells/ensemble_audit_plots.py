COLORS = {"old__E35": "#0072B2", "context__D08": "#D55E00", "blend__E35": "#009E73"}
native_metrics = METRICS.set_index("source").loc[NATIVE]
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
for ax, column, title in zip(axes, ["mean_event_f1", "fn@0.3", "fa_per_hour@0.3"],
                             ["Official mean event F1", "Missed falls (tIoU .3)", "False alarms/hour (tIoU .3)"]):
    bars = ax.bar(range(3), native_metrics[column], color=[COLORS[k] for k in NATIVE])
    ax.set_xticks(range(3), ["Old ensemble", "Context mean", "75/25 blend"])
    ax.set_title(title)
    ax.bar_label(bars, fmt="%.3f" if column == "mean_event_f1" else "%.2f", padding=3)
    ax.margins(y=.2)
fig.savefig(AUDIT_DIR / "operating_point_tradeoff.png", dpi=180)
plt.show(); plt.close(fig)
print("Nhận xét: đọc đồng thời F1, số bỏ sót và báo động giả; bộ đứng đầu F1 không nhất thiết có recall cao nhất.")

cases, seen = [], set()
def add_case(sid, start, end, case_id, why, event_id=None):
    key = (sid, round(start, 3), round(end, 3))
    if key not in seen and len(cases) < MAX_CASE_FIGURES:
        seen.add(key)
        cases.append({"case_id": case_id, "stream_id": sid, "t_start": start, "t_end": end, "event_id": event_id, "selection": why})

for target, transition in [("context__D08", "gained_TP"), ("blend__E35", "lost_TP"),
                           ("blend__E35", "gained_TP"), ("context__D08", "lost_TP")]:
    subset = TRANSITIONS.loc[TRANSITIONS["baseline"].eq("old__E35") & TRANSITIONS["candidate"].eq(target)
                             & TRANSITIONS["tiou"].eq(.3) & TRANSITIONS["transition"].eq(transition)].copy()
    subset["priority"] = np.where(subset["fall_type"].eq("Chute04"), 0, 1)
    for row in subset.sort_values(["priority", "p_max_gt", "event_id"]).head(2).to_dict("records"):
        add_case(row["stream_id"], row["t_start"], row["t_end"], row["event_id"], f"{target}: {transition} vs old at .3", row["event_id"])
still = GT_AUDIT.loc[GT_AUDIT["candidate"].eq("blend__E35") & GT_AUDIT["tiou"].eq(.3) & GT_AUDIT["tp"].eq(0)].sort_values(["p_max_gt", "event_id"])
for row in still.head(2).to_dict("records"):
    add_case(row["stream_id"], row["t_start"], row["t_end"], row["event_id"], "Blend FN with lowest p_max inside GT", row["event_id"])
fp = PRED_AUDIT.loc[PRED_AUDIT["candidate"].isin(["old__E35", "blend__E35"]) & PRED_AUDIT["tiou"].eq(.3) & PRED_AUDIT["status"].eq("FP")].sort_values(["score", "candidate"], ascending=[False, True])
for row in fp.to_dict("records"):
    add_case(row["stream_id"], row["t_start"], row["t_end"], f"fp_{row['stream_id']}_{row['pred_index']}", f"High-score FP: {row['candidate']} / {row['reason']}")
    if len(cases) >= MAX_CASE_FIGURES:
        break
case_table = pd.DataFrame(cases)
case_table.to_csv(AUDIT_DIR / "figure_selection.csv", index=False)
display(case_table)
print("Hình chọn có chủ đích, ưu tiên ca đổi trạng thái và Chute04; không đại diện tỷ lệ lỗi toàn bộ dữ liệu.")

signal_traces = {}
if PLOT_SIGNAL:
    rms = np.asarray(pipeline["train_rms"], np.float64)
    EMA_ALPHA = -np.expm1(-1. / (50 * pipeline["preprocess"]["ema_tau_s"]))
    for sid in sorted({case["stream_id"] for case in cases}):
        trace = np.empty((frames[sid], 3, 2), np.float32)
        state = previous = None
        with h5py.File(raw_paths[sid], "r") as handle:
            # Start from stream beginning so EMA/difference are not reset at the plotted crop.
            for start in range(0, frames[sid], 2048):
                stop = min(frames[sid], start + 2048)
                block, state, previous = feature_chunk(handle["cir"][:, start:stop], state, previous)
                trace[start:stop] = np.sqrt(np.square(block, dtype=np.float64).mean(-1)) / rms[None]
        signal_traces[sid] = trace
        np.savez_compressed(AUDIT_DIR / f"{sid}_signal_rms_traces.npz", rms_over_train_rms=trace)
        print("Signal traces from published CIR:", sid)

figure_notes = []
for number, case in enumerate(cases, 1):
    sid = case["stream_id"]
    left, right = max(0., case["t_start"] - 4), min(VAL_DURATIONS[sid], case["t_end"] + 4)
    a, b = audit_bounds(left, right, frames[sid])
    time = np.arange(a, b) / 50
    rows = 5 if PLOT_SIGNAL else 3
    fig, axes = plt.subplots(rows, 1, figsize=(16, 3 * rows), sharex=True, constrained_layout=True)
    for ax, candidate in zip(axes[:3], NATIVE):
        config = CANDIDATES[candidate]
        values = PROBABILITIES[config["family"]][sid][a:b]
        ax.plot(time, values, color=COLORS[candidate], linewidth=1.5, label=candidate)
        ax.axhline(config["decoder"]["high_threshold"], color="black", linestyle="--", linewidth=1, label="high")
        ax.axhline(config["decoder"]["low_threshold"], color="black", linestyle=":", linewidth=1, label="low")
        intervals = PRED_AUDIT.loc[PRED_AUDIT["candidate"].eq(candidate) & PRED_AUDIT["stream_id"].eq(sid) & PRED_AUDIT["tiou"].eq(.3)
                                  & PRED_AUDIT["t_end"].gt(left) & PRED_AUDIT["t_start"].lt(right)]
        for p in intervals.to_dict("records"):
            color = {"TP": "#009E73", "FP": "#E69F00", "IGNORED": "#777777"}[p["status"]]
            ax.plot([max(left, p["t_start"]), min(right, p["t_end"])], [1.06, 1.06], color=color, linewidth=5)
            ax.text(max(left, p["t_start"]), 1.09, p["status"], fontsize=9, color=color)
        ax.set(ylim=(-.03, 1.23), ylabel="Probability", title=candidate)
        ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1.), ncols=1)
    if PLOT_SIGNAL:
        for channel, ax in enumerate(axes[3:]):
            for radar, color in enumerate(["#0072B2", "#D55E00", "#009E73"]):
                ax.plot(time, signal_traces[sid][a:b, radar, channel], color=color, label=str([29171, 29444, 30722][radar]))
            ax.set(ylabel="RMS / train RMS", title=["Continuous EMA residual", "Frame difference"][channel])
            ax.legend(loc="upper right", ncols=3)
    for ax in axes:
        for g in [g for g in VAL_GT if g["stream_id"] == sid]:
            margin = 2 if g["ignore"] else 0
            start, end = max(left, g["t_start"] - margin), min(right, g["t_end"] + margin)
            if end > start:
                ax.axvspan(start, end, color="#777777" if g["ignore"] else "#CC3311", alpha=.12 if g["ignore"] else .17)
        ax.axvline(case["t_start"], color="#663399", linestyle="--", linewidth=.8)
        ax.axvline(case["t_end"], color="#663399", linestyle="--", linewidth=.8)
        ax.grid(alpha=.2)
    axes[-1].set(xlabel="Time from stream start (seconds)", xlim=(left, right))
    fig.suptitle(f"{sid} | {case['case_id']} | {case['selection']}\nRed: evaluable GT; grey: ignored +/-2 s; upper bars: official status at tIoU .3", fontsize=12)
    filename = f"case_{number:02d}_{sid}.png"
    fig.savefig(AUDIT_DIR / filename, dpi=160)
    plt.show(); plt.close(fig)
    details = GT_AUDIT.loc[GT_AUDIT["candidate"].isin(NATIVE) & GT_AUDIT["event_id"].eq(case["event_id"]) & GT_AUDIT["tiou"].eq(.3)]
    if len(details):
        display(details[["candidate", "tp", "reason", "p_max_gt", "fraction_ge_high_gt", "best_prediction_tiou", "members_above_high_gt", "supporting_peak_spread_s"]].round(4))
        note = "; ".join(f"{r['candidate']}: {'TP' if r['tp'] else 'FN'}, pmax={r['p_max_gt']:.4f}, best tIoU={r['best_prediction_tiou']:.3f}" for r in details.to_dict("records"))
    else:
        note = "Prediction-centered FP example; no GT identity assigned. Check all GT/ignore bands, not only the interval selected."
    print("Nhận xét định lượng:", note)
    figure_notes.append({**case, "file": filename, "note": note})
