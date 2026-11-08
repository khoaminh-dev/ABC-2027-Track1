EF_FIGURES = []
ef_order = EF_RESULTS.candidate.tolist()[::-1]
ef_chart = EF_RESULTS.set_index("candidate").loc[ef_order]
fig, axes = plt.subplots(1, 3, figsize=(18, 7), gridspec_kw={"width_ratios": [1.4, 1, 1]}, layout="constrained")
y = np.arange(len(ef_chart))
colors = ["#15803d" if c == EF_SELECTED else "#2563eb" if c in NATIVE else "#ea580c" for c in ef_order]
axes[0].barh(y, ef_chart.mean_event_f1, color=colors)
axes[0].set_yticks(y, ef_order)
axes[0].set_xlim(0, 1.04)
axes[0].set_title("Official mean event F1 (.1 / .3 / .5)")
for i, v in enumerate(ef_chart.mean_event_f1):
    axes[0].text(v + .008, i, f"{v:.4f}", va="center", fontsize=9)
for ax, col, title in zip(axes[1:], ["fp@0.3", "fn@0.3"], ["False positives at tIoU .3", "Missed events at tIoU .3"]):
    ax.barh(y, ef_chart[col], color=colors)
    ax.set_yticks(y, [])
    ax.set_title(title)
    for i, v in enumerate(ef_chart[col]):
        ax.text(v + .1, i, str(int(v)), va="center")
    ax.set_xlim(0, max(1, float(ef_chart[col].max()) * 1.15 + 1))
for ax in axes:
    ax.grid(axis="x", alpha=.2)
fig.suptitle("Frozen-model event rescue: all candidates, including negative results", fontsize=15)
file = AUDIT_DIR / "01_all_candidates.png"
fig.savefig(file, dpi=160, bbox_inches="tight"); plt.show(); plt.close(fig)
EF_FIGURES.append(file.name)
print("Đọc hình: F1 cao hơn tốt hơn; FP/FN thấp hơn tốt hơn. Màu xanh lá = được chọn trên development, không phải test.")

fig, axes = plt.subplots(1, 2, figsize=(16, 7), layout="constrained")
for ax, theta in zip(axes, [.3, .5]):
    table = EF_RECALL.loc[EF_RECALL.tiou.eq(theta)].pivot(index="candidate", columns="fall_type", values="recall").reindex(EF_RESULTS.candidate)
    im = ax.imshow(table.to_numpy(), vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(table.columns)), table.columns)
    ax.set_yticks(range(len(table)), table.index, fontsize=9)
    ax.set_title(f"Recall by fall type | tIoU {theta}")
    for i in range(len(table)):
        for j in range(len(table.columns)):
            v = table.iloc[i, j]
            ax.text(j, i, f"{v:.2f}" if pd.notna(v) else "N/A", ha="center", va="center", color="white" if v > .6 else "black")
fig.colorbar(im, ax=axes, shrink=.7)
file = AUDIT_DIR / "02_recall_all_types.png"
fig.savefig(file, dpi=160, bbox_inches="tight"); plt.show(); plt.close(fig)
EF_FIGURES.append(file.name)
print("Đọc hình: recall không phải accuracy; xem cả FP và tIoU .5, không chỉ Chute04 hay tIoU .3.")

# If a control wins, still inspect the best locked fusion arm; label it explicitly.
EF_DIAGNOSTIC = EF_SELECTED if EF_SELECTED not in NATIVE else next(c for c in EF_RESULTS.candidate if c not in NATIVE)
ef_policy = next(p for p in EF_PLAN if p["id"] == EF_DIAGNOSTIC)
ef_anchor = ef_policy["anchor"] + "__E35"
pool = EF_TRANSITIONS.loc[EF_TRANSITIONS.candidate.eq(EF_DIAGNOSTIC) & EF_TRANSITIONS.baseline.eq(ef_anchor) & EF_TRANSITIONS.tiou.eq(.3)]
case_rows = []
for transition, limit in [("gained_TP", 2), ("still_FN", 2)]:
    subset = pool.loc[pool.transition.eq(transition)].sort_values(["fall_type", "stream_id", "t_start"], ascending=[False, True, True])
    for r in subset.head(limit).to_dict("records"):
        case_rows.append({"kind": transition, "stream_id": r["stream_id"], "start": r["t_start"], "end": r["t_end"], "event_id": r["event_id"]})
subset = EF_OUTCOMES.loc[EF_OUTCOMES.candidate.eq(EF_DIAGNOSTIC) & EF_OUTCOMES.tiou.eq(.3) & EF_OUTCOMES.official_added_status.eq("FP")]
for r in subset.sort_values(["stream_id", "t_start"]).head(2).to_dict("records"):
    case_rows.append({"kind": "added_FP", "stream_id": r["stream_id"], "start": r["t_start"], "end": r["t_end"], "event_id": "prediction_not_GT"})
case_rows = case_rows[:MAX_CASE_FIGURES]
pd.DataFrame(case_rows, columns=["kind", "stream_id", "start", "end", "event_id"]).to_csv(AUDIT_DIR / "selected_illustrations_NOT_representative.csv", index=False)
for number, case in enumerate(case_rows, 1):
    sid = case["stream_id"]
    left, right = max(0., case["start"] - 3), min(VAL_DURATIONS[sid], case["end"] + 3)
    a, b = audit_bounds(left, right, frames[sid])
    t = np.arange(a, b) / 50
    fig, axes = plt.subplots(3, 1, figsize=(15, 8), sharex=True, layout="constrained", gridspec_kw={"height_ratios": [2, 1.2, 1.5]})
    for family, color in [("old", "#2563eb"), ("context", "#ea580c"), ("blend", "#7c3aed")]:
        axes[0].plot(t, PROBABILITIES[family][sid][a:b], color=color, label=family, linewidth=1.7)
    axes[0].axhline(.8, color="#64748b", linestyle="--", label="E35 high .80")
    axes[0].axhline(.35, color="#ea580c", linestyle=":", label="D08 high .35")
    axes[0].set_ylim(-.04, 1.04); axes[0].set_ylabel("Frame probability"); axes[0].legend(ncol=5, fontsize=9)
    for i, member in enumerate(context_ids):
        axes[1].plot(t, MEMBERS[member][sid][a:b], label=f"context member {i}", linewidth=1.5)
    axes[1].set_ylim(-.04, 1.04); axes[1].set_ylabel("Member probability"); axes[1].legend(loc="upper right")
    for g in VAL_GT:
        if g["stream_id"] != sid:
            continue
        ga, gb = (g["t_start"]-official_evaluator.IGNORE_MARGIN_S, g["t_end"]+official_evaluator.IGNORE_MARGIN_S) if g["ignore"] else (g["t_start"], g["t_end"])
        if gb > left and ga < right:
            for ax in axes[:2]:
                ax.axvspan(max(left, ga), min(right, gb), color="#64748b" if g["ignore"] else "#ef4444", alpha=.18)
            if not g["ignore"]:
                axes[2].broken_barh([(g["t_start"], g["t_end"]-g["t_start"])], (2.1, .5), facecolors="#dc2626")
    for name, ypos, color in [(ef_anchor, 1.1, "#2563eb"), (EF_DIAGNOSTIC, .1, "#16a34a")]:
        for p in EF_PREDICTIONS[name]:
            if p["stream_id"] == sid and p["t_end"] > left and p["t_start"] < right:
                axes[2].broken_barh([(p["t_start"], p["t_end"]-p["t_start"])], (ypos, .5), facecolors=color)
    axes[2].set_yticks([.35, 1.35, 2.35], ["Fusion events", "Anchor events", "Evaluable GT"])
    axes[2].set_ylim(0, 2.8); axes[2].set_xlim(left, right); axes[2].set_xlabel("Stream time (seconds)")
    for ax in axes:
        ax.grid(axis="x", alpha=.2)
    fig.suptitle(f"{EF_DIAGNOSTIC} | {sid} | {case['kind']} | {case['event_id']}", fontsize=13)
    file = AUDIT_DIR / f"case_{number:02d}_{case['kind']}.png"
    fig.savefig(file, dpi=150, bbox_inches="tight"); plt.show(); plt.close(fig)
    EF_FIGURES.append(file.name)
    print(f"Ca {number}: {case['kind']} @ tIoU .3. Đỏ nhạt=GT; xám=ignore ±2s. Dữ liệu probability thật từ checkpoint; không phải tín hiệu CIR hay SNR.")
print("Hình chọn có chủ đích, không đại diện tỷ lệ lỗi. Các ca và kết quả đầy đủ nằm trong CSV.")
