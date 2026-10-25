from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

if not all(name in globals() for name in ["DATA_ROOT", "cache_index"]):
    raise RuntimeError("Cần DATA_ROOT và cache_index từ notebook training.")
AUDIT8_AUDIT_DIR = globals().get("AUDIT8_AUDIT_DIR", globals().get("AUDIT7_DIR"))
if AUDIT8_AUDIT_DIR is None:
    raise RuntimeError("Cần AUDIT7_DIR từ cell trước, hoặc đặt AUDIT8_AUDIT_DIR tới thư mục error_audit đã lưu.")
AUDIT8_AUDIT_DIR = Path(AUDIT8_AUDIT_DIR)
AUDIT8_CONFIG = {"fall_type": "Chute04", "pre_s": 4.0, "post_s": 5.0, "theta": 0.3, "save_window_arrays": True, "color_percentile": 99.5}


def audit8_choose_cases(meta, val_audit):
    pool = val_audit.loc[val_audit["fall_type"].eq(AUDIT8_CONFIG["fall_type"])].copy()
    chosen, used = [], set()

    def add(row, selection):
        if row["gt_id"] in used:
            return
        used.add(row["gt_id"])
        chosen.append({**row.to_dict(), "case_id": f"{len(chosen) + 1:02d}", "selection": selection})

    no_overlap = pool.loc[pool["status"].eq("FN") & pool["best_tiou"].eq(0)].sort_values(["p_max", "gt_id"])
    if len(no_overlap):
        add(no_overlap.iloc[0], "Val FN không chồng GT: p_max thấp nhất")
        other = no_overlap.loc[no_overlap["dataset"].ne(no_overlap.iloc[0]["dataset"])]
        if len(other):
            add(other.iloc[0], "Val FN không chồng GT: vị trí khác, p_max thấp nhất")
    overlap = pool.loc[pool["status"].eq("FN") & pool["best_tiou"].gt(0)].sort_values(["best_tiou", "gt_id"])
    if len(overlap):
        add(overlap.iloc[0], "Val FN có chồng GT: best tIoU thấp nhất")
    tp = pool.loc[pool["status"].eq("TP")].copy()
    if chosen and len(tp.loc[tp["dataset"].eq(chosen[0]["dataset"])]):
        tp = tp.loc[tp["dataset"].eq(chosen[0]["dataset"])].copy()
    if len(tp):
        tp["distance"] = (tp["matched_tiou"] - tp["matched_tiou"].median()).abs()
        add(tp.sort_values(["distance", "gt_id"]).iloc[0], "Val TP: matched tIoU gần trung vị; ưu tiên cùng vị trí với FN đầu")
    for dataset in sorted(pool["dataset"].dropna().unique())[:2]:
        train = meta.loc[meta["split"].eq("train") & meta["evaluable"] & meta["fall_type"].eq(AUDIT8_CONFIG["fall_type"]) & meta["dataset"].eq(dataset)].copy()
        if len(train):
            duration = train["t_end"] - train["t_start"]
            train["distance"] = (duration - duration.median()).abs()
            row = train.sort_values(["distance", "gt_id"]).iloc[0].copy()
            row["status"] = "TRAIN_NO_PRED"
            add(row, "Train evaluable: thời lượng gần trung vị; không chọn theo biên độ")
    if not chosen:
        raise ValueError("Không có ví dụ Chute04 phù hợp.")
    columns = ["case_id", "gt_id", "event_id", "stream_id", "split", "dataset", "fall_type", "status", "t_start", "t_end", "p_max", "best_tiou", "matched_tiou", "selection"]
    return pd.DataFrame(chosen).reindex(columns=columns)


def audit8_read_window(case, row, root, scales, ground, rate, margin, serials):
    n = int(row["frames"])
    start = max(0, int(np.floor((case["t_start"] - AUDIT8_CONFIG["pre_s"]) * rate)))
    end = min(n, int(np.ceil((case["t_end"] + AUDIT8_CONFIG["post_s"]) * rate)))
    if not 0 <= start < end <= n:
        raise ValueError("Khoảng đọc CIR không hợp lệ.")
    path = root / "streams" / case["split"] / f"stream_{case['stream_id'].rsplit('_', 1)[1]}.h5"
    read_start = max(0, start - 1)
    with h5py.File(path, "r") as handle:
        if handle["cir"].shape != (3, n, 368) or np.asarray(handle["radar_serials"]).reshape(-1).tolist() != serials:
            raise ValueError(f"Schema/radar không khớp: {case['stream_id']}")
        block = np.asarray(handle["cir"][:, read_start:end, :], dtype=np.float32)
        stamps = np.asarray(handle["t"][read_start:end]).reshape(-1)
    if not np.isfinite(block).all() or not np.allclose(stamps, np.arange(read_start, end) / rate, rtol=0, atol=1e-6):
        raise ValueError(f"CIR/timestamp lỗi: {case['gt_id']}")
    offset = start - read_start
    raw = block[:, offset:, :].copy()
    difference = np.zeros_like(block)
    difference[:, 1:, :] = block[:, 1:, :] - block[:, :-1, :]
    difference = difference[:, offset:, :].transpose(1, 0, 2)
    feature_map = np.load(row["feature_path"], mmap_mode="r", allow_pickle=False)
    try:
        if feature_map.shape != (n, 3, 2, 368):
            raise ValueError("Feature cache sai shape.")
        features = np.array(feature_map[start:end], copy=True)
    finally:
        feature_map._mmap.close()
    target_map = np.load(row["target_path"], mmap_mode="r", allow_pickle=False)
    try:
        if target_map.shape != (n,):
            raise ValueError("Target cache sai shape.")
        targets = np.array(target_map[start:end], copy=True)
    finally:
        target_map._mmap.close()
    if not np.isfinite(features).all():
        raise ValueError("Feature cache chứa NaN/Inf.")
    delta_error = float(np.max(np.abs(features[:, :, 1] - difference)))
    if not np.allclose(features[:, :, 1], difference, rtol=1e-6, atol=1e-10):
        raise AssertionError(f"Sai phân trong cache không khớp raw CIR: {case['gt_id']}")
    frames = np.arange(start, end)
    expected = np.zeros(end - start, dtype=np.int8)
    ignored_mask = np.zeros(end - start, dtype=bool)
    other_positive = np.zeros(end - start, dtype=bool)
    for ignore in [True, False]:
        for g in ground:
            if g["stream_id"] != case["stream_id"] or g["ignore"] != ignore:
                continue
            pad = margin if ignore else 0
            left = math.ceil((g["t_start"] - pad) * rate - 1e-7)
            right = math.ceil((g["t_end"] + pad) * rate - 1e-7)
            mask = (frames >= left) & (frames < right)
            expected[mask] = -1 if ignore else 1
            if ignore:
                ignored_mask |= mask
            elif g["gt_id"] != case["gt_id"]:
                other_positive |= mask
    if not np.array_equal(targets, expected):
        raise AssertionError(f"Target cache không khớp GT/ignore: {case['gt_id']}")
    time = frames / rate
    focus = (frames >= math.ceil(case["t_start"] * rate - 1e-7)) & (frames < math.ceil(case["t_end"] * rate - 1e-7))
    if not focus.any() or not (targets[focus] == 1).all():
        raise AssertionError("GT được chọn không phải evaluable positive trong cache.")
    rms = np.sqrt(np.mean(np.square(features.astype(np.float64) / scales[None, :, :, None]), axis=3))
    repeat = np.all(difference == 0, axis=2)
    valid_pair = frames > 0
    checks = {"case_id": case["case_id"], "gt_id": case["gt_id"], "frames": end - start, "window_start_s": start / rate, "window_end_s": end / rate, "timestamp_ok": True, "target_matches": True, "cache_delta_max_abs_error": delta_error,
              "context_other_evaluable_frames": int((other_positive & ~focus).sum()), "context_ignored_zone_frames": int((ignored_mask & ~focus).sum()), "source_hdf5": str(path), "raw_window_sha256": hashlib.sha256(raw.tobytes()).hexdigest(), "feature_window_sha256": hashlib.sha256(features.tobytes()).hexdigest()}
    stats = []
    for ri, radar in enumerate(serials):
        record = {"case_id": case["case_id"], "gt_id": case["gt_id"], "status": case["status"], "radar": radar}
        for name, mask in [("pre", time < case["t_start"] - 1e-8), ("gt", focus), ("post", time >= case["t_end"] - 1e-8)]:
            record[f"{name}_frames"] = int(mask.sum())
            for ci, channel in enumerate(["ema", "delta"]):
                record[f"{channel}_rms_{name}"] = float(np.sqrt(np.mean(rms[mask, ri, ci] ** 2))) if mask.any() else np.nan
        record["gt_repeat_pair_pct"] = float(100 * repeat[focus & valid_pair, ri].mean()) if (focus & valid_pair).any() else np.nan
        record["window_delta_peak_offset_s"] = float(time[int(np.argmax(rms[:, ri, 1]))] - case["t_start"])
        stats.append(record)
    return {"case": case, "raw": raw, "features": features, "targets": targets, "time": time, "rms": rms, "checks": checks, "stats": stats}


audit8_settings7 = json.loads((AUDIT8_AUDIT_DIR / "settings.json").read_text(encoding="utf-8"))
audit8_baseline = Path(audit8_settings7["baseline_directory"])
for name, digest in audit8_settings7["artifact_sha256"].items():
    if hashlib.sha256((audit8_baseline / name).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Artifacts baseline đã đổi từ lần audit: {name}")
for name, digest in audit8_settings7["source_sha256"].items():
    if hashlib.sha256((Path(DATA_ROOT) / name).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Metadata/evaluator đã đổi: {name}")
audit8_manifest = json.loads((audit8_baseline / "manifest.json").read_text(encoding="utf-8"))
audit8_scales = np.asarray(audit8_manifest["metadata"]["train_rms"], dtype=np.float64)
audit8_preprocess = audit8_manifest["metadata"]["preprocess"]
if audit8_scales.shape != (3, 2) or not np.isfinite(audit8_scales).all() or (audit8_scales <= 0).any():
    raise ValueError("Train RMS không hợp lệ.")
if audit8_preprocess["channels"] != ["ema_residual", "frame_difference"] or audit8_preprocess["state_reset"] != "stream_start_only":
    raise ValueError("Cell chỉ hỗ trợ cache EMA/delta liên tục theo stream của baseline.")
audit8_rate = float(audit8_preprocess["rate_hz"])
audit8_serials = [29171, 29444, 30722]
if audit8_rate != 50.0 or audit8_preprocess["radar_serials"] != audit8_serials:
    raise ValueError("Tần số/thứ tự radar khác baseline.")
audit8_spec = importlib.util.spec_from_file_location("audit8_official", Path(DATA_ROOT) / "src/abc2027/evaluate.py")
audit8_evaluator = importlib.util.module_from_spec(audit8_spec)
audit8_spec.loader.exec_module(audit8_evaluator)
audit8_ground = [dict(g, gt_id=f"gt_{i:04d}") for i, g in enumerate(audit8_evaluator.load_ground_truth(Path(DATA_ROOT) / "streams_events.csv", ignore_flagged=True))]
audit8_meta = pd.read_csv(Path(DATA_ROOT) / "streams_events.csv")
if len(audit8_meta) != len(audit8_ground):
    raise ValueError("Metadata khác danh sách GT.")
audit8_meta["gt_id"] = [g["gt_id"] for g in audit8_ground]
audit8_meta["evaluable"] = [not g["ignore"] for g in audit8_ground]
audit8_meta["split"] = audit8_meta["stream_id"].str.split("_").str[0]
audit8_meta["dataset"] = audit8_meta["dataset"].fillna("")
audit8_gt7 = pd.read_csv(AUDIT8_AUDIT_DIR / "ground_truth_audit.csv", keep_default_na=False)
audit8_val = audit8_gt7.merge(audit8_meta[["gt_id", "event_id", "stream_id", "t_start", "t_end", "split", "dataset", "fall_type", "evaluable"]], on="gt_id", suffixes=("", "_meta"), validate="one_to_one")
if len(audit8_val) != int((audit8_meta["split"].eq("val") & audit8_meta["evaluable"]).sum()) or not audit8_val["evaluable"].all() or not audit8_val["split"].eq("val").all():
    raise ValueError("Bảng audit không phủ đúng evaluable validation.")
if not audit8_val["stream_id"].eq(audit8_val["stream_id_meta"]).all() or any(not np.allclose(audit8_val[key], audit8_val[key + "_meta"], rtol=0, atol=1e-8) for key in ["t_start", "t_end"]):
    raise ValueError("GT ID/thời gian không khớp metadata.")
audit8_frame_counts = {r["stream_id"]: int(r["frames"]) for r in audit8_manifest["metadata"]["streams"]}
audit8_durations = {sid: n / audit8_rate for sid, n in audit8_frame_counts.items() if sid.startswith("val_")}
audit8_predictions = [dict(p, pred_id=f"pred_{i:04d}") for i, p in enumerate(audit8_evaluator.validate_predictions(audit8_baseline / "best_val_predictions.csv", audit8_durations))]
audit8_matched, audit8_pred_status = {}, {}
for sid in sorted(audit8_durations):
    gs = [g for g in audit8_ground if g["stream_id"] == sid]
    ps = [p for p in audit8_predictions if p["stream_id"] == sid]
    result = audit8_evaluator._match_stream(gs, ps, AUDIT8_CONFIG["theta"])
    matched_indices = {pi for pi, _, _ in result["pairs"]}
    for pi, gi, tiou in result["pairs"]:
        audit8_matched[result["scored"][gi]["gt_id"]] = (ps[pi]["pred_id"], tiou)
    for pi, p in enumerate(ps):
        ignored = any(g["ignore"] and min(p["t_end"], g["t_end"] + audit8_evaluator.IGNORE_MARGIN_S) > max(p["t_start"], g["t_start"] - audit8_evaluator.IGNORE_MARGIN_S) for g in gs)
        audit8_pred_status[p["pred_id"]] = "TP" if pi in matched_indices else "IGNORED" if ignored else "FP"
for row in audit8_val.to_dict("records"):
    matched = audit8_matched.get(row["gt_id"])
    if row["status"] != ("TP" if matched else "FN") or row["matched_pred_id"] != (matched[0] if matched else ""):
        raise AssertionError("Trạng thái/matching audit khác evaluator.")
audit8_val["matched_tiou"] = audit8_val["gt_id"].map(lambda key: audit8_matched[key][1] if key in audit8_matched else np.nan)
with np.load(audit8_baseline / "best_val_probabilities.npz", allow_pickle=False) as saved:
    if set(saved.files) != set(audit8_durations):
        raise ValueError("Danh sách probability khác validation.")
    audit8_probs = {sid: saved[sid].copy() for sid in saved.files}
for sid, values in audit8_probs.items():
    if values.shape != (audit8_frame_counts[sid],) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError(f"Probability lỗi: {sid}")
audit8_recall = audit8_val.assign(tp=audit8_val["status"].eq("TP"), fn=audit8_val["status"].eq("FN")).groupby("fall_type").agg(evaluable=("gt_id", "size"), tp=("tp", "sum"), fn=("fn", "sum")).reset_index()
audit8_recall["recall_at_0_3"] = audit8_recall["tp"] / audit8_recall["evaluable"]
audit8_selection = audit8_choose_cases(audit8_meta, audit8_val)
audit8_composition = pd.read_csv(Path(DATA_ROOT) / "streams_composition.csv")
if cache_index["stream_id"].duplicated().any():
    raise ValueError("cache_index có stream trùng.")
audit8_cache = cache_index.set_index("stream_id").to_dict("index")
for case in audit8_selection.to_dict("records"):
    row = audit8_cache.get(case["stream_id"])
    if row is None or row["split"] != case["split"] or int(row["frames"]) != audit8_frame_counts[case["stream_id"]]:
        raise ValueError(f"Cache index không khớp: {case['stream_id']}")
    if not all(Path(row[key]).is_file() for key in ["feature_path", "target_path"]):
        raise FileNotFoundError("Cache runtime không còn. Cần tạo lại cache trước khi chạy audit CIR.")
audit8_windows, audit8_segments = [], []
for case in audit8_selection.to_dict("records"):
    window = audit8_read_window(case, audit8_cache[case["stream_id"]], Path(DATA_ROOT), audit8_scales, audit8_ground, audit8_rate, audit8_evaluator.IGNORE_MARGIN_S, audit8_serials)
    left, right = window["checks"]["window_start_s"], window["checks"]["window_end_s"]
    segments = audit8_composition.loc[audit8_composition["stream_id"].eq(case["stream_id"]) & audit8_composition["t_start"].lt(right) & audit8_composition["t_end"].gt(left)].copy()
    segments.insert(0, "case_id", case["case_id"])
    window["segments"] = segments
    audit8_segments.append(segments)
    audit8_windows.append(window)
    print(f"[{case['case_id']}/{len(audit8_selection):02d}] {case['stream_id']} | {case['gt_id']} | {case['status']} | timestamp/cache/nhãn: PASS", flush=True)
audit8_checks = pd.DataFrame([w["checks"] for w in audit8_windows])
audit8_stats = pd.DataFrame([r for w in audit8_windows for r in w["stats"]])
audit8_segment_table = pd.concat(audit8_segments, ignore_index=True)
audit8_raw_limit = max(float(np.percentile(np.concatenate([np.abs(w["raw"][:, ::3, ::2]).ravel() for w in audit8_windows]), AUDIT8_CONFIG["color_percentile"])), 1e-12)
for w in audit8_windows:
    w["ema_display"] = np.arcsinh(w["features"][:, :, 0, :] / audit8_scales[None, :, 0, None]).transpose(1, 0, 2)
audit8_ema_limit = max(float(np.percentile(np.concatenate([np.abs(w["ema_display"][:, ::3, ::2]).ravel() for w in audit8_windows]), AUDIT8_CONFIG["color_percentile"])), 1e-12)
audit8_delta_limit = max(1.0, max(float(w["rms"][:, :, 1].max()) for w in audit8_windows) * 1.05)
AUDIT8_DIR = audit8_baseline / ("chute04_signal_audit_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
AUDIT8_DIR.mkdir(parents=True, exist_ok=False)
for name, table in {"recall_by_type": audit8_recall, "chute04_all_validation": audit8_val.loc[audit8_val["fall_type"].eq(AUDIT8_CONFIG["fall_type"])], "selected_cases": audit8_selection, "window_checks": audit8_checks, "signal_statistics": audit8_stats, "source_segments": audit8_segment_table}.items():
    table.to_csv(AUDIT8_DIR / f"{name}.csv", index=False)
print("\n=== RECALL THEO LOẠI TÉ — VALIDATION, tIoU 0.3 ===")
display(audit8_recall.round(4))
print("\n=== VÍ DỤ CHỌN CÓ CHỦ ĐÍCH — TRAIN KHÔNG CÓ PREDICTION ===")
display(audit8_selection[["case_id", "gt_id", "stream_id", "dataset", "status", "t_start", "t_end", "p_max", "selection"]].round(4))
print("\n=== ĐỐI CHIẾU TIMESTAMP / CACHE / NHÃN ===")
display(audit8_checks.drop(columns=["source_hdf5", "raw_window_sha256", "feature_window_sha256"]))
print("\n=== TÍN HIỆU THEO RADAR — RMS CHIA CHO TRAIN RMS, KHÔNG PHẢI SNR ===")
display(audit8_stats[["case_id", "radar", "delta_rms_pre", "delta_rms_gt", "delta_rms_post", "ema_rms_gt", "gt_repeat_pair_pct", "window_delta_peak_offset_s"]].round(4))
print("Pre/post là ngữ cảnh trước/sau GT, không mặc định là nền sạch. Repeat là cặp frame bằng nhau, không tự chứng minh mất gói.")
print("\n=== SEGMENT NGUỒN TRONG CỬA SỔ — CHỈ AUDIT ===")
display(audit8_segment_table[["case_id", "segment_id", "kind", "label", "dataset", "t_start", "t_end", "source_t0", "source_t1"]])

audit8_prediction_colors = {"TP": "seagreen", "FP": "darkorange", "IGNORED": "slategray"}
for w in audit8_windows:
    case, times = w["case"], w["time"]
    relative = times - case["t_start"]
    extent = [relative[0], relative[-1] + 1 / audit8_rate, 0, 368]
    length = case["t_end"] - case["t_start"]
    fig = plt.figure(figsize=(15, 11), layout="constrained")
    grid = fig.add_gridspec(5, 2, height_ratios=[1.15, 1, 1, 1, 1.15])
    probability_ax = fig.add_subplot(grid[0, :])
    plot_axes = [probability_ax]
    if case["split"] == "val":
        frames = np.rint(times * audit8_rate).astype(np.int64)
        probability = audit8_probs[case["stream_id"]][frames]
        probability_ax.plot(relative, probability, color="navy", lw=1.2, label="P(fall)")
        for key, style, color in [("high_threshold", "--", "crimson"), ("low_threshold", ":", "darkgoldenrod")]:
            probability_ax.axhline(audit8_settings7["decoder"][key], ls=style, color=color, lw=1, label=key.split("_")[0])
        for p in audit8_predictions:
            if p["stream_id"] == case["stream_id"]:
                a, b = max(times[0], p["t_start"]), min(times[-1] + 1 / audit8_rate, p["t_end"])
                if a < b:
                    probability_ax.broken_barh([(a - case["t_start"], b - a)], (-0.19, 0.09), facecolors=audit8_prediction_colors[audit8_pred_status[p["pred_id"]]])
        probability_ax.legend(loc="upper right", ncols=3, fontsize=8)
    else:
        probability = np.array([], dtype=np.float32)
        probability_ax.text(0.5, 0.5, "TRAIN: chỉ xem tín hiệu và nhãn; không chạy inference / không gán TP-FN", transform=probability_ax.transAxes, ha="center", fontsize=10)
    probability_ax.set(ylabel="P(fall)\nDự đoán ở dưới", ylim=(-0.25, 1.05))
    heat_axes = [[], []]
    for ri, radar in enumerate(audit8_serials):
        for column, (key, limit, title) in enumerate([("raw", audit8_raw_limit, "Raw CIR — biên độ gốc"), ("ema_display", audit8_ema_limit, "asinh(EMA residual / train RMS)")]):
            ax = fig.add_subplot(grid[ri + 1, column])
            im = ax.imshow(w[key][ri].T, origin="lower", aspect="auto", extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
            ax.set_ylabel(f"Radar {radar}\nRange bin")
            if ri == 0:
                ax.set_title(title, fontsize=10)
            heat_axes[column].append(ax)
            plot_axes.append(ax)
            if ri == 2:
                fig.colorbar(im, ax=heat_axes[column], shrink=0.8, label="CIR" if column == 0 else "asinh(normalized residual)")
    delta_ax = fig.add_subplot(grid[4, :])
    for ri, radar in enumerate(audit8_serials):
        delta_ax.plot(relative, w["rms"][:, ri, 1], label=str(radar), lw=1)
    delta_ax.set_yscale("symlog", linthresh=0.1)
    delta_ax.set(xlabel="Thời gian so với bắt đầu GT (giây)", ylabel="Delta RMS / train RMS", ylim=(0, audit8_delta_limit))
    delta_ticks = [value for value in [0, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000] if value <= audit8_delta_limit]
    delta_ax.set_yticks(delta_ticks, labels=[f"{value:g}" for value in delta_ticks])
    delta_ax.legend(loc="upper right", ncols=3, fontsize=8)
    plot_axes.append(delta_ax)
    bounds = sorted(set(w["segments"]["t_start"].tolist() + w["segments"]["t_end"].tolist()))
    for ax in plot_axes:
        ax.axvspan(0, length, color="crimson", alpha=0.10)
        ax.axvline(0, color="black", ls="--", lw=0.9)
        ax.axvline(length, color="black", ls="--", lw=0.9)
        for boundary in bounds:
            if times[0] < boundary < times[-1] + 1 / audit8_rate:
                ax.axvline(boundary - case["t_start"], color="gray", ls=":", lw=0.7)
        ax.set_xlim(extent[0], extent[1])
    for g in audit8_ground:
        if g["stream_id"] != case["stream_id"] or g["gt_id"] == case["gt_id"]:
            continue
        margin = audit8_evaluator.IGNORE_MARGIN_S if g["ignore"] else 0
        a, b = max(times[0], g["t_start"] - margin), min(times[-1] + 1 / audit8_rate, g["t_end"] + margin)
        if a < b:
            probability_ax.axvspan(a - case["t_start"], b - case["t_start"], color="gray" if g["ignore"] else "purple", alpha=0.16)
    fig.suptitle(f"{case['case_id']} | {case['stream_id']} | {case['gt_id']} | {case['dataset']} | Chute04 | {case['status']}", fontsize=12)
    fig.savefig(AUDIT8_DIR / f"case_{case['case_id']}_{case['gt_id']}.png", dpi=150, bbox_inches="tight")
    if AUDIT8_CONFIG["save_window_arrays"]:
        np.savez_compressed(AUDIT8_DIR / f"case_{case['case_id']}_{case['gt_id']}.npz", raw=w["raw"], cached_features=w["features"], targets=w["targets"], time_s=times, probability=probability)
    plt.show()
    plt.close(fig)
audit8_settings = {"config": AUDIT8_CONFIG, "source_audit_directory": str(AUDIT8_AUDIT_DIR), "baseline_directory": str(audit8_baseline), "best_epoch": audit8_settings7["best_epoch"], "model_sha256": audit8_settings7["model_sha256"], "decoder": audit8_settings7["decoder"], "source_sha256": audit8_settings7["source_sha256"], "baseline_artifact_sha256": audit8_settings7["artifact_sha256"], "audit_table_sha256": hashlib.sha256((AUDIT8_AUDIT_DIR / "ground_truth_audit.csv").read_bytes()).hexdigest(), "train_rms": audit8_scales.tolist(), "preprocess": audit8_preprocess,
                   "color_limits": {"raw": audit8_raw_limit, "asinh_ema": audit8_ema_limit, "delta_rms_ymax": audit8_delta_limit}, "color_limits_scope": "shared across selected cases and radars, separately per column; visualization only", "ema_source": "existing continuous-stream cache; no window-local EMA reset", "cache_checks": "raw delta equality and target equality on selected windows; not a full EMA recomputation", "source_segments": "audit only; never features or filter reset points", "train_probability": "not computed; empty array in NPZ", "new_inference": False, "optimizer_steps": 0, "selection": "purposeful; not representative population estimates", "rms": "pooled RMS across frames and bins divided by train RMS, not SNR; pre/post may contain other activity or falls", "peak_offset": "argmax of delta RMS in selected window relative to GT start; not fall onset or online alarm latency"}
(AUDIT8_DIR / "settings.json").write_text(json.dumps(audit8_settings, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
print("Đỏ nhạt/biên đen: GT đang xét. Trên ô xác suất: tím là GT khác; xám nhạt là ignored ±2 s. Vạch xám chấm: biên segment nguồn.")
print("Thanh prediction: xanh = TP, cam = FP, xám = ignored tại tIoU 0.3. Heatmap dùng thang màu chung theo cột, có bão hòa ở P99.5; không sửa dữ liệu.")
print("EMA lấy nguyên từ cache liên tục. Đỉnh delta không tự xác định thời điểm té; ví dụ có chủ đích không đại diện toàn tập.")
