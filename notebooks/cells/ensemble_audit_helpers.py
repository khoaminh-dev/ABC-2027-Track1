def audit_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_json(value, path):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def audit_child(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Artifact path outside bundle")
    return path


def audit_bounds(start, end, n, rate=50.):
    return max(0, min(n, math.ceil(start * rate - 1e-7))), max(0, min(n, math.ceil(end * rate - 1e-7)))


def audit_average(probabilities, weights):
    if not probabilities or len(weights) != len(probabilities) or min(weights) < 0 or not np.isclose(sum(weights), 1.):
        raise ValueError("Invalid weights")
    keys = set(probabilities[0])
    if any(set(p) != keys for p in probabilities):
        raise ValueError("Member stream mismatch")
    return {sid: sum(w * p[sid].astype(np.float64) for p, w in zip(probabilities, weights)).astype(np.float32)
            for sid in sorted(keys)}


def audit_validate_probability(probability, frames):
    if set(probability) != set(frames):
        raise ValueError("Probability stream mismatch")
    for sid, n in frames.items():
        p = probability[sid]
        if p.shape != (n,) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError(f"Invalid probability: {sid}")


def audit_iou(a, b):
    return official_evaluator.temporal_iou(a["t_start"], a["t_end"], b["t_start"], b["t_end"])


def audit_overlap(a, b):
    return min(a["t_end"], b["t_end"]) > max(a["t_start"], b["t_start"])


def audit_event_tables(candidate, probabilities, predictions, ground, durations, decoder, metadata, member_probabilities, weights):
    """Use official pairs first; no secondary matcher to decide TP/FP/FN."""
    gt_rows, pred_rows = [], []
    for sid in sorted(durations):
        gt = [g for g in ground if g["stream_id"] == sid]
        pred = [p for p in predictions if p["stream_id"] == sid]
        ignored = [dict(g, t_start=g["t_start"] - official_evaluator.IGNORE_MARGIN_S,
                        t_end=g["t_end"] + official_evaluator.IGNORE_MARGIN_S) for g in gt if g["ignore"]]
        p = probabilities[sid]
        for theta in [.3, .5]:
            match = official_evaluator._match_stream(gt, pred, theta)
            by_gt = {j: (i, tiou) for i, j, tiou in match["pairs"]}
            by_pred = {i: (j, tiou) for i, j, tiou in match["pairs"]}
            ignored_count = fp_count = 0
            for i, prediction in enumerate(match["predictions"]):
                overlaps = [audit_iou(prediction, g) for g in match["scored"]]
                best_iou = max(overlaps, default=0.)
                if i in by_pred:
                    status, reason = "TP", "official_match"
                elif any(audit_overlap(prediction, g) for g in ignored):
                    status, reason = "IGNORED", "unmatched_overlap_ignore_zone"
                    ignored_count += 1
                else:
                    status = "FP"
                    fp_count += 1
                    reason = "competition_or_duplicate" if best_iou >= theta else "overlap_low_tiou" if best_iou > 0 else "no_evaluable_overlap"
                matched_gt = match["scored"][by_pred[i][0]] if i in by_pred else None
                pred_rows.append({"candidate": candidate, "stream_id": sid, "tiou": theta, "pred_index": i,
                                  "t_start": prediction["t_start"], "t_end": prediction["t_end"], "score": prediction["score"],
                                  "duration_s": prediction["t_end"] - prediction["t_start"], "status": status, "reason": reason,
                                  "best_evaluable_tiou": best_iou,
                                  "matched_gt_start": matched_gt["t_start"] if matched_gt else np.nan})
            assert fp_count == match["false_positive"] and ignored_count == match["ignored_predictions"]
            for j, g in enumerate(match["scored"]):
                key = (sid, round(g["t_start"], 7), round(g["t_end"], 7))
                if key not in metadata:
                    raise ValueError("Missing/ambiguous event metadata")
                info = metadata[key]
                a, b = audit_bounds(g["t_start"], g["t_end"], len(p))
                if b <= a:
                    raise ValueError("GT contains no frames")
                overlaps = [audit_iou(g, prediction) for prediction in pred]
                best_iou = max(overlaps, default=0.)
                p_max = float(p[a:b].max())
                found = j in by_gt
                if found:
                    reason = "matched"
                elif best_iou >= theta:
                    reason = "eligible_overlap_but_greedy_competition"
                elif best_iou > 0:
                    reason = "prediction_overlap_low_tiou"
                elif p_max < decoder["high_threshold"]:
                    reason = "no_overlap_and_no_high_inside_gt"
                else:
                    reason = "no_overlap_despite_high_inside_gt"
                member_peaks = [float(m[sid][a:b].max()) for m in member_probabilities]
                member_times = [int(m[sid][a:b].argmax()) / 50 for m in member_probabilities]
                support_times = [t for t, peak in zip(member_times, member_peaks) if peak >= decoder["high_threshold"]]
                prediction = pred[by_gt[j][0]] if found else None
                gt_rows.append({"candidate": candidate, "stream_id": sid, "event_id": info["event_id"],
                                "fall_type": info.get("fall_type", "unknown"), "dataset": info.get("dataset", "unknown"),
                                "tiou": theta, "t_start": g["t_start"], "t_end": g["t_end"],
                                "duration_s": g["t_end"] - g["t_start"], "tp": int(found), "reason": reason,
                                "best_prediction_tiou": best_iou, "matched_tiou": by_gt[j][1] if found else np.nan,
                                "p_max_gt": p_max, "p_mean_gt": float(p[a:b].mean()),
                                "fraction_ge_high_gt": float((p[a:b] >= decoder["high_threshold"]).mean()),
                                "high_threshold": decoder["high_threshold"],
                                "members_above_high_gt": sum(v >= decoder["high_threshold"] for v in member_peaks),
                                "member_pmax_range": max(member_peaks) - min(member_peaks),
                                "weighted_member_peak_minus_ensemble_peak": float(np.dot(weights, member_peaks) - p_max),
                                "supporting_peak_spread_s": max(support_times) - min(support_times) if len(support_times) >= 2 else np.nan,
                                "pred_start": prediction["t_start"] if found else np.nan,
                                "pred_end": prediction["t_end"] if found else np.nan,
                                "start_error_s": prediction["t_start"] - g["t_start"] if found else np.nan,
                                "end_error_s": prediction["t_end"] - g["t_end"] if found else np.nan})
    prediction_columns = ["candidate", "stream_id", "tiou", "pred_index", "t_start", "t_end", "score", "duration_s",
                          "status", "reason", "best_evaluable_tiou", "matched_gt_start"]
    return pd.DataFrame(gt_rows), pd.DataFrame(pred_rows, columns=prediction_columns)


def audit_transitions(gt_table, baseline, candidate):
    keys = ["stream_id", "event_id", "tiou"]
    before = gt_table.loc[gt_table["candidate"].eq(baseline)]
    after = gt_table.loc[gt_table["candidate"].eq(candidate)]
    columns = keys + ["tp", "matched_tiou", "start_error_s", "end_error_s"]
    joined = after.merge(before[columns].rename(columns={k: "baseline_" + k for k in columns if k not in keys}),
                         on=keys, validate="one_to_one")
    if len(joined) != len(before) or len(joined) != len(after):
        raise ValueError("GT coverage mismatch across candidates")
    joined["baseline"] = baseline
    joined["transition"] = np.select([joined["tp"].gt(joined["baseline_tp"]), joined["tp"].lt(joined["baseline_tp"]), joined["tp"].eq(1)],
                                     ["gained_TP", "lost_TP", "kept_TP"], default="still_FN")
    return joined
