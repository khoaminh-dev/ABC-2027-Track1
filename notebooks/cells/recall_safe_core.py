"""Recall-safe event rescue learned only from train OOF proposals."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RS_MULTIPLIERS = (1.0, 3.0, 6.0)
RS_QUALITY_THRESHOLDS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30,
                         0.35, 0.40, 0.45, 0.50, 0.60, 0.70)
RS_BENEFIT_THRESHOLDS = (float("inf"), 0.10, 0.05, 0.02, 0.0, -0.02)
RS_NMS_TIOU = 0.30
RS_MAX_SHIFT_S = 1.0


class RSConstantRegressor:
    """Serializable safe fallback when an inner split has one gain sign only."""
    def __init__(self, value):
        self.value = float(value)

    def predict(self, x):
        return np.full(len(x), self.value, np.float64)


def rs_overlap(a, b):
    return min(float(a["t_end"]), float(b["t_end"])) > max(float(a["t_start"]), float(b["t_start"]))


def rs_tiou(a, b):
    intersection = max(0., min(float(a["t_end"]), float(b["t_end"])) -
                       max(float(a["t_start"]), float(b["t_start"])))
    union = float(a["t_end"])-float(a["t_start"])+float(b["t_end"])-float(b["t_start"])-intersection
    return intersection/max(union, 1e-12)


def rs_target_arrays(targets):
    keep = np.asarray([bool(t["keep"]) for t in targets])
    quality = np.asarray([float(t["quality"]) for t in targets])
    boundary = np.asarray([bool(t["boundary"]) for t in targets]) & keep
    keys = [None if t.get("gt_key") in (None, "", "nan") else str(t["gt_key"]) for t in targets]
    if not len(targets) or not np.isfinite(quality).all() or ((quality < 0) | (quality > 1)).any():
        raise ValueError("Invalid refiner targets")
    return keep, quality, boundary, keys


def rs_duplicate_weights(targets):
    _, quality, _, keys = rs_target_arrays(targets)
    counts = {}
    for key, value in zip(keys, quality):
        if key is not None and value > 0:
            counts[key] = counts.get(key, 0) + 1
    return np.asarray([1./counts[key] if key in counts else 1. for key in keys], np.float64)


def rs_fit_quality(x, targets, indices, positive_multiplier):
    indices = np.asarray(indices, dtype=int)
    keep, quality, _, _ = rs_target_arrays(targets)
    selected = indices[keep[indices]]
    if len(selected) < 30 or not (quality[selected] > 0).any() or not (quality[selected] == 0).any():
        raise ValueError("Insufficient positive/negative proposals for quality model")
    weight = rs_duplicate_weights(targets)[selected]
    weight *= np.where(quality[selected] > 0, float(positive_multiplier), 1.)
    model = ExtraTreesRegressor(n_estimators=240, max_depth=6, min_samples_leaf=8,
        max_features=.8, random_state=2027, n_jobs=1)
    model.fit(x[selected], quality[selected], sample_weight=weight)
    return model


def rs_crossfit_quality(x, targets, folds, multiplier):
    folds = np.asarray(folds, dtype=int)
    unique = sorted(set(folds.tolist()))
    if len(unique) < 3:
        raise ValueError("At least three proposal folds required")
    score = np.full(len(x), np.nan, np.float64)
    for held in unique:
        train = np.flatnonzero(folds != held)
        test = np.flatnonzero(folds == held)
        score[test] = rs_fit_quality(x, targets, train, multiplier).predict(x[test])
    if not np.isfinite(score).all():
        raise ValueError("Incomplete quality cross-fitting")
    return np.clip(score, 0, 1)


def rs_fit_boundary(x, targets, indices):
    indices = np.asarray(indices, dtype=int)
    _, _, boundary, _ = rs_target_arrays(targets)
    selected = indices[boundary[indices]]
    if len(selected) < 15:
        raise ValueError("Insufficient boundary proposals")
    y = np.clip(np.asarray([[targets[i]["delta_start"], targets[i]["delta_end"]]
                            for i in selected], np.float64), -RS_MAX_SHIFT_S, RS_MAX_SHIFT_S)
    weight = rs_duplicate_weights(targets)[selected]
    model = make_pipeline(StandardScaler(), Ridge(alpha=30.))
    model.fit(x[selected], y, ridge__sample_weight=weight)
    return model


def rs_crossfit_boundary(x, targets, folds):
    folds = np.asarray(folds, dtype=int)
    shifts = np.full((len(x), 2), np.nan, np.float64)
    for held in sorted(set(folds.tolist())):
        train, test = np.flatnonzero(folds != held), np.flatnonzero(folds == held)
        shifts[test] = rs_fit_boundary(x, targets, train).predict(x[test])
    if not np.isfinite(shifts).all():
        raise ValueError("Incomplete boundary cross-fitting")
    return np.clip(shifts, -RS_MAX_SHIFT_S, RS_MAX_SHIFT_S)


def rs_gt_from_key(key):
    if key in (None, "", "nan"):
        return None
    sid, start, end = str(key).rsplit(":", 2)
    return {"stream_id": sid, "t_start": float(start), "t_end": float(end)}


def rs_apply_shift(event, shift, duration, rate=50.):
    start = max(0., round((float(event["t_start"])+float(shift[0]))*rate)/rate)
    end = min(float(duration), round((float(event["t_end"])+float(shift[1]))*rate)/rate)
    if end-start < .20:
        return {**event, "t_start": float(event["t_start"]), "t_end": float(event["t_end"])}, False
    return {**event, "t_start": start, "t_end": end}, True


def rs_shift_gains(pool, targets, shifts, durations):
    gains = np.zeros(len(pool), np.float64)
    valid = np.zeros(len(pool), bool)
    for i, (event, target) in enumerate(zip(pool, targets)):
        gt = rs_gt_from_key(target.get("gt_key"))
        if gt is None or gt["stream_id"] != event["stream_id"]:
            continue
        refined, _ = rs_apply_shift(event, shifts[i], durations[event["stream_id"]])
        gains[i] = rs_tiou(refined, gt)-rs_tiou(event, gt)
        valid[i] = True
    return gains, valid


def rs_fit_benefit(x, shifts, gains, valid, targets, indices):
    indices = np.asarray(indices, dtype=int)
    selected = indices[valid[indices]]
    if len(selected) < 20:
        raise ValueError("Insufficient boundary-gain examples")
    z = np.concatenate([x, shifts], axis=1)
    if not (gains[selected] > 0).any() or not (gains[selected] <= 0).any():
        return RSConstantRegressor(np.average(gains[selected], weights=rs_duplicate_weights(targets)[selected]))
    model = ExtraTreesRegressor(n_estimators=200, max_depth=5, min_samples_leaf=8,
        max_features=.8, random_state=3407, n_jobs=1)
    model.fit(z[selected], np.clip(gains[selected], -1, 1),
              sample_weight=rs_duplicate_weights(targets)[selected])
    return model


def rs_nested_crossfit_benefit(x, pool, targets, folds, durations):
    """Outer-held benefit scores; benefit training uses inner-held boundary gains."""
    folds = np.asarray(folds, dtype=int)
    unique = sorted(set(folds.tolist()))
    outer_shifts = rs_crossfit_boundary(x, targets, folds)
    score = np.full(len(x), np.nan, np.float64)
    for held in unique:
        fit_folds = [f for f in unique if f != held]
        fit = np.flatnonzero(folds != held)
        test = np.flatnonzero(folds == held)
        inner_shifts = np.full((len(x), 2), np.nan, np.float64)
        for inner_held in fit_folds:
            inner_train = np.flatnonzero((folds != held) & (folds != inner_held))
            inner_test = np.flatnonzero(folds == inner_held)
            inner_shifts[inner_test] = rs_fit_boundary(x, targets, inner_train).predict(x[inner_test])
        gains, valid = rs_shift_gains(pool, targets, np.nan_to_num(inner_shifts), durations)
        valid &= np.isfinite(inner_shifts).all(axis=1)
        benefit = rs_fit_benefit(x, inner_shifts, gains, valid, targets, fit)
        score[test] = benefit.predict(np.concatenate([x[test], outer_shifts[test]], axis=1))
    if not np.isfinite(score).all():
        raise ValueError("Incomplete nested benefit cross-fitting")
    final_gains, final_valid = rs_shift_gains(pool, targets, outer_shifts, durations)
    final_model = rs_fit_benefit(x, outer_shifts, final_gains, final_valid, targets, np.arange(len(x)))
    return outer_shifts, score, final_model, final_gains, final_valid


def rs_rank_anchors(anchors):
    order = sorted(range(len(anchors)), key=lambda i: (-float(anchors[i]["score"]), i))
    rank = {idx: .5+.5*(len(anchors)-position)/(len(anchors)+1)
            for position, idx in enumerate(order)}
    return [{**event, "score": rank[i]} for i, event in enumerate(anchors)]


def rs_apply(anchors, pool, quality, quality_threshold, durations,
             shifts=None, benefit=None, benefit_threshold=float("inf")):
    """Preserve every anchor; only filter/refine non-overlapping rescue proposals."""
    if len(pool) != len(quality) or shifts is not None and len(shifts) != len(pool):
        raise ValueError("Proposal arrays mismatch")
    anchors = rs_rank_anchors(anchors)
    accepted, decisions = [], []
    candidates = []
    for i, event in enumerate(pool):
        reason = "candidate"
        if any(rs_overlap(event, anchor) for anchor in anchors):
            reason = "anchor_overlap"
        elif quality[i] < quality_threshold:
            reason = "quality_reject"
        candidate, corrected = dict(event), False
        predicted_benefit = None if benefit is None else float(benefit[i])
        if reason == "candidate" and shifts is not None and benefit is not None and benefit[i] >= benefit_threshold:
            candidate, corrected = rs_apply_shift(event, shifts[i], durations[event["stream_id"]])
            if any(rs_overlap(candidate, anchor) for anchor in anchors):
                candidate, corrected = dict(event), False
        decisions.append({"proposal": i, "stream_id": event["stream_id"],
            "original_start": float(event["t_start"]), "original_end": float(event["t_end"]),
            "t_start": float(candidate["t_start"]), "t_end": float(candidate["t_end"]),
            "quality": float(quality[i]), "quality_threshold": float(quality_threshold),
            "predicted_boundary_benefit": predicted_benefit, "boundary_corrected": bool(corrected),
            "decision": reason})
        if reason == "candidate":
            candidates.append((i, {**candidate, "score": .49*float(quality[i])}))
    for i, event in sorted(candidates, key=lambda pair: (-pair[1]["score"], pair[1]["stream_id"],
                                                          pair[1]["t_start"], pair[0])):
        if any(event["stream_id"] == other["stream_id"] and rs_tiou(event, other) > RS_NMS_TIOU
               for other in accepted):
            decisions[i]["decision"] = "rescue_nms_reject"
        else:
            decisions[i]["decision"] = "accepted"
            accepted.append(event)
    return anchors+accepted, decisions


def rs_report(predictions, ground, durations, evaluator):
    ready = [{**event, "t_alarm": event.get("t_alarm")} for event in predictions]
    return evaluator.evaluate(ground, ready, durations)


def rs_row(name, report):
    primary = report["by_theta"]["0.3"]
    return {"candidate": name, "mean_event_f1": report["ranking_score"]["f1_mean"],
        **{f"f1@{theta}": report["by_theta"][theta]["f1"] for theta in ["0.1", "0.3", "0.5", "0.7"]},
        "tp@0.3": primary["tp"], "fp@0.3": primary["fp"], "fn@0.3": primary["fn"],
        "fa_per_hour@0.3": primary["false_alarms_per_hour"],
        "start_median_abs_s@0.3": primary["start_error_median_abs"],
        "end_mae_s@0.3": primary["end_error_mean_abs"],
        "ignored_predictions@0.3": primary["n_ignored_predictions"]}


def rs_anchor_from_oof(pool):
    return [{"stream_id": e["stream_id"], "t_start": float(e["t_start"]),
             "t_end": float(e["t_end"]), "score": float(e["score"])}
            for e in pool if int(e["from_blend"]) == 1]


def rs_official_key(report):
    primary = report["by_theta"]["0.3"]
    return (report["ranking_score"]["f1_mean"], report["by_theta"]["0.5"]["f1"],
            -primary["fp"], -primary["false_alarms_per_hour"])
