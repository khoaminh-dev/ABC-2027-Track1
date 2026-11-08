"""Permutation-invariant six-member features for a train-only rescue selector."""
import numpy as np


S6_RECIPES = (
    {"name": "old_s2027_pw1", "family": "old", "seed": 2027, "positive_weight": 1.0,
     "use_context": False, "reuse_source_arm": "old"},
    {"name": "old_s3407_pw1", "family": "old", "seed": 3407, "positive_weight": 1.0,
     "use_context": False, "reuse_source_arm": None},
    {"name": "old_s2027_pw1p5", "family": "old", "seed": 2027, "positive_weight": 1.5,
     "use_context": False, "reuse_source_arm": None},
    {"name": "old_s3407_pw2", "family": "old", "seed": 3407, "positive_weight": 2.0,
     "use_context": False, "reuse_source_arm": None},
    {"name": "context_s2027_pw1", "family": "context", "seed": 2027, "positive_weight": 1.0,
     "use_context": True, "reuse_source_arm": "context"},
    {"name": "context_s3407_pw1", "family": "context", "seed": 3407, "positive_weight": 1.0,
     "use_context": True, "reuse_source_arm": None},
)


def s6_average(member_probabilities):
    if not member_probabilities:
        raise ValueError("Empty member family")
    keys = set(member_probabilities[0])
    if not keys or any(set(member) != keys for member in member_probabilities):
        raise ValueError("Member stream keys mismatch")
    output = {}
    for sid in sorted(keys):
        arrays = [np.asarray(member[sid], np.float64) for member in member_probabilities]
        if any(a.ndim != 1 or a.shape != arrays[0].shape or not np.isfinite(a).all()
               or ((a < 0) | (a > 1)).any() for a in arrays):
            raise ValueError("Invalid member probabilities")
        output[sid] = np.mean(arrays, axis=0).astype(np.float32)
    return output


def s6_families(members):
    if set(members) != {"old", "context"} or len(members["old"]) != 4 or len(members["context"]) != 2:
        raise ValueError("Expected exactly four old and two context members")
    old, context = s6_average(members["old"]), s6_average(members["context"])
    blend = {sid: (.75 * old[sid].astype(np.float64) +
                   .25 * context[sid].astype(np.float64)).astype(np.float32) for sid in old}
    return {"old": old, "context": context, "blend": blend}


def s6_exact_anchor(families, members, apply_selected):
    predictions, decisions = apply_selected(families, members["context"],
                                            "blend_rescue_dual_moderate", 50.)
    return predictions, decisions


def _s6_summary(row, prefix, values):
    values = np.asarray(values, np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid member summary")
    for stat, value in (("mean", values.mean()), ("std", values.std()),
                        ("min", values.min()), ("max", values.max())):
        row[f"{prefix}_{stat}"] = float(value)


def s6_features(pool, families, members, descriptors, base_feature_function, rate=50.):
    """Base proposal features plus symmetric support/disagreement across six members.

    Feature order is invariant to permutation inside the old/context families.  No
    stream ID, absolute timestamp, subtype, source metadata or label enters X.
    """
    aggregate = {"old": families["old"], "context": families["context"]}
    base, base_names = base_feature_function(pool, aggregate, descriptors, rate)
    if not len(pool):
        return base, base_names
    extra_rows, extra_names = [], None
    for event in pool:
        sid = event["stream_id"]
        n = len(families["old"][sid])
        a, b = round(float(event["t_start"]) * rate), round(float(event["t_end"]) * rate)
        if not 0 <= a < b <= n:
            raise ValueError("Invalid proposal interval")
        row = {}
        all_segments = []
        for family in ["old", "context"]:
            segments = np.stack([np.asarray(member[sid], np.float64)[a:b]
                                 for member in members[family]], axis=0)
            all_segments.append(segments)
            member_mean = segments.mean(axis=1)
            member_max = segments.max(axis=1)
            member_frac35 = (segments >= .35).mean(axis=1)
            member_frac80 = (segments >= .80).mean(axis=1)
            for label, values in [("mean", member_mean), ("max", member_max),
                                  ("frac35", member_frac35), ("frac80", member_frac80)]:
                _s6_summary(row, f"{family}_member_{label}", values)
            row[f"{family}_support_peak35"] = float((member_max >= .35).sum())
            row[f"{family}_support_peak80"] = float((member_max >= .80).sum())
            row[f"{family}_support_frac35p20"] = float((member_frac35 >= .20).sum())
            row[f"{family}_support_frac80p20"] = float((member_frac80 >= .20).sum())
            row[f"{family}_frame_dispersion_mean"] = float(segments.std(axis=0).mean())
            row[f"{family}_frame_dispersion_max"] = float(segments.std(axis=0).max())
            for seconds in [1, 2]:
                h = round(seconds * rate)
                pre_values, post_values = [], []
                for member in members[family]:
                    p = np.asarray(member[sid], np.float64)
                    pre, post = p[max(0, a-h):a], p[b:min(n, b+h)]
                    pre_values.append(float(pre.mean()) if len(pre) else 0.)
                    post_values.append(float(post.mean()) if len(post) else 0.)
                _s6_summary(row, f"{family}_member_pre{seconds}", pre_values)
                _s6_summary(row, f"{family}_member_post{seconds}", post_values)
        all_segments = np.concatenate(all_segments, axis=0)
        all_mean, all_max = all_segments.mean(axis=1), all_segments.max(axis=1)
        _s6_summary(row, "all_member_mean", all_mean)
        _s6_summary(row, "all_member_max", all_max)
        row["all_support_peak35"] = float((all_max >= .35).sum())
        row["all_support_peak80"] = float((all_max >= .80).sum())
        row["all_frame_dispersion_mean"] = float(all_segments.std(axis=0).mean())
        row["old_context_member_mean_gap"] = float(
            np.mean([np.asarray(m[sid], np.float64)[a:b].mean() for m in members["old"]]) -
            np.mean([np.asarray(m[sid], np.float64)[a:b].mean() for m in members["context"]]))
        if extra_names is None:
            extra_names = list(row)
        if list(row) != extra_names:
            raise AssertionError("Six-member feature order changed")
        extra_rows.append(list(row.values()))
    extra = np.asarray(extra_rows, np.float64)
    output = np.concatenate([base, extra], axis=1)
    names = list(base_names) + list(extra_names)
    if output.shape != (len(pool), len(names)) or not np.isfinite(output).all():
        raise ValueError("Invalid six-member feature matrix")
    return output, names
