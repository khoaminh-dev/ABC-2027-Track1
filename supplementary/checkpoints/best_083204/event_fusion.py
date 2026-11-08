from pathlib import Path
import hashlib
import json
import math
import numpy as np
import pandas as pd
import torch

def decode_probabilities(probability, stream_id, rate_hz, config):
    probability = np.asarray(probability, dtype=np.float64)
    if probability.ndim != 1 or not np.isfinite(probability).all():
        raise ValueError('Probability phải là vector hữu hạn.')
    if np.any((probability < 0) | (probability > 1)):
        raise ValueError('Probability ngoài [0, 1].')
    low, high = (float(config['low_threshold']), float(config['high_threshold']))
    gap_s, min_s = (float(config['merge_gap_s']), float(config['min_duration_s']))
    if not np.isfinite([rate_hz, low, high, gap_s, min_s]).all():
        raise ValueError('Cấu hình decoder không hữu hạn.')
    if rate_hz <= 0 or not 0 < low <= high <= 1 or gap_s < 0 or (min_s < 0):
        raise ValueError('Cấu hình decoder không hợp lệ.')
    if config.get('score') != 'mean_probability_over_final_interval':
        raise ValueError('Cách tính score không được hỗ trợ.')
    edges = np.diff(np.r_[False, probability >= low, False].astype(np.int8))
    starts, ends = (np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    gap_frames = int(np.floor(gap_s * rate_hz + 1e-09))
    minimum_frames = max(1, int(np.ceil(min_s * rate_hz - 1e-09)))
    intervals = []
    for start, end in zip(starts, ends):
        start, end = (int(start), int(end))
        if probability[start:end].max() < high:
            continue
        if intervals and start - intervals[-1][1] <= gap_frames:
            intervals[-1][1] = end
        else:
            intervals.append([start, end])
    return [{'stream_id': str(stream_id), 't_start': start / rate_hz, 't_end': end / rate_hz, 'score': float(probability[start:end].mean())} for start, end in intervals if end - start >= minimum_frames]

"""Label-free event fusion. No GT, fall type or source metadata is accepted."""
EF_DECODERS = {
    "D08": {"high_threshold": .35, "low_threshold": .2, "merge_gap_s": .2, "min_duration_s": .6,
            "score": "mean_probability_over_final_interval"},
    "E35": {"high_threshold": .8, "low_threshold": .3, "merge_gap_s": .4, "min_duration_s": .2,
            "score": "mean_probability_over_final_interval"},
}
EF_DECISION_COLUMNS = ["candidate", "stream_id", "proposal_index", "t_start", "t_end", "duration_s",
    "raw_context_score", "ranking_score", "decision", "anchor_overlap", "gate_pass",
    "member0_pmax", "member1_pmax", "member0_fraction_strong", "member1_fraction_strong",
    "member0_fraction_moderate", "member1_fraction_moderate"]


def ef_apply_selected(families, context_members, selected, rate=50.):
    """Deployment postprocessor: accepts probabilities only, never labels."""
    ef_validate_inputs(families, context_members)
    if rate != 50.:
        raise ValueError("Expected 50 Hz")
    controls = {"old__E35": ("old", "E35"), "context__D08": ("context", "D08"), "blend__E35": ("blend", "E35")}
    if selected in controls:
        family, decoder = controls[selected]
        return [e for sid, p in sorted(families[family].items())
                for e in decode_probabilities(p, sid, rate, EF_DECODERS[decoder])], []
    plan = [policy for policy in ef_plan() if policy["id"] == selected]
    if len(plan) != 1:
        raise ValueError("Unknown selected candidate")
    return ef_predictions(families, context_members, plan[0], rate)


def ef_plan():
    return [{"id": f"{anchor}_rescue_{gate}", "anchor": anchor, "gate": gate,
             "strong_threshold": .8, "moderate_threshold": .35, "min_member_fraction": .2,
             "overlap_rule": "reject_any_positive_overlap_with_anchor_or_accepted_context",
             "anchor_decoder": "E35", "context_decoder": "D08", "score_rule": "anchor_rank_above_context"}
            for anchor in ["old", "blend"] for gate in ["none", "single_strong", "dual_moderate"]]


def ef_validate_inputs(families, context_members):
    if set(families) != {"old", "context", "blend"} or len(context_members) != 2:
        raise ValueError("Expected old/context/blend and exactly two context members")
    keys = set(families["old"])
    if not keys or any(set(p) != keys for p in list(families.values()) + list(context_members)):
        raise ValueError("Probability stream keys mismatch")
    for sid in keys:
        n = len(families["old"][sid])
        for p in list(families.values()) + list(context_members):
            a = np.asarray(p[sid])
            if n < 1 or a.shape != (n,) or not np.isfinite(a).all() or ((a < 0) | (a > 1)).any():
                raise ValueError("Invalid probability array")


def ef_predictions(families, context_members, policy, rate=50.):
    ef_validate_inputs(families, context_members)
    if policy not in ef_plan():
        raise ValueError("Policy is not in the locked plan")
    if rate != 50.:
        raise ValueError("Expected 50 Hz")
    predictions, decisions = [], []
    for sid in sorted(families["old"]):
        anchor = decode_probabilities(families[policy["anchor"]][sid], sid, rate, EF_DECODERS["E35"])
        proposals = decode_probabilities(families["context"][sid], sid, rate, EF_DECODERS["D08"])
        # Distinct ranking scores preserve the original stable descending order,
        # including ties, and always outrank new context events. NOT calibrated p.
        order = sorted(range(len(anchor)), key=lambda i: anchor[i]["score"], reverse=True)
        rank_score = {idx: .5 + .5 * (len(anchor) - rank) / (len(anchor) + 1) for rank, idx in enumerate(order)}
        for i, event in enumerate(anchor):
            predictions.append({**event, "score": rank_score[i]})
        accepted = []
        for proposal_index in sorted(range(len(proposals)), key=lambda i: proposals[i]["score"], reverse=True):
            event = proposals[proposal_index]
            a = max(0, math.ceil(event["t_start"] * rate - 1e-7))
            b = min(len(families["context"][sid]), math.ceil(event["t_end"] * rate - 1e-7))
            if b <= a:
                raise ValueError("Empty proposal interval")
            max_p = [float(p[sid][a:b].max()) for p in context_members]
            strong = [float((p[sid][a:b] >= policy["strong_threshold"]).mean()) for p in context_members]
            moderate = [float((p[sid][a:b] >= policy["moderate_threshold"]).mean()) for p in context_members]
            overlap_anchor = any(min(event["t_end"], q["t_end"]) > max(event["t_start"], q["t_start"]) for q in anchor)
            overlap_added = any(min(event["t_end"], q["t_end"]) > max(event["t_start"], q["t_start"]) for q in accepted)
            gate_pass = (policy["gate"] == "none" or
                         policy["gate"] == "single_strong" and max(strong) >= policy["min_member_fraction"] or
                         policy["gate"] == "dual_moderate" and min(moderate) >= policy["min_member_fraction"])
            reason = "anchor_overlap" if overlap_anchor else "added_context_overlap" if overlap_added else "support_gate_failed" if not gate_pass else "accepted"
            decision = {"candidate": policy["id"], "stream_id": sid, "proposal_index": proposal_index,
                        "t_start": event["t_start"], "t_end": event["t_end"], "duration_s": event["t_end"] - event["t_start"],
                        "raw_context_score": event["score"], "ranking_score": .49 * event["score"], "decision": reason,
                        "anchor_overlap": overlap_anchor, "gate_pass": bool(gate_pass),
                        "member0_pmax": max_p[0], "member1_pmax": max_p[1],
                        "member0_fraction_strong": strong[0], "member1_fraction_strong": strong[1],
                        "member0_fraction_moderate": moderate[0], "member1_fraction_moderate": moderate[1]}
            decisions.append(decision)
            if reason == "accepted":
                accepted.append(event)
                predictions.append({**event, "score": decision["ranking_score"]})
    return predictions, decisions


def ef_official_order(report):
    r = report["ranking_score"]
    return (r["f1_mean"], -float(r["start_error_median_abs"] if r["start_error_median_abs"] is not None else math.inf),
            -float(r["false_alarms_per_hour"] if r["false_alarms_per_hour"] is not None else math.inf))


def ef_gt_status(predictions, ground, durations, evaluator):
    rows, boundary_rows = [], []
    for sid in sorted(durations):
        gt = [g for g in ground if g["stream_id"] == sid]
        pred = [p for p in predictions if p["stream_id"] == sid]
        for theta in [.1, .3, .5, .7]:
            matched = evaluator._match_stream(gt, pred, theta)
            pairs = {j: (i, tiou) for i, j, tiou in matched["pairs"]}
            for j, g in enumerate(matched["scored"]):
                p = matched["predictions"][pairs[j][0]] if j in pairs else None
                rows.append({"stream_id": sid, "tiou": theta, "t_start": g["t_start"], "t_end": g["t_end"], "tp": int(j in pairs)})
                if p is not None:
                    boundary_rows.append({"stream_id": sid, "tiou": theta, "t_start": g["t_start"], "t_end": g["t_end"],
                                          "pred_start": p["t_start"], "pred_end": p["t_end"], "matched_tiou": pairs[j][1]})
    return rows, boundary_rows

def ef_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def ef_replay(bundle_dir, output_csv):
    """Replay cached validation probabilities; no labels or training.

    This is NOT raw-H5/test inference. For new data call ef_apply_selected after
    obtaining the aligned old/context/blend and two context member probabilities.
    Only run code/checkpoints from your own trusted bundle.
    """
    root, output_csv = Path(bundle_dir).resolve(), Path(output_csv)
    manifest = json.loads((root / "artifact_manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["sha256"].items():
        file = (root / name).resolve()
        if not file.is_relative_to(root) or not file.is_file() or ef_sha(file) != digest:
            raise IOError(f"Checksum mismatch: {name}")
    if output_csv.exists():
        raise FileExistsError(output_csv)
    rule = json.loads((root / "selected_policy.json").read_text(encoding="utf-8"))
    if rule["version"] != "event_fusion_rescue_v1":
        raise ValueError("Unsupported rule version")
    base = json.loads((root / "base_models/pipeline.json").read_text(encoding="utf-8"))
    old, context, all_members = [], [], []
    for member in base["members"]:
        path = (root / "base_models" / member["checkpoint"]).resolve()
        if not path.is_relative_to(root / "base_models") or ef_sha(path) != member["sha256"]:
            raise IOError("Invalid checkpoint path/hash")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        p = {sid: value.numpy().copy() for sid, value in ckpt["probabilities"].items()}
        (context if ckpt["model_config"].get("use_context", False) else old).append(p)
        all_members.append(p)
    if len(old) != 4 or len(context) != 2:
        raise ValueError("Expected four old and two context models")
    def average(members, weights):
        keys = set(members[0])
        if any(set(m) != keys for m in members):
            raise ValueError("Member stream keys mismatch")
        return {sid: sum(w * m[sid].astype(np.float64) for m, w in zip(members, weights)).astype(np.float32) for sid in sorted(keys)}
    families = {"old": average(old, [.25]*4), "context": average(context, [.5]*2),
                "blend": average(all_members, [m["weight"] for m in base["members"]])}
    predictions, decisions = ef_apply_selected(families, context, rule["candidate"])
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(predictions, columns=["stream_id", "t_start", "t_end", "score"]).to_csv(output_csv, index=False)
    return predictions, decisions
