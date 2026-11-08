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
