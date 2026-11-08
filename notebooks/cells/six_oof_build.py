"""Train/reuse six OOF members and create exact-anchor marginal examples."""
S6_OOF_ANCHORS, S6_OOF_RESCUES, S6_OOF_X, S6_OOF_FOLDS = [], [], [], []
S6_FEATURE_NAMES = None
fold_summary = []
for fold, held_ids in enumerate(S6_FOLDS):
    fit_ids = sorted(set(train_ids) - set(held_ids))
    rms, scaler, paths = s6_load_fold_preprocessing(fold, fit_ids, held_ids)
    by_family = {"old": [], "context": []}
    for recipe in S6_RECIPES:
        probabilities = s6_train_member(fold, recipe, fit_ids, held_ids, rms, scaler, paths)
        by_family[recipe["family"]].append(probabilities)
    families = s6_families(by_family)
    descriptors = {sid: ctx_standardize(np.load(paths[sid], allow_pickle=False), scaler) for sid in held_ids}
    anchor, anchor_decisions = s6_exact_anchor(families, by_family, ef_apply_selected)
    pool = or_pool({"old": families["old"], "context": families["context"]}, decode_probabilities)
    x, names = s6_features(pool, families, by_family, descriptors, or_features)
    rescue_index = mr_rescue_indices(anchor, pool)
    rescues = [pool[i] for i in rescue_index]
    rescue_x = x[rescue_index]
    for event in anchor:
        event["fold"] = fold
    for event in rescues:
        event["fold"] = fold
    if S6_FEATURE_NAMES is None:
        S6_FEATURE_NAMES = names
    if names != S6_FEATURE_NAMES or not len(rescues):
        raise ValueError("Feature schema changed or fold has no rescues")
    folder = S6_DIR / f"fold{fold}"
    folder.mkdir(exist_ok=True)
    pd.DataFrame(anchor).to_csv(folder / "exact_oof_anchor.csv", index=False)
    pd.DataFrame(anchor_decisions).to_csv(folder / "exact_oof_anchor_decisions.csv", index=False)
    pd.DataFrame(rescues).to_csv(folder / "rescue_candidates.csv", index=False)
    or_save_npz(folder / "rescue_features.npz", x=rescue_x)
    S6_OOF_ANCHORS.extend(anchor)
    S6_OOF_RESCUES.extend(rescues)
    S6_OOF_X.append(rescue_x)
    S6_OOF_FOLDS.extend([fold] * len(rescues))
    fold_summary.append({"fold": fold, "fit_streams": len(fit_ids), "held_streams": len(held_ids),
                         "anchor_events": len(anchor), "pool_events": len(pool),
                         "rescue_candidates": len(rescues)})
    del by_family, families, descriptors, pool, x, rescue_x
    gc.collect()
    torch.cuda.empty_cache()

S6_OOF_X = np.concatenate(S6_OOF_X)
S6_OOF_FOLDS = np.asarray(S6_OOF_FOLDS, int)
if S6_OOF_X.shape != (len(S6_OOF_RESCUES), len(S6_FEATURE_NAMES)):
    raise ValueError("Final OOF alignment mismatch")
S6_TARGETS = mr_marginal_targets(S6_OOF_ANCHORS, S6_OOF_RESCUES,
    [g for g in gt_records if g["stream_id"] in train_ids],
    {sid: cache_manifest["streams"][sid]["frames"] / RATE_HZ for sid in train_ids}, official_evaluator)
pd.DataFrame(fold_summary).to_csv(S6_DIR / "fold_summary.csv", index=False)
pd.DataFrame(S6_OOF_RESCUES).to_csv(S6_DIR / "oof_rescue_candidates.csv", index=False)
pd.DataFrame([{**event, **target} for event, target in zip(S6_OOF_RESCUES, S6_TARGETS)]).to_csv(
    S6_DIR / "oof_marginal_targets_TRAIN_ONLY.csv", index=False)
or_save_npz(S6_DIR / "oof_rescue_features.npz", x=S6_OOF_X, folds=S6_OOF_FOLDS)
ign_json_save({"features": S6_FEATURE_NAMES, "rows": len(S6_OOF_RESCUES)}, S6_DIR / "feature_schema.json")
print("=== SIX-MEMBER TRAIN OOF BUILT ===")
display(pd.DataFrame(fold_summary))
display(pd.DataFrame([{
    "rescue_candidates": len(S6_TARGETS),
    "helpful_any_threshold": sum(t["gain_mean"] > 0 for t in S6_TARGETS),
    "fp_all_thresholds": sum(t["fp_mean"] == 1 for t in S6_TARGETS),
    "ignored_all_thresholds": sum(t["ignored_mean"] == 1 for t in S6_TARGETS),
    "unique_gained_gt@0.3": len({t["gained_gt@0.3"] for t in S6_TARGETS if t["gained_gt@0.3"]}),
}]))
