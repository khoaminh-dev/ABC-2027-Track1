"""Freeze the six-member OOF protocol and reuse fold preprocessing from notebook 05."""
import copy
import gc
import io
import time
from contextlib import redirect_stdout


S6_EPOCHS = 20
S6_WINDOWS = 2048
S6_BATCH = 8
S6_MODEL_CONFIG = copy.deepcopy(MODEL_CONFIG)
source_protocol = json.loads((OOF_SOURCE / "protocol.json").read_text(encoding="utf-8"))
source_completion = json.loads((OOF_SOURCE / "completion.json").read_text(encoding="utf-8"))
source_manifest = json.loads((OOF_SOURCE / "output_manifest.json").read_text(encoding="utf-8"))["sha256"]
if source_completion.get("status") != "COMPLETE":
    raise ValueError("Notebook-05 OOF source is incomplete")
for relative in ["protocol.json", "completion.json"] + [
        f"fold{fold}/{arm}/last.pt" for fold in range(3) for arm in ["old", "context"]] + [
        f"fold{fold}/{arm}/held_probabilities.npz" for fold in range(3) for arm in ["old", "context"]]:
    path = (OOF_SOURCE / relative).resolve()
    if not path.is_relative_to(OOF_SOURCE.resolve()) or relative not in source_manifest or \
            not path.is_file() or ign_file_sha(path) != source_manifest[relative]:
        raise IOError("OOF source artifact mismatch: " + relative)
S6_FOLDS = [list(fold) for fold in source_protocol["folds"]]
train_ids = sorted(cache_index.loc[cache_index.split.eq("train"), "stream_id"].tolist())
val_ids = sorted(cache_index.loc[cache_index.split.eq("val"), "stream_id"].tolist())
if sorted(sum(S6_FOLDS, [])) != train_ids or len(S6_FOLDS) != 3:
    raise ValueError("Unexpected source folds")

s6_contract = {
    "version": "six_member_oof_marginal_v1",
    "implementation_sha256": S6_IMPLEMENTATION_SHA256,
    "source_oof": str(OOF_SOURCE),
    "anchor_bundle": str(ANCHOR_BUNDLE),
    "folds": S6_FOLDS,
    "recipes": [dict(recipe) for recipe in S6_RECIPES],
    "epochs": S6_EPOCHS,
    "windows_per_epoch": S6_WINDOWS,
    "batch_size": S6_BATCH,
    "neural_selection": "fixed epoch 20; no held-fold or validation checkpoint selection",
    "oof_anchor": "exact blend_rescue_dual_moderate using four old plus two context OOF members",
    "selector_target": "official one-candidate marginal TP/FP/ignored after exact OOF anchor",
    "selector_features": "aggregate signal/probability plus permutation-invariant six-member support/disagreement",
    "validation_use": "load probabilities only after selector serialization/freeze",
    "raw_hashes": IGN_RAW_HASHES,
    "metadata_hashes": {name: ign_file_sha(DATA_ROOT / name) for name in
                        ["streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]},
}
S6_KEY = hashlib.sha256(json.dumps(s6_contract, sort_keys=True).encode()).hexdigest()[:20]
S6_DIR = DATA_ROOT.parent / "training_studies" / ("six_member_oof_marginal_" + S6_KEY)
S6_DIR.mkdir(parents=True, exist_ok=True)
if (S6_DIR / "protocol_before_training.json").exists():
    if json.loads((S6_DIR / "protocol_before_training.json").read_text(encoding="utf-8")) != s6_contract:
        raise ValueError("Study protocol mismatch")
else:
    ign_json_save(s6_contract, S6_DIR / "protocol_before_training.json")
ign_json_save(S6_NOTEBOOK_BACKUP, S6_DIR / "RUN_ALL_BACKUP.ipynb")
(S6_DIR / "six_oof_core.py").write_text(S6_CORE_SOURCE, encoding="utf-8")
ign_json_save({"python": platform.python_version(), "torch": str(torch.__version__),
               "cuda": torch.version.cuda, "sklearn": sklearn.__version__,
               "gpu": torch.cuda.get_device_name(0)}, S6_DIR / "runtime.json")


def s6_load_fold_preprocessing(fold, fit_ids, held_ids):
    folder = OOF_SOURCE / f"descriptors_fold{fold}"
    meta = json.loads((folder / "preprocessing.json").read_text(encoding="utf-8"))
    if meta["fit_ids"] != fit_ids or meta["predict_ids"] != held_ids:
        raise ValueError("Fold preprocessing split mismatch")
    rms = np.asarray(meta["rms"], np.float64)
    paths = {}
    local_root = CACHE_DIR / f"s6_{S6_KEY}_fold{fold}"
    local_root.mkdir(parents=True, exist_ok=True)
    for sid in sorted(set(fit_ids) | set(held_ids)):
        source = folder / f"{sid}.npy"
        expected = meta["descriptor_hashes"][sid]
        if ign_file_sha(source) != expected:
            raise IOError("Descriptor checksum mismatch: " + sid)
        local = local_root / f"{sid}.npy"
        if not local.exists() or ign_file_sha(local) != expected:
            pending = local.with_suffix(".pending.npy")
            shutil.copyfile(source, pending)
            if ign_file_sha(pending) != expected:
                raise IOError("Descriptor copy mismatch")
            pending.replace(local)
        paths[sid] = str(local)
    return rms, meta["scaler"], paths


def s6_weighted_loss(logits, targets, positive_weight):
    core = logits[:, CONTEXT:CONTEXT + CORE_FRAMES]
    if core.shape != targets.shape:
        raise ValueError("Logit/target shape mismatch")
    valid = targets >= 0
    values = F.binary_cross_entropy_with_logits(
        core.float(), targets.clamp_min(0).float(), reduction="none",
        pos_weight=torch.tensor(float(positive_weight), device=core.device))
    return (values * valid).sum() / valid.sum().clamp_min(1)


def s6_load_reused_member(fold, recipe, held_ids):
    arm = recipe["reuse_source_arm"]
    directory = OOF_SOURCE / f"fold{fold}" / arm
    checkpoint = torch.load(directory / "last.pt", map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != S6_EPOCHS or checkpoint["contract"]["seed"] != recipe["seed"]:
        raise ValueError("Reused checkpoint contract mismatch")
    expected_context = bool(checkpoint["contract"]["model"].get("use_context", False))
    if expected_context != recipe["use_context"] or recipe["positive_weight"] != 1.0:
        raise ValueError("Reused recipe mismatch")
    probabilities = or_load_npz(directory / "held_probabilities.npz")
    if set(probabilities) != set(held_ids):
        raise ValueError("Reused probability streams mismatch")
    return probabilities


def s6_train_member(fold, recipe, fit_ids, held_ids, rms, scaler, paths):
    if recipe["reuse_source_arm"] is not None:
        print(f"fold{fold}/{recipe['name']}: reuse notebook 05 epoch {S6_EPOCHS}", flush=True)
        return s6_load_reused_member(fold, recipe, held_ids)
    directory = S6_DIR / f"fold{fold}" / recipe["name"]
    directory.mkdir(parents=True, exist_ok=True)
    cfg = {**S6_MODEL_CONFIG, "dropout": .15, "pos_weight": float(recipe["positive_weight"]),
           "use_context": bool(recipe["use_context"]), "context_features": 129, "context_width": 32}
    contract = {"study": S6_KEY, "fold": fold, "fit_ids": fit_ids, "held_ids": held_ids,
                "recipe": dict(recipe), "model": cfg, "epochs": S6_EPOCHS,
                "windows": S6_WINDOWS, "batch": S6_BATCH, "rms": rms.tolist(), "scaler": scaler}
    torch.manual_seed(recipe["seed"])
    torch.cuda.manual_seed_all(recipe["seed"])
    network = ContextFallNet(cfg).to(DEVICE)
    optimizer = torch.optim.AdamW(network.parameters(), lr=3e-4, weight_decay=1e-4)
    last = directory / "last.pt"
    completed, history = 0, []
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["contract"] != contract:
            raise ValueError("Resume contract mismatch")
        network.load_state_dict(saved["model_state"])
        if state_fingerprint(network) != saved["fingerprint"]:
            raise IOError("Resume weights mismatch")
        optimizer.load_state_dict(saved["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(DEVICE)
        completed, history = int(saved["epoch"]), saved["history"]
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
    fit_index = cache_index.loc[cache_index.stream_id.isin(fit_ids)].copy()
    fit_index["split"] = "train"
    held_index = cache_index.loc[cache_index.stream_id.isin(held_ids)].copy()
    held_index["split"] = "val"
    fit_gt = [g for g in gt_records if g["stream_id"] in fit_ids]
    dataset = ContextWindowDataset(fit_index, fit_gt, "train", rms,
        samples_per_epoch=S6_WINDOWS, seed=recipe["seed"], context_paths=paths, context_scaler=scaler)
    loader = DataLoader(dataset, batch_size=S6_BATCH, shuffle=False, num_workers=0)
    for epoch in range(completed + 1, S6_EPOCHS + 1):
        torch.manual_seed(recipe["seed"] + epoch)
        torch.cuda.manual_seed_all(recipe["seed"] + epoch)
        dataset.set_epoch(epoch)
        network.train()
        lr = 3e-4 * epoch / 2 if epoch <= 2 else 3e-5 + .5 * (3e-4 - 3e-5) * (
            1 + math.cos(math.pi * (epoch - 2) / max(1, S6_EPOCHS - 2)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        began, loss_sum, valid_count = time.perf_counter(), 0., 0
        sampled = hashlib.sha256()
        for batch in loader:
            if not set(batch["stream_id"]).issubset(fit_ids):
                raise AssertionError("Held stream entered training")
            optimizer.zero_grad(set_to_none=True)
            y = batch["y"].to(DEVICE)
            logits = network(batch["x"].to(DEVICE), batch["context"].to(DEVICE))
            loss = s6_weighted_loss(logits, y, recipe["positive_weight"])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            count = int((y >= 0).sum())
            loss_sum += float(loss.item()) * count
            valid_count += count
            for sid, start in zip(batch["stream_id"], batch["core_start"].tolist()):
                sampled.update(f"{sid}:{start};".encode())
        history.append({"epoch": epoch, "loss": loss_sum / max(1, valid_count), "lr": lr,
                        "seconds": time.perf_counter() - began, "sampling_sha": sampled.hexdigest()})
        state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
        or_atomic_torch({"contract": contract, "epoch": epoch, "model_state": state,
                         "optimizer": optimizer.state_dict(), "fingerprint": state_fingerprint(network),
                         "history": history, "cpu_rng": torch.get_rng_state(),
                         "cuda_rng": torch.cuda.get_rng_state_all()}, last)
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        print(f"fold{fold}/{recipe['name']} E{epoch:02d}/{S6_EPOCHS} | "
              f"loss={history[-1]['loss']:.4f} | {history[-1]['seconds']:.0f}s", flush=True)
    or_close(dataset)
    del dataset, loader
    probability_path = directory / "held_probabilities.npz"
    provenance_path = directory / "probability_provenance.json"
    fingerprint = state_fingerprint(network)
    if probability_path.exists() and provenance_path.exists():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        if provenance["model_sha256"] != fingerprint:
            raise ValueError("Probability/weights mismatch")
        probabilities = or_load_npz(probability_path)
    else:
        held = ContextWindowDataset(held_index, [], "val", rms, context_paths=paths, context_scaler=scaler)
        held_loader = DataLoader(held, batch_size=S6_BATCH, shuffle=False, num_workers=0)
        with redirect_stdout(io.StringIO()):
            probabilities, _ = predict_full_streams(network, held_loader, held_index, DEVICE)
        or_close(held)
        del held, held_loader
        or_save_npz(probability_path, **probabilities)
        ign_json_save({"model_sha256": fingerprint, "fit_ids": fit_ids, "held_ids": held_ids,
                       "selection": "fixed last epoch; no held/validation selection"}, provenance_path)
    if set(probabilities) != set(held_ids):
        raise ValueError("Held probabilities incomplete")
    del optimizer, network
    gc.collect()
    torch.cuda.empty_cache()
    return probabilities


print("Study:", S6_DIR)
print("12 additional fold models × 20 epochs; two existing models/fold reused. GPU required.")
print("All artifacts persist on Drive; Run all resumes completed epochs.")
