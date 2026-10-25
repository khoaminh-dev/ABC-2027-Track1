import gc


def ign_close(dataset):
    for name in ["features", "targets"]:
        for mapping in getattr(dataset, name, {}).values():
            mapping._mmap.close()
        getattr(dataset, name, {}).clear()


def ign_bounds(start, end, n):
    if not np.isfinite([start, end]).all() or start < 0 or end <= start or end > n / RATE_HZ + 1e-6:
        raise ValueError(f"Invalid event interval: {start}, {end}, {n}")
    return max(0, math.ceil(start * RATE_HZ - 1e-7)), min(n, math.ceil(end * RATE_HZ - 1e-7))


def ign_masks(sid, n, records):
    if not sid.startswith("train_") or any(g["stream_id"] != sid for g in records):
        raise ValueError("Ignored supervision masks accept one train stream only.")
    ignored = np.zeros(n, dtype=bool)
    evaluable = np.zeros(n, dtype=bool)
    for g in records:
        left, right = ign_bounds(float(g["t_start"]), float(g["t_end"]), n)
        if g["ignore"]:
            ignored[left:right] = True
        else:
            evaluable[left:right] = True
    return ignored & ~evaluable, ignored & evaluable


class IgnoredTrainDataset(StreamWindowDataset):
    def __init__(self, index, ground_truth, split, train_rms, samples_per_epoch=2048, seed=2027, ignored_weight=0.0):
        if split != "train" or not index["split"].eq("train").all():
            raise ValueError("Training dataset must receive train index only.")
        ids = set(index["stream_id"])
        if any(not sid.startswith("train_") for sid in ids) or any(g["stream_id"] not in ids for g in ground_truth):
            raise ValueError("Ground truth outside train rejected.")
        if not np.isfinite(ignored_weight) or not 0 <= ignored_weight <= 1:
            raise ValueError("ignored_weight must be in [0,1].")
        super().__init__(index, ground_truth, split, train_rms, samples_per_epoch, seed)
        self.ignored_weight = float(ignored_weight)
        self.ignored_masks = {}
        for row in self.rows:
            sid = row["stream_id"]
            mask, _ = ign_masks(sid, int(row["frames"]), [g for g in ground_truth if g["stream_id"] == sid])
            self.ignored_masks[sid] = mask

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sid, start = sample["stream_id"], int(sample["core_start"])
        mask = torch.from_numpy(self.ignored_masks[sid][start:start + CORE_FRAMES].copy())
        y = sample["y"].clone()
        if mask.shape != y.shape or torch.any(y[mask] != -1):
            raise AssertionError("Ignored exact intervals must be masked in the original targets.")
        weights = (y >= 0).float()
        if self.ignored_weight > 0:
            y[mask] = 1
            weights[mask] = self.ignored_weight
        sample.update(y=y, loss_weight=weights, ignored_core=mask)
        return sample


def ignored_core_bce(logits, targets, weights):
    core = logits[:, CONTEXT:CONTEXT + CORE_FRAMES].float()
    if core.shape != targets.shape or weights.shape != targets.shape:
        raise ValueError("Loss shapes mismatch.")
    if not torch.isfinite(weights).all() or torch.any((weights < 0) | (weights > 1)):
        raise ValueError("Invalid weights.")
    if torch.any((targets < 0) & (weights != 0)) or weights.sum() <= 0:
        raise ValueError("Masked frames cannot carry loss; batch needs supervision.")
    values = F.binary_cross_entropy_with_logits(core, targets.clamp_min(0).float(), reduction="none")
    return (values * weights).sum() / weights.sum()


def ign_sample_location(dataset, index):
    rng = np.random.default_rng(np.random.SeedSequence([dataset.seed, dataset.epoch, int(index)]))
    if index % 2 == 0:
        event = dataset.events[int(rng.integers(len(dataset.events)))]
        row = dataset.by_id[event["stream_id"]]
        jitter = rng.uniform(-MODEL_CONFIG["event_center_jitter_s"], MODEL_CONFIG["event_center_jitter_s"])
        center = int(round((.5 * (event["t_start"] + event["t_end"]) + jitter) * RATE_HZ))
        return row["stream_id"], int(np.clip(center - CORE_FRAMES // 2, 0, int(row["frames"]) - CORE_FRAMES))
    for _ in range(100):
        row_index = int(rng.choice(len(dataset.rows), p=dataset.stream_probabilities))
        row = dataset.rows[row_index]
        start = int(rng.integers(dataset.start_counts[row_index]))
        if row["stream_id"] not in dataset.targets:
            dataset.targets[row["stream_id"]] = np.load(row["target_path"], mmap_mode="r", allow_pickle=False)
        if np.any(dataset.targets[row["stream_id"]][start:start + CORE_FRAMES] >= 0):
            return row["stream_id"], start
    raise RuntimeError("No valid uniform window.")


def ign_exposure(index, records, seed, epochs, samples):
    dataset = StreamWindowDataset(index, records, "train", TRAIN_RMS, samples, seed)
    exposure = {row["stream_id"]: np.zeros(int(row["frames"]), dtype=np.int64) for row in dataset.rows}
    schedule = []
    try:
        for epoch in range(epochs):
            dataset.set_epoch(epoch)
            digest = hashlib.sha256()
            for i in range(samples):
                sid, start = ign_sample_location(dataset, i)
                exposure[sid][start:start + CORE_FRAMES] += 1
                digest.update(f"{sid}:{start};".encode())
            schedule.append({"seed": seed, "epoch": epoch + 1, "sampling_sha256": digest.hexdigest()})
        result = []
        for i, g in enumerate(records):
            if not g["ignore"]:
                continue
            sid = g["stream_id"]
            left, right = ign_bounds(g["t_start"], g["t_end"], len(exposure[sid]))
            mask, _ = ign_masks(sid, len(exposure[sid]), [r for r in records if r["stream_id"] == sid])
            counts = exposure[sid][left:right][mask[left:right]]
            result.append({"seed": seed, "event_index": i, "stream_id": sid, "t_start": g["t_start"], "t_end": g["t_end"],
                           "ignored_only_frames": len(counts), "sampled_frame_presentations": int(counts.sum()),
                           "covered_frames": int((counts > 0).sum()),
                           "coverage_fraction": float((counts > 0).mean()) if len(counts) else None})
        return result, schedule
    finally:
        ign_close(dataset)
