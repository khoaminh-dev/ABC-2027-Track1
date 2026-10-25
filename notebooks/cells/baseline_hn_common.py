import gc

HN_VERSION = "d1_train_only_v1"
HN_DECODER = {**DECODER_CONFIG, "high_threshold": 0.35, "low_threshold": 0.20,
              "merge_gap_s": 0.20, "min_duration_s": 0.60, "status": "fixed_D08"}
HN_MINING = {"max_per_stream": 32, "max_repeats_per_epoch": 4,
             "require_full_input_negative": True, "proposal_decoder": HN_DECODER}


def hn_digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def hn_close(dataset):
    for maps in [dataset.features, dataset.targets]:
        for mapping in maps.values():
            mapping._mmap.close()
        maps.clear()


class HardNegativeDataset(StreamWindowDataset):
    def __init__(self, index, ground_truth, split, train_rms, samples_per_epoch=2048,
                 seed=2027, hard_pool=None, max_repeats=4):
        super().__init__(index, ground_truth, split, train_rms, samples_per_epoch, seed)
        self.hard_pool = list(hard_pool or [])
        if samples_per_epoch % 4 or max_repeats < 1:
            raise ValueError("Số mẫu phải chia hết cho 4; max_repeats phải dương.")
        for item in self.hard_pool:
            sid, start = item["stream_id"], int(item["core_start"])
            if sid not in self.by_id or not sid.startswith("train_"):
                raise ValueError("Hard pool chỉ được chứa train.")
            if start < CONTEXT or start + CORE_FRAMES + CONTEXT > int(self.by_id[sid]["frames"]):
                raise ValueError("Hard window vượt stream.")
            target = np.load(self.by_id[sid]["target_path"], mmap_mode="r", allow_pickle=False)
            try:
                if not np.all(target[start-CONTEXT:start+CORE_FRAMES+CONTEXT] == 0):
                    raise ValueError("Hard window chạm positive/ignored, kể cả context.")
            finally:
                target._mmap.close()
        self.hard_slots = min(samples_per_epoch // 4, len(self.hard_pool) * max_repeats)
        self.set_epoch(0)

    def set_epoch(self, epoch):
        super().set_epoch(epoch)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, 991]))
        self.hard_order = rng.permutation(len(self.hard_pool))
        self.hard_slot_set = set(rng.permutation(self.samples_per_epoch // 4)[:self.hard_slots].tolist())
        self.hard_assignment = {slot: int(self.hard_order[i % len(self.hard_order)])
                                for i, slot in enumerate(sorted(self.hard_slot_set))}

    def __getitem__(self, index):
        index = int(index)
        if self.split == "train" and index % 4 == 1 and index // 4 in self.hard_assignment:
            row = self.hard_pool[self.hard_assignment[index // 4]]
            result = self._window(row["stream_id"], int(row["core_start"]) - CONTEXT,
                                  CORE_FRAMES, "hard_negative")
            if not torch.all(result["y"] == 0):
                raise AssertionError("Hard negative không còn sạch.")
            return result
        return super().__getitem__(index)


def hn_build_pool(probabilities, index, mining):
    rows, audit = [], []
    if not index["split"].eq("train").all() or set(probabilities) != set(index["stream_id"]):
        raise ValueError("Mining chỉ nhận toàn bộ train, không nhận validation.")
    for row in index.sort_values("stream_id").itertuples():
        probability = probabilities[row.stream_id]
        if len(probability) != int(row.frames):
            raise ValueError("Probability/cache length mismatch.")
        proposals = decode_probabilities(probability, row.stream_id, RATE_HZ, mining["proposal_decoder"])
        target = np.load(row.target_path, mmap_mode="r", allow_pickle=False)
        candidates = []
        try:
            for proposal in proposals:
                left = max(0, int(round(proposal["t_start"] * RATE_HZ)))
                right = min(int(row.frames), int(round(proposal["t_end"] * RATE_HZ)))
                if left >= right or not np.all(target[left:right] == 0):
                    continue
                peak = left + int(np.argmax(probability[left:right]))
                start = int(np.clip(peak - CORE_FRAMES // 2, CONTEXT,
                                    int(row.frames) - CORE_FRAMES - CONTEXT))
                if not np.all(target[start-CONTEXT:start+CORE_FRAMES+CONTEXT] == 0):
                    continue
                candidates.append({"stream_id": row.stream_id, "core_start": start,
                                   "core_start_s": start / RATE_HZ, "peak_probability": float(probability[peak]),
                                   "proposal_start_s": proposal["t_start"], "proposal_end_s": proposal["t_end"]})
        finally:
            target._mmap.close()
        accepted = []
        for candidate in sorted(candidates, key=lambda r: (-r["peak_probability"], r["core_start"])):
            if any(abs(candidate["core_start"] - r["core_start"]) < INPUT_FRAMES for r in accepted):
                continue
            accepted.append(candidate)
            if len(accepted) >= mining["max_per_stream"]:
                break
        rows.extend(accepted)
        audit.append({"stream_id": row.stream_id, "proposals": len(proposals),
                      "clean_candidates": len(candidates), "selected_windows": len(accepted)})
    return sorted(rows, key=lambda r: (r["stream_id"], r["core_start"])), pd.DataFrame(audit)


@torch.inference_mode()
def hn_predict_train(network):
    train_index = cache_index.loc[cache_index["split"].eq("train")].copy()
    grid = StreamWindowDataset(train_index.assign(split="grid"), [], "grid", TRAIN_RMS)
    loader = torch.utils.data.DataLoader(grid, batch_size=FIT_CONFIG["batch_size"], shuffle=False,
                                        num_workers=0, pin_memory=DEVICE.type == "cuda")
    mode, rng = network.training, capture_fit_rng()
    probabilities = {r.stream_id: np.full(int(r.frames), np.nan, dtype=np.float32) for r in train_index.itertuples()}
    coverage = {sid: np.zeros(len(p), dtype=np.uint8) for sid, p in probabilities.items()}
    network.eval()
    try:
        for batch in loader:
            logits = network(batch["x"].to(DEVICE))
            if logits.shape != (len(batch["stream_id"]), INPUT_FRAMES) or not torch.isfinite(logits).all():
                raise ValueError("Train inference logits không hợp lệ.")
            core = logits[:, CONTEXT:CONTEXT+CORE_FRAMES].sigmoid().cpu().numpy()
            for i, sid in enumerate(batch["stream_id"]):
                start, length = int(batch["core_start"][i]), int(batch["core_length"][i])
                if coverage[sid][start:start+length].any():
                    raise AssertionError("Train grid bị trùng frame.")
                probabilities[sid][start:start+length] = core[i, :length]
                coverage[sid][start:start+length] = 1
    finally:
        network.train(mode)
        restore_fit_rng(rng)
        hn_close(grid)
    for sid, p in probabilities.items():
        if not (coverage[sid] == 1).all() or not np.isfinite(p).all():
            raise AssertionError("Train grid chưa phủ hết.")
    return probabilities


def hn_run(name, pool):
    destination = HN_STUDY_DIR / name
    destination.mkdir(parents=True, exist_ok=True)
    config = {**FIT_CONFIG, "experiment": name, "pool_sha256": hn_digest(pool),
              "max_hard_repeats": HN_MINING["max_repeats_per_epoch"],
              "selection": "fixed_D08_mean_f1_then_start_median_then_false_alarms"}
    last = destination / "last.pt"
    network, history, summary = fit_hn_experiment(config, [HN_DECODER], destination,
                                                last if last.is_file() else None, pool=pool)
    checkpoint = torch.load(destination / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["model_sha256"] != state_fingerprint(network):
        raise AssertionError("Best checkpoint weights mismatch.")
    with redirect_stdout(io.StringIO()):
        probability, _ = predict_full_streams(network, val_loader, cache_index, DEVICE)
    for sid, p in probability.items():
        np.testing.assert_allclose(p, checkpoint["probabilities"][sid].numpy(), atol=2e-6, rtol=1e-5)
    predictions = [event for sid, p in sorted(probability.items()) for event in decode_probabilities(p, sid, RATE_HZ, HN_DECODER)]
    report = write_and_score_events(predictions, VAL_GT, VAL_DURATIONS, destination / "verified_val_predictions.csv")
    if report != checkpoint["report"]:
        raise AssertionError("Verified evaluator report mismatch.")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    axes[0].plot(history["epoch"], history["train_loss"])
    axes[0].set(xlabel="Epoch", ylabel="Sampled BCE")
    axes[1].plot(history["epoch"], history["mean_event_f1"])
    axes[1].set(xlabel="Epoch", ylabel="Validation mean event F1", ylim=(0, 1))
    fig.savefig(destination / "training_curves.png", dpi=150)
    plt.close(fig)
    del network
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    print(f"{name} | best epoch {summary['best_epoch']} | mean F1={report['ranking_score']['f1_mean']:.5f} | artifact check PASS")
    return destination
