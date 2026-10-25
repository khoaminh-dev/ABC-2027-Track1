hn_control = torch.load(HN_CONTROL_DIR / "best.pt", map_location="cpu", weights_only=True)
if hn_control["signature"] != fit_signature()[0] or hn_control["decoder"] != HN_DECODER:
    raise ValueError("Control checkpoint không khớp study.")
hn_pool_path = HN_STUDY_DIR / "hard_pool.json"
hn_mining_identity = {"control_weights": hn_control["model_sha256"], "mining": HN_MINING,
                      "data_signature": fit_signature()[0]}
if hn_pool_path.is_file():
    hn_saved_pool = json.loads(hn_pool_path.read_text(encoding="utf-8"))
    if hn_saved_pool["identity"] != hn_mining_identity or hn_saved_pool["sha256"] != hn_digest(hn_saved_pool["rows"]):
        raise ValueError("Pool hash/source mismatch; không dùng pool khác thí nghiệm.")
    HN_POOL = hn_saved_pool["rows"]
    hn_pool_audit = pd.DataFrame(hn_saved_pool["audit"])
else:
    hn_teacher = FallTemporalNet(MODEL_CONFIG).to(DEVICE)
    hn_teacher.load_state_dict(hn_control["model_state"], strict=True)
    if state_fingerprint(hn_teacher) != hn_control["model_sha256"]:
        raise AssertionError("Mining weights mismatch.")
    hn_train_probability = hn_predict_train(hn_teacher)
    HN_POOL, hn_pool_audit = hn_build_pool(hn_train_probability, cache_index.loc[cache_index["split"].eq("train")], HN_MINING)
    np.savez_compressed(HN_STUDY_DIR / "control_train_probabilities.npz", **hn_train_probability)
    hn_payload = {"identity": hn_mining_identity, "sha256": hn_digest(HN_POOL),
                  "rows": HN_POOL, "audit": hn_pool_audit.to_dict("records")}
    hn_pending = hn_pool_path.with_suffix(".pending")
    hn_pending.write_text(json.dumps(hn_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    hn_pending.replace(hn_pool_path)
    del hn_teacher, hn_train_probability
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
hn_sampler_check = HardNegativeDataset(cache_index, gt_records, "train", TRAIN_RMS,
                                       samples_per_epoch=FIT_CONFIG["samples_per_epoch"], seed=FIT_CONFIG["seed"],
                                       hard_pool=HN_POOL, max_repeats=HN_MINING["max_repeats_per_epoch"])
hn_n = FIT_CONFIG["samples_per_epoch"]
HN_COUNTS = {"event": hn_n // 2, "uniform": hn_n // 2 - hn_sampler_check.hard_slots,
             "hard_negative": hn_sampler_check.hard_slots, "unique_hard_windows": len(HN_POOL)}
hn_close(hn_sampler_check)
pd.DataFrame(HN_POOL, columns=["stream_id", "core_start", "core_start_s", "peak_probability", "proposal_start_s", "proposal_end_s"]).to_csv(HN_STUDY_DIR / "hard_pool.csv", index=False)
hn_pool_audit.to_csv(HN_STUDY_DIR / "mining_audit.csv", index=False)
display(hn_pool_audit)
display(pd.DataFrame([HN_COUNTS]))
print("Pool chỉ từ train; toàn bộ input 8 s không chạm fall/ignored. Mỗi hard window tối đa 4 lần/epoch; phần thiếu trả về uniform.")
