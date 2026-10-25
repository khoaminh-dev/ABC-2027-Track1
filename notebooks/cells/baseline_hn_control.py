hn_required = ["fit_signature", "FIT_CONFIG", "MODEL_CONFIG", "cache_index", "val_loader", "BASELINE_DIR"]
if any(name not in globals() for name in hn_required):
    raise RuntimeError("Chạy phần baseline 1–6 hoặc khôi phục đầy đủ runtime trước.")
HN_SPEC = {"version": HN_VERSION, "implementation": HN_IMPLEMENTATION_SHA256,
           "data_signature": fit_signature()[0], "fit": FIT_CONFIG, "decoder": HN_DECODER,
           "mining": HN_MINING, "torch": str(torch.__version__), "numpy": np.__version__,
           "device": str(DEVICE), "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None}
HN_STUDY_DIR = DATA_ROOT.parent / "training_studies" / ("baseline_d1_" + hn_digest(HN_SPEC)[:16])
HN_STUDY_DIR.mkdir(parents=True, exist_ok=True)
hn_spec_path = HN_STUDY_DIR / "study.json"
if hn_spec_path.exists() and json.loads(hn_spec_path.read_text(encoding="utf-8")) != HN_SPEC:
    raise ValueError("Study signature mismatch.")
hn_spec_path.write_text(json.dumps(HN_SPEC, indent=2, ensure_ascii=False), encoding="utf-8")
print("D1 study:", HN_STUDY_DIR)
print("R0: train từ đầu; decoder D08 cố định; tự resume last.pt tương thích.")
HN_CONTROL_DIR = hn_run("R0_control", [])
