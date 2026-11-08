"""Build the standalone latest six-model training + event-rescue notebook."""
import ast
import hashlib
import json
from pathlib import Path

from build_ensemble_retrain import sources as retrain_sources
from build_context_state import sources as context_sources, trainer_source as context_trainer, inference_library as context_inference_library

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "notebooks/cells"
DESTINATION = ROOT / "notebooks/baselines/04_latest_083204_train.ipynb"


def read(name):
    return (CELLS / name).read_text(encoding="utf-8")


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one replacement for {old!r}, found {source.count(old)}")
    return source.replace(old, new, 1)


def latest_inference_library():
    return context_inference_library() + "\n" + read("event_fusion_core.py") + "\n" + read("latest083_inference.py")


def model_source():
    return read("context_state_model.py") + '''
smoke_ds = ContextWindowDataset(cache_index, gt_records, "train", TRAIN_RMS, samples_per_epoch=2, seed=SEED)
smoke_batch = next(iter(DataLoader(smoke_ds, batch_size=2)))
smoke_cfg = {**CTX_BASE_MODEL_CONFIG, "use_context": True, "context_features": len(CTX_NAMES), "context_width": 32}
smoke_net = ContextFallNet(smoke_cfg).to(DEVICE)
smoke_loss = masked_core_bce(smoke_net(smoke_batch["x"].to(DEVICE), smoke_batch["context"].to(DEVICE)), smoke_batch["y"].to(DEVICE))
smoke_loss.backward()
assert torch.isfinite(smoke_loss) and any(p.grad is not None and p.grad.abs().sum() > 0 for p in smoke_net.context_encoder.parameters())
print(f"Context model: {sum(p.numel() for p in smoke_net.parameters()):,} parameters | backward PASS | 0 updates")
for mapping in list(smoke_ds.features.values()) + list(smoke_ds.targets.values()): mapping._mmap.close()
del smoke_net, smoke_ds, smoke_batch, smoke_loss
torch.cuda.empty_cache()
'''


def sources():
    r, c = retrain_sources(), context_sources()
    if r[0].count('RETRAIN_TAG = "repeat_01"') != 2:
        raise ValueError("Unexpected retrain setup/bootstrap layout")
    setup = r[0].replace('RETRAIN_TAG = "repeat_01"', 'RETRAIN_TAG = "latest_083204_v1"')
    code = [setup, r[1], r[2], r[3], r[4], r[5], c[2], model_source(), c[4],
            context_trainer() + "\n" + read("latest083_context_train.py"),
            read("event_fusion_core.py") + "\n" + read("latest083_fusion_export.py")]
    inference = latest_inference_library()
    raw_digest = hashlib.sha256(("\n\n".join(code) + inference).encode()).hexdigest()
    code[0] += f'''\nCTX_IMPLEMENTATION_SHA256 = {raw_digest!r}
LATEST_IMPLEMENTATION_SHA256 = {raw_digest!r}
LATEST_INFERENCE_SOURCE = {inference!r}
'''
    bundle = list(code)
    bootstrap = ('LATEST_REPRODUCTION_SOURCE = "LATEST_CODE_BUNDLE = " + repr(LATEST_CODE_BUNDLE) + "\\n" '
                 '+ "LATEST_BOOTSTRAP = " + repr(LATEST_BOOTSTRAP) + "\\n" + LATEST_BOOTSTRAP + "\\n\\n" '
                 '+ "\\n\\n".join(LATEST_CODE_BUNDLE)\n')
    code[0] = f"LATEST_CODE_BUNDLE = {bundle!r}\nLATEST_BOOTSTRAP = {bootstrap!r}\n" + bootstrap + code[0]
    return code


INTRO = """# Latest — train từ đầu recipe event-rescue 0,83204

**Một notebook hoàn chỉnh: GPU → kiểm tra `DATA_ROOT` → Run all.** Không cần chạy main, baseline hay context notebook trước.
Notebook không tải checkpoint lịch sử: bốn CNN–TCN gốc và hai CNN–TCN context bắt đầu từ khởi tạo theo seed,
hoặc chỉ resume `last.pt` của chính study này sau khi runtime ngắt.

## Pipeline cố định

1. Published CIR: 3 radar × 368 bins × 50 Hz.
2. EMA residual tau 3 s + frame difference → train RMS → asinh.
3. Train bốn member cũ đúng recipe ensemble35: `(seed,pos_weight) = (3407,1), (2027,1.5), (3407,2), (2027,1)`.
4. Tính 129 đặc trưng context label-free theo stream; scaler chỉ fit train.
5. Train hai context member seed 2027/3407, 30 epoch, chọn checkpoint bằng D08.
6. Blend frame probability: mỗi old `0.1875`, mỗi context `0.125` (75%/25%).
7. Anchor = blend với E35; proposal = context mean với D08.
8. Thêm proposal không overlap khi **cả hai context member** ≥0,35 trên ≥20% frame của proposal.
   Anchor luôn có thứ tự matching cao hơn; score cuối là ranking score, không phải calibrated probability.

| Decoder | high | low | merge | min duration |
| --- | ---: | ---: | ---: | ---: |
| D08 proposal | .35 | .20 | .20 s | .60 s |
| E35 anchor | .80 | .30 | .40 s | .20 s |

Mốc đã quan sát của đúng ý tưởng này là **development mean event F1 0,83204**. Notebook tính lại điểm thực,
không gán sẵn và không dừng khi đạt mốc. CUDA adaptive pooling không deterministic tuyệt đối nên cùng recipe/seed
không bảo đảm weights hoặc điểm trùng từng bit.

## Train và đánh giá đúng quy tắc

- Train 6 model thực sự dùng trong bản cuối; bỏ hai control ablation để tiết kiệm thời gian.
- Bốn old member: tối đa 30 epoch với early stopping cũ. Hai context member: đúng 30 epoch.
- 2048 windows/epoch, batch 8; 50% evaluable-centered + 50% uniform; ignored ±2 s không vào loss.
- Validation không vào loss/sampler/RMS/scaler, nhưng dùng chọn checkpoint và development evaluation nhiều lần.
- Objective BTC: mean event F1 @tIoU .1/.3/.5, `ignore_flagged=True`; không phải clip accuracy hoặc test độc lập.
- Chỉ published streams; không dùng LIARA source/external copy. Pipeline có future context, offline/noncausal.

## Lưu và resume

Tất cả cache, best/last checkpoint, optimizer/RNG, probability, CSV, proposal decisions, report, source backup,
inference và checksum lưu trên Drive trong `ABC2027/training_studies/`.
Mất runtime: mở lại đúng notebook này và **Run all**, cấu hình không đổi sẽ tiếp tục từ checkpoint tương thích.
Không chạy hai runtime đồng thời vào cùng study. Muốn train một lần độc lập mới phải đổi `RETRAIN_TAG` trong cell đầu.

Cuối notebook tạo `selected_pipeline/RESTORE_LATEST.ipynb` và hàm raw-H5 inference hoàn chỉnh cho test mới,
không cần GT và không tự gửi submission. Notebook cũ/checkpoint cũ không bị sửa.
"""


def main():
    code = sources()
    titles = ["Thiết lập Drive, dữ liệu và recipe", "Cache tín hiệu; RMS chỉ fit train",
              "CNN–TCN gốc", "Evaluator BTC và decoder contract", "Train bốn old member từ đầu",
              "Đóng gói và xác minh old ensemble", "Đặc trưng context liên tục; scaler chỉ train",
              "Nhánh context và smoke test", "Context inference theo toàn stream",
              "Train hai context member từ đầu", "Blend + event rescue, chấm điểm và xuất latest bundle"]
    cells = [{"cell_type":"markdown","id":"latest-intro","metadata":{},"source":INTRO.splitlines(True)}]
    for i, (title, source) in enumerate(zip(titles, code), 1):
        ast.parse(source)
        cells.extend([{"cell_type":"markdown","id":f"latest-title-{i}","metadata":{},"source":[f"## {i}. {title}\n"]},
                      {"cell_type":"code","id":f"latest-code-{i}","metadata":{},"execution_count":None,"outputs":[],"source":source.splitlines(True)}])
    notebook = {"nbformat":4,"nbformat_minor":5,"cells":cells,"metadata":{
        "latest_event_rescue_train":"v1","accelerator":"GPU","language_info":{"name":"python"},
        "kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}}}
    if DESTINATION.exists():
        old = json.loads(DESTINATION.read_text(encoding="utf-8"))
        if old.get("metadata",{}).get("latest_event_rescue_train") != "v1" or any(c.get("outputs") or c.get("execution_count") is not None for c in old["cells"]):
            raise RuntimeError("Refusing to overwrite an executed/user notebook")
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
    print(f"Created {DESTINATION}: {len(code)} code cells; six models; previous notebooks untouched")


if __name__ == "__main__":
    main()
