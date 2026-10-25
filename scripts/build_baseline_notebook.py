"""Build the standalone historical baseline without changing main.ipynb."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELL_DIR = ROOT / "notebooks/cells"


def read(name):
    return (CELL_DIR / name).read_text(encoding="utf-8")


def replace_once(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new, 1)


def sources():
    setup = read("training01_setup_audit.py")
    setup = replace_once(setup, "SEED = 2027", "SEED = 2027\nBASELINE_RESUME_FROM = None")
    setup = replace_once(setup, ' / "training_reports" / RUN_ID', ' / "baseline_reproduction" / RUN_ID')
    setup = replace_once(setup, 'required = ["README.md",', 'required = ["sample_submission.csv", "README.md",')
    setup += '\nprint("Artifacts:", RUN_DIR)\n'
    cache = read("training02_prepare_cache.py")
    model = read("training03_model_smoke.py")
    model = model.split('print("=== DATALOADER ===")')[0]
    model += '''assert smoke_report["parameters"] == 327213
print(f"CNN–TCN: {smoke_report['parameters']:,} tham số | val: {len(val_loader)} batches | forward/backward: PASS")
print("Smoke test không cập nhật weights; phần train tạo mô hình mới với seed 2027.")
'''
    evaluation = read("training04_evaluation_pipeline.py").split("model_hash_before =")[0]
    evaluation += '''contract_tests.to_csv(EVAL4_DIR / "contract_tests.csv", index=False)
(EVAL4_DIR / "official_energy_report.json").write_text(json.dumps(baseline_report, indent=2), encoding="utf-8")
'''
    training = read("training06_baseline_fit.py")
    training = replace_once(training,
        '                if batch_index % config["progress_every_batches"] == 0 or batch_index == len(train_batches):\n'
        '                    print(f"Epoch {epoch:02d}/{config[\'epochs\']} | train {batch_index}/{len(train_batches)} | loss={loss_sum / valid_count:.4f}", flush=True)\n', '')
    training = replace_once(training, '            print(f"Epoch {epoch:02d} | validation toàn bộ stream...", flush=True)\n', '')
    training = replace_once(training, 'print(f"Epoch {epoch:02d} | mean F1=',
                            'print(f"Epoch {epoch:02d} | loss={loss_sum / valid_count:.4f} | mean F1=')
    verification = read("baseline_reproduction_verify.py")
    return [setup, cache, model, evaluation, training, verification]


def main():
    main_path = ROOT / "notebooks/experiments/01_cnn_tcn_sweep.ipynb"
    main_before = main_path.read_bytes()
    code = sources()
    titles = [
        "1. Dữ liệu, seed và nơi lưu kết quả",
        "2. Cache tín hiệu, nhãn frame và chuẩn hóa chỉ từ train",
        "3. CNN–TCN và kiểm tra forward/backward",
        "4. Decoder và evaluator chính thức",
        "5. Huấn luyện baseline từ đầu",
        "6. Nạp lại best.pt và kiểm tra toàn bộ validation",
    ]
    intro = """# Baseline CNN–TCN — tái chạy cấu hình lịch sử 0.72000

Chọn GPU (ưu tiên Tesla T4), sửa `DATA_ROOT` nếu cần rồi **Run all**. Notebook tự chứa toàn bộ code, không cần chạy `main.ipynb` hay có checkpoint cũ. Cache khoảng 12.2 GiB nằm trong runtime; checkpoint, cấu hình, bảng và biểu đồ được lưu trên Drive trong `ABC2027/baseline_reproduction/<run_id>/`.

**Một lần train, không sweep/ensemble/D08.** Dùng cùng preprocessing và kiến trúc trong main: EMA residual + sai phân frame → RMS fit trên train → asinh → CNN dùng chung cho ba radar → TCN → xác suất từng frame → event. Input 8 giây, chỉ core 4 giây tính loss; ngữ cảnh 2 giây mỗi phía nên đây không phải detector online nhân quả.

Giữ recipe lịch sử: seed 2027; 327,213 tham số; dilation [1,2,4,8,16]; dropout 0.15; masked BCE thường (positive weight 1); batch 8; 2,048 cửa sổ/epoch (50% quanh event, 50% uniform); AdamW LR 3e-4 → 3e-5; warmup 2; weight decay 1e-4; clip gradient 5; float32. Lịch học tối đa 30 epoch, early stopping sau tối thiểu 10 epoch, patience 8. Con số 1,024 trong phần smoke test chỉ là dataset kiểm tra; phần fit dùng đúng 2,048.

Giữ cách chọn checkpoint của lần cũ: ba cặp high/low cố định (0.35/0.20, 0.50/0.30, 0.65/0.40); merge gap và minimum duration đều 0.20 s. Chọn bằng mean event F1 @tIoU 0.1/0.3/0.5 trên validation, rồi tie-break theo evaluator. Lần cũ tốt nhất epoch 12, decoder 0.35/0.20, điểm 0.72000; dừng epoch 20. **Không ép train đúng 12 epoch, không gán điểm cũ cho lần chạy mới.**

Validation là development set, không phải test độc lập. CUDA adaptive pooling có thể cảnh báo nondeterministic như lần cũ; cùng seed/config không bảo đảm bitwise hoặc đúng 0.72000 trên runtime khác. Runtime tham chiếu: Python 3.13.15, PyTorch 2.11.0+cu130, Tesla T4.

Mặc định `BASELINE_RESUME_FROM = None` tạo run mới, không ghi đè run trước. Khi mất runtime: điền đường dẫn **last.pt của run muốn tiếp tục** ở phần thiết lập rồi Run all. Cache được tạo lại; optimizer, RNG và epoch hoàn tất được phục hồi sau khi kiểm tra config/data/RMS. Epoch đang chạy dở sẽ chạy lại. Không dùng best.pt làm resume checkpoint.
"""
    cells = [{"cell_type": "markdown", "id": "baseline-intro", "metadata": {}, "source": intro.splitlines(True)}]
    for i, (title, source) in enumerate(zip(titles, code), 1):
        ast.parse(source)
        cells.append({"cell_type": "markdown", "id": f"baseline-title-{i}", "metadata": {}, "source": [f"## {title}\n"]})
        cells.append({"cell_type": "code", "id": f"baseline-code-{i}", "metadata": {},
                      "execution_count": None, "outputs": [], "source": source.splitlines(True)})
    notebook = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "accelerator": "GPU",
        "baseline_reproduction": {"recipe": "historical_072_v1", "code_sha256": hashlib.sha256("\n".join(code).encode()).hexdigest()},
    }, "nbformat": 4, "nbformat_minor": 5}
    destination = ROOT / "notebooks/baselines/01_historical_072_train.ipynb"
    if destination.stat().st_size:
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if not existing.get("metadata", {}).get("baseline_reproduction"):
            raise RuntimeError("Refusing to overwrite a notebook not generated by this builder.")
        if any(c.get("outputs") for c in existing["cells"]):
            raise RuntimeError("Notebook contains captured outputs; preserve it before rebuilding.")
    destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    assert main_path.read_bytes() == main_before
    print(f"Created {destination}: 6 executable cells; main unchanged")


if __name__ == "__main__":
    main()
