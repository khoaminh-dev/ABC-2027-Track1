"""Build a standalone Run-all Colab submission notebook; never rebuild training notebooks."""
import ast
import hashlib
import json
from pathlib import Path
from build_context_state import inference_library, replace

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "notebooks/cells"
DESTINATION = ROOT / "notebooks/submission/01_best083204_test_submission.ipynb"


def library():
    infer = (CELLS / "latest083_inference.py").read_text(encoding="utf-8")
    infer = replace(infer, 'def latest_predict_folder(bundle, stream_folder, output_csv, batch_size=8):',
                    'def sub_infer_folder(bundle, stream_folder, output_csv, batch_size=8, stream_paths=None):')
    infer = replace(infer, 'paths = sorted(stream_folder.glob("stream_*.h5"))',
                    'paths = sorted(stream_paths) if stream_paths is not None else sorted(stream_folder.glob("stream_*.h5"))')
    infer = replace(infer, 'raw = handle["cir"][:, start:stop]',
                    'raw = handle["cir"][:, start:stop]\n                if not np.isfinite(raw).all():\n                    raise ValueError(f"Nonfinite CIR: {sid}, frame {start}")')
    infer = replace(infer, 'xs, cs = [], []',
                    'if offset == 0 or (offset // batch_size) % 40 == 0:\n                    print(f"{sid}: batch {offset // batch_size + 1}/{math.ceil(len(starts)/batch_size)} (6 models)", flush=True)\n                xs, cs = [], []')
    infer = replace(infer, 'return families, context_members, predictions, decisions',
                    'return families, context_members, predictions, decisions, per_member')
    return (inference_library() + '\n' + (CELLS / 'event_fusion_core.py').read_text(encoding='utf-8')
            + '\n' + infer + '\n' + (CELLS / 'submission083_helpers.py').read_text(encoding='utf-8'))


SETUP = '''from pathlib import Path
from google.colab import drive
if not Path("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")

# Chỉ sửa đường dẫn nếu bạn đã di chuyển dữ liệu/bundle. Không cần notebook khác.
PROJECT = Path("/content/drive/MyDrive/ABC2027")
DATA_ROOT = PROJECT / "data_abc"
BUNDLE_ROOT = PROJECT / "event_fusion_experiments/20261026T044204_246985Z/selected_event_pipeline"
ZIP_PATH = None  # Ví dụ: DATA_ROOT / "streams/abc2027_uwb_test_v1.zip"
EXTRACT_ROOT = PROJECT / "submission_data/test_v1"
RUN_TAG = "official_test_v1_best083204"  # Giữ nguyên để resume; không chạy hai runtime đồng thời.

import torch
if not torch.cuda.is_available():
    raise RuntimeError("Chọn Runtime → Change runtime type → GPU, rồi Run all.")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
print("GPU:", torch.cuda.get_device_name(), "| torch:", torch.__version__)
print("Không training / không tuning / không tự nộp submission.")
'''

LOAD = '''bundle, selected_rule, official = sub_load(BUNDLE_ROOT, "cuda")
if not re.fullmatch(r"[A-Za-z0-9_-]+", RUN_TAG):
    raise ValueError("RUN_TAG chỉ dùng chữ/số/_/-")
runtime_contract = {"python": platform.python_version(), "torch": str(torch.__version__),
                    "numpy": np.__version__, "h5py": h5py.__version__, "gpu": torch.cuda.get_device_name(),
                    "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                    "tf32": False, "batch_size": 8}
contract = {"source_manifest_sha256": ign_file_sha(BUNDLE_ROOT / "artifact_manifest.json"),
            "implementation_sha256": SUB_IMPLEMENTATION_SHA, "runtime": runtime_contract,
            "candidate": SUB_CANDIDATE}
contract_hash = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
OUTPUT = PROJECT / "submissions" / RUN_TAG / contract_hash[:16]
OUTPUT.mkdir(parents=True, exist_ok=True)
sub_json(contract, OUTPUT / "inference_contract.json")
(OUTPUT / "submission_inference.py").write_text(SUB_LIBRARY_SOURCE, encoding="utf-8")
(OUTPUT / "README_v1.1_reference.md").write_text(SUB_RULES_SOURCE, encoding="utf-8")
for name in ["selected_policy.json", "artifact_manifest.json"]:
    shutil.copy2(BUNDLE_ROOT / name, OUTPUT / ("source_" + name))
print("Loaded: 4 old + 2 context checkpoints | fixed 75/25 blend + dual-moderate rescue")
print("Historical development F1:", selected_rule["report"]["ranking_score"]["f1_mean"])
print("Lưu kết quả/resume trên Drive:", OUTPUT)
'''

VALIDATION = '''val_paths = sorted((DATA_ROOT / "streams/val").glob("stream_*.h5"))
if [p.name for p in val_paths] != [f"stream_{i:02d}.h5" for i in range(5)]:
    raise FileNotFoundError("Cần đủ 5 validation H5 gốc tại DATA_ROOT/streams/val; kiểm tra DATA_ROOT.")
val_members, val_durations, _ = sub_predict_resume(bundle, val_paths, OUTPUT / "validation_members", contract)
sub_verify_validation(bundle, selected_rule, BUNDLE_ROOT, val_members, val_durations, OUTPUT, official, DATA_ROOT)
del val_members
VALIDATION_PASSED = True
'''

EXTRACT = '''archive = sub_find_zip(PROJECT, DATA_ROOT, ZIP_PATH)
print("ZIP:", archive)
TEST_FOLDER, extraction = sub_extract(archive, EXTRACT_ROOT)
print("Test H5 lưu bền vững tại:", TEST_FOLDER)
print("Tổng giờ:", round(sum(v["frames"] for v in extraction["files"].values()) / 50 / 3600, 4))
'''

TEST = '''if not globals().get("VALIDATION_PASSED", False):
    raise RuntimeError("Phải PASS validation reinference trước khi chạy test.")
test_contract = {**contract, "test_zip_sha256": extraction["zip_sha256"]}
TEST_OUTPUT = OUTPUT / ("test_" + extraction["zip_sha256"][:16])
test_paths = [TEST_FOLDER / f"stream_{i:02d}.h5" for i in range(5)]
test_members, test_durations, coverage_rows = sub_predict_resume(bundle, test_paths, TEST_OUTPUT / "members", test_contract)
if set(test_durations) != {f"test_{i:02d}" for i in range(5)}:
    raise AssertionError("Chưa xử lý đủ 5 test stream")
test_predictions, test_decisions = sub_fuse(bundle, test_members)
SUBMISSION = TEST_OUTPUT / "test_submission.csv"
checked = sub_csv(test_predictions, SUBMISSION, test_durations, official)
pd.DataFrame(test_decisions, columns=EF_DECISION_COLUMNS).to_csv(TEST_OUTPUT / "proposal_decisions.csv", index=False)
for row in coverage_rows:
    row["predicted_events"] = sum(p["stream_id"] == row["stream_id"] for p in checked)
pd.DataFrame(coverage_rows).to_csv(TEST_OUTPUT / "stream_coverage.csv", index=False)
sub_json({"status": "COMPLETE", "contract": test_contract, "all_five_streams_processed": True,
          "duration_seconds": test_durations, "submission_sha256": ign_file_sha(SUBMISSION),
          "prediction_count": len(checked), "optimizer_steps": 0, "test_ground_truth_used": False,
          "independent_stream_processing": True, "test_score": None}, TEST_OUTPUT / "completion.json")
(TEST_OUTPUT / "SUBMISSION_NOTES.txt").write_text(
    "Nộp duy nhất test_submission.csv qua form chính thức. Chưa tự gửi.\\n"
    "Original LIARA source recordings and external copies were not used for training or inference.\\n"
    "Each test stream was processed independently. No repeated-content matching was used.\\n"
    "Offline/non-causal inference; no t_alarm. Scores are ranking scores, not calibrated probabilities.\\n"
    "Historical 0.83204 is validation/development mean event F1, NOT test performance.\\n"
    "Review these declarations against all team activity before submission.\\n", encoding="utf-8")
sub_json({"sha256": {p.relative_to(TEST_OUTPUT).as_posix(): ign_file_sha(p)
                     for p in sorted(TEST_OUTPUT.rglob("*")) if p.is_file() and p.name != "output_manifest.json"}},
         TEST_OUTPUT / "output_manifest.json")
display(pd.DataFrame(coverage_rows))
print("HOÀN TẤT — CSV đã qua validator BTC, chưa gửi:", SUBMISSION)
print("Không có nhãn test nên không tính/khẳng định điểm test.")
from IPython.display import FileLink
display(FileLink(str(SUBMISSION)))
# Nếu muốn tải về máy: from google.colab import files; files.download(str(SUBMISSION))
'''

INTRO = '''# Submission test — exact saved best 0,83204

**GPU → Run all.** Notebook độc lập, không cần chạy main hay train lại. Dùng chính bundle đã chọn
ngày 26/10/2026, đủ sáu checkpoint; không chọn “run mới nhất”, không quét ngưỡng trên test.
0,83204 là **mean event F1 trên development** tại tIoU 0,1 / 0,3 / 0,5, không bảo đảm điểm test.

1. Mount Drive, nạp và kiểm tra SHA-256 của bundle đã lưu.
2. Chạy lại 5 validation stream: đối chiếu xác suất từng model, event và TP/FP/FN với kết quả cũ.
3. Tìm ZIP trong `ABC2027/data_abc/streams/`, `stream/` hoặc thư mục gốc tương ứng; giải nén chỉ 5 H5.
4. Xử lý từng test stream độc lập, lưu xác suất sáu model; blend + event-rescue cố định.
5. Validator BTC kiểm tra CSV; lưu `test_submission.csv`, coverage, decisions, checksum và khai báo.
6. Bổ sung `t_alarm=t_start` theo form BTC, giữ nguyên event và kiểm tra lại. **Nộp bản cuối trong `submission_5columns/test_submission.csv`.**

## Cấu hình không thay đổi

- Bốn CNN–TCN cũ: mỗi model 0,1875; hai context CNN–TCN: mỗi model 0,125 trong blend.
- Anchor: blend, E35 `(high=.80, low=.30, gap=.40s, min=.20s)`.
- Proposal: context mean, D08 `(.35, .20, .20s, .60s)`.
- Chỉ thêm proposal không chồng anchor/proposal đã nhận, khi **mỗi context model** ≥0,35 trên ≥20% frame.
- Score anchor luôn ưu tiên trước proposal; không thay bằng xác suất được hiệu chỉnh.
- EMA/difference, train RMS và context scaler giữ nguyên. Không fit bất cứ thứ gì trên test.

## README v1.1 và tuân thủ

368 thành phần = `[I_0… I_183, Q_0… Q_183]` của **184 complex bins**, không phải 368 khoảng cách.
Checkpoint lịch sử được train trực tiếp trên 368 thành phần này; notebook giữ nguyên biểu diễn và thứ tự
129 descriptors (kể cả cách chia 4 nhóm 92 thành phần), không đổi sang amplitude hoặc gọi chúng là 4 dải khoảng cách vật lý.
Không dùng nguồn LIARA gốc/external copy, không tìm đoạn lặp trong/giữa test hoặc so với train/val.
Hash toàn file chỉ để kiểm tra toàn vẹn/resume, không dùng nhận diện nội dung hành động.
Non-causal theo từng stream được phép. Bản xuất cuối ghi `t_alarm=t_start` theo quy ước offline,
không phải thời điểm cảnh báo online đo thực tế. Không chạy generator, không giải nén code từ ZIP.

## Sau mất runtime

Mở lại notebook → **Run all**. Các stream đã hoàn tất có checksum sẽ được dùng lại nếu bundle, code,
file đầu vào và môi trường khớp. Thay GPU/runtime có thể tạo thư mục kết quả khác để kiểm tra lại an toàn.
Mọi H5 giải nén, xác suất và kết quả lưu trên **Drive**; chỉ cache xử lý tạm của một stream ở máy Colab.
Không sửa training data/checkpoint/notebook cũ. Đừng chạy hai runtime đồng thời cùng RUN_TAG.
Nếu validation không tái lập, dừng trước test; không tự bỏ qua hoặc tự đổi mô hình.

**Nộp một file `test_submission.csv`**, không nộp CSV validation, NPZ hoặc toàn notebook thay CSV.
Lấy bản **5 cột trong thư mục `submission_5columns` do cell 6 xuất**, không lấy bản trung gian 4 cột của cell 5.
Stream không phát hiện event không cần dòng giả; bảng coverage vẫn chứng minh đã xử lý đủ năm stream.
Notebook không tự gửi form. Kiểm tra khai báo trong `SUBMISSION_NOTES.txt` trước khi nộp.
'''


def sources():
    lib = library()
    rules = (ROOT / "reports/research/README_test_v1.1_reference.md").read_text(encoding="utf-8")
    sha = hashlib.sha256((lib + SETUP + LOAD + VALIDATION + EXTRACT + TEST).encode()).hexdigest()
    return [SETUP, f"SUB_IMPLEMENTATION_SHA = {sha!r}\nSUB_LIBRARY_SOURCE = {lib!r}\nSUB_RULES_SOURCE = {rules!r}\nexec(compile(SUB_LIBRARY_SOURCE, 'submission_inference.py', 'exec'))\n" + LOAD,
            VALIDATION, EXTRACT, TEST, (CELLS / "submission083_add_alarm.py").read_text(encoding="utf-8")]


def main():
    code = sources()
    for source in code + [library()]:
        ast.parse(source)
    titles = ["1. Drive và cấu hình", "2. Nạp đúng sáu checkpoint", "3. Tái lập validation — bắt buộc PASS",
              "4. Giải nén test an toàn lên Drive", "5. Inference test và xuất submission",
              "6. BẮT BUỘC: xuất CSV 5 cột theo form BTC — không inference lại"]
    cells = [{"cell_type": "markdown", "id": "submission-intro", "metadata": {}, "source": INTRO.splitlines(True)}]
    for i, (title, source) in enumerate(zip(titles, code)):
        cells.extend([{"cell_type": "markdown", "id": f"title-{i}", "metadata": {}, "source": ["## " + title]},
                      {"cell_type": "code", "id": f"code-{i}", "metadata": {}, "execution_count": None,
                       "outputs": [], "source": source.splitlines(True)}])
    if DESTINATION.exists():
        old = json.loads(DESTINATION.read_text(encoding="utf-8"))
        if any(c.get("outputs") or c.get("execution_count") is not None for c in old["cells"]):
            raise RuntimeError("Refusing to overwrite executed notebook")
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps({"nbformat": 4, "nbformat_minor": 5, "cells": cells,
        "metadata": {"accelerator": "GPU", "submission083": "v1", "language_info": {"name": "python"},
                     "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}}, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
    print(DESTINATION)


def append_format_fix():
    """Append one self-contained cell, preserving all executed cells and their outputs."""
    notebook = json.loads(DESTINATION.read_text(encoding="utf-8"))
    original = list(notebook["cells"])
    if any(c["id"] == "code-5" for c in original):
        raise RuntimeError("Format-fix cell already exists; do not append twice")
    source = sources()[-1]
    ast.parse(source)
    notebook["cells"].extend([
        {"cell_type": "markdown", "id": "title-5", "metadata": {}, "source": [
            "## 6. BẮT BUỘC: CSV cuối đủ 5 cột theo form BTC\n",
            "**Đã chạy xong năm cell trên: chỉ chạy cell này. Sau restart cũng chạy riêng được, không cần GPU.**\n",
            "Các output trên là lịch sử bản bốn cột. Cell này giữ nguyên file gốc và xuất bản cuối vào `submission_5columns/test_submission.csv`.\n",
            "Thêm `t_alarm=t_start` theo quy ước offline (không phải thời điểm cảnh báo online đo thực tế); giữ nguyên mọi event/score và kiểm tra lại bằng validator BTC.\n",
            "**Nộp file năm cột được in ở cuối cell này**, thay cho đường dẫn bốn cột ở cell 5.\n"]},
        {"cell_type": "code", "id": "code-5", "metadata": {}, "execution_count": None,
         "outputs": [], "source": source.splitlines(True)}])
    assert notebook["cells"][:len(original)] == original
    DESTINATION.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
    print("Appended cell 6; all prior executed cells and outputs preserved")


if __name__ == "__main__":
    import sys
    if "--append-format-fix" in sys.argv:
        append_format_fix()
    else:
        main()
