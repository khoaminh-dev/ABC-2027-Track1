"""Build only a new self-contained pilot notebook; never overwrite executed output."""
import ast
import hashlib
import json
from pathlib import Path
from build_baseline_notebook import sources as baseline_sources
from build_ignored_supervision import sources as ignored_sources
from build_context_state import definitions

ROOT=Path(__file__).resolve().parents[1]
DESTINATION=ROOT/'notebooks/experiments/05_stream_oof_proposal_refiner.ipynb'


def read(name):
    return (ROOT/'notebooks/cells'/name).read_text(encoding='utf-8')


def sources():
    base=baseline_sources()
    setup=base[0].replace(' / "baseline_reproduction" / RUN_ID',' / "training_studies" / "oof_refiner_sessions" / RUN_ID')
    setup+='''
import copy
import sklearn
import joblib
OR_CONFIG = dict(epochs=20, windows=2048, batch=8, tag="pilot_v1")
OR_REFERENCE = DATA_ROOT.parent / "event_fusion_experiments/20261026T044204_246985Z"
if DEVICE.type != 'cuda':
    raise RuntimeError('Chọn GPU trước khi Run all.')
'''
    model=base[2]+'\nimport copy\n'+read('context_state_model.py')
    evaluation=base[3]
    inference=evaluation[evaluation.index('@torch.inference_mode()'):evaluation.index('\ndef state_fingerprint')]
    assert inference.count('logits = network(x)')==1
    inference=inference.replace('logits = network(x)','logits = network(x, batch["context"].to(device))')
    evaluation+='\n'+inference+'\n'+read('event_fusion_core.py')
    core=read('oof_refiner_core.py')
    code=[setup,ignored_sources()[1],model,evaluation,
          read('context_state_features.py')+'\n'+core+'\n'+read('oof_refiner_train.py'),
          read('oof_refiner_run.py'),read('oof_refiner_report.py')]
    digest=hashlib.sha256('\n\n'.join(code).encode()).hexdigest()
    code[0]+=f'\nOR_IMPLEMENTATION_SHA256 = {digest!r}\nOR_CORE_SOURCE = {core!r}\n'
    # Backup embeds code without recursively embedding itself. The first cell
    # reconstructs the same backup object on rerun.
    bundled=list(code)
    bootstrap="OR_NOTEBOOK_BACKUP = make_or_backup(OR_CODE_BUNDLE)\n"
    maker='''def make_or_backup(bundle):
    first = "OR_CODE_BUNDLE = " + repr(bundle) + "\\nOR_BACKUP_MAKER = " + repr(OR_BACKUP_MAKER) + "\\n" + OR_BACKUP_MAKER + "\\nOR_NOTEBOOK_BACKUP = make_or_backup(OR_CODE_BUNDLE)\\n" + bundle[0]
    cells = [dict(cell_type='code',id=f'or-backup-{i}',metadata={},execution_count=None,outputs=[],source=s.splitlines(True)) for i,s in enumerate([first]+bundle[1:])]
    return dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'name':'python3','language':'python','display_name':'Python 3'}},cells=cells)
'''
    code[0]=f'OR_CODE_BUNDLE = {bundled!r}\nOR_BACKUP_MAKER = {maker!r}\n'+maker+'\n'+bootstrap+code[0]
    return code


INTRO='''# Thử nghiệm — lọc proposal và hiệu chỉnh biên bằng stream-OOF train

**Notebook mới, độc lập. GPU → kiểm tra DATA_ROOT → Run all. Không sửa bản 0,83204.**

## Câu hỏi nghiên cứu
Audit thấy ba vấn đề: proposal cũ bị mất khi blend, báo động giả, và biên chưa chính xác.
Thử pool gồm old E35 + context D08 + blend E35 → đặc trưng proposal → quality filter / boundary regressor.
Đây là giả thuyết dựa trên validation đã xem, không phải bảo đảm tăng điểm.

## Kế hoạch cố định, không sweep lớn
1. Chia 13 stream TRAIN thành 3 fold bằng seed 2027.
2. Mỗi fold train CNN–TCN old và context từ đầu trên phần còn lại, predict toàn bộ stream held-out.
   RMS và scaler chỉ fit phần train của fold. Không chọn checkpoint bằng held fold hoặc validation.
3. Ghép proposal ngoài fold, học ExtraTrees quality nhỏ + Ridge hiệu chỉnh start/end, CHỈ TRAIN.
4. Train hai mô hình đầy đủ trên 13 train stream, lấy last epoch 20. Không lấy checkpoint lịch sử đã chọn bằng val.
5. So 4 nhánh cố định: pool_control / quality_only / boundary_only / quality_boundary.
   Thêm 3 control old/context/blend mới. Mốc historical sáu model được replay nếu còn trên Drive.
6. Lưu mọi kết quả âm/dương, phân tích từng stream/GT/loại té và REPORT.md.

**8 lượt train × 20 epoch × 256 batch = 40.960 optimizer updates**; một seed.
Đây là pilot 2 nhánh, chưa phải refiner cho đủ ensemble 6 thành viên.
Dự trù vài giờ T4 kể cả đọc Drive/cache/inference; log một dòng/epoch.

## Giới hạn quan trọng
- TRAIN có đường dẫn nguồn lặp giữa stream: stream-OOF **không phải source-disjoint OOF**.
  Notebook lưu số nguồn dùng chung mỗi fold; không đưa source/loại té/mốc GT vào X.
  Chưa loại được ảnh hưởng ghi nhớ nguồn, không gọi đây là CV độc lập.
- 20 epoch cố định, quality threshold .45, NMS IoU .30, biên dịch tối đa ±1 s; không tune trên val.
- Quality target là trung bình eligibility IoU .1/.3/.5, không phải xác suất TP theo matching one-to-one.
- Evaluator BTC giữ ignore-flagged, metric mean event F1 .1/.3/.5; ignored không tự đổi thành negative train.
- Metadata validation chỉ chấm/diagnostic cuối; không vào loss/sampler/normalization/refiner.
- Hai-model pilot khác hệ 6 model 0,83204: so ablation cùng backbone trước, không hứa đạt/vượt mốc.
- Offline, có future context; không gọi start error là latency cảnh báo online.

## Lưu và chạy tiếp
Tất cả cache chuẩn, checkpoint/optimizer/RNG, probability, refiner và báo cáo lưu ở
`MyDrive/ABC2027/training_studies/stream_oof_refiner_<signature>/`.
Runtime chỉ giữ bản cache nhanh. **Mất runtime → Run all cùng notebook/config**, tiếp tục epoch đã hoàn tất.
Không chạy hai runtime ghi cùng study. Notebook này không sửa run cũ hay tự gửi submission.
`RUN_ALL_BACKUP.ipynb` trên Drive là bản tự chứa để tiếp tục.
Đây là notebook thử nghiệm, chưa đóng gói inference raw-H5 test mới.
'''


def main():
    if DESTINATION.exists():
        old=json.loads(DESTINATION.read_text(encoding='utf-8'))
        if old.get('metadata',{}).get('oof_refiner')!='v1' or any(c.get('outputs') or c.get('execution_count') is not None for c in old['cells']):
            raise RuntimeError('Refusing to overwrite executed/user notebook')
    titles=['Drive, split và cấu hình','Cache CIR trên Drive','Kiến trúc CNN–TCN và context',
            'Evaluator BTC, decoder, inference toàn stream','Fold preprocessing, proposal features và resume',
            'Train 3 fold, fit refiner, train 2 full models','Đánh giá cố định và báo cáo']
    cells=[dict(cell_type='markdown',id='or-intro',metadata={},source=INTRO.splitlines(True))]
    for i,(title,code) in enumerate(zip(titles,sources())):
        ast.parse(code)
        cells.extend([dict(cell_type='markdown',id=f'or-title-{i}',metadata={},source=[f'## {i+1}. {title}\n']),
                      dict(cell_type='code',id=f'or-code-{i}',metadata={},source=code.splitlines(True),outputs=[],execution_count=None)])
    nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(oof_refiner='v1',accelerator='GPU',
         kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')))
    DESTINATION.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print('Created',DESTINATION)


if __name__=='__main__': main()
