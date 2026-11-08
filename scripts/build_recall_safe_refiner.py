"""Build a CPU-only train-OOF meta-learning experiment; preserve executed notebooks."""
import ast
import hashlib
import json
from pathlib import Path

from build_context_state import definitions

ROOT=Path(__file__).resolve().parents[1]
CELLS=ROOT/'notebooks/cells'
DESTINATION=ROOT/'notebooks/experiments/06_recall_safe_six_model_refiner.ipynb'


def read(name):
    return (CELLS/name).read_text(encoding='utf-8')


def library_source():
    return (definitions('training04_evaluation_pipeline.py',['decode_probabilities'])+'\n'+
            definitions('event_fusion_core.py',['ef_gt_status'])+'\n'+
            definitions('context_state_features.py',['ctx_standardize'])+'\n'+
            read('oof_refiner_core.py')+'\n'+read('recall_safe_core.py'))


def sources():
    helper=library_source()
    code=[read('recall_safe_setup.py'),helper+'\n'+read('recall_safe_load.py'),
          read('recall_safe_fit.py'),read('recall_safe_six_load.py'),read('recall_safe_report.py')]
    digest=hashlib.sha256('\n\n'.join(code).encode()).hexdigest()
    core=read('recall_safe_core.py')
    code[0]+=f'\nRS_IMPLEMENTATION_SHA256 = {digest!r}\nRS_CORE_SOURCE = {core!r}\n'
    bundle=list(code)
    maker='''def make_rs_backup(bundle):
    first = "RS_CODE_BUNDLE = " + repr(bundle) + "\\nRS_BACKUP_MAKER = " + repr(RS_BACKUP_MAKER) + "\\n" + RS_BACKUP_MAKER + "\\nRS_NOTEBOOK_BACKUP = make_rs_backup(RS_CODE_BUNDLE)\\n" + bundle[0]
    cells = [dict(cell_type='code',id=f'rs-backup-{i}',metadata={},execution_count=None,outputs=[],source=s.splitlines(True)) for i,s in enumerate([first]+bundle[1:])]
    return dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'name':'python3','language':'python','display_name':'Python 3'}},cells=cells)
'''
    code[0]=f'RS_CODE_BUNDLE = {bundle!r}\nRS_BACKUP_MAKER = {maker!r}\n'+maker+'\nRS_NOTEBOOK_BACKUP = make_rs_backup(RS_CODE_BUNDLE)\n'+code[0]
    return code


INTRO='''# 06 — Recall-safe rescue cho hệ sáu model

**Notebook thí nghiệm mới. CPU → sửa đường dẫn nếu cần → Run all.**
Không train lại CNN–TCN, không sửa notebook 05, không ghi đè hệ `0,83204`.

## Mục tiêu

Notebook 05 chứng minh quality filter giảm FP mạnh nhưng xóa nhầm TP, đặc biệt Chute04.
Notebook này giữ **toàn bộ event 0,83204 làm anchor bất biến**, rồi chỉ học cách thêm proposal mới.
Quality/boundary model và mọi ngưỡng được chọn bằng train OOF đã lưu; validation chỉ chấm một lần sau khi frozen.

## Quy trình

1. Kiểm checksum run stream-OOF hoàn chỉnh và bundle sáu model.
2. Với mỗi hệ số phạt false-negative 1/3/6, cross-fit quality model theo ba fold train.
3. Chọn quality threshold trên train OOF, bắt buộc giữ ≥95% TP unfiltered ở tIoU .3 và .5.
4. Cross-fit boundary Ridge. Trong mỗi outer fold, học benefit model từ inner-held boundary errors;
   vì vậy benefit score của fold không học từ chính fold đó.
5. Chọn benefit threshold trên train OOF, không được giảm TP .3/.5 so với quality-only.
   `disabled` là ứng viên hợp lệ: không ép phải sửa biên.
6. Freeze + serialize, sau đó mới đọc validation probability của 4 old + 2 context model.
7. So bốn arm: anchor; anchor + mọi rescue; anchor + recall-safe; recall-safe + boundary.

Anchor luôn đứng trước rescue trong matching; proposal chồng anchor bị loại. Không xóa hay đổi biên anchor.
Nếu boundary làm proposal chồng anchor hoặc ngắn hơn .2 s thì rollback. Không dùng subtype, dataset,
source path, stream ID, absolute timestamp hay GT validation làm đặc trưng.

## Chi phí và lưu trữ

Không có optimizer/neural inference; chỉ đọc probability/descriptor đã lưu và fit cây/Ridge nhỏ.
CPU đủ dùng, thường nhanh hơn rất nhiều notebook 05; thời gian thực tế phụ thuộc Drive/checksum.
Output mới: `MyDrive/ABC2027/training_studies/recall_safe_six_model/<timestamp>/`.
Protocol được ghi trước fit; notebook backup, model, selection tables, CSV, report và checksum đều nằm trên Drive.

## Giới hạn phải giữ khi báo cáo

- Stream OOF **không source-disjoint**: 89/85/81 source paths lặp giữa fit/held theo audit hiện tại.
- OOF dùng hai model, còn deployment proposal là aggregate sáu model; có distribution shift.
- Chọn config trên train OOF không tạo ra ước lượng CV độc lập; validation đã được xem nhiều lần.
- Một seed, 186 train event và 67 validation event; chưa có test độc lập hay ý nghĩa thống kê.
- Recall loại té/per-stream chỉ phân tích sau frozen, không dùng sửa rule trong cùng run.
- Offline/noncausal; start error không phải latency cảnh báo online.
- Kể cả vượt 0,83204 trên development, notebook không tự promote hoặc gửi submission.
'''


def main():
    if DESTINATION.exists():
        old=json.loads(DESTINATION.read_text(encoding='utf-8'))
        if old.get('metadata',{}).get('recall_safe')!='v1' or any(c.get('outputs') or c.get('execution_count') is not None for c in old['cells']):
            raise RuntimeError('Refusing to overwrite executed/user notebook')
    titles=['Drive và nguồn read-only','Evaluator, OOF artifacts và protocol trước fit',
            'Cross-fit quality, boundary và đóng băng refiner','Nạp anchor/sáu model sau khi frozen',
            'Đánh giá bốn arm, bảo toàn anchor và báo cáo']
    cells=[dict(cell_type='markdown',id='rs-intro',metadata={},source=INTRO.splitlines(True))]
    for i,(title,source) in enumerate(zip(titles,sources()),1):
        ast.parse(source)
        cells.extend([dict(cell_type='markdown',id=f'rs-title-{i}',metadata={},source=[f'## {i}. {title}\n']),
                      dict(cell_type='code',id=f'rs-code-{i}',metadata={},execution_count=None,outputs=[],source=source.splitlines(True))])
    notebook=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={'recall_safe':'v1','accelerator':'CPU',
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
    DESTINATION.parent.mkdir(parents=True,exist_ok=True)
    DESTINATION.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print('Created',DESTINATION,'| 5 executable cells | sources untouched')


if __name__=='__main__': main()
