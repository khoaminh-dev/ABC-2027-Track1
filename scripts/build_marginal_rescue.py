"""Build the standalone CPU marginal-rescue experiment; preserve executed notebooks."""
import ast
import hashlib
import json
from pathlib import Path
from build_context_state import definitions

ROOT=Path(__file__).resolve().parents[1]
CELLS=ROOT/'notebooks/cells'
DESTINATION=ROOT/'notebooks/experiments/07_marginal_rescue_selector.ipynb'


def read(name): return (CELLS/name).read_text(encoding='utf-8')


def library_source():
    return (definitions('training04_evaluation_pipeline.py',['decode_probabilities'])+'\n'+
            definitions('event_fusion_core.py',['ef_gt_status'])+'\n'+
            definitions('context_state_features.py',['ctx_standardize'])+'\n'+
            read('oof_refiner_core.py')+'\n'+read('marginal_rescue_core.py'))


def sources():
    helper=library_source()
    code=[read('marginal_rescue_setup.py'),helper+'\n'+read('marginal_rescue_load.py'),
          read('marginal_rescue_fit.py'),read('marginal_rescue_six_load.py'),read('marginal_rescue_report.py')]
    digest=hashlib.sha256('\n\n'.join(code).encode()).hexdigest();core=read('marginal_rescue_core.py')
    code[0]+=f'\nMR_IMPLEMENTATION_SHA256 = {digest!r}\nMR_CORE_SOURCE = {core!r}\n'
    bundle=list(code)
    maker='''def make_mr_backup(bundle):
    first = "MR_CODE_BUNDLE = " + repr(bundle) + "\\nMR_BACKUP_MAKER = " + repr(MR_BACKUP_MAKER) + "\\n" + MR_BACKUP_MAKER + "\\nMR_NOTEBOOK_BACKUP = make_mr_backup(MR_CODE_BUNDLE)\\n" + bundle[0]
    cells = [dict(cell_type='code',id=f'mr-backup-{i}',metadata={},execution_count=None,outputs=[],source=s.splitlines(True)) for i,s in enumerate([first]+bundle[1:])]
    return dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'name':'python3','language':'python','display_name':'Python 3'}},cells=cells)
'''
    code[0]=f'MR_CODE_BUNDLE = {bundle!r}\nMR_BACKUP_MAKER = {maker!r}\n'+maker+'\nMR_NOTEBOOK_BACKUP = make_mr_backup(MR_CODE_BUNDLE)\n'+code[0]
    return code


INTRO='''# 07 — Học giá trị tăng thêm của rescue proposal

**Notebook mới, CPU → Run all.** Không train lại CNN–TCN, không sửa notebook 05/06 hay pipeline 0,83204.

## Vì sao cần notebook này?

Notebook 06 cho thấy `anchor + all rescue` tăng TP 55→61 và Chute04 6→10,
nhưng FP tăng 7→18 nên mean F1 giảm 0,83204→0,80822. Bộ lọc cũ chọn zero rescue vì
ràng buộc 95% được tính trên tổng TP; anchor đã tự đạt đúng ngưỡng đó.

Notebook này sửa đúng mục tiêu: chỉ xét proposal **không overlap anchor** và học:

- nếu thêm riêng proposal sau anchor, nó tạo thêm TP ở bao nhiêu ngưỡng .1/.3/.5;
- hay tạo FP/được evaluator bỏ qua;
- utility dự đoán = expected marginal gain − λ × expected FP.

Đây là marginal label chính thức bằng evaluator trên TRAIN OOF, không phải best-IoU shortcut.

## Protocol khóa trước

1. Frozen OOF blend proposals làm train anchor; proposal ngoài anchor làm rescue candidates.
2. Với từng candidate, chạy official evaluator khi thêm riêng sau anchor để tạo TP/FP/ignored target.
3. Cross-fit hai ExtraTrees (gain và FP) theo ba stream fold; positive multiplier 1/3/6.
4. Train-only grid λ = .25/.5/1/2 và threshold cố định; không xem validation để chọn.
5. Policy phải giữ ≥80% **additional TP do all-rescue tạo ra** tại tIoU .3 và .5.
6. Fit model cuối trên toàn bộ rescue OOF, serialize/freeze, sau đó mới đọc six-model validation.
7. Giữ mọi interval 0,83204; rescue luôn xếp sau anchor; reject anchor overlap;
   giữa rescue trùng thời gian giữ proposal utility cao nhất.
8. So anchor / anchor+all-ranked-rescue / anchor+marginal-rescue. Không sửa biên trong notebook này
   để cô lập đúng câu hỏi chọn proposal.

Không dùng fall type, dataset/source, stream identity, absolute timestamp hoặc validation GT làm X.
Validation label chỉ dùng chấm và phân tích sau khi policy frozen. Không tự promote/gửi submission.

## Chi phí, output và giới hạn

CPU đủ dùng, chỉ đọc probability/descriptors và fit cây nhỏ. Output mới nằm trong
`MyDrive/ABC2027/training_studies/marginal_rescue_six_model/<timestamp>/`.

Stream OOF không source-disjoint (89/85/81 source paths dùng chung); train meta-selection không phải
CV performance độc lập. OOF hai-model sang six-model có distribution shift. Individual marginal target
không mô hình hóa hoàn hảo cạnh tranh giữa nhiều proposal; overlap clustering là xấp xỉ cố định.
Một seed, 186 train/67 val event; development đã được xem nhiều vòng. Offline/noncausal.
Kể cả điểm tăng cũng chưa phải test độc lập hay bằng chứng ý nghĩa thống kê.
'''


def main():
    if DESTINATION.exists():
        old=json.loads(DESTINATION.read_text(encoding='utf-8'))
        if old.get('metadata',{}).get('marginal_rescue')!='v1' or any(c.get('outputs') or c.get('execution_count') is not None for c in old['cells']):
            raise RuntimeError('Refusing to overwrite executed/user notebook')
    titles=['Drive và nguồn read-only','Official marginal targets và protocol trước selection',
            'Cross-fit gain/FP, chọn utility policy và freeze','Nạp six-model validation sau freeze',
            'So sánh, bảo toàn anchor và báo cáo']
    cells=[dict(cell_type='markdown',id='mr-intro',metadata={},source=INTRO.splitlines(True))]
    for i,(title,source) in enumerate(zip(titles,sources()),1):
        ast.parse(source)
        cells.extend([dict(cell_type='markdown',id=f'mr-title-{i}',metadata={},source=[f'## {i}. {title}\n']),
                      dict(cell_type='code',id=f'mr-code-{i}',metadata={},execution_count=None,outputs=[],source=source.splitlines(True))])
    notebook=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={'marginal_rescue':'v1','accelerator':'CPU',
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
    DESTINATION.parent.mkdir(parents=True,exist_ok=True)
    DESTINATION.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print('Created',DESTINATION,'| 5 executable cells | source notebooks untouched')


if __name__=='__main__': main()
