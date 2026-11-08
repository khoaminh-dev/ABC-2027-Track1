"""Create only the new diagnostic notebook; preserve all executed notebooks."""
import ast
import hashlib
import json
from pathlib import Path
from build_proposal_audit import sources as deep_sources

ROOT=Path(__file__).resolve().parents[1]
DESTINATION=ROOT/'notebooks/analysis/05_old_pool_completion_evidence.ipynb'


def read(name):return (ROOT/'notebooks/cells'/name).read_text(encoding='utf-8')


def sources():
    setup=deep_sources()[0].split('\nPA_SOURCE_ARCHIVE = ')[0]
    old='AUDIT_DIR = DATA_ROOT.parent / "audit_reports" / "proposal_boundary_deep" / RUN_ID'
    assert setup.count(old)==1
    setup=setup.replace(old,'''DEEP_RUN = DATA_ROOT.parent / "audit_reports/proposal_boundary_deep/20261026T072659_773314Z"
AUDIT_DIR = DATA_ROOT.parent / "audit_reports" / "old_pool_completion" / RUN_ID''')
    setup=setup.replace('[DATA_ROOT, STUDY_DIR, BUNDLE_DIR, FUSION_RUN]:','[DATA_ROOT, STUDY_DIR, BUNDLE_DIR, FUSION_RUN, DEEP_RUN]:')
    setup=setup.replace('MAX_CASE_FIGURES = 8','MAX_CASE_FIGURES = 6')
    setup+='\n'+read('pool_completion_core.py')
    protocol='''audit_json({
    'version':'old_pool_completion_v1','fusion_source':str(FUSION_RUN),'deep_audit_source':str(DEEP_RUN),
    'implementation_sha256':PC_IMPLEMENTATION_SHA256,'new_pool_component':'old E35 fixed existing decoder',
    'purpose':'Complete diagnostic coverage and read prior evidence; NOT train or build a new detector',
    'geometry_not_achievable_tp':True,'replacement_using_gt':False,'new_threshold_search':False,
    'raw_cir_recomputed':False,'trace_source':'checksum-verified previous continuous-CIR traces',
    'metadata_use':'audit only','validation_used_for_training':False,
    'limits':['development reuse','small correlated sample','not independent test','no causal attribution'],
},AUDIT_DIR/'protocol.json')
(AUDIT_DIR/'notebook_source.py').write_text(PC_SOURCE_ARCHIVE,encoding='utf-8')
print('Protocol saved before diagnostics:',AUDIT_DIR)
'''
    code=[setup,protocol,deep_sources()[2]+'\n'+read('pool_completion_load.py'),
          read('pool_completion_analysis.py'),read('pool_completion_report.py')]
    archive='# Code archive; embedded constants supplied by notebook. Not standalone entry point.\n'+'\n\n'.join(code)
    digest=hashlib.sha256(archive.encode()).hexdigest()
    code[0]+=f'\nPC_SOURCE_ARCHIVE = {archive!r}\nPC_IMPLEMENTATION_SHA256 = {digest!r}\n'
    return code


INTRO='''# Bổ sung old E35 vào pool và đọc đầy đủ bằng chứng

**Notebook mới — CPU → Run all. Không train, không sweep, không thay mô hình 0,83204.**
Audit trước chưa đưa old E35 riêng vào pool; do đó `no_pool_overlap` chưa có nghĩa tất cả mô hình đều không nhận ra.
Notebook này bổ sung đúng thành phần thiếu, không mở grid decoder hay tối ưu theo từng GT.

## Input trên Drive

- FUSION_RUN: `ABC2027/event_fusion_experiments/20261026T044204_246985Z`.
- DEEP_RUN: `ABC2027/audit_reports/proposal_boundary_deep/20261026T072659_773314Z`.
- Context study metadata/leaderboard và published data/evaluator như các notebook trước.

Sửa đường dẫn cell đầu nếu cần. Dùng runtime mới được; không cần chạy notebook cũ trước.
CPU đủ; hash CIR mặc định bật có thể mất vài phút đọc Drive. Tái sử dụng trace đã lưu, không tính lại CIR hay inference network.

## Nội dung

1. Kiểm checksum/provenance, tái lập selected và đối chiếu audit cũ.
2. Thêm old E35, deduplicate interval, giữ nguồn proposal; so coverage từng GT trước/sau.
3. Hiển thị GT old match nhưng selected bỏ sót, mọi edge proposal–GT và overlap với selected.
4. Đọc và HIỂN THỊ các bảng trước chỉ lưu file: joins/exposure/ignore, transitions .3→.5, member complementarity, feature median/IQR.
5. Tính feature cho pool bổ sung từ probability và trace thật; lưu báo cáo tiếng Việt, nguồn, phiên bản và checksum.

**Không tự thay interval bằng cách nhìn GT**, không gọi tổng eligible proposal là achievable TP, không xuất detector/submission mới.
Giữ đầy đủ kết quả âm. Dữ liệu/nhãn val chỉ phân tích; không fit scaler, verifier hay threshold.
Thống kê features descriptive không chứng minh tính tổng quát hoặc nguyên nhân vật lý.

Output: `ABC2027/audit_reports/old_pool_completion/<timestamp>/REPORT.md`.
Chỉ completion COMPLETE xác nhận chạy hết. Không ghi vào run nguồn hay notebook đã chạy.
Sau audit mới chốt kế hoạch OOF TRAIN cho verifier/boundary; OOF training không nằm trong notebook này.
'''


def main():
    if DESTINATION.exists():
        old=json.loads(DESTINATION.read_text(encoding='utf-8'))
        if old.get('metadata',{}).get('old_pool_completion')!='v1' or any(c.get('outputs') or c.get('execution_count') is not None for c in old['cells']):
            raise RuntimeError('Refusing to overwrite executed/user notebook')
    titles=['Thiết lập Drive và helpers','Ghi protocol','Đối chiếu hai run và đọc traces đã lưu',
            'Hoàn thiện pool và các ca bị bỏ sót','Hiển thị bằng chứng, hình và báo cáo']
    cells=[dict(cell_type='markdown',id='pc-intro',metadata={},source=INTRO.splitlines(True))]
    for i,(title,source) in enumerate(zip(titles,sources()),1):
        ast.parse(source)
        cells.extend([dict(cell_type='markdown',id=f'pc-title-{i}',metadata={},source=[f'## {i}. {title}\n']),
                      dict(cell_type='code',id=f'pc-code-{i}',metadata={},execution_count=None,outputs=[],source=source.splitlines(True))])
    nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={'old_pool_completion':'v1','language_info':{'name':'python'},
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    DESTINATION.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(f'Created {DESTINATION}; five executable cells, existing notebooks untouched')


if __name__=='__main__':main()
