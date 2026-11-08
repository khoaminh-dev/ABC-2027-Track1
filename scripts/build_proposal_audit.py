"""Build a new analysis notebook only; never rebuild an executed notebook."""
import ast
import hashlib
import json
from pathlib import Path
from build_ensemble_audit import sources as audit_sources

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / 'notebooks/analysis/04_proposal_boundary_deep_audit.ipynb'


def read(name):
    return (ROOT/'notebooks/cells'/name).read_text(encoding='utf-8')


def sources():
    setup = audit_sources()[0]
    old = 'AUDIT_DIR = DATA_ROOT.parent / "audit_reports" / "ensemble_context_comparison" / RUN_ID'
    assert setup.count(old)==1
    setup = setup.replace(old, '''FUSION_RUN = DATA_ROOT.parent / "event_fusion_experiments/20261026T044204_246985Z"
# Artifacts copied by the completed fusion run. The original context study is
# still required for study.json + development_leaderboard.csv provenance checks.
BUNDLE_DIR = FUSION_RUN / "selected_event_pipeline/base_models"
AUDIT_DIR = DATA_ROOT.parent / "audit_reports" / "proposal_boundary_deep" / RUN_ID''')
    setup = setup.replace('for source in [DATA_ROOT, STUDY_DIR, BUNDLE_DIR]:','for source in [DATA_ROOT, STUDY_DIR, BUNDLE_DIR, FUSION_RUN]:')
    setup = setup.replace('MAX_CASE_FIGURES = 12','MAX_CASE_FIGURES = 8')
    setup += '\n'+read('event_fusion_core.py')+'\n'+read('proposal_audit_core.py')
    protocol = '''PA_PROTOCOL = {
    'version': 'proposal_boundary_deep_audit_v1', 'source_fusion_run': str(FUSION_RUN),
    'created_utc': datetime.now(timezone.utc).isoformat(), 'implementation_sha256': PA_IMPLEMENTATION_SHA256,
    'purpose': 'Explain residual errors; not training, new threshold selection or a new detector.',
    'diagnostic_pool': ['selected events', 'context mean D08', 'context member0 D08', 'context member1 D08'],
    'official_thresholds': [.1, .3, .5, .7], 'diagnostic_active_threshold': .35,
    'proposal_pre_post_seconds': 2, 'join_zone_margin_seconds': 2,
    'gt_duration_bins_seconds': [0,1,2,3], 'last_duration_bin': '>=3',
    'features_use_gt_or_composition': False, 'metadata_use': 'audit only, joined after extraction',
    'signal': 'published CIR, continuous EMA/difference from stream start; saved TRAIN RMS; no fitting',
    'hypothesis_origin': 'Previous development results already inspected; not blind preregistration.',
    'limits': ['reused small development set', 'geometry opportunity is not achievable TP',
               'descriptive associations not causation', 'gross exposure near joins includes ignored time',
               'TP-only boundary summaries have selection bias', 'no independent test'],
    'new_model_training': False, 'threshold_search': False, 'new_submission': False,
}
audit_json(PA_PROTOCOL, AUDIT_DIR/'protocol.json')
(AUDIT_DIR/'notebook_source.py').write_text(PA_SOURCE_ARCHIVE, encoding='utf-8')
print('Protocol saved. CPU audit; no fitting/search. Every output goes to Drive:', AUDIT_DIR)
'''
    code = [setup, protocol, read('ensemble_audit_load.py')+'\n'+read('proposal_audit_load.py'),
            read('proposal_audit_tables.py'), read('proposal_audit_features.py'), read('proposal_audit_report.py')]
    archive = '# Code archive; payload constants are supplied by the notebook, not a standalone script.\n'+'\n\n'.join(code)
    digest = hashlib.sha256(archive.encode()).hexdigest()
    code[0] += f'\nPA_SOURCE_ARCHIVE = {archive!r}\nPA_IMPLEMENTATION_SHA256 = {digest!r}\n'
    return code


INTRO = '''# Audit sâu: proposal, biên, member disagreement và tín hiệu thật

**Notebook mới, độc lập — CPU → Run all. Không train, không tune ngưỡng, không sửa kết quả cũ.**
Đọc run event-fusion đã hoàn tất `20261026T044204_246985Z`, hệ `blend_rescue_dual_moderate` đạt khoảng **0,83204 development**.
Notebook xác minh lại điểm, không giả định số TP/FP luôn đúng và không tìm winner mới.

## Cần có trên Drive

1. `ABC2027/event_fusion_experiments/20261026T044204_246985Z/` đầy đủ manifest, CSV, reports và selected_event_pipeline.
2. Study context-state `context_state_27d7d2cfc24d83e87dfa` (study.json + leaderboard để đối chiếu).
3. Published `data_abc/streams/val/*.h5`, nhãn/composition và evaluator BTC.

Kiểm tra DATA_ROOT, STUDY_DIR, FUSION_RUN ở cell đầu. Không cần runtime/notebook train cũ.
Mặc định hash CIR và tính trace thật từ đầu mỗi stream; CPU đủ, đọc Drive có thể mất vài phút.
Không tạo cache tín hiệu 12GiB; chỉ lưu trace gọn và bảng đặc trưng trên Drive.

## Câu hỏi cần trả lời

- FN có proposal đủ overlap nhưng gate loại, bị overlap-anchor chặn, sai biên, hay không có proposal trong pool?
- Các TP .3 mất ở .5 thuộc loại lỗi nào? Event ngắn có chịu sai số tương đối lớn hơn không?
- Hai member đồng thuận cùng thời điểm hay chỉ đủ tỷ lệ ở hai đoạn khác nhau? Mỗi member cứu/mất cùng GT nào?
- FP có tập trung gần biên ghép, sau khi xét **thời lượng phơi nhiễm** và phân bố GT/ignore không?
- Tín hiệu trước–trong–sau proposal khác nhau ra sao? Có đặc trưng nào cần kiểm tra tiếp trên TRAIN/OOF?

## Ranh giới phương pháp

Matching BTC evaluable-first, ignore-flagged, metric .1/.3/.5; báo thêm .7. Metadata chỉ audit.
Features dùng interval **dự đoán**, không dùng GT để cắt feature. Join outcome sau extraction lưu file AUDIT_ONLY riêng.
Không học threshold/classifier từ validation. Không sửa nhãn, không thêm dữ liệu validation vào train.
Pool member D08 chỉ để đo cơ hội hình học và bổ sung thông tin, không phải ensemble mới hoặc oracle F1.
Không cộng best-IoU từng GT thành số TP đạt được vì có matching cạnh tranh.
Chỉ báo recall theo độ dài/loại GT, không gán nhãn loại/thời lượng giả cho FP để tính F1 nhóm.
Biên ghép: dùng midpoint event và vùng chuyển tiếp ±2s, hợp nhất exposure; mối liên hệ không chứng minh học tắt.
RMS/train RMS không phải SNR; centroid range-bin không phải tọa độ cơ thể/vận tốc; pre/post không mặc định nền sạch.

## Kết quả lưu ở đâu?

`ABC2027/audit_reports/proposal_boundary_deep/<timestamp>/REPORT.md` cùng tất cả CSV, trace, hình, protocol, source và SHA256.
Chỉ `completion.json` COMPLETE mới xác nhận chạy hết. Mỗi Run all tạo thư mục mới, không ghi vào run nguồn.
Hình có chủ đích, không đại diện tỷ lệ lỗi. Audit development đã dùng nhiều lần, không phải test độc lập.
Sau khi đọc kết quả mới chọn hướng: bộ lọc OOF, hiệu chỉnh biên hoặc cải thiện representation. Notebook không tự triển khai các hướng đó.
'''


def main():
    if DESTINATION.exists():
        old = json.loads(DESTINATION.read_text(encoding='utf-8'))
        if old.get('metadata',{}).get('proposal_boundary_deep_audit')!='v1' or any(c.get('outputs') or c.get('execution_count') is not None for c in old['cells']):
            raise RuntimeError('Refusing to overwrite executed/user notebook')
    titles = ['Thiết lập Drive và hàm chẩn đoán label-free','Ghi protocol và source để báo cáo',
              'Đối chiếu nguồn, điểm và proposal decisions','Phân tích GT/FP/FN, biên, joins và ignore',
              'Tính đặc trưng từ CIR thật và probability từng member','Hình, diễn giải, báo cáo và manifest']
    cells = [dict(cell_type='markdown',id='pa-intro',metadata={},source=INTRO.splitlines(True))]
    for i,(title,source) in enumerate(zip(titles,sources()),1):
        ast.parse(source)
        cells.extend([dict(cell_type='markdown',id=f'pa-title-{i}',metadata={},source=[f'## {i}. {title}\n']),
                      dict(cell_type='code',id=f'pa-code-{i}',metadata={},execution_count=None,outputs=[],source=source.splitlines(True))])
    nb = dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={'proposal_boundary_deep_audit':'v1',
              'language_info':{'name':'python'},'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    DESTINATION.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(f'Created {DESTINATION}: six executable cells; existing notebooks untouched')


if __name__=='__main__':
    main()
