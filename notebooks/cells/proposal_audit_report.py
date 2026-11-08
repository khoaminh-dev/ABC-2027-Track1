import platform
PA_FIGURES = []
counts = PA_FN.loc[PA_FN.tiou.isin([.3, .5])].groupby(['reason', 'tiou']).size().unstack(fill_value=0)
if len(counts):
    ax = counts.plot.barh(figsize=(14, 6), color=['#2563eb', '#ea580c'])
    ax.set_title('FN geometry / gate audit — opportunities, NOT oracle true positives')
    ax.set_xlabel('Number of GT events'); ax.set_ylabel('')
    fig = ax.get_figure(); fig.tight_layout()
    fig.savefig(AUDIT_DIR / '01_fn_opportunities.png', dpi=160, bbox_inches='tight'); plt.show(); plt.close(fig)
    PA_FIGURES.append('01_fn_opportunities.png')
fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout='constrained')
for label, color in [('TP', '#16a34a'), ('FP', '#dc2626'), ('IGNORED', '#64748b')]:
    rows = PA_FEATURE_AUDIT.loc[PA_FEATURE_AUDIT['selected_status_0.3'].eq(label)]
    axes[0].scatter(rows.duration_s, rows.joint_fraction, color=color, label=f'{label} n={len(rows)}', alpha=.75)
axes[0].set(xlabel='Predicted duration (s)', ylabel='Joint member activation fraction', title='Emitted events: no proposed decision boundary')
axes[0].legend()
rows = PA_SELECTED_GT.loc[PA_SELECTED_GT.tiou.eq(.3) & PA_SELECTED_GT.tp.eq(1)]
axes[1].scatter(rows.duration_s, rows.duration_ratio, color='#7c3aed', alpha=.75)
axes[1].axhline(1, color='#64748b', linestyle='--')
axes[1].set(xlabel='GT duration (s)', ylabel='Predicted duration / GT duration', title='Matched events only @ tIoU .3; ratio 1 = equal length')
fig.savefig(AUDIT_DIR / '02_support_and_boundaries.png', dpi=160); plt.show(); plt.close(fig)
PA_FIGURES.append('02_support_and_boundaries.png')

# Cases are deterministic and disclosed, NOT representative. All tables retain every event.
cases, seen = [], set()
def pa_case(sid, start, end, why, identifier):
    key = pa_key(sid, start, end)
    if key not in seen and len(cases) < MAX_CASE_FIGURES:
        seen.add(key); cases.append(dict(stream_id=sid, t_start=start, t_end=end, selection=why, identifier=identifier))
fn03 = PA_FN.loc[PA_FN.tiou.eq(.3)].sort_values(['reason', 'stream_id', 't_start'])
for reason, group in fn03.groupby('reason', sort=True):
    r = group.iloc[0]
    pa_case(r.stream_id, r.t_start, r.t_end, reason, r.event_id)
for r in PA_THRESHOLD_TRANSITIONS.loc[PA_THRESHOLD_TRANSITIONS.lost_at_05].sort_values(['stream_id', 't_start']).head(2).itertuples():
    pa_case(r.stream_id, r.t_start, r.t_end, 'TP_at_03_FN_at_05', r.event_id)
for r in PA_SELECTED_PRED.loc[PA_SELECTED_PRED.tiou.eq(.3) & PA_SELECTED_PRED.status.eq('FP')].sort_values(['stream_id', 't_start']).head(2).itertuples():
    pa_case(r.stream_id, r.t_start, r.t_end, 'selected_FP_'+r.reason, 'prediction')
pd.DataFrame(cases).to_csv(AUDIT_DIR / 'figure_selection_NOT_representative.csv', index=False)
for i, case in enumerate(cases, 1):
    sid = case['stream_id']; left = max(0, case['t_start']-3); right = min(VAL_DURATIONS[sid], case['t_end']+3)
    a, b = audit_bounds(left, right, frames[sid]); t = np.arange(a, b)/50
    fig, axes = plt.subplots(5, 1, figsize=(16, 13), sharex=True, layout='constrained')
    for family, color in [('old', '#2563eb'), ('context', '#ea580c'), ('blend', '#7c3aed')]:
        axes[0].plot(t, PROBABILITIES[family][sid][a:b], label=family, color=color)
    axes[0].axhline(.8, color='#64748b', linestyle='--'); axes[0].axhline(.35, color='#64748b', linestyle=':')
    axes[0].set(ylabel='Frame p', ylim=(-.03, 1.05)); axes[0].legend(ncol=3, loc='upper left')
    for idx, member in enumerate(context_ids):
        axes[1].plot(t, MEMBERS[member][sid][a:b], label=f'context member {idx}')
    axes[1].set(ylabel='Member p', ylim=(-.03, 1.05)); axes[1].legend(ncol=2, loc='upper left')
    for radar, color in enumerate(['#2563eb', '#ea580c', '#16a34a']):
        axes[2].plot(t, PA_TRACES[sid]['rms'][a:b, radar, 1], color=color, label=str([29171,29444,30722][radar]))
    axes[2].set_ylabel('Difference RMS / train RMS'); axes[2].legend(ncol=3, loc='upper left')
    heat = np.log1p(PA_TRACES[sid]['rms'][a:b, :, 1].astype(np.float64)**2).T
    heat_image=axes[3].imshow(heat, aspect='auto', origin='lower', extent=[a/50, b/50, -.5, 2.5], cmap='YlOrRd', vmin=0,
                             vmax=max(float(heat.max()),1e-6))
    fig.colorbar(heat_image,ax=axes[3],pad=.01,label='log(1 + normalized difference energy)')
    axes[3].set_yticks([0,1,2], ['29171','29444','30722']); axes[3].set_ylabel('log(1+diff energy)')
    for g in VAL_GT:
        if g['stream_id'] != sid:
            continue
        margin = official_evaluator.IGNORE_MARGIN_S if g['ignore'] else 0
        ga, gb = max(left, g['t_start']-margin), min(right, g['t_end']+margin)
        if gb > ga:
            for ax in axes[:3]:
                ax.axvspan(ga, gb, color='#64748b' if g['ignore'] else '#ef4444', alpha=.15)
            if not g['ignore']:
                axes[4].broken_barh([(ga, gb-ga)], (2.1,.5), facecolors='#dc2626')
    for name, y, color in [(PA_ANCHOR,1.1,'#2563eb'),(PA_SELECTED,.1,'#16a34a')]:
        for p in PA_PREDICTIONS[name]:
            if p['stream_id']==sid and p['t_end']>left and p['t_start']<right:
                axes[4].broken_barh([(max(left,p['t_start']),min(right,p['t_end'])-max(left,p['t_start']))],(y,.5),facecolors=color)
    for join in joins:
        if join['stream_id']==sid and left <= join['join_start'] <= right:
            for ax in axes:
                ax.axvline(join['join_start'], color='#111827', linestyle=':', alpha=.7)
    axes[4].set_yticks([.35,1.35,2.35], ['Selected','Anchor','Evaluable GT'])
    axes[4].set(xlim=(left,right), ylim=(0,2.8), xlabel='Stream time (seconds)')
    for ax in axes:
        ax.axvline(case['t_start'],color='#7c3aed',linestyle='--',linewidth=1.2)
        ax.axvline(case['t_end'],color='#7c3aed',linestyle='--',linewidth=1.2)
    fig.suptitle(f"{sid} | {case['identifier']} | {case['selection']}\nCached probabilities + published-CIR signal; red GT, grey ignore, dotted join; purple dashed = inspected interval", fontsize=12)
    filename = f'case_{i:02d}_{sid}.png'
    fig.savefig(AUDIT_DIR/filename, dpi=140, bbox_inches='tight'); plt.show(); plt.close(fig)
    PA_FIGURES.append(filename)
    print(f"{case['identifier']}: {case['selection']}. Pre/post không mặc định là nền sạch; RMS không phải SNR; hình không chứng minh nguyên nhân vật lý.")

def pa_md(table):
    def fmt(v):
        if isinstance(v, float):
            return f'{v:.5f}' if math.isfinite(v) else 'N/A'
        return str(v).replace('|','/').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(str,table.columns))+' |', '| '+' | '.join(['---']*len(table.columns))+' |']+
                     ['| '+' | '.join(fmt(v) for v in row)+' |' for row in table.itertuples(index=False, name=None)])
metrics = pd.DataFrame([metric_row(name, PA_REPORTS[name]) for name in [PA_ANCHOR,'context__D08',PA_SELECTED]])
fn03_counts = PA_FN.loc[PA_FN.tiou.eq(.3)].groupby('reason').size().rename('events').reset_index()
bad05 = int(PA_THRESHOLD_TRANSITIONS.lost_at_05.sum())
report = f'''# Deep proposal / boundary audit — báo cáo

Run `{RUN_ID}`; nguồn `{FUSION_RUN}`; selected `{PA_SELECTED}`.
Không train, không fit scaler, không quét ngưỡng, không chọn lại winner. Tất cả điểm là development đã dùng nhiều lần.

## 1. Đối chiếu

{pa_md(metrics[['source','mean_event_f1','f1@0.5','tp@0.3','fp@0.3','fn@0.3']])}

Manifest nguồn, CIR hash (theo cấu hình), metadata/evaluator, chín report và selected replay đã kiểm tra.
Không inference lại network. Không đọc recordings nguồn; chỉ published CIR.

## 2. FN tại .3: cơ hội nằm ở đâu?

{pa_md(fn03_counts)}

Các nhãn là phân nhóm hình học có thứ tự ưu tiên, không phải kết luận nhân quả.
`eligible` nghĩa có interval đủ tIoU cho GT riêng đó. Không cộng số này thành TP đạt được: matching là một-một, có cạnh tranh.
Pool gồm selected, context mean D08 và hai member D08 chốt sẵn; không có sweep.
`no_pool_overlap` chỉ nói không có proposal trong pool này, không chứng minh thiếu tín hiệu hay model khác không làm được.

## 3. Localization

Có **{bad05}** GT là TP @.3 nhưng FN @.5. Đây là đếm cùng GT qua hai ngưỡng, không dùng chênh TP tổng làm số ca chuyển trạng thái.

{pa_md(PA_BOUNDARY.loc[PA_BOUNDARY.tiou.isin([.3,.5])])}

Sai số biên theo giây và chuẩn hóa theo độ dài GT. Bảng TP-only bị chọn mẫu; xem cả FN/low-IoU trong CSV.
Không báo F1 theo độ dài GT vì FP không có độ dài GT để gán hợp lệ. Các nhóm duration/dataset/type chỉ báo recall và số mẫu.

## 4. Member complementarity

{pa_md(PA_MEMBER_COUNTS)}

Matching hai member riêng trên cùng GT; không phải điểm ensemble/oracle.
Đồng ý giữa hai mạng cùng họ không đồng nghĩa hai nguồn bằng chứng độc lập.
`joint_fraction`, onset/offset disagreement và peak lag mô tả khác nhau; argmax peak có thể không ổn định khi probability bão hòa.

## 5. Biên ghép và ignore

{pa_md(PA_JOIN)}

### Đối chứng theo vùng có/không có GT gần biên ghép

{pa_md(PA_JOIN_POOLED)}

Các vùng exposure của bảng này không chồng nhau: ưu tiên vùng join gần GT, phần join còn lại, rồi vùng xa join.
Phân nhóm dùng GT chỉ để audit, không thể làm feature triển khai. Có lưu ignored exposure để thấy yếu tố gây nhiễu.
Không lấy trung bình các rate stream: pooled rate tính tổng FP / tổng exposure.

Near-join = midpoint event nằm trong vùng chuyển tiếp giữa end đoạn trước/start đoạn sau, mở rộng ±2s; vùng chồng được hợp nhất.
FP/hour ở đây dùng **gross exposure** của vùng, không loại ignore; khác mật độ FP trên nền sạch.
GT và FP được gán bằng midpoint cùng quy tắc. Không suy diễn tương quan thành học tắt; phân bố GT, ignore, dataset và vị trí đều có thể gây nhiễu.
`composition_joins_AUDIT_ONLY.csv` có kind hai phía để kiểm tra đối chứng; metadata không vào features hay detector.

{pa_md(PA_ALARMS)}

Ignored predictions không được gọi đúng/sai; tổng events/hour là gánh nặng cảnh báo, không phải FA/h BTC.

## 6. Đặc trưng mới và giới hạn

`proposal_features_LABEL_FREE.csv`: chỉ proposal ID + đặc trưng tính từ interval dự đoán, probability member và CIR.
`proposal_features_with_outcomes_AUDIT_ONLY.csv`: join nhãn/kết quả sau extraction, không dùng làm tập train.
`feature_dictionary.json`: tên/định nghĩa/cảnh báo. Không fit trên validation, không chọn threshold, không tính một AUC rồi gọi là khả năng tổng quát.
Các đặc trưng năng lượng/profile phần nào trùng nhánh context; chỉ thêm cột không chứng minh có thông tin bổ sung.
Centroid là trọng tâm năng lượng theo bin, không phải vị trí cơ thể; biến thiên centroid không phải vận tốc vật lý.
Pre/post 2s có thể có event khác hoặc ignored, không giả định nền sạch. Coverage được lưu khi crop chạm cạnh stream.
Đặc trưng mô tả tính trong proposal, không dùng biên GT. Hình có GT chỉ để audit.

## 7. Quyết định tiếp theo — chưa tự động triển khai

- Nếu nhiều FN có eligible context bị gate loại: ưu tiên bộ lọc proposal học từ OOF TRAIN; không fit trên bảng audit validation này.
- Nếu nhiều FN chỉ overlap thấp, hoặc nhiều TP .3 mất ở .5: ưu tiên quality/boundary head; tách ablation lọc và biên.
- Nếu pool không có ứng viên: kiểm tra representation/time-range và state progression, không kỳ vọng chỉnh gate tự cứu.
- Nếu activation tập trung biên ghép: đối chứng với joins không có GT, kiểm soát exposure/ignore/dataset trước kết luận học tắt.
- OOF phải chia nhóm nguồn phù hợp, kiểm tra trùng nguồn trong train; scaler/early stopping cũng không dùng held-out fold hay val chính thức.
- Không sửa nhãn val hoặc đưa fall type/dataset/source joins vào input. Giữ nguyên hệ {PA_SELECTED} làm mốc.

## 8. Files và tái lập

Toàn bộ GT, prediction, gate decisions, FN geometry, transitions .3→.5, relative boundaries, recall theo type/dataset/stream/duration/join,
alarm burden, member complementarity, features và trace CIR được lưu trong thư mục này.
`notebook_source.py`, `protocol.json`, `runtime_versions.json`, `output_manifest.json` cho provenance.
Chỉ `completion.json` COMPLETE mới xác nhận kết thúc. Không xuất detector mới, không gửi submission, không sửa nguồn.
Các hình chọn có chủ đích; không đại diện tỷ lệ lỗi. 67 GT validation nhỏ và được tái sử dụng; không có test độc lập, không khẳng định ý nghĩa thống kê.

## Hình

''' + '\n'.join(f'![{name}]({name})' for name in PA_FIGURES)
(AUDIT_DIR/'REPORT.md').write_text(report, encoding='utf-8')
audit_json({'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'torch':str(torch.__version__),
            'h5py':h5py.__version__,'implementation_sha256':PA_IMPLEMENTATION_SHA256}, AUDIT_DIR/'runtime_versions.json')
for name,digest in SOURCE_MANIFEST['sha256'].items():
    if audit_sha(audit_child(FUSION_RUN,name))!=digest:
        raise IOError('Source fusion artifacts changed during audit')
if audit_sha(DATA_ROOT/'streams_composition.csv')!=COMPOSITION_SHA:
    raise IOError('Composition changed during audit')
audit_json({'status':'COMPLETE','selected':PA_SELECTED,'source_unchanged':True,'optimizer_steps':0,
            'new_threshold_search':False,'new_detector_exported':False,'gt_evaluable':len(t03),
            'proposal_count':len(PA_PROPOSALS)},AUDIT_DIR/'completion.json')
audit_json({'sha256':{p.relative_to(AUDIT_DIR).as_posix():audit_sha(p) for p in sorted(AUDIT_DIR.rglob('*'))
                      if p.is_file() and p.name!='output_manifest.json'}},AUDIT_DIR/'output_manifest.json')
print('COMPLETE | audit only | no training / no search / no source changes')
print('Báo cáo:',AUDIT_DIR/'REPORT.md')
print('Đọc fn_reason_counts.csv, threshold_03_to_05_all_gt.csv và proposal_features_with_outcomes_AUDIT_ONLY.csv trước khi quyết định train.')
