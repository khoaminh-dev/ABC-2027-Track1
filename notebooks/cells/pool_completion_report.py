import platform
PC_TABLES={}
for name in ['join_controls_pooled','join_controls_disjoint_exposures_NOT_causal','alarm_burden_including_ignored',
             'threshold_03_to_05_all_gt','feature_descriptives_NOT_threshold_selection','member_complementarity_counts_by_type']:
    PC_TABLES[name]=pd.read_csv(DEEP_RUN/(name+'.csv'))
    PC_TABLES[name].to_csv(AUDIT_DIR/(name+'_source_copy.csv'),index=False)
print('=== BIÊN GHÉP: EXPOSURE VÀ IGNORE — CHƯA KẾT LUẬN HỌC TẮT ===')
display(PC_TABLES['join_controls_pooled'].round(5))
print('=== TỔNG CẢNH BÁO KỂ CẢ IGNORED ===')
display(PC_TABLES['alarm_burden_including_ignored'].round(5))
transition=PC_TABLES['threshold_03_to_05_all_gt']
if not transition.lost_at_05.isin([True,False]).all():
    raise ValueError('Invalid transition boolean schema')
print('=== CÙNG GT: TP .3 → FN .5 ===')
display(transition.loc[transition.lost_at_05,['stream_id','event_id','fall_type','t_start','t_end','pred_start','pred_end','matched_tiou']].round(5))
print('=== MEMBER COMPLEMENTARITY THEO LOẠI ===')
display(PC_TABLES['member_complementarity_counts_by_type'])
# Show descriptors one family at a time so saved outputs stay readable.
# Context standalone TP/FP is a diagnostic label, NOT selected-system status.
desc=PC_TABLES['feature_descriptives_NOT_threshold_selection']
for feature in ['joint_fraction','onset_disagreement_s','offset_disagreement_s','duration_s',
                'context_variation_per_s','r0_profile_pre_post_change','r1_profile_pre_post_change','r2_profile_pre_post_change']:
    print('=== DESCRIPTIVE:',feature,'| không chọn threshold từ bảng này ===')
    display(desc.loc[desc.feature.eq(feature),['decision','context_standalone_status_03','proposals','valid_values','median','q25','q75']].round(5))

PC_FIGURES=[]
counts=PC_FN.loc[PC_FN.tiou.isin([.3,.5])].groupby(['tiou','pool_geometry_after']).size().unstack(fill_value=0)
if not counts.empty:
    ax=counts.plot.bar(figsize=(10,5),color=['#2563eb','#ea580c','#16a34a'])
    ax.set(title='Selected FN: geometry after adding old E35 (not achievable TP)',xlabel='tIoU threshold',ylabel='GT count')
    ax.tick_params(axis='x',rotation=0)
    fig=ax.get_figure();fig.tight_layout();fig.savefig(AUDIT_DIR/'01_completed_pool_geometry.png',dpi=150)
    plt.show();plt.close(fig);PC_FIGURES.append('01_completed_pool_geometry.png')
cases=[]
for row in PC_FN.loc[PC_FN.tiou.eq(.3)&PC_FN.newly_eligible_by_old].sort_values(['stream_id','t_start']).to_dict('records'):
    cases.append(row)
for row in PC_OLD_GT.loc[PC_OLD_GT.tiou.eq(.3)&PC_OLD_GT.transition.eq('old_matches_selected_misses')].sort_values(['stream_id','t_start']).to_dict('records'):
    if not any(r['event_id']==row['event_id'] and r['stream_id']==row['stream_id'] for r in cases):
        cases.append(row)
cases=cases[:MAX_CASE_FIGURES]
pd.DataFrame(cases).to_csv(AUDIT_DIR/'illustration_selection_NOT_representative.csv',index=False)
for i,g in enumerate(cases,1):
    sid=g['stream_id'];a,b=audit_bounds(max(0,g['t_start']-3),min(VAL_DURATIONS[sid],g['t_end']+3),frames[sid]);t=np.arange(a,b)/50
    fig,axes=plt.subplots(3,1,figsize=(15,9),sharex=True,layout='constrained')
    for family,color in [('old','#2563eb'),('context','#ea580c'),('blend','#7c3aed')]:
        axes[0].plot(t,PROBABILITIES[family][sid][a:b],label=family,color=color)
    axes[0].axhline(.8,color='grey',linestyle='--');axes[0].legend(ncol=3);axes[0].set(ylabel='Frame probability',ylim=(-.03,1.05))
    for r,color in enumerate(['#2563eb','#ea580c','#16a34a']):
        axes[1].plot(t,PC_TRACES[sid]['rms'][a:b,r,1],label=str([29171,29444,30722][r]),color=color)
    axes[1].legend(ncol=3);axes[1].set_ylabel('Difference RMS / train RMS')
    for gt in VAL_GT:
        if gt['stream_id']!=sid:continue
        margin=official_evaluator.IGNORE_MARGIN_S if gt['ignore'] else 0
        x,y=max(a/50,gt['t_start']-margin),min(b/50,gt['t_end']+margin)
        if y>x:
            for ax in axes[:2]:ax.axvspan(x,y,color='grey' if gt['ignore'] else '#ef4444',alpha=.15)
            if not gt['ignore']:axes[2].broken_barh([(x,y-x)],(3.1,.5),facecolors='#dc2626')
    for name,y,color in [('old__E35',2.1,'#2563eb'),('context__D08',1.1,'#ea580c'),(PA_SELECTED,.1,'#16a34a')]:
        for p in PA_PREDICTIONS[name]:
            if p['stream_id']==sid and p['t_end']>a/50 and p['t_start']<b/50:
                x,yend=max(a/50,p['t_start']),min(b/50,p['t_end'])
                axes[2].broken_barh([(x,yend-x)],(y,.5),facecolors=color)
    axes[2].set_yticks([.35,1.35,2.35,3.35],['Selected','Context D08','Old E35','Evaluable GT'])
    axes[2].set(xlim=(a/50,b/50),ylim=(0,3.8),xlabel='Stream time (s)')
    for ax in axes:
        ax.axvline(g['t_start'],color='#7c3aed',linestyle='--');ax.axvline(g['t_end'],color='#7c3aed',linestyle='--')
    fig.suptitle(f"{sid} | {g['event_id']} | old E35 proposal audit, not a new detector")
    name=f'case_{i:02d}_{sid}.png';fig.savefig(AUDIT_DIR/name,dpi=150,bbox_inches='tight');plt.show();plt.close(fig);PC_FIGURES.append(name)
    print('Ca có chủ đích:',g['event_id'],'| CIR trace đã kiểm checksum; RMS không phải SNR; không kết luận nhãn sai.')

def pc_md(df):
    def fmt(v):
        if isinstance(v,float):return f'{v:.5f}' if math.isfinite(v) else 'N/A'
        return str(v).replace('|','/').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(str,df.columns))+' |','| '+' | '.join(['---']*len(df.columns))+' |']+
                     ['| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None)])
report=f'''# Pool completion + evidence review

Run `{RUN_ID}`; fusion nguồn `{FUSION_RUN}`; audit nguồn `{DEEP_RUN}`.
Mốc giữ nguyên `{PA_SELECTED}`, mean event F1 {PA_REPORTS[PA_SELECTED]['ranking_score']['f1_mean']:.8f} DEVELOPMENT.
Không train, không chọn threshold/winner mới, không sửa event. Không xuất submission mới.

## 1. Vì sao bổ sung old?

Pool audit trước chưa chứa old E35 độc lập. Nhãn no_pool_overlap không có nghĩa mọi model không nhận ra.
Pool cũ {len(PC_PREVIOUS)} intervals, pool mới {len(PC_POOL)}, thêm {int((~PC_POOL.existed_before).sum())} interval duy nhất.
Giữ origin nếu trùng interval; không so sánh proposal_id giữa hai run vì ID cục bộ khác nhau.

{pc_md(PC_FN_SUMMARY.loc[PC_FN_SUMMARY.tiou.isin([.3,.5])])}

### GT mà old match riêng nhưng selected không match

{pc_md(PC_OLD_GT.loc[PC_OLD_GT.transition.eq('old_matches_selected_misses'),['stream_id','event_id','fall_type','tiou','old_matched_tiou']])}

Đây không phải lợi ích đạt được nếu cộng old prediction vào selected. Thêm có thể thêm FP, trùng event, đổi greedy matching.
Coverage theo từng GT là hình học, không phải oracle F1. `eligible_proposal_gt_competition.csv` giữ các proposal đủ tIoU với nhiều GT.

## 2. Chất lượng biên / overlap

`all_gt_proposal_edges_AUDIT_ONLY.csv` chứa mọi edge có overlap, tIoU, start/end error và duration ratio.
Delta so selected matched tIoU chỉ có với GT đã match; FN để NaN, không giả vờ có matched score bằng 0.
`proposal_selected_overlap_links_NO_replacement.csv` ghi đầy đủ interval chồng selected. Không tự thay bằng interval có tIoU tốt nhất theo GT.
Các đầu ra này chỉ giúp thiết kế target quality/boundary trên TRAIN OOF; không dùng để viết rule riêng cho các GT validation.

## 3. Biên ghép và ignore — số liệu đã lưu, giờ hiển thị đầy đủ

{pc_md(PC_TABLES['join_controls_pooled'])}

Các rate pooled = tổng FP / tổng gross exposure, không trung bình rate từng stream. Vùng gần join dùng midpoint và ±2s.
Ignored exposure và GT distribution gây nhiễu; không suy diễn rate khác nhau thành bằng chứng học tắt.

{pc_md(PC_TABLES['alarm_burden_including_ignored'])}

Ignored prediction không được gọi đúng/sai. Tổng events/hour khác official FA/h.

## 4. Cùng GT: thay đổi .3 → .5

{pc_md(transition.loc[transition.lost_at_05,['stream_id','event_id','fall_type','t_start','t_end','pred_start','pred_end','matched_tiou']])}

## 5. Thống kê features đầy đủ — không chọn ngưỡng

{pc_md(desc)}

Nhãn context_standalone_status_03 là matching của context D08 riêng, không phải matching sau fusion.
Khác biệt median/IQR chỉ descriptive, mẫu nhỏ, features tương quan, cùng stream phụ thuộc; không khẳng định gain hoặc significance.
Giá trị thiếu không bị điền bằng 0. Đặc trưng newly-added old interval tính từ probability/trace trong interval dự đoán, không dùng GT.
`completed_pool_features_LABEL_FREE.csv` không chứa GT/type/dataset. File AUDIT_ONLY join provenance/status không dùng train.

## 6. Bước triển khai tiếp theo có điều kiện

1. Chốt pool generation dựa trên bằng chứng đầy đủ, không sweep lại val.
2. Sinh OOF chỉ TRAIN, chia nhóm nguồn và kiểm tra lặp nguồn/nhân vật nếu metadata cho phép; không random cửa sổ.
3. Checkpoint/scaler fold không được chọn/fit bằng held-out fold đang tạo OOF. Dùng inner train split hoặc lịch train chốt trước.
4. Bắt đầu verifier nhỏ, kiểm tra riêng proposal validity và localization quality. So ablation filter-only, boundary-only, combined.
5. Nếu cho thay anchor, ghi cả gained/lost GT và FP, không còn tuyên bố bảo toàn TP anchor.
6. Giữ validation chính thức ngoài gradient/feature fitting; điểm vẫn là development reuse, không test độc lập.

Không có training trong notebook này. Ghi nhận cả kết quả không ủng hộ giả thuyết. Không tự nâng mức .83204.
Protocol, source, runtime, hashes và mọi bảng nằm cùng thư mục; completion COMPLETE mới xác nhận hoàn tất.

## Hình (chọn có chủ đích)

'''+ '\n'.join(f'![{name}]({name})' for name in PC_FIGURES)
(AUDIT_DIR/'REPORT.md').write_text(report,encoding='utf-8')
audit_json({'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'torch':str(torch.__version__),
            'implementation_sha256':PC_IMPLEMENTATION_SHA256},AUDIT_DIR/'runtime_versions.json')
for root,manifest in [(FUSION_RUN,SOURCE_MANIFEST),(DEEP_RUN,DEEP_MANIFEST)]:
    for name,digest in manifest['sha256'].items():
        if audit_sha(audit_child(root,name))!=digest:raise IOError('Source changed during analysis')
audit_json({'status':'COMPLETE','selected_unchanged':PA_SELECTED,'mean_event_f1_unchanged':PA_REPORTS[PA_SELECTED]['ranking_score']['f1_mean'],
            'new_detector':False,'optimizer_steps':0,'threshold_search':False,'source_unchanged':True,
            'pool_before':len(PC_PREVIOUS),'pool_after':len(PC_POOL)},AUDIT_DIR/'completion.json')
audit_json({'sha256':{p.relative_to(AUDIT_DIR).as_posix():audit_sha(p) for p in sorted(AUDIT_DIR.rglob('*'))
                      if p.is_file() and p.name!='output_manifest.json'}},AUDIT_DIR/'output_manifest.json')
print('COMPLETE | old-pool completion + evidence review | no training / no new score')
print('REPORT:',AUDIT_DIR/'REPORT.md')
