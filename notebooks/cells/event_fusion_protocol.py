EF_PLAN = ef_plan()
EF_PROTOCOL = {
    "version": "event_fusion_rescue_v1", "implementation_sha256": EF_IMPLEMENTATION_SHA256,
    "created_utc": datetime.now(timezone.utc).isoformat(), "source_study": str(STUDY_DIR),
    "hypothesis": "Independent context event proposals may rescue events suppressed by probability averaging with a high .8 gate.",
    "hypothesis_origin": "Previously inspected development audit, not a blind preregistration.",
    "fixed_models": "4 historical CNN-TCN + 2 context CNN-TCN, no optimizer updates",
    "controls": ["old__E35", "context__D08", "blend__E35"], "fusion_candidates": EF_PLAN,
    "candidate_count_including_controls": 9, "post_result_expansion_allowed": False,
    "primary_metric": "official mean event F1 at .1/.3/.5; official start-median then FA/h tie-breaks",
    "selection_scope": "development only, previously used for model/decoder selection",
    "input_contract": "frame probabilities + fixed policy only; no GT/type/dataset/ignore/source joins in fusion",
    "boundary_policy": "anchor bounds unchanged, accepted context keeps D08 bounds; no boundary refinement in this experiment",
    "score_semantics": "priority ranking in [0,1], not probability; anchors >.5, context <=.49",
    "acceptance_checks": ["official format", "anchor GT matches not lost at .1/.3/.5/.7", "source bundle unchanged"],
    "compute": "CPU sufficient for cached-probability experiment; no network inference required",
    "failure_reporting": "Keep all candidates including negative findings; never replace historical checkpoints",
}
audit_json(EF_PROTOCOL, AUDIT_DIR / "protocol_before_fusion_evaluation.json")
(AUDIT_DIR / "notebook_source.py").write_text(EF_SOURCE_ARCHIVE, encoding="utf-8")
print("Protocol đã lưu trước khi chấm fusion:", AUDIT_DIR / "protocol_before_fusion_evaluation.json")
display(pd.DataFrame(EF_PLAN)[["id", "anchor", "gate", "min_member_fraction"]])
print("Không tune thêm sau khi xem kết quả; score là thứ tự ưu tiên, không phải xác suất hiệu chỉnh.")
