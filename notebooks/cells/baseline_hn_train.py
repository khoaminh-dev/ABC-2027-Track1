if not HN_POOL:
    HN_CANDIDATE_DIR = None
    print("Không có hard-negative hợp lệ: bỏ qua D1, không train một bản trùng control.")
else:
    print("D1: khởi tạo ngẫu nhiên cùng seed với R0, không fine-tune teacher.")
    HN_CANDIDATE_DIR = hn_run("D1_hard_negative", HN_POOL)
