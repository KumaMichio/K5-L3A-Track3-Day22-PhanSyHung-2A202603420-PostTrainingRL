# Phản tư (reflection) Day 22

| Câu hỏi | Trả lời |
|---|---|
| 1 · Với p̂ = 0,95 và G = 8, xác suất một nhóm là zero-std bằng bao nhiêu, và gradient của nhóm đó bằng bao nhiêu khi beta = 0 (không có KL penalty)? So với `frac_reward_zero_std` khi có log từ run GPU. | _(điền)_ |
| 2 · Điểm tăng chủ yếu nhờ đúng format hay nhờ tính đúng hơn? Tính accuracy chỉ trên các completion đạt format C1, tức P(đúng | đạt C1), và trích kết quả nếu có run GPU. | _(điền)_ |
| 3 · Vì sao xếp hạng checkpoint theo pass@1 và theo pass@4 có thể khác nhau? Liên hệ entropy và bảng checkpoint khi có run GPU. | _(điền)_ |
| 4 · CI 95% DAPO − GRPO chứa 0 hay không khi có run? Xấp xỉ sai số chuẩn (standard error) với 200 bài và nêu giả định để ước lượng cỡ mẫu cho 3 điểm phần trăm. | _(điền)_ |
| 5 · Dữ liệu, loss, clip, mask và reward cùng đổi. Có thể kết luận đến đâu và phép đối chứng kế tiếp trên dev là gì? | _(điền)_ |
| 6 · Nếu dùng verifier yếu để chấm reward khi train, metric nào báo động? Vì sao reward train tăng chưa đủ để kết luận? | _(điền)_ |
| 7 · Với tác vụ thực tế nào nên chọn RLVR, SFT hoặc DPO? Nêu tín hiệu có thể thu, theo slide 92 bài giảng Day 22. | _(điền)_ |
| Khai báo AI · Công cụ, phần việc đã dùng, cách kiểm lại hoặc ghi không dùng | Công cụ: Claude Code (model Claude Opus 5.5, Anthropic) trong VS Code. Đã dùng để: (1) đọc README/GUIDE/RUBRIC/RULES và tóm tắt các việc cần làm; (2) chẩn đoán lỗi môi trường `WinError 4551` (Smart App Control chặn Python do `uv` tải về) và tạo lại `.venv` bằng Python 3.12 chính thức; (3) viết code các hàm TODO trong `rlvr/data.py`, `rlvr/verifiers.py`, `rlvr/rewards.py`, `rlvr/objectives.py`, `rlvr/profiles.py`, `rlvr/dynamic_sampling.py`, `rlvr/metrics.py`, `rlvr/hacking.py`; (4) đề xuất các negative case và exploit mới (dấu trừ Unicode U+2212) trong `student_tests/test_reward_regression.py`; (5) soạn các mục có số liệu CPU trong `submission/REPORT.md` (mục 1, 2, 5). Cách kiểm lại: chạy `python run.py check CP0`–`CP5` (đều ĐẠT), `python evaluate.py`, đối chiếu verifier C1 với cả 60 dòng `data/hack_bank.jsonl` (0 sai lệch), thử thêm các ca biên (đầu vào sai kiểu, bool, ngoài miền) cho từng hàm, và tự đọc lại từng hàm để giải thích được logic. Số liệu trong báo cáo đều lấy từ tệp do lệnh sinh ra, không do AI tự đặt. |
