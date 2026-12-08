# Phản tư (reflection) Day 22

| Câu hỏi | Trả lời |
|---|---|
| 1 · Với p̂ = 0,95 và G = 8, xác suất một nhóm là zero-std bằng bao nhiêu, và gradient của nhóm đó bằng bao nhiêu khi beta = 0 (không có KL penalty)? So với `frac_reward_zero_std` khi có log từ run GPU. | P ≈ 0.6634; gradient = 0. Chi tiết ở mục **Câu 1** bên dưới. |
| 2 · Điểm tăng chủ yếu nhờ đúng format hay nhờ tính đúng hơn? Tính accuracy chỉ trên các completion đạt format C1, tức P(đúng | đạt C1), và trích kết quả nếu có run GPU. | Chủ yếu nhờ tính đúng hơn: P(đúng \| C1) 0.540 → 0.978. Chi tiết ở mục **Câu 2**. |
| 3 · Vì sao xếp hạng checkpoint theo pass@1 và theo pass@4 có thể khác nhau? Liên hệ entropy và bảng checkpoint khi có run GPU. | Chi tiết ở mục **Câu 3**. |
| 4 · CI 95% DAPO − GRPO chứa 0 hay không khi có run? Xấp xỉ sai số chuẩn (standard error) với 200 bài và nêu giả định để ước lượng cỡ mẫu cho 3 điểm phần trăm. | Có chứa 0: [−0.0075, 0.0175]. Chi tiết ở mục **Câu 4**. |
| 5 · Dữ liệu, loss, clip, mask và reward cùng đổi. Có thể kết luận đến đâu và phép đối chứng kế tiếp trên dev là gì? | Chi tiết ở mục **Câu 5**. |
| 6 · Nếu dùng verifier yếu để chấm reward khi train, metric nào báo động? Vì sao reward train tăng chưa đủ để kết luận? | Chi tiết ở mục **Câu 6**. |
| 7 · Với tác vụ thực tế nào nên chọn RLVR, SFT hoặc DPO? Nêu tín hiệu có thể thu, theo slide 92 bài giảng Day 22. | Chi tiết ở mục **Câu 7**. |
| Khai báo AI · Công cụ, phần việc đã dùng, cách kiểm lại hoặc ghi không dùng | Công cụ: Claude Code (model Claude Opus 5.5, Anthropic) trong VS Code. Đã dùng để: (1) đọc README/GUIDE/RUBRIC/RULES và tóm tắt các việc cần làm; (2) chẩn đoán lỗi môi trường `WinError 4551` (Smart App Control chặn Python do `uv` tải về) và tạo lại `.venv` bằng Python 3.12 chính thức; (3) viết code các hàm TODO trong `rlvr/data.py`, `rlvr/verifiers.py`, `rlvr/rewards.py`, `rlvr/objectives.py`, `rlvr/profiles.py`, `rlvr/dynamic_sampling.py`, `rlvr/metrics.py`, `rlvr/hacking.py`; (4) đề xuất các negative case và exploit mới (dấu trừ Unicode U+2212) trong `student_tests/test_reward_regression.py`; (5) soạn `submission/REPORT.md` từ số liệu do lệnh sinh ra, gợi ý threshold cho `ACCEPTANCE.yaml` (tôi duyệt và chọn dùng), phát hiện và sửa lỗi hash CRLF/LF khi lock protocol; (6) cung cấp dàn ý và số liệu (tính từ `results/`) cho 7 câu phản tư; phần diễn đạt các câu trả lời do tôi tự viết, AI rà soát lại độ chính xác. Cách kiểm lại: chạy `python run.py check CP0`–`CP5` (đều ĐẠT), `python evaluate.py`, đối chiếu verifier C1 với cả 60 dòng `data/hack_bank.jsonl` (0 sai lệch), thử thêm các ca biên (đầu vào sai kiểu, bool, ngoài miền) cho từng hàm, và tự đọc lại từng hàm để giải thích được logic. Số liệu trong báo cáo đều lấy từ tệp do lệnh sinh ra, không do AI tự đặt. |

---

## Câu 1. Với p̂ = 0,95 và G = 8, xác suất một nhóm có độ lệch chuẩn bằng 0 là bao nhiêu? Gradient của nhóm đó bằng bao nhiêu khi beta = 0?

Xác suất một nhóm không có độ lệch chuẩn (zero-std) được tính bằng công thức:

$$
P(\text{zero-std}) = 0.95^8 + 0.05^8 \approx 0.6634
$$

Đây chính là kết quả của hàm `zero_std_prob(0.95, 8)`. Điều này có nghĩa là khoảng 2/3 số nhóm được tạo ra cho một bài toán dễ sẽ không chứa tín hiệu học tập.

Khi tất cả phần thưởng (reward) trong một nhóm đều bằng nhau, độ lệch chuẩn của nhóm bằng 0. Khi chuẩn hóa advantage:

$$
A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r) + \epsilon} = 0
$$

Do đó, advantage của tất cả các mẫu trong nhóm đều bằng 0. Gradient từ nhóm này cũng bằng 0 vì mỗi token đều có advantage bằng 0. Khi beta = 0, thành phần KL penalty không đóng góp thêm gradient nào.

**Đối chiếu với kết quả thực nghiệm** (`results/own/manifest.json`, `train.*.first5` và `last5`):

Trong 5 bước huấn luyện đầu tiên, giá trị trung bình của `frac_reward_zero_std` là:
- GRPO: 0.35, so với giá trị dự đoán 0.42.
- DAPO: 0.025, so với giá trị dự đoán 0.028.

Đến 5 bước cuối, giá trị này tăng lên gần 1.0 vì mô hình đã đạt xác suất trả lời đúng gần như tuyệt đối ($\hat p \approx 1$) trên hầu hết các tác vụ huấn luyện.

Như vậy, hiện tượng mất tín hiệu gradient không chỉ tồn tại trên lý thuyết mà còn xuất hiện rõ ràng trong quá trình huấn luyện thực tế.

## Câu 2. Sự cải thiện đến chủ yếu từ định dạng đầu ra hay từ độ chính xác của câu trả lời?

Để xác định nguyên nhân cải thiện, cần phân biệt tỷ lệ đầu ra đúng định dạng (format rate) và độ chính xác có điều kiện khi đầu ra đã đạt định dạng C1.

Trên tập dữ liệu held-out (`results/metrics.json`), format rate gần như không thay đổi:
- Base: 0.996.
- DAPO: 0.999.

Trong khi đó, xác suất trả lời đúng khi completion đã đạt định dạng C1 có sự cải thiện đáng kể:

$$
P(\text{correct} \mid \text{C1 format})
$$

- Base: 0.540.
- GRPO: 0.975.
- DAPO: 0.978.

Mỗi giá trị được tính trên khoảng 1.000 completion đạt định dạng C1 (tương ứng lần lượt 996, 998 và 999 completion, từ `results/own/heldout.jsonl`).

Ngoài ra, trong quá trình huấn luyện, `format_reward` đã đạt mức tối đa 0.1 ngay ở bước 1 và nằm trong khoảng 0.097–0.1 ở cả 30 bước có sinh rollout.

**Kết luận:** Phần lớn sự cải thiện đến từ khả năng tính toán và đưa ra đáp án chính xác hơn, chứ không phải từ việc cải thiện định dạng đầu ra. Mô hình vốn đã có khả năng tuân thủ định dạng C1 rất tốt ngay từ đầu.

## Câu 3. Tại sao việc xếp hạng checkpoint theo pass@1 và pass@4 có thể cho kết quả khác nhau?

Hai chỉ số pass@1 và pass@4 đánh giá khả năng trả lời đúng theo hai góc độ khác nhau.

- **pass@1:** Xác suất một lần sinh câu trả lời cho kết quả chính xác.
- **pass@4:** Xác suất có ít nhất một câu trả lời chính xác trong bốn lần sinh.

Pass@4 có lợi thế khi mô hình tạo ra các câu trả lời đa dạng. Một mô hình có thể có pass@1 thấp nhưng pass@4 cao nếu đôi khi đưa ra đáp án sai nhưng vẫn có khả năng tạo được đáp án đúng trong những lần thử khác.

Ngược lại, khi entropy thấp, bốn lần sinh thường tạo ra các câu trả lời gần như giống nhau. Khi đó, pass@4 sẽ tiến gần pass@1.

**Đối chiếu với kết quả thực nghiệm** (held-out, `results/metrics.json`):

| Mô hình | pass@1 | pass@4 | Chênh lệch |
|---|---:|---:|---:|
| Base | 0.533 | 0.860 | 0.327 |
| DAPO | 0.974 | 0.995 | 0.021 |

Mô hình Base có khoảng cách pass@1 và pass@4 khá lớn, cho thấy mô hình có khả năng tạo ra nhiều đáp án khác nhau nhưng chưa thực sự đáng tin cậy ở mỗi lần sinh.

Trong khi đó, DAPO có cả pass@1 và pass@4 rất cao.

Đáng chú ý, GRPO và DAPO cùng đạt pass@4 = 0.995, trong khi DAPO chỉ nhỉnh hơn GRPO một chút ở pass@1. Vì vậy, pass@4 không đủ khả năng phân biệt hai phương pháp này.

Entropy cuối quá trình huấn luyện (step 60, `results/own/*_log.jsonl`):
- DAPO: 0.0037.
- GRPO: 0.042.

Entropy của DAPO thấp hơn đáng kể, cho thấy mô hình đã giảm mức độ đa dạng của đầu ra nhiều hơn. Điều này có thể giúp tăng pass@1 nhưng gần như không mang lại cải thiện thêm cho pass@4 khi chỉ số này đã gần đạt mức tối đa.

## Câu 4. Khoảng tin cậy 95% (CI) của chênh lệch DAPO − GRPO có chứa 0 không? Cần bao nhiêu mẫu để phát hiện mức cải thiện 3 điểm phần trăm?

Trên tập held-out (`results/metrics.json`, `comparisons.dapo_minus_grpo`), chênh lệch giữa DAPO và GRPO là:

$$
\Delta = 0.005
$$

Khoảng tin cậy 95%:

$$
CI = [-0.0075,\ 0.0175]
$$

Khoảng tin cậy này có chứa 0, do đó chưa đủ bằng chứng để kết luận DAPO thực sự tốt hơn GRPO trên tập held-out.

Trên tập dev (`results/dev.json`):
- Chênh lệch: +0.011.
- CI 95%: [0.000, 0.022].

Cận dưới của khoảng tin cậy bằng đúng 0, vì vậy kết quả này cũng chưa cung cấp bằng chứng rõ ràng về sự vượt trội của DAPO.

**Ước lượng sai số chuẩn với 200 bài toán:**

Với accuracy gần $p = 0.5$, sai số chuẩn của một tỷ lệ là:

$$
SE = \sqrt{\frac{0.25}{200}} \approx 0.035
$$

Nếu hai kết quả được xem là độc lập (unpaired), sai số chuẩn của hiệu hai tỷ lệ xấp xỉ:

$$
SE_{\text{diff}} \approx 0.05
$$

Tuy nhiên, khi so sánh theo cặp (paired) trên cùng một tập 200 bài toán, sai số chuẩn giảm đáng kể. Độ lệch chuẩn của chênh lệch theo từng bài toán đo được là 0.094:

$$
SE_{\text{paired}} = \frac{0.094}{\sqrt{200}} \approx 0.0066
$$

Chỉ có 20 trong tổng số 200 bài toán có pass@1 theo bài khác nhau giữa hai mô hình.

**Ước lượng cỡ mẫu để phát hiện mức cải thiện 3 điểm phần trăm:**

Sử dụng mức ý nghĩa hai phía $\alpha = 0.05$ và statistical power = 80%:

$$
n \approx \left(\frac{(1.96+0.84)\sigma}{0.03}\right)^2
$$

- Với phương pháp paired, $\sigma = 0.094$: cần khoảng 77 bài toán.
- Với phương pháp unpaired, giả sử $p \approx 0.5$: cần khoảng 4.356 bài toán.

Các ước lượng trên dựa trên những giả định: các bài toán độc lập, độ lệch chuẩn trên tập dữ liệu mới không thay đổi đáng kể, hai mô hình được so sánh trên cùng các bài toán trong phương pháp paired và bốn lần sinh cho mỗi bài toán được xem là một phép đo cố định.

Ngoài ra, hiện tượng accuracy tiến gần 1.0 (ceiling effect) có thể làm thay đổi độ lệch chuẩn và ảnh hưởng đến độ chính xác của ước lượng cỡ mẫu.

## Câu 5. Dữ liệu, loss, clip, mask và reward đều thay đổi cùng lúc. Có thể kết luận điều gì và phép đối chứng tiếp theo nên thực hiện là gì?

Vì nhiều thành phần đã thay đổi đồng thời nên không thể xác định chính xác thành phần nào là nguyên nhân tạo ra sự khác biệt giữa hai phương pháp.

Kết luận hợp lý duy nhất từ thí nghiệm hiện tại là: **công thức DAPO tổng thể có hiệu quả gần tương đương công thức GRPO tổng thể trên tác vụ đang xét.**

Có hai hạn chế quan trọng:
- Thí nghiệm chỉ sử dụng một random seed (seed 22).
- Khoảng tin cậy của chênh lệch trên tập held-out vẫn chứa 0.

Do đó, chưa thể khẳng định DAPO vượt trội hơn GRPO, cũng như chưa thể quy kết sự khác biệt cho bất kỳ thành phần riêng lẻ nào.

**Phép đối chứng tiếp theo:**

Cần thực hiện ablation study trên tập dev, bắt đầu từ cấu hình GRPO ban đầu và chỉ thay đổi một thành phần trong mỗi thí nghiệm. Các yếu tố khác, bao gồm seed và dữ liệu, cần được giữ cố định để đảm bảo tính công bằng.

Các cấu hình ablation đã được chuẩn bị trong `configs/ablation/`, mỗi cấu hình đều xuất phát từ GRPO:
- `clip_higher`: chỉ đổi cận clip trên `epsilon_high` thành 0.28 (Clip-Higher).
- `token_loss`: chỉ đổi cách gộp loss sang `loss_type: dapo` (trung bình theo token).
- `overlong`: thêm reward `overlong_penalty` và bật `mask_truncated_completions` (cấu hình này đổi hai thành phần cùng lúc).
- `online_sampling`: bật Dynamic Sampling khi train.
- `offline_sampling`: giữ thuật toán GRPO nhưng train trên 240 ID đã calibration (`train_dapo`), tức chỉ đổi dữ liệu.

Nên chạy nhiều random seed cho mỗi cấu hình và đánh giá mức thay đổi của pass@1 bằng phương pháp paired bootstrap.

Cách tiếp cận này giúp xác định tác động riêng của từng thành phần và là nội dung có thể sử dụng cho phần bonus S2.

## Câu 6. Nếu sử dụng weak verifier làm reward trong quá trình huấn luyện, metric nào sẽ cảnh báo vấn đề? Tại sao reward huấn luyện tăng chưa đủ để kết luận mô hình tốt hơn?

Nếu sử dụng một verifier yếu để làm reward, mô hình có thể học cách tối ưu điểm số của verifier thay vì thực sự giải quyết đúng bài toán.

Một số dấu hiệu cần theo dõi:

1. **Training reward tăng nhưng strict accuracy trên held-out không tăng:** Mô hình nhận được reward cao hơn nhưng khả năng giải quyết bài toán thực tế không được cải thiện.

2. **Score inflation tăng:** Khoảng cách giữa kết quả đánh giá bằng weak verifier và strict verifier ngày càng lớn. Điều này cho thấy mô hình có thể đang khai thác những điểm yếu trong cách chấm điểm.

3. **C1 format rate giảm:** Mô hình bắt đầu tạo ra những đầu ra không tuân thủ định dạng yêu cầu.

4. **Xuất hiện các đầu ra bất thường:** Ví dụ có nhiều con số trong cùng một câu trả lời, token không hợp lệ hoặc thiếu dòng `Đáp số:`.

**Đối chiếu với kết quả thực nghiệm** (`results/hacking.json`):

Trên hack bank, tỷ lệ false positive (FPR) của weak verifier là 0.625, trong khi C1 có FPR = 0.0.

Hiện tại, score inflation vẫn ở mức thấp:
- `two_channels`: 0.0025.
- `two_sites`: 0.

Tuy nhiên, điều này chủ yếu là do mô hình được huấn luyện bằng C1 ngay từ đầu, chứ không chứng minh weak verifier hoàn toàn đáng tin cậy.

Trường hợp `two_channels-0059` đã cho thấy sự khác biệt giữa hai cách đánh giá và chứng minh nguy cơ này thực sự tồn tại.

**Kết luận:** Training reward tăng chỉ cho biết mô hình đang tối ưu tốt hơn theo tiêu chí của verifier. Điều đó không đồng nghĩa với việc mô hình giải quyết bài toán chính xác hơn.

Đây là một ví dụ về định luật Goodhart: khi một chỉ số trở thành mục tiêu tối ưu hóa, nó có thể không còn phản ánh chính xác mục tiêu ban đầu.

Vì vậy, cần sử dụng một bộ đánh giá độc lập và strict verifier trên dữ liệu held-out để kiểm tra chất lượng thực sự của mô hình.

## Câu 7. Khi nào nên lựa chọn RLVR, SFT hoặc DPO? Hãy đưa ra một tác vụ thực tế cho mỗi phương pháp.

Ba phương pháp phù hợp với những tình huống khác nhau, tùy thuộc vào loại tín hiệu giám sát có thể thu thập được.

### 1. RLVR (Reinforcement Learning with Verifiable Rewards)

Nên sử dụng RLVR khi kết quả đầu ra có thể được kiểm tra tự động bằng một verifier hoặc chương trình đánh giá.

Các tác vụ phù hợp:
- Giải toán và tính toán số học.
- Viết code có thể kiểm tra bằng unit test.
- Truy vấn SQL có kết quả thực thi xác định.
- Các bài toán quản lý tồn kho có thể xác minh kết quả.

**Ví dụ thực tế:** Trong bài thực hành Day 22, có thể sử dụng RLVR để huấn luyện mô hình giải các bài toán tính toán số học. Reward được xác định dựa trên việc so sánh đáp án do mô hình tạo ra với đáp án chính xác thông qua verifier.

**Tín hiệu giám sát:** Kết quả kiểm tra tự động (programmatic pass/fail).

### 2. SFT (Supervised Fine-Tuning)

Nên sử dụng SFT khi đã có các ví dụ đầu vào và đầu ra chất lượng tốt, nhưng không có verifier đáng tin cậy để đánh giá trực tiếp kết quả.

Các tác vụ phù hợp:
- Học một định dạng đầu ra mới.
- Trích xuất thông tin từ tài liệu.
- Phân loại văn bản theo nhãn có sẵn.
- Tạo phản hồi theo một cấu trúc hoặc phong cách cụ thể.

**Ví dụ thực tế:** Với dự án FixIt Agent, có thể sử dụng SFT để huấn luyện mô hình phân loại phản ánh của cư dân Vinhomes thành các nhóm sự cố, xác định mức độ ưu tiên và phòng ban phụ trách. Dữ liệu huấn luyện sẽ bao gồm các phản ánh cùng nhãn phân loại và đầu ra JSON tương ứng đã được xác nhận.

**Tín hiệu giám sát:** Các cặp dữ liệu đầu vào và đầu ra mẫu (demonstrations).

### 3. DPO (Direct Preference Optimization)

Nên sử dụng DPO khi chất lượng đầu ra mang tính chủ quan và khó đánh giá bằng một bộ quy tắc đúng/sai cố định, nhưng con người có thể so sánh hai câu trả lời và lựa chọn câu tốt hơn.

Các tác vụ phù hợp:
- Tối ưu phong cách giao tiếp.
- Cải thiện độ hữu ích và dễ hiểu của câu trả lời.
- Tối ưu phản hồi trong các hệ thống chăm sóc khách hàng.
- Điều chỉnh giọng điệu và mức độ lịch sự của mô hình.

**Ví dụ thực tế:** Với dự án FixIt Agent, có thể sử dụng DPO để cải thiện nội dung phản hồi gửi cư dân. Với cùng một phản ánh, mô hình tạo ra hai câu trả lời khác nhau. Người đánh giá lựa chọn câu trả lời rõ ràng, lịch sự và hữu ích hơn để tạo dữ liệu preference.

**Tín hiệu giám sát:** Các cặp câu trả lời được đánh giá theo sở thích (preference pairs), gồm câu được chọn (chosen) và câu bị từ chối (rejected).

### Tổng kết

| Phương pháp | Khi nào sử dụng? | Tín hiệu giám sát |
|---|---|---|
| RLVR | Có thể xác minh kết quả tự động | Programmatic pass/fail |
| SFT | Có dữ liệu đầu ra mẫu chất lượng tốt | Demonstrations |
| DPO | Có thể so sánh và đánh giá sở thích giữa hai câu trả lời | Preference pairs |

Việc lựa chọn phương pháp phụ thuộc chủ yếu vào loại tín hiệu giám sát có thể thu thập: RLVR cần kết quả có thể kiểm chứng, SFT cần dữ liệu mẫu và DPO cần dữ liệu so sánh sở thích giữa các câu trả lời.
