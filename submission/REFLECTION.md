# Phản tư (reflection) Day 22

## 1. Xác suất zero-std và tín hiệu cập nhật

Với p̂ = 0,95 và G = 8, giả sử tám lần thử độc lập với cùng xác suất đúng, nhóm đồng điểm khi cả tám cùng đúng hoặc cùng sai. Xác suất là 0,95⁸ + 0,05⁸ = 0,6634204313, khoảng **66,34%**. Khi các reward trong nhóm bằng nhau, mỗi reward trừ trung bình nhóm đều bằng 0. Vì advantage bằng 0 và β = 0, đóng góp gradient của nhóm vào mục tiêu policy bằng 0.

Trung bình `frac_reward_zero_std` trong 5 bước đầu và 5 bước cuối lần lượt là 35,00% và 90,00% với GRPO, 2,50% và 100,00% với DAPO. Phép tính 66,34% giả định một p cố định và reward nhị phân. Log tổng hợp nhiều bài, với policy thay đổi trong lúc train và reward gồm cả định dạng. Trace minh họa trường hợp cụ thể: ở `restock-0205` của DAPO, cả 8 mẫu có reward 1,1 và advantage bằng 0. [Manifest Colab, `first5` và `last5`](../results/own/manifest.json) · [Trace](../results/trace.json)

## 2. Mức tăng do định dạng hay do tính đúng?

Trên 800 mẫu thường của mỗi checkpoint ở held-out, tôi dùng `parse_final_line` để lọc mẫu đạt định dạng C1, rồi dùng `verify_final_line` để đếm mẫu đúng trong số đó. Kết quả là **426/796 (53,52%)** cho Base, **758/793 (95,59%)** cho GRPO và **788/800 (98,50%)** cho DAPO. Base đã có 796/800 mẫu đạt định dạng, trong khi xác suất đúng sau khi đã đạt định dạng vẫn tăng mạnh ở cả hai bản RL. Điều này cho thấy phần tăng chủ yếu đến từ tính đúng. [Completion held-out](../results/own/heldout.jsonl) · [Verifier C1](../rlvr/verifiers.py)

## 3. Khi nào thứ hạng pass@1 và pass@4 có thể khác?

Pass@1 đo khả năng đúng khi thử một lần. Pass@4 đo xác suất có ít nhất một đáp án đúng qua bốn lần thử. Mô hình có thể đúng thường xuyên trên nhóm bài quen thuộc nhưng lặp lại cùng lỗi ở các bài còn lại. Một mô hình có tỷ lệ đúng lượt đầu thấp hơn vẫn có thể vượt ở pass@4 nếu các lần lấy mẫu giúp giải được nhiều bài mà mô hình kia luôn sai.

Trong run này, cả hai chỉ số cùng xếp DAPO, GRPO rồi Base trên held-out. DAPO hơn GRPO 3,75 điểm phần trăm ở pass@1 và 0,50 điểm phần trăm ở pass@4. Dev cho thấy hiệu ứng chạm trần rõ hơn, với cả hai bản đạt pass@4 bằng 100% dù pass@1 chênh 2,50 điểm phần trăm. Ở bước train 59, entropy của DAPO là 0,00302, thấp hơn 0,11273 của GRPO. Đây là entropy token trên batch train của từng profile. Để kiểm tra độ đa dạng có liên quan thế nào đến pass@k, cần đo nhiều mẫu trên cùng prompt dev với cùng cấu hình sinh. [Dev](../results/dev.json) · [Held-out](../results/metrics.json) · [Log GRPO](../results/own/grpo_log.jsonl) · [Log DAPO](../results/own/dapo_log.jsonl)

## 4. Khoảng tin cậy, sai số chuẩn và cỡ mẫu

CI 95% của DAPO − GRPO ở pass@1 là **[+2,375; +5,625] điểm phần trăm** quanh chênh lệch **+3,75 điểm phần trăm**, nên 0 nằm ngoài khoảng. Với pass@4, khoảng **[0; +2,00] điểm phần trăm** chạm 0. [So sánh held-out](../results/metrics.json)

Trên mỗi bài, lấy tỷ lệ đúng trong 4 mẫu DAPO trừ tỷ lệ đúng trong 4 mẫu GRPO. Với 100 cặp ở mỗi họ, phương sai mẫu của delta lần lượt là 0,020574 ở `two_channels` và 0,005170 ở `two_sites`. Phương sai gộp có trọng số theo số bài là 0,012872, nên sai số chuẩn xấp xỉ √(0,012872 / 200) = 0,00802, tức **0,80 điểm phần trăm**. Để phát hiện mức chênh lệch 3 điểm phần trăm bằng kiểm định hai phía ở mức 5% và power 80%, xấp xỉ chuẩn cho n ≈ (1,96 + 0,84)² × 0,012872 / 0,03² ≈ 112,1. Làm tròn lên là 113 bài, hoặc **114 bài** nếu giữ hai họ cân bằng với 57 bài mỗi họ. Ước lượng giả định các cặp bài độc lập trong từng họ, tỷ trọng và phương sai gần như hiện tại, đồng thời giữ ngân sách lấy mẫu như cũ. Phương sai có thể thay đổi với họ bài hoặc seed huấn luyện khác. [Completion held-out](../results/own/heldout.jsonl) · [Protocol](../results/protocol.json)

## 5. Giới hạn suy luận và thí nghiệm đối chứng

Cấu hình DAPO đầy đủ đạt điểm cao hơn cấu hình GRPO đầy đủ trong run seed 22. Hai cấu hình thay đổi đồng thời tập huấn luyện, lấy mẫu động, cách gộp loss, cận clip, mask khi bị cắt và reward độ dài. Thí nghiệm tiếp theo trên dev là chạy hai bản DAPO dùng chung 240 ID, cùng checkpoint khởi tạo, seed, 60 bước, reward, clip, mask và cấu hình sinh. Chỉ bật hoặc tắt Dynamic Sampling. So sánh pass@1, pass@4, tỷ lệ nhóm đồng điểm và tổng số rollout sinh. Ghi thêm tổng token sinh để thấy chi phí lấy mẫu bù. Đây là thí nghiệm đề xuất dựa vào việc bước 29 của DAPO cần 12 nhóm sinh ra để lấy được 1 nhóm có tín hiệu cho batch. [Manifest Colab](../results/own/manifest.json) · [Log DAPO, bước 29](../results/own/dapo_log.jsonl)

## 6. Tín hiệu cảnh báo khi train bằng verifier yếu

Tôi sẽ theo dõi chênh lệch giữa điểm của verifier yếu và pass@1 do C1 chấm trên cùng completion dev. Nếu reward train tăng nhưng pass@1 theo C1 đứng yên hoặc giảm, đồng thời tỷ lệ bị C1 từ chối tăng, cần xem lại các đầu ra verifier yếu nhận. Entropy giảm và tỷ lệ nhóm zero-std tăng có thể báo rằng đầu ra đang lặp lại, nên cần đọc cùng các chỉ số đúng giá trị và đúng định dạng. Trong bài lab, verifier yếu nhận nhầm 25/40 ca âm (62,50%) còn C1 nhận nhầm 0/40. Trên các mẫu DAPO held-out đã thu, chênh lệch pass@1 giữa hai verifier bằng 0 ở cả hai họ. Hai phép đo dùng hai tập đầu ra khác nhau. [Kết quả reward hacking](../results/hacking.json)

## 7. Khi nào chọn RLVR, SFT hoặc DPO?

- **RLVR:** Tính tồn kho hoặc sinh mã có bộ test. Có thể thu đáp án chuẩn, kiểm tra định dạng và chấm hành vi của đầu ra bằng verifier.
- **SFT:** Huấn luyện trợ lý viết bản tóm tắt hồ sơ theo mẫu nội bộ. Có thể thu cặp hồ sơ và bản tóm tắt do nhân viên duyệt để mô hình học cách trình bày.
- **DPO:** Tinh chỉnh giọng điệu phản hồi khách hàng. Có thể thu cặp câu trả lời cho cùng một tình huống và hỏi người đánh giá chọn bản rõ ràng, phù hợp hơn.

## Khai báo AI

Tôi dùng OpenAI Codex hỗ trợ viết code và test CP1–CP5, tính số liệu từ đầu ra gốc. Tôi chạy notebook Colab ở hai pha dev và held-out, tạo kết quả reward hacking và thực hiện các commit checkpoint. Code và số liệu được đối chiếu bằng test công khai, `check-run`, chấm lại trace, protocol đã khóa và kết quả tính lại từ completion gốc.
