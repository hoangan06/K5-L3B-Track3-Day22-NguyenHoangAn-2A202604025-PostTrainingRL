# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | _(điền)_ |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | _(điền)_ |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | _(điền)_ |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Xem kết quả dev và ngưỡng đã đặt ở dưới. Bảng held-out, quyết định và phân tích lỗi: _(điền)_ |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | _(điền)_ |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | _(điền)_ |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

### Kết quả dev và ngưỡng chấp nhận

Kết quả từ `results/dev.json` trên 160 bài thuộc 4 họ. Mỗi checkpoint có 4 mẫu thường và 1 mẫu greedy cho mỗi bài. Pass@k dùng mẫu thường. Tỷ lệ đúng định dạng tính trên cả 800 đầu ra của mỗi checkpoint.

| Checkpoint | Pass@1 | Pass@4 | Đúng định dạng | Chênh lệch pass@1 so với Base và CI 95% |
|---|---:|---:|---:|---:|
| Base | 55,47% | 81,25% | 99,38% | |
| GRPO | 97,50% | 100,00% | 99,38% | +42,03 điểm phần trăm [37,81; 46,25] |
| DAPO | 100,00% | 100,00% | 100,00% | +44,53 điểm phần trăm [40,16; 48,75] |

Ngưỡng trong `ACCEPTANCE.yaml` yêu cầu pass@1 tăng ít nhất 3 điểm phần trăm so với Base và cận dưới CI 95% lớn hơn 0. Pass@4 phải ít nhất bằng Base để giữ khả năng tìm đáp án đúng qua nhiều lượt. Sàn định dạng 99% giữ chất lượng gần mức Base đo trên dev là 99,38%. Mỗi họ chỉ được giảm tối đa 5 điểm phần trăm pass@1 để giới hạn mức suy giảm mà điểm trung bình có thể che khuất. Cả GRPO và DAPO đạt các ngưỡng này trên dev. Quyết định cuối dùng held-out sau khi commit protocol.
