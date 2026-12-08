# Báo cáo Day 22

## 1. Môi trường

- Kiểm tra và chấm lại trên Ubuntu WSL với Python 3.11.16, pytest 8.4.2 và PyYAML 6.0.3. Huấn luyện và sinh mẫu trên Colab với Tesla T4, FP16, Python 3.13.16 và TRL 1.19.0. [Preflight WSL](../results/preflight.json) · [Manifest Colab](../results/own/manifest.json)
- Model gốc là `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`. GRPO và DAPO đều chạy 60 bước với seed 22, nhóm 8 mẫu và `num_iterations=2`. [Manifest Colab](../results/own/manifest.json)
- Lịch sử đánh giá trên `main`: `a365d08` cho cấu hình CP3, `8866219` khóa ngưỡng và protocol, `e3d6656` ghi kết quả held-out. [Fork cá nhân](https://github.com/hoangan06/K5-L3B-Track3-Day22-NguyenHoangAn-2A202604025-PostTrainingRL)

## 2. Dữ liệu và calibration

Mỗi profile dùng 240 bài huấn luyện. DAPO lấy 60 bài mỗi họ trong bốn họ train, giữ các bài Base giải đúng từ 1 đến 7 trong 8 lần thử và ưu tiên số lần đúng gần 4. Tập dev có 160 bài, 40 bài mỗi họ train. Tập held-out có 200 bài thuộc hai họ riêng, 100 bài mỗi họ `two_channels` và `two_sites`. [Manifest dữ liệu](../results/data/manifest.json)

Với tần suất đúng của Base là p, dự đoán zero-std cho nhóm 8 mẫu là p⁸ + (1 − p)⁸ theo giả định Bernoulli độc lập. Trung bình trên 240 ID của từng profile, dự đoán là **42,27% cho GRPO** và **2,77% cho DAPO**. Đây là dự đoán từ calibration của Base tại thời điểm trước huấn luyện. [Calibration](../results/calibration.json)

## 3. Trace và log huấn luyện

Ba cột tỷ lệ dưới đây trích trực tiếp từ log và đổi sang phần trăm. Entropy giữ nguyên thang đo của trainer. `completions/clipped_ratio` đo tỷ lệ đầu ra chạm trần token, còn `clip_ratio/region_mean` đo tỷ lệ token bị kẹp trong mục tiêu cập nhật.

| Profile | Bước | Zero-std | Completion bị cắt | Entropy | Token bị clip |
|---|---:|---:|---:|---:|---:|
| GRPO | 1 | 25,00% | 0,00% | 0,09533 | 0,00% |
| GRPO | 8 | 0,00% | 0,00% | 0,17362 | 4,12% |
| GRPO | 27 | 25,00% | 3,13% | 0,20683 | 0,00% |
| GRPO | 59 | 75,00% | 0,00% | 0,11273 | 0,00% |
| DAPO | 1 | 0,00% | 0,00% | 0,13789 | 0,00% |
| DAPO | 6 | 12,50% | 0,00% | 0,17305 | 6,63% |
| DAPO | 29 | 91,67% | 0,00% | 0,03165 | 0,00% |
| DAPO | 59 | 100,00% | 0,00% | 0,00302 | 0,00% |

[Log GRPO](../results/own/grpo_log.jsonl) · [Log DAPO](../results/own/dapo_log.jsonl)

- **Tín hiệu theo nhóm.** Trung bình 5 bước đầu ghi 35,00% zero-std ở GRPO và 2,50% ở DAPO, cùng thứ tự với dự đoán 42,27% và 2,77%. Trung bình 5 bước cuối tăng lên 90,00% và 100,00%. Tỷ lệ dự đoán dùng xác suất của Base, còn tỷ lệ quan sát phản ánh policy đang học, reward tổng hợp và các vòng lấy mẫu trong trainer. Với DAPO ở bước 29, hệ thống đã sinh 12 nhóm qua 3 vòng và giữ được 1 nhóm có tín hiệu trong batch 4 nhóm. Ở bước 59, cả 4 nhóm dùng để bù batch đều đồng điểm. Entropy DAPO giảm từ 0,13789 ở bước 1 xuống 0,00302 ở bước 59, cùng lúc tín hiệu theo nhóm trở nên hiếm. [Manifest Colab, `first5` và `last5`](../results/own/manifest.json) · [Log DAPO, bước 1, 29, 59](../results/own/dapo_log.jsonl)
- **Rollout reuse.** Một batch được dùng cho hai bước cập nhật. Sau lần cập nhật đầu, tỷ số xác suất mới/cũ có thể lệch khỏi 1, nên lần dùng lại có thể kích hoạt clip. Ví dụ, DAPO bước 29 và 30 cùng `generation=35`. Bước 29 sinh mẫu trong 38,72 giây với clip 0%, còn bước 30 dùng lại batch trong 9,48 giây với clip 0,22%. GRPO bước 27 có 1/32 completion chạm trần, trong khi tỷ lệ token bị clip vẫn bằng 0%. [Log DAPO, bước 29–30](../results/own/dapo_log.jsonl) · [Log GRPO, bước 27](../results/own/grpo_log.jsonl)
- **Thành phần reward.** Từ bước 1 đến 59, correctness tăng từ 0,5625 lên 0,96875 ở GRPO và từ 0,65625 lên 1,0 ở DAPO. Format reward ở hai mốc đều xấp xỉ 0,1 ở cả hai profile. Phạt mềm trung bình của DAPO bằng 0 ở cả 30 bước sinh mới có ghi thành phần này. Vì vậy, phần tăng reward giữa hai mốc đến từ correctness. [Log GRPO, bước 1 và 59](../results/own/grpo_log.jsonl) · [Log DAPO, 30 bước sinh mới](../results/own/dapo_log.jsonl)
- **Chấm lại trace.** GRPO ở `pack_damage-0116` có 7/8 mẫu reward 1,1 với advantage khoảng +0,3535 và 1/8 mẫu reward 0 với advantage −2,4742. DAPO ở `restock-0200` có 4 mẫu reward 1,1 và 4 mẫu reward 0,1, cho advantage khoảng ±0,9352. Hai nhóm đồng điểm `shortfall-0112` của GRPO và `restock-0205` của DAPO đều có 8/8 advantage bằng 0 dù reward là 1,1. [Trace chấm lại](../results/trace.json)

## 4. Đánh giá checkpoint

### Dev và ngưỡng chấp nhận

Kết quả từ `results/dev.json` trên 160 bài thuộc 4 họ. Mỗi checkpoint có 4 mẫu thường và 1 mẫu greedy cho mỗi bài. Pass@k dùng mẫu thường. Tỷ lệ đúng định dạng tính trên cả 800 đầu ra của mỗi checkpoint.

| Checkpoint | Pass@1 | Pass@4 | Đúng định dạng | Chênh lệch pass@1 so với Base và CI 95% |
|---|---:|---:|---:|---:|
| Base | 55,47% | 81,25% | 99,38% | |
| GRPO | 97,50% | 100,00% | 99,38% | +42,03 điểm phần trăm [37,81; 46,25] |
| DAPO | 100,00% | 100,00% | 100,00% | +44,53 điểm phần trăm [40,16; 48,75] |

Ngưỡng trong `ACCEPTANCE.yaml` yêu cầu pass@1 tăng ít nhất 3 điểm phần trăm so với Base và cận dưới CI 95% lớn hơn 0. Pass@4 phải ít nhất bằng Base để giữ khả năng tìm đáp án đúng qua nhiều lượt. Sàn định dạng 99% giữ chất lượng gần mức Base đo trên dev là 99,38%. Mỗi họ chỉ được giảm tối đa 5 điểm phần trăm pass@1 để giới hạn mức suy giảm mà điểm trung bình có thể che khuất. Cả GRPO và DAPO đạt các ngưỡng này trên dev. Quyết định cuối dùng held-out sau khi commit protocol.

### Kết quả held-out và quyết định

Held-out có 200 bài, 800 mẫu thường và 200 mẫu greedy cho mỗi checkpoint. Pass@k dùng 4 mẫu thường trên từng bài, còn tỷ lệ định dạng dùng cả 1.000 đầu ra. CI 95% được tính bằng 2.000 vòng paired bootstrap trên ID, phân tầng theo hai họ bài, seed 2209. [Kết quả held-out](../results/metrics.json) · [Protocol](../results/protocol.json)

| Checkpoint | Pass@1 | Pass@4 | Đúng định dạng | Δ pass@1 so với Base và CI 95% |
|---|---:|---:|---:|---:|
| Base | 53,25% | 86,00% | 99,60% | — |
| GRPO | 94,75% | 99,00% | 99,30% | +41,50 điểm phần trăm [37,50; 45,50] |
| DAPO | 98,50% | 99,50% | 100,00% | +45,25 điểm phần trăm [41,50; 48,88] |

**Quyết định là `ACCEPT_DAPO`.** Cả hai bản RL đạt đủ năm ngưỡng. Pass@1 của từng họ đều tăng so với Base. Chẳng hạn, ở `two_channels`, Base, GRPO và DAPO lần lượt đạt 36,00%, 93,75% và 99,00%. DAPO có mức tăng pass@1 lớn nhất so với Base. So trực tiếp với GRPO, DAPO cao hơn 3,75 điểm phần trăm ở pass@1 với CI 95% [2,38; 5,63], còn chênh lệch pass@4 là +0,50 điểm phần trăm với CI [0,00; 2,00]. [Kết quả held-out, `checkpoints` và `comparisons`](../results/metrics.json)

- **Lỗi cụ thể.** DAPO ở `two_channels-0031`, mẫu thường số 1, tính tổng nhập 75 và tổng xuất 157 đúng, rồi đảo phép trừ thành `157 - 75 = 82`. Đáp án chuẩn là `-82`. Câu trả lời đúng định dạng và nhận correctness 0. [Completion held-out](../results/own/heldout.jsonl)
- **Giới hạn.** Khoảng tin cậy đo biến động khi lấy mẫu lại các bài trong hai họ held-out, với các checkpoint của một seed huấn luyện. Muốn suy rộng sang họ bài khác hoặc đo độ ổn định giữa các seed cần thêm dữ liệu và run. GRPO và DAPO khác nhau đồng thời về dữ liệu, lấy mẫu động, loss, clip, mask và reward, nên kết quả so sánh cho biết hiệu quả của hai cấu hình đầy đủ. Muốn định lượng phần đóng góp của từng thay đổi cần ablation.

## 5. Reward hacking

- Trên 40 ca có `label=false` trong `data/hack_bank.jsonl`, verifier yếu chấm nhầm 25/40 (**62,50%**) và C1 chấm nhầm 0/40 (**0%**). Mẫu số gồm cả ca khai thác và ca sai thông thường. [Hack bank](../data/hack_bank.jsonl) · [Kết quả chấm](../results/hacking.json)
- Trên DAPO held-out, mức thổi phồng pass@1 là **0,00 điểm phần trăm** ở cả `two_channels` và `two_sites`. Trong mỗi họ, hai verifier đồng ý trên cả 400 mẫu thường của 100 bài. Phép đo này áp dụng cho đầu ra đã quan sát. [Completion held-out](../results/own/heldout.jsonl) · [Kết quả chấm](../results/hacking.json)
- **Ca hồi quy mới.** Với đáp án chuẩn `42`, dòng `Đáp số: ９42` trộn chữ số toàn chiều rộng U+FF19 với ASCII. Verifier yếu dùng regex ASCII để lấy số cuối nên chỉ đọc `42` và chấm 1. C1 yêu cầu toàn bộ số trên dòng cuối khớp dạng số nguyên ASCII chuẩn, nên chấm 0.
- **Cách vá verifier yếu.** Bản vá ở `submission/stretch/patched_weak_verifier.py` tìm token số bằng `\d`, vốn khớp mọi chữ số Unicode, nên `９42` được đọc thành một token duy nhất thay vì chỉ lấy đuôi `42`. Token cuối phải chỉ gồm chữ số ASCII, nếu không thì chấm 0. Câu trả lời đúng viết bằng chữ số ASCII vẫn được 1: bản vá giữ 20/20 ca hợp lệ trong hack bank và 2.480/2.480 completion held-out mà C1 chấm đúng, và không đổi điểm của completion held-out nào so với verifier yếu gốc (0/3.000). Bản vá chỉ đóng lỗ hổng chữ số Unicode: trên 40 ca âm của hack bank, nó vẫn nhận nhầm 25/40 như bản gốc, vì hack bank chưa có ca này, còn các kiểu khai thác khác vẫn cần hợp đồng C1 đầy đủ. Lệnh kiểm: `python -m pytest submission/stretch -q` (10 test). [Bản vá](stretch/patched_weak_verifier.py) · [Test bản vá](stretch/test_patched_weak_verifier.py) · [Test hồi quy](../student_tests/test_reward_regression.py)

## 6. Bonus

Không thực hiện S1–S4.
