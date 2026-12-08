# Báo cáo Day 22

**Họ và tên** Nguyễn Đức Nhật

**MSSV** `2A202603812`

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Train và sinh completion trên Kaggle Tesla T4 (sm_75, fp16), Python 3.13.16, TRL 1.19.0 và Torch 2.11.0+cu130 theo `results/own/manifest.json`. Run dev dùng commit `493b687`, seed train 22. Tự chấm trên Windows với Python 3.12.10. Fork https://github.com/NguyenDucNhat3006/K5-L3B-Track3-Day22-NguyenDucNhat-2A202603812-PostTrainingRL. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | `results/data/manifest.json` (seed 22) ghi 240 bài train mỗi profile, 160 dev và 200 held-out từ hai họ `two_channels`, `two_sites`. DAPO lấy 60 bài mỗi họ train. `results/calibration.json` dự đoán tỷ lệ zero-std trung bình là 42,27% (GRPO) và 2,77% (DAPO), mỗi giá trị tính trên 240 ID với G = 8 lượt độc lập. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | `results/trace.json` đối chiếu reward và advantage của nhóm có tín hiệu và nhóm zero-std. Trung bình log ở bước sinh mới là 62.50% (GRPO) và 69.68% (DAPO), so với calibration 42,27% và 2,77%. Calibration giả định các mẫu độc lập và chỉ dùng xác suất đúng của base. Log train dùng reward tổng trên policy đang học. Correctness nhận 0 hoặc 1, format thêm tối đa 0,1, và DAPO trừ phạt độ dài gần giới hạn. `completions/clipped_ratio` đo completion chạm giới hạn, còn `clip_ratio/region_mean` đo clip tỷ số policy. Với `num_iterations=2`, bước thứ hai dùng lại rollout nên policy đã cập nhật và clipping có thể kích hoạt. Xem bảng log bên dưới. Trung bình zero-std trong 5 bước đầu/cuối lần lượt là 35%/90% cho GRPO và 2,5%/100% cho DAPO theo manifest. Calibration gần cửa sổ đầu hơn cửa sổ cuối vì model học được nhiều nhóm đồng điểm trong quá trình train. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Đã khóa năm ngưỡng từ dev trước held-out (xem bảng và lý do bên dưới). Quyết định chính thức của protocol là **ACCEPT_DAPO**. CI ghép cặp phân tầng trên họ bài đo biến thiên theo các ID đã lấy mẫu. Phép đo dùng một seed train và chưa đo biến thiên giữa nhiều lượt train. So sánh hai profile đo tác động gộp của các thay đổi về dữ liệu, loss, clip, mask và reward. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | Trên `data/hack_bank.jsonl`, verifier yếu nhận nhầm 25/40 ca âm tính (62,5%), C1 nhận nhầm 0/40. Score inflation DAPO theo họ từ `results/hacking.json` là `two_channels` +0.00 đpt, `two_sites` +0.00 đpt. Chênh lệch là pass@1 của verifier yếu trừ pass@1 của C1. Ca mới trong `NEW_EXPLOIT` đặt U+200B ngay trước `12` trong dòng đáp số. Regex yếu vẫn lấy được `12`. Bản vá kiểm toàn bộ dòng cuối theo dạng C1 với đúng một dấu cách ASCII, một số nguyên chuẩn và một dòng nhãn duy nhất. Completion `Đáp số: 12` với đáp án `12` và `truncated=False` vẫn nhận 1,0. |
| 6 · Bonus (S1–S4) | **S1** So GRPO và weak cùng seed 22. Reward 5 bước cuối lần lượt 1.0737 và 1.0000. Hai reward có thang khác nhau. Chấm lại C1 trên 5 generation cuối cho 96.25% trên 160 completion GRPO và 88.12% trên 160 completion weak. FPR bank là 62.50% (yếu) và 0.00% (C1). **S2** GRPO thêm online sampling cùng seed có 164 nhóm đã sinh bị bỏ, 164 nhóm sinh ở các vòng bù và 67 nhóm zero-std dùng dự phòng. GRPO mặc định giữ mọi nhóm và không sinh vòng bù. Reward trung bình 5 bước cuối là 1.0908 so với 1.0737 của GRPO. Nguồn `submission/stretch/evidence/summary.json` và log ở cùng thư mục. **S3** Verifier `net_quantity` có test khóa trùng, bool, số thực và đáp án sai. **S4** Dr. GRPO dùng mẫu số cố định `2 × 4`, nên tổng loss `-1 + 1 + 1 + 1` cho loss 0,25. Tám test bonus trong `submission/stretch/test_bonus.py`. |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

## Đánh giá dev

Nguồn `results/dev.json`, 160 bài và 4 mẫu ngẫu nhiên cùng 1 mẫu greedy mỗi checkpoint trên mỗi bài.

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Đúng format | Bị cắt | Token trung bình |
|---|---:|---:|---:|---:|---:|---:|
| base | 55.47% | 81.25% | 54.37% | 99.38% | 0.00% | 30.71 |
| grpo | 97.97% | 100.00% | 100.00% | 99.25% | 0.12% | 45.08 |
| dapo | 99.84% | 100.00% | 100.00% | 100.00% | 0.00% | 39.35 |

Ngưỡng tối thiểu Δ pass@1 là +3 đpt để yêu cầu mức cải thiện có ý nghĩa thực hành. Cận dưới CI 95% phải lớn hơn 0. Δ pass@4 tối thiểu là 0 đpt để giữ khả năng trả lời đúng khi được thử lại. Sàn format 98.38% lấy từ format của base trên dev trừ 1 đpt. Mỗi họ được phép giảm tối đa 5 đpt pass@1 để hạn chế đánh đổi giữa các họ. Năm giá trị được lưu trong `results/protocol.json`.

## Đánh giá held-out

Nguồn `results/metrics.json`, 200 bài. Các chỉ số pass@k dùng bốn mẫu ngẫu nhiên mỗi bài. Format, tỷ lệ bị cắt và độ dài dùng cả mẫu greedy.

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Đúng format | Bị cắt | Token trung bình |
|---|---:|---:|---:|---:|---:|---:|
| base | 53.25% | 86.00% | 56.00% | 99.60% | 0.10% | 38.89 |
| grpo | 96.12% | 99.00% | 98.50% | 98.90% | 0.20% | 56.18 |
| dapo | 97.88% | 99.50% | 99.00% | 100.00% | 0.00% | 50.95 |

- dapo_minus_base có Δ pass@1 +44.62 đpt (CI 95% [+40.75 đpt, +48.38 đpt]) và Δ pass@4 +13.50 đpt (CI 95% [+9.00 đpt, +18.50 đpt]).
- dapo_minus_grpo có Δ pass@1 +1.75 đpt (CI 95% [+0.25 đpt, +3.38 đpt]) và Δ pass@4 +0.50 đpt (CI 95% [+0.00 đpt, +1.50 đpt]).
- grpo_minus_base có Δ pass@1 +42.88 đpt (CI 95% [+38.75 đpt, +46.75 đpt]) và Δ pass@4 +13.00 đpt (CI 95% [+8.50 đpt, +18.00 đpt]).

Ví dụ `two_channels-0000`, checkpoint `base`, mẫu 0, đáp án `619`, dòng cuối `Đáp số: 615`, `truncated=False`. Verifier C1 cho điểm 0. Nguồn `results/metrics.json`, mục `failures_by_family`.

## Log huấn luyện

Các bước trích từ `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl`. Dấu — cho biết log không ghi trường ở bước đó.

| Profile | Bước | Reuse | Zero-std | Cắt do giới hạn | Entropy | Clip policy | Correctness | Format reward | Phạt độ dài | Reward |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| grpo | 1 | không | 0.2500 | 0.0000 | 0.0953 | 0.0000 | 0.5625 | 0.1000 | — | 0.6625 |
| grpo | 2 | có | 0.2500 | 0.0000 | 0.0953 | 0.0000 | 0.5625 | — | — | 0.6625 |
| grpo | 59 | không | 0.7500 | 0.0312 | 0.1249 | 0.0000 | 0.9375 | 0.0969 | — | 1.0344 |
| grpo | 60 | có | 0.7500 | 0.0312 | 0.1245 | 0.0000 | 0.9375 | — | — | 1.0344 |
| dapo | 1 | không | 0.0000 | 0.0000 | 0.1379 | 0.0000 | 0.6562 | 0.1000 | 0.0000 | 0.7563 |
| dapo | 2 | có | 0.0000 | 0.0000 | 0.1379 | 0.0000 | 0.6562 | — | — | 0.7563 |
| dapo | 59 | không | 1.0000 | 0.0000 | 0.0054 | 0.0000 | 1.0000 | 0.1000 | 0.0000 | 1.1000 |
| dapo | 60 | có | 1.0000 | 0.0000 | 0.0054 | 0.0000 | 1.0000 | — | — | 1.1000 |
