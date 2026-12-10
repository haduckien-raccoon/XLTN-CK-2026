# M01–M04 · Baseline Migration

Dùng năm outer fold `ABPR`, `DFIL`, `CNQS`, `EJMT`, `GHKO` của Bài 4 với 208 WAV mỗi fold. Với M02–M04, baseline là V10 `R3-M2-split-fixed` với Weighted CMN trên `C1–C12` theo từng WAV, scaler fit từ train và một GMM–HMM cho mỗi từ. Đây là cấu hình đạt 915/1.040 trong notebook V10. Mỗi fold tái lập lần lượt 200, 172, 180, 197 và 166 mẫu đúng trước khi dùng làm đối chứng. Biến thể V10 được chấm từng WAV độc lập.

| ID | Thành phần chuyển | Quy trình kiểm tra |
| --- | --- | --- |
| M01 | V12-D1 + Weighted CMN 0,5 | Tạo lại MFCC từ WAV gốc và các bản speed/noise. Weighted CMN chạy trên `C1–C12` trước delta, cùng VAD, fold, bản tăng cường và người cho nhiễu. Fit lại scaler, HMM global và hai bank MAP trong mỗi fold. So với V12-D1 riêng theo Inductive, Online và Batch. |
| M02 | V10 + R02 S1 Covariance Sharing | Căn chỉnh thành phần Gaussian và chia sẻ covariance có trọng số occupancy. Tạo lại các cụm trên V10, chọn cấu hình cụm và mức shrinkage bằng inner. Giữ Gaussian mean, mixture weights và transition của V10. |
| M03 | V10 + R03 D4 Local Experts | Tạo lại các đặc trưng score, thời lượng, alignment, emission, DTW và thống kê MFCC. Confusion graph và expert học từ WAV OOF của speaker phát triển. Chọn graph, expert, hệ số fusion, confidence gate và minimum margin bằng inner. |
| M04 | V10 + R08 Neural Emission | Tạo lại teacher posterior từ HMM V10 trên train. Dùng cùng engine và ngân sách R08 để sàng lọc N1–N3/L1–L3. Xác minh residual bằng 0 tái lập V10. Khi học residual, Gaussian, mixture và chuyển trạng thái V10 được giữ cố định. |

M01 giữ CMN theo protocol của V12 sau bước weighted cepstral centering. Việc so M01 với V12-D1 dùng cùng scorer. M02–M04 chọn trong 12 speaker fit và 4 speaker inner validation, rồi refit hoặc dựng lại thành phần trên 16 speaker outer train trước khi chấm 4 speaker còn lại. Ở M03, mỗi block OOF fit HMM và DTW medoid mà không có speaker của block, kể cả ở vòng inner. Phiên bản `-policy` chỉ bật kỹ thuật khi lợi ích Top-1 trên inner dương. Báo cáo giữ cả kết quả chạy kỹ thuật và kết quả qua policy.

## Chạy lại

Dùng môi trường nghiên cứu của [R04](R04.md) cùng cache đóng băng V12/P06, R03 và R05. Chạy từ gốc repo.

```bash
python bai4/research/migration_m01.py --device cuda --jobs 8 --r05 bai4/outputs/research/r05/runs/15f674c4a077c37ffcd4
python bai4/research/migration_v10.py --jobs 8
python bai4/research/migration_compare.py --device cuda --jobs 3
```

`migration_v10.py --tier core` đủ cho M02/M04. M03 dùng cả checkpoint loại trừ 2–3 nhóm speaker trong lượt `--tier all`. Có thể chạy `migration_compare.py --methods M02 M04` và `migration_compare.py --methods M03 --jobs 2` để tách các chặng. Kết quả và checkpoint nằm dưới `bai4/outputs/research/migration/`.

## Kết quả M01

| Protocol | V12-D1 | M01 · Weighted CMN 0,5 | Fixed / Broken | Net Gain |
| --- | ---: | ---: | ---: | ---: |
| Inductive | 868 · 83,46% | **890 · 85,58%** | 42 / 20 | +22 |
| Online | 929 · 89,33% | 914 · 87,88% | 18 / 33 | −15 |
| Batch | 941 · 90,48% | 917 · 88,17% | 8 / 32 | −24 |

M01 tăng 2,12 điểm phần trăm ở Inductive. Net Gain từng fold là 0, +4, +2, +6 và +10. Ở fold 1, kiểm tra độc lập xác nhận scaler có mean và variance mới, cả 156 HMM được tính lại Gaussian mean, và cùng WAV validation tạo đúng số frame với đặc trưng tĩnh khác khi dùng Weighted CMN. [Bảng M01](../outputs/research/migration/m01/665cac9f650e9230b5eb/summary.csv).

## Kết quả trên V10 Inductive

| Phương pháp | Đúng / 1.040 | Accuracy | Fixed / Broken | Net Gain | Thắng / hòa / thua theo fold |
| --- | ---: | ---: | ---: | ---: | ---: |
| V10 | 915 | 87,98% | 0 / 0 | 0 | — |
| M02 · Covariance Sharing | 923 | 88,75% | 16 / 8 | +8 | 3 / 2 / 0 |
| M03 · Local Experts D4 | 915 | 87,98% | 9 / 9 | 0 | 1 / 2 / 2 |
| M04 · Neural Emission | 916 | 88,08% | 4 / 3 | +1 | 1 / 4 / 0 |

- **M02** tăng 0,77 điểm phần trăm. Inner chọn khoảng cách Wasserstein-2 (D4) ở cả năm fold, bốn lần với tỷ lệ cụm từ 50% trở lên. Kết quả của I tăng từ 17 lên 20 WAV đúng và K từ 37 lên 38. Macro-F1 tăng từ 87,93% lên 88,71%.
- **M03** dùng Connected Components (G2) ở cả năm fold, với E3, E6, E2, E2 và E6 lần lượt được chọn. Inner tăng từ 4 đến 9 WAV đúng mỗi fold. Trên outer, M03 sửa 9 WAV và làm sai 9 WAV vốn đúng. Số WAV đúng của I giữ ở 17 và của K giảm từ 37 xuống 35. [Bảng M03](../outputs/research/migration/v10/b03cd9890a420051675b/evaluation/697624404f7be361e63b/M03_summary.csv).
- **M04** tăng 0,10 điểm phần trăm, với 12 dự đoán thay đổi và số WAV đúng của K giảm từ 37 xuống 34. Inner chọn N3 ở ba fold, N1 ở hai fold. M04 thắng một fold, dưới mốc sàng lọc +5 WAV và thắng 3/5 fold.
- Cả M02, M03 và M04 đều có lợi ích inner dương ở cả năm fold, nên các kết quả `-policy` trùng với các hàng trong bảng. [Bảng M02 và M04](../outputs/research/migration/v10/b03cd9890a420051675b/evaluation/bffc4bc301c42b1e92cf/M02-M04_summary.csv).

V10 là đối chứng Inductive mạnh hơn V12-D1 và V12 sau M01 trên cùng năm fold. M02 là ứng viên Inductive đạt kết quả cao nhất trong lượt migration. Phạm vi đánh giá hiện tại là năm fold nghiên cứu. Chưa có kết quả trên tập test độc lập của giảng viên.

### Đối soát dự đoán

Tính lại Accuracy, Fixed và Broken từ điểm của từng WAV. Hai baseline dùng đúng cùng 1.040 mã WAV và nhãn. Đối soát đủ 40 block đặc trưng M03, với các speaker truy vấn tách biệt khỏi tập fit HMM và DTW medoid và checksum khớp. Trên bốn WAV của fold 1, thay nhãn đầu vào giữ nguyên toàn bộ điểm của cả bốn phương pháp. Khi chấm từng WAV riêng, tất cả giữ nguyên nhãn. Chênh lệch tuyệt đối lớn nhất của điểm theo thứ tự M01–M04 là 0, 4,55 × 10⁻¹³, 0 và 2,44 × 10⁻⁴. Các checkpoint và scaler đã nạp giữ nguyên trong phép thử.
