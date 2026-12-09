# Bài 4 · Tích hợp và bàn giao mô hình cuối

## F01 · Phân tích tính bổ trợ

Ghép các lượt hoàn chỉnh R01–R08 theo đường dẫn WAV, nhãn và người nói. Chỉ so phương pháp trong cùng protocol. Dữ liệu gồm 1.040 WAV từ 20 speaker. Fixed là WAV sai ở V12-D1 và đúng ở phương pháp đang xét. Broken là WAV đúng ở V12-D1 và sai ở phương pháp đang xét. `complementarity_pairs.csv` giữ giao Fixed, giao Broken, số WAV bị mỗi phương pháp làm sai trong nhóm phương pháp kia nhận đúng, và oracle cho từng cặp. `changes_by_wav.csv` liệt kê WAV bị đổi trạng thái đúng/sai trong nhóm ứng viên F01. Oracle dùng nhãn thật để chọn phương pháp đúng trên từng WAV, nên chỉ là giới hạn trên để chẩn đoán.

| Protocol | Nhóm F01 | Oracle nhóm | Oracle toàn bộ cache |
| --- | --- | ---: | ---: |
| Inductive | R05-A1, R08-N-selected | 883/1.040 · 84,90% | 950/1.040 · 91,35% |
| Online | R05-B2, R06-D1, R05-T4 | 942/1.040 · 90,58% | 983/1.040 · 94,52% |
| Batch | R05-B3, R02-S1, R03-D4 | 973/1.040 · 93,56% | 1.010/1.040 · 97,12% |

| Cặp | Fixed chung | Chỉ A sửa đúng | Chỉ B sửa đúng | A sai trên WAV B đúng | B sai trên WAV A đúng | Oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R05-A1 × R08-N-selected | 2 | 12 | 1 | 10 | 12 | 883 |
| R05-B2 × R06-D1 | 3 | 7 | 2 | 7 | 7 | 941 |
| R05-B3 × R02-S1 | 3 | 20 | 8 | 12 | 28 | 971 |
| R05-B3 × R03-D4 | 1 | 22 | 2 | 7 | 23 | 966 |

R02-S1 có 8 WAV sửa riêng so với R05-B3. Cặp này có oracle cao nhất trong các cặp Batch đã chỉ định và bổ sung tối đa 12 WAV trên phương pháp tốt hơn của cặp. Trong Inductive, R08 có một WAV sửa riêng và 10 WAV đúng mà A1 đoán sai. Trong Online, B2 và D1 có mức bất đồng đúng/sai cân bằng, nên cần kiểm tra trực tiếp tác động của prior sau khi thích nghi.

### Cách kết hợp

| ID | Protocol | Hiệu chỉnh và dữ liệu dùng để fit |
| --- | --- | --- |
| F1 | Inductive | Tái tạo residual R08 theo lựa chọn inner và nạp checkpoint đã xác minh ở outer. Sau khi cộng residual, fit lại thang điểm từng bank từ WAV gốc của tập fit tương ứng và áp A1 trọng số đều. |
| F2 | Online | Chạy B2/T1 với lịch prefix và pseudo-label của HMM. Cộng D1 đúng một lần vào điểm đã chia cho số frame. Chọn ridge, confidence quantile và hệ số duration trên inner. |
| F3 | Batch | Áp covariance sharing S1 rồi fit B3 trên score của HMM đã chia sẻ. Dùng average linkage với Wasserstein-2, tỷ lệ cụm 50% và shrinkage 0,5 trong tất cả block. Occupancy và tham số chỉ đến từ speaker fit của checkpoint đang dùng. |
| F4 | Batch | Áp B3 trên V12 rồi tính lại F1–F4 từ đặc trưng sau fMLLR và bank thắng mới. Giữ DTW F5 và thống kê MFCC gốc F6. Fit lại confusion graph, expert, chuẩn hóa score và gate D4 từ dữ liệu adapted OOF. |
| F5 | Batch | Áp S1 rồi B3 như F3, sau đó tính lại đặc trưng, fit expert và chọn gate giống F4. |

F3–F5 dùng confidence cutoff là phân vị 40% log-likelihood margin theo frame của toàn bộ WAV chưa nhãn của chính speaker đang thích nghi. Đây là hiệu chỉnh tương đối trong Batch. RIDGE của B3 là 1, phép fit vẫn kiểm tra số WAV tin cậy và tính hợp lệ của affine. B3 đối chứng lấy trực tiếp từ R05. Cấu hình S1 cố định để có thể tạo mọi block cross-fit mà không dùng nhãn speaker đang chấm. Cách chọn cụm và căn chỉnh Gaussian kế thừa R02. Với F4/F5, họ graph và expert lấy từ cấu hình inner của R03. Top-5, confusion edges, đặc trưng, chuẩn hóa và các hệ số D4 được làm lại trên pipeline mới.

Mỗi outer fold có 16 speaker phát triển và 4 speaker giữ ngoài. Inner dùng 12 speaker fit, 4 speaker chọn. Expert inner học từ dự đoán cross-fit của 12 speaker, với HMM bỏ hẳn nhóm speaker cần dự đoán. Expert outer fit lại trên các đặc trưng cross-fit của 16 speaker. F-selected chỉ dùng phương án có lợi ích Top-1 dương trên inner, ưu tiên ít Broken khi hòa. Ứng viên cố định cho gói cuối lấy theo số lượt được chọn trên inner, rồi dùng tổng Net Gain inner để phân hạng khi hòa. Việc chuyển ứng viên cố định vào gói cần cả F-selected và chính ứng viên đó vượt đối chứng trên outer. Outer được dùng làm điều kiện phát hành, còn thứ tự ứng viên lấy từ inner. Mỗi incumbent có protocol riêng.

### Kết quả outer và quyết định phát hành

| Protocol | Phương án | Đúng / 1.040 | Accuracy | Fixed / Broken so với R05 cùng chế độ |
| --- | --- | ---: | ---: | ---: |
| Inductive | R05-A1 | 873 | 83,94% | 0 / 0 |
| Inductive | F1 | 873 | 83,94% | 2 / 2 |
| Inductive | F-selected | 873 | 83,94% | 0 / 0 |
| Online | R05-T4 | 935 | 89,90% | 0 / 0 |
| Online | F2 | 935 | 89,90% | 2 / 2 |
| Online | F-selected | 935 | 89,90% | 2 / 2 |
| Batch | R05-B3 | 959 | 92,21% | 0 / 0 |
| Batch | F3 | 963 | 92,60% | 13 / 9 |
| Batch | F4 | 959 | 92,21% | 11 / 11 |
| Batch | F5 | 963 | 92,60% | 13 / 9 |
| Batch | F-selected | 967 | 92,98% | 11 / 3 |

F3 và F5 cho cùng nhãn trên mọi WAV. So với R05-B3, cả hai tăng 4 WAV đúng ở I và giảm 4 ở K. F-selected Batch chọn lần lượt F5, F4, F5, F4 và R05-B3. Kết quả 92,98% đo quy trình chọn riêng theo fold. Với một cấu hình triển khai cố định, F4 và F5 hòa số lượt chọn inner. Tổng Net Gain inner của F4 là +20 WAV và F5 là +19, vì vậy F4 là ứng viên cố định. F4 hòa R05-B3 trên outer, nên gói cuối dùng **R05-A1 cho Inductive, R05-T4 cho Online và R05-B3 cho Batch**. [Chi tiết lượt F01](../outputs/research/final/integration/b2b1329fbf81fed554e3/summary.csv) · [Điều kiện phát hành](../outputs/research/final/integration/b2b1329fbf81fed554e3/final_selection.json).

## F02 · Huấn luyện lại và chạy thư mục mới

Lõi full refit dùng 20 speaker, 1.040 WAV gốc và 3.120 bản tăng cường V12. Cùng một checkpoint chứa ba bank GMM–HMM, thứ tự 52 nhãn, cấu hình VAD/MFCC39, scaler và policy cho mỗi protocol. Với policy R05, fit lại thang điểm A1 hoặc các confidence cutoff từ OOF đủ 20 speaker. Dùng họ fMLLR xuất hiện nhiều nhất trong lựa chọn inner, rồi chọn ridge và phân vị phổ biến nhất của họ đó. Đồng hành với gói là manifest SHA-256. Khi nạp lại, CLI kiểm tra hash trước khi đọc model.

| Protocol cuối | Cấu hình refit |
| --- | --- |
| Inductive · R05-A1 | Ba bank trọng số 1/3. Thang điểm OOF lần lượt 6,6770, 6,6419 và 6,6302 |
| Online · R05-T4 | B2 với scale đường chéo và bias, ridge 0,25, phân vị 0,40, cutoff 3,58314 mỗi frame. Cập nhật bằng prefix đã đến |
| Batch · R05-B3 | B3 với ba khối 13 chiều và bias, T1, ridge 1,0, phân vị 0,40, cutoff 3,60173 mỗi frame |

Gói `c49c30fe0fcdaaf027b0` nạp lại và tái lập chính xác score trên 52 WAV mỗi protocol. Lõi V12 refit trong 94,5 giây với 12 worker trên máy nghiên cứu. Đường cong của 52 HMM global có 34–60 vòng EM. [Checkpoint](../outputs/research/final/deployment/c49c30fe0fcdaaf027b0/final_model.joblib) · [Manifest](../outputs/research/final/deployment/c49c30fe0fcdaaf027b0/final_model.json) · [Đường cong EM](../outputs/research/final/anchor/00e2a2f99b2b3646121e/em_log_likelihood.png) · [Log-likelihood từng vòng](../outputs/research/final/anchor/00e2a2f99b2b3646121e/em_log_likelihood.csv).

```bash
python bai4/research/final_integration.py --device cuda
python bai4/research/final_refit.py --jobs 12
python bai4/research/final_package.py --integration bai4/outputs/research/final/integration/<run-id> --jobs 12
python bai4/research/final_deploy.py --model <final_model.joblib> --test-dir <thu-muc-WAV> --output-dir <thu-muc-ket-qua> --protocol inductive
```

Chạy ba lệnh đầu bằng môi trường nghiên cứu [R04](R04.md). Máy chấm có thể chép `final_model.joblib` cùng `final_model.json` và dùng CLI. Policy R05 dùng các thư viện CPU trong `bai4/requirements.txt`. Nếu dùng Online, truyền `--arrival <file>` với một đường dẫn WAV tương đối trên mỗi dòng theo đúng thứ tự nhận. Khi bỏ tùy chọn này CLI dùng thứ tự đường dẫn để mô phỏng lượt đến. Batch gom WAV theo thư mục speaker. CLI mặc định Inductive. Dùng `--unlabeled` nếu WAV không có mã từ trong tên. Với cấu trúc đề, chương trình dự đoán trước rồi mới đọc mã từ để ghi `test_predictions.csv`, `test_metrics.json`, `test_confusion.csv` và `test_confusion.png` với 52 hàng × 52 cột. [Đề Bài 4](<../../require4teacher/K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói.docx>).

Đã chạy CLI bằng Python 3.12.16 trên Windows CPU với 104 WAV từ hai speaker của tập train được chép sang thư mục cấu trúc như đề. Cả ba protocol xuất đủ 104 dự đoán, JSON accuracy và ma trận 52×52. Online giữ chính xác score của 38 WAV đầu khi thêm các WAV đến sau. CLI cũng nhận dạng một WAV riêng có tên không mang nhãn và ghi dự đoán. Đối chiếu riêng trên fold 1 cho cùng nhãn từng WAV với scorer R05 ở cả ba chế độ, kể cả sau fMLLR T4/B3. Đây là chạy thử chức năng và môi trường hiện tại. Tập kiểm thử độc lập và môi trường thi chính thức vẫn chờ giảng viên cung cấp. Điều kiện sử dụng Batch trong buổi thi do giảng viên xác nhận.

### Đối soát đường nhận dạng của gói cuối

| Vị trí | Thống kê và phạm vi |
| --- | --- |
| `word_audio.prepare_waveform` và VAD | Mean để trừ DC, peak để chuẩn hóa biên độ, RMS và các phân vị để cắt tiếng nói đều tính trong từng WAV. MFCC, delta và delta-delta cũng tính trong WAV đó. |
| `final_scoring.normalize` | Inductive dùng `train_mu` và `StandardScaler.transform` từ checkpoint. Online tính CMN từ WAV đã đến của cùng speaker sau khi đủ prefix. Batch tính CMN từ cả nhóm WAV chưa gắn nhãn của speaker. |
| `final_scoring.equal_fusion` | Chia theo số frame, center trên 52 điểm từ của mỗi bank trong chính WAV và lấy mean qua ba bank. `bank_scale` dùng độ lệch chuẩn của điểm OOF lúc đóng gói. CLI đọc thang điểm đã lưu. |
| `r05_adapt.fit_affine` | Online và Batch ước lượng affine từ audio và pseudo-label của mô hình. Mỗi phép biến đổi dùng trong lượt chấm, và HMM cùng scaler giữ nguyên. Inductive trả điểm trực tiếp trước nhánh fMLLR. |
| `final_deploy.main` | `filename_label` chỉ cấp nhãn cho bước xuất kết quả sau khi tính điểm. `--unlabeled` bỏ bước đọc nhãn và xuất accuracy. Đường nhận dạng của gói này dùng speaker và thứ tự cho Online và Batch. |

Lệnh đối soát chặn `BaseHMM.fit`, `StandardScaler.fit`, `StandardScaler.fit_transform` và `KMeans.fit` trong lúc chấm. Với Inductive, nó so 52 điểm của từng WAV giữa thư mục gốc, lượt đổi nhãn thật, lượt bỏ nhãn, và lượt chấm WAV riêng. Nó chấm thêm Online và Batch, kiểm tra toàn bộ đối tượng đã nạp và SHA-256 của checkpoint cùng manifest trước và sau từng lượt.

```bash
python bai4/research/final_audit.py --model <final_model.joblib> --test-dir <thu-muc-WAV-co-nhan> --output-dir <thu-muc-audit>
```

Đợt đối soát trên Windows CPU dùng 104 WAV đã qua smoke test. Đổi hoặc bỏ toàn bộ nhãn thật giữ nguyên nhãn dự đoán và cả 52 điểm mỗi WAV. Chấm riêng từng WAV cho cùng điểm như khi chấm cả thư mục, với sai lệch tuyệt đối lớn nhất bằng 0. CLI cũng đọc lại `T/T01.wav` dưới tên `clip.wav` và tái lập đúng MFCC, điểm và nhãn. CLI mặc định chọn Inductive R05-A1 và thực hiện 0 lần fit affine. Online thực hiện 24 lần fit affine, áp dụng cho 88 WAV. Batch thực hiện 2 lần fit affine, áp dụng cho 104 WAV. Cả ba chế độ giữ nguyên đối tượng checkpoint đang nạp và SHA-256 của checkpoint cùng manifest. [Kết quả đối soát](../outputs/research/final/audit/windows/audit.json).

## F03 · Bốn đóng góp chính

| Đóng góp | Bằng chứng và phạm vi |
| --- | --- |
| Speaker Adaptation | R05-B3 dùng block fMLLR và pseudo-label. Ở Batch, tăng 18/1.040 mẫu đúng so với V12-D1, từ 90,48% lên 92,21%, tức +1,73 điểm phần trăm. Giữ thứ tự dữ liệu cho đánh giá Online và báo riêng Inductive. [R05](R05.md) |
| Acoustic State Clustering | R02-S4 Hard Tying lưu tham số chung theo chỉ mục, giảm 34,5% kích thước checkpoint nén, từ 1,430 MB xuống 0,937 MB. Accuracy giảm từ 90,48% xuống 89,52%. Covariance Sharing S1 đạt 90,67%. [R02](R02.md) |
| Confidence-Aware Local Experts | R03-D4 dùng confidence gate và margin tối thiểu. Sửa đúng 3 WAV, làm sai 1 WAV baseline đúng, tăng từ 941 lên 943 mẫu đúng. Graph và expert học trên speaker training OOF. [R03](R03.md) |
| Differentiable HMM Engine | R04 triển khai Forward log-space có gradient qua emission và chuyển trạng thái. Kiểm chứng bằng liệt kê đường đi, sai phân hữu hạn và đối chiếu từng WAV. Đây là hạ tầng tái sử dụng trong R08, nơi MFCC và tham số GMM được giữ cố định khi học residual. [R04](R04.md) · [R08](R08.md) |

Các kết quả âm tính đưa vào ablation. DTW reranking được chọn trong R01 ở dưới V12-D1. Fine-tuning R04 không vượt V12-D1. R06 giữ hoặc giảm Top-1 khi chọn duration nested. R07 L2 cải thiện word head nhưng giảm 2,21 điểm phần trăm ở Inductive GMM–HMM. R08 sửa thêm 3 WAV so với V12-D1 Inductive, và thấp hơn R05-A1 2 WAV. [R01](R01.md) · [R04](R04.md) · [R06](R06.md) · [R07](R07.md) · [R08](R08.md).
