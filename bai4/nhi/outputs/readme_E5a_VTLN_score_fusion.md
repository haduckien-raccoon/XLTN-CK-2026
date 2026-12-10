# E5a · + VTLN Score Fusion

Bài 4 · Nhóm 12 · Nhánh `nhi/` · Nhận dạng không phụ thuộc người nói (SI), v14 kế hoạch v1

**E5a đạt 88,37% Top-1 (919/1.040 WAV) trên Nested CV theo người nói**, tăng 13 WAV đúng (+1,25 điểm phần trăm) so với E0-V10 trên cùng phân hoạch. Toàn bộ mức tăng ròng đến từ nhóm giọng F0 trầm. Cấu hình E5a được chọn riêng trong từng fold và bật VTLN ở 3/5 fold. Gói bàn giao huấn luyện lại trên 20 người chọn `w=0`, nên khi chạy gói này chỉ có nhánh MFCC thường + SAT MAP. Kết quả test chính thức của giảng viên chưa có trong hồ sơ. [Tổng quan Bài 4](../../TONG_HOP_PHUONG_PHAP_BAI4.md) · [Kết quả v1](si_v14/RESULTS_SI.md) · [Cấu hình đã lưu](si_v14/summary.json)

## 1. Kiến trúc và tiền xử lý

| Thành phần | Cách triển khai |
| --- | --- |
| Bài toán | Phân lớp từ đơn tiếng Việt, mỗi WAV chứa một từ. Đầu ra là 52 điểm theo thứ tự `VC001–VC052`, mã có điểm cao nhất và danh sách Top-5. |
| Dữ liệu train | 20 người nói `A–T` × 52 từ = 1.040 WAV. `TextLabels.docx` ánh xạ mã từ sang tên tiếng Việt. Nhóm F0 cao `ABCDEFHLPT` và nhóm F0 trầm `GIJKMNOQRS` có 520 WAV mỗi nhóm. Phân nhóm F0 dùng để chia fold và phân tích kết quả. |
| Tiền xử lý | Đọc mono ở 16 kHz, trừ DC, cắt vùng tiếng nói bằng VAD thích nghi theo RMS. Ước lượng nền từ hai đầu WAV (tối đa 150 ms mỗi đầu), dùng hai ngưỡng nền +12/+7 dB kết hợp ngưỡng theo đỉnh, gộp ngắt ≤120 ms và giữ biên 30 ms. Khi VAD không tìm được vùng hợp lệ, dùng `trim` 30 dB. Sau đó chuẩn hóa đỉnh và tiền nhấn 0,97. |
| MFCC 39 chiều | Cửa sổ Hamming 25 ms, bước 10 ms, FFT 512 điểm, 40 bộ lọc Mel từ 0 Hz ở cả năm cấu hình E5a được chọn. Ghép 13 MFCC tĩnh (giữ C0), 13 Δ và 13 ΔΔ, độ rộng delta 9 khung. Weighted CMN tác động lên C1–C12 tĩnh, ưu tiên khung có biến thiên cepstrum lớn. Hệ số được chọn là 0,25 hoặc 0,5 theo fold. |
| GMM–HMM theo từ | Mỗi bộ mô hình có 52 HMM trái sang phải, bắt đầu ở trạng thái đầu, chỉ tự lặp hoặc tiến một trạng thái. R3 đặt `S = clip(3n_phon + 4, 3, floor(T_min/2))`, với `n_phon` từ bảng âm vị và `T_min` là độ dài chuỗi train ngắn nhất của từ trong lần fit. Gói refit có 7–16 trạng thái/từ. |
| Huấn luyện âm học | Mỗi trạng thái có 2 Gaussian hiệp phương sai đường chéo. Khởi tạo bằng phân đoạn đều theo thời gian và tách Gaussian. `StandardScaler` fit trên các khung thuộc tập fit của từng nhánh. Baum–Welch/EM chạy tối đa 60 vòng, sàn phương sai 0,05. Điểm forward cộng xác suất qua mọi trạng thái kết thúc hợp lệ theo topology. |
| SAT và MAP | Với cấu hình bật SAT, trừ dịch chuyển của 13 hệ số tĩnh theo từng cặp người nói train và loại bản tăng cường. Từ các WAV gốc ở train, học prior GMM 2 thành phần cho độ dịch. Khi suy luận, MAP ước lượng độ dịch của chính WAV trên hợp các danh sách Top-K của các thành phần prior rồi chấm lại các ứng viên, giữ cố định tham số HMM. |
| Bộ mô hình theo cụm | Một số fold chọn thêm hai bộ mô hình thích nghi MAP từ bộ chung, dựa trên hai cụm K-means học từ trung bình C1–C12 của người nói train. Khi chấm lấy điểm lớn nhất theo từng lớp qua các bộ mô hình. Gói refit đặt `bank_tau=0` và chỉ lưu bộ chung. |

Các giá trị VAD, fmin, delta và CMN trong bảng mô tả cấu hình thực tế của E5a. V10 đã khảo sát quy tắc số trạng thái và `nMixes ∈ {1,2,3}` trên fold cũ. Nested CV của v14 kế thừa R3 và cố định `nMixes=2` khi khảo sát các khối E1–E5. [Mã frontend](../si_frontend.py) · [Mã VAD và MFCC](../../kien/word_audio.py) · [Mã R3 và lưới V10](../../kien/word_v10.py) · [Mã huấn luyện HMM](../si_hmm.py) · [Mã SAT/MAP](../si_sat.py) · [Mã phân cụm](../si_banks.py) · [Số trạng thái 52 từ](si_v14/refit/states_by_word.csv)

## 2. Pipeline VTLN Score Fusion

VTLN (Vocal Tract Length Normalization) uốn trục tần số của bộ lọc Mel để bù khác biệt phổ giữa các giọng. E5a giữ cả điểm từ đặc trưng thường và điểm từ đặc trưng đã uốn khi cấu hình chọn `w>0`. [Mã uốn bộ lọc Mel](../../kien/word_v5.py)

```mermaid
flowchart LR
    A["Một WAV, mono 16 kHz"] --> B["VAD, tiền nhấn, phổ công suất"]
    B --> C["Mel thường → MFCC 39D"]
    C --> D["Chấm 52 từ bằng nhánh thường"]
    D --> E["Top-3 của WAV"]
    B --> F["Thử 13 hệ số uốn trục Mel"]
    E --> F
    F --> G["Chọn alpha bằng bộ GMM–HMM chung của nhánh thường"]
    G --> H["MFCC đã uốn → chấm 52 từ bằng nhánh VTLN"]
    D --> I["Trộn điểm đã chia số khung"]
    H --> I
    I --> J["Top-1 và Top-5"]
```

Sơ đồ áp dụng khi `w>0`. Với `w=0`, hệ thống xếp hạng trực tiếp bằng điểm nhánh thường. Mỗi nhánh áp dụng CMN, scaler và SAT/MAP nếu cấu hình bật các bước tương ứng. [Mã fit và suy luận](../si_stack.py)

| Bước | Cách làm |
| --- | --- |
| Fit nhánh thường | Tăng cường WAV train rồi fit bộ GMM–HMM trên MFCC với `α=1`. Bộ chung của nhánh này đồng thời dùng để chọn `α`. |
| Fit nhánh VTLN | Với mỗi WAV gốc thuộc tập fit, chọn một `α` bằng điểm của lớp đúng đã biết ở train. Dùng lại hệ số đó cho các bản tăng cường của WAV, trích MFCC qua bộ lọc Mel đã uốn và fit nhánh GMM–HMM riêng. |
| Chọn `α` khi suy luận | Lấy Top-3 giả thuyết từ nhánh thường của chính WAV. Thử 13 giá trị `α` từ 0,88 đến 1,12, cách nhau 0,02. VTLN uốn vị trí các điểm gãy của bộ lọc Mel bằng hàm tuyến tính ba đoạn. Bộ chung của nhánh thường chọn `α` tối đa hóa log-likelihood/khung tốt nhất trên Top-3 sau khi trừ phạt `0,15 × ((α−1)/0,05)²`. Nếu có prior SAT, phép chọn `α` xét các tâm bias prior. |
| Trộn và xếp hạng | Dùng `α` đã chọn để chấm đủ 52 từ bằng nhánh VTLN. Với từ `c`, tính `score(c) = (1−w) × s_thường(c)/T_thường + w × s_VTLN(c)/T_VTLN`. `s` là điểm nhánh trước chuẩn hóa và `T` là số khung tương ứng. Sắp giảm dần để lấy Top-1 và Top-5. Top-3 chỉ giới hạn bước chọn `α`. |

[Triển khai chọn α và hợp điểm](../si_stack.py) · [Bộ lọc Mel uốn tần số](../../kien/word_v5.py) · [Kế hoạch v1 và tài liệu tham chiếu](../../Huong_phat_trien/CODEX_PLAN_bai4_SI.md)

## 3. Train, validation, refit và test

| Giai đoạn | Dữ liệu và quy tắc |
| --- | --- |
| Inner CV · chọn cấu hình | Với mỗi outer fold, chia 16 người còn lại thành 4 inner fold. Mỗi lượt fit trên 12 người (624 WAV gốc), validation 4 người (208 WAV). Các fold đều cân bằng số người F0 cao/trầm. Chọn theo số WAV đúng cộng qua 4 inner fold, hòa thì dùng thứ tự độ phức tạp trong mã. Ở E5a, mỗi fold thử lại cấu hình E4 làm ứng viên `w=0` cùng `w ∈ {0,20; 0,35; 0,50}`. |
| Augmentation · chỉ tập fit | Tạo bản thay đổi tốc độ bằng resampling và bản trộn nền từ người nói khác thuộc chính split fit, lấy clip nền 300 ms ngoài biên VAD. E4 khảo sát lịch tốc độ mở rộng, nhiễu toàn dải 10/15/20 dB và nhiễu thông thấp 150 Hz ở 20 dB. Các cấu hình E5a đã chọn đều dùng nhiễu toàn dải 20 dB. WAV validation và test được chấm ở dạng gốc. |
| Outer CV · đánh giá | Seed chia nhóm 42. Lần lượt giữ `AFGN`, `BHIO`, `CLJQ`, `DPKR`, `ETMS`, mỗi fold 4 người (2 cao + 2 trầm, 208 WAV). Fit lại cấu hình inner trên 16 người (832 WAV gốc) rồi chấm 4 người giữ lại. Gộp 5 fold thành 1.040 dự đoán out-of-fold (OOF) cho mỗi bước. |
| Chọn quy trình | Cổng outer yêu cầu compliance đạt, số đúng ròng tăng so với E0, ít nhất 3/5 fold giữ hoặc tăng và nhóm F0 cao giảm tối đa 1 WAV. E5a qua cổng và hòa 919 WAV với E5b nên được chọn trước theo thứ tự các bước. |
| Refit · tạo gói triển khai | Đếm số lần mỗi cấu hình được chọn qua 5 lượt inner. Năm cấu hình đầy đủ được chọn 1 lần mỗi cấu hình, nên dùng thứ tự độ phức tạp trong mã để phá hòa. Gói thu được dùng VAD thích nghi, fmin 0 Hz, delta 9, CMN 0,5, tốc độ 0,85/0,90/1,10/1,20, nhiễu 20 dB, SAT MAP `τ=0,5`, `K=3`, 2 vòng, `bank_tau=0`, `vtln_weight=0`, `mmi=false`. Fit trên toàn bộ 20 người và 6.240 chuỗi (1 gốc + 4 tốc độ + 1 nhiễu cho mỗi WAV). |
| Test · dự đoán rồi chấm | Nạp gói đã refit, chạy `predict_one` độc lập cho từng WAV. Ghi `predictions.csv` trước. Sau đó đọc mã từ trong tên tệp và bảng nhãn Word để tính accuracy, xuất `test_predictions.csv`, `test_summary.json` và ma trận 52×52 dưới dạng CSV/PNG. |

`predict_one` dùng nội dung của một WAV và tham số đã đóng gói. Nhãn người nói chỉ dùng lúc fit, phân hoạch và tổng hợp kết quả. Kiểm tra SI của gói refit dùng 40 WAV từ 20 người, xáo theo seed 42/43/44 và đổi cả tên tệp lẫn thư mục. Chênh lệch lớn nhất của 52 điểm là **0,0**. Năm gói E5a trong outer cũng đạt kiểm tra, mỗi gói trên 40 WAV thuộc 4 người giữ lại. [Phân hoạch](si_v14/protocol_si.json) · [Lượt thử inner](si_v14/nested/inner_trials.csv) · [Audit outer](si_v14/nested/audit.json) · [Compliance refit](si_v14/refit/compliance.json) · [Mã CV](../si_cv.py) · [Mã chấm điểm](../si_evaluation.py)

## 4. Kết quả thực nghiệm

### Bảng so sánh trên cùng 5 outer fold cân bằng F0

| Bước | Thay đổi được khảo sát ở inner | Đúng/1.040 | Top-1 | F0 cao /520 | F0 trầm /520 | Δ số đúng so với E0 | ms/WAV |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0-V10 | Đối chứng R3-M2-split | 906 | 87,12% | 516 | 390 | 0 | 8,84 |
| E1 | VAD, fmin, delta và CMN | 911 | 87,60% | 517 | 394 | +5 | 9,95 |
| E2 | SAT và MAP bias theo WAV | 899 | 86,44% | 516 | 383 | −7 | 18,44 |
| E3 | Thêm bộ mô hình thích nghi theo cụm train | 905 | 87,02% | 516 | 389 | −1 | 29,28 |
| E4 | Mở rộng tăng cường tốc độ và nhiễu | 915 | 87,98% | 516 | 399 | +9 | 27,34 |
| **E5a** | **Thử hợp điểm VTLN** | **919** | **88,37%** | **516** | **403** | **+13** | **53,95** |
| E5b | Thử thêm Light MMI | 919 | 88,37% | 516 | 403 | +13 | 51,27 |

### Kết quả từng fold và trọng số thực tế

| Outer fold | E0 /208 | E4 /208 | E5a /208 | `w` E5a | E5a − E4 | E5a − E0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AFGN` | 188 | 188 | 188 | 0,20 | 0 | 0 |
| `BHIO` | 160 | 161 | 165 | 0,50 | +4 | +5 |
| `CLJQ` | 185 | 187 | 187 | 0,20 | 0 | +2 |
| `DPKR` | 179 | 182 | 182 | 0 | 0 | +3 |
| `ETMS` | 194 | 197 | 197 | 0 | 0 | +3 |
| **Tổng** | **906** | **915** | **919** | **3/5 bật VTLN** | **+4** | **+13** |

- **So với E4**, E5a tăng ròng 4 WAV (+0,38 điểm phần trăm), với 9 WAV từ sai thành đúng và 5 WAV từ đúng thành sai. Mức tăng ròng nằm ở fold `BHIO`. So với E0-V10, các con số tương ứng là 26 sửa đúng, 13 sai mới và +13 ròng. McNemar hai phía theo từng WAV cho E5a so với E0 có `p=0,05325`, cao hơn ngưỡng 0,05. [OOF từng WAV](si_v14/nested/oof.csv) · [Chỉ số outer](si_v14/nested/metrics.csv) · [Trọng số theo fold](si_v14/nested/audit.json)
- **Nhóm F0 trầm** tăng từ 390/520 (75,00%) lên 403/520 (77,50%). Nhóm F0 cao giữ 516/520 (99,23%). Trong nhóm trầm, K tăng 35→38/52, O tăng 40→45/52, còn I giữ 19/52. Top-3 của E5a đạt **96,25%**, Top-5 **97,60%**. **53,95 ms/WAV** là thời gian trung bình chấm outer của các cấu hình theo fold, gần gấp đôi E4 trong lần chạy này. [Chỉ số outer](si_v14/nested/metrics.csv)
- **Ma trận nhầm lẫn OOF** có 919 mẫu trên đường chéo và 121 lỗi. Cặp có nhiều lỗi theo một chiều nhất là `VC038 Một → VC041 Bốn` (4 WAV). Cặp `VC016 To ↔ VC050 O` nhầm 3 WAV mỗi chiều. Hàng là nhãn thật, cột là nhãn dự đoán. [Ma trận OOF PNG](si_v14/nested/validation_confusion.png) · [Ma trận OOF CSV](si_v14/nested/validation_confusion.csv) · [Dự đoán OOF E5a](si_v14/nested/validation_predictions.csv)

### Các lượt đánh giá cho cấu hình bàn giao

| Phép đo | Kết quả | Dùng để trình bày |
| --- | ---: | --- |
| Nested outer cân bằng F0 | **919/1.040 · 88,37%** | Kết quả chính của **quy trình E5a**, với cấu hình chọn riêng theo inner của từng fold. |
| 5 fold cũ `ABPR / DFIL / CNQS / EJMT / GHKO` | **914/1.040 · 87,88%** | Đánh giá lại cấu hình cố định `w=0`, fit lại trong từng fold. E0-V10 cùng split đạt 915/1.040 (87,98%). |
| Chạy thử notebook giữ riêng `ABPR` | **197/208 · 94,71%** | Kiểm tra đọc, dự đoán và chấm nhãn trên 4 người giữ lại, dùng gói fit trên 16 người. |
| Test chính thức của giảng viên | **Chưa có số liệu** | Chạy gói refit 20 người trên WAV của giảng viên và ghi số liệu vào báo cáo sau khi chấm. |

[Số liệu fold cũ](si_v14/final_old/metrics.csv) · [Smoke test ABPR](si_v14/smoke_abpr/test_summary.json) · [Log chạy thử](si_v14/smoke_abpr/scored.log) · [Mô hình refit](si_v14/refit/model_plan_v1.joblib)

## 5. Chạy lại hoặc kiểm thử gói hiện có

- **Chạy lại kế hoạch v1** từ thư mục gốc repo, trong môi trường Bài 4 đã cài theo `setup.sh`. Có thể truyền `--train-dir` và `--label-docx` khi dữ liệu nằm ở vị trí khác. CLI sẽ ghi các kết quả v1 và huấn luyện lại gói refit vào đường dẫn dưới đây. [CLI v1](../si_run.py) · [Thiết lập môi trường](../../../setup.sh)

  ```bash
  bai4/.venv/bin/python bai4/nhi/si_run.py train \
    --output-dir bai4/nhi/outputs/si_v14 \
    --model bai4/nhi/outputs/si_v14/refit/model_plan_v1.joblib
  ```

- **Kiểm thử với WAV mới** bằng `test_v14.ipynb`. Trong ô cấu hình, đặt `MODEL_FILE = NHI_DIR / "outputs/si_v14/refit/model_plan_v1.joblib"`, `TEST_OUTPUT = NHI_DIR / "outputs/si_v14/test"` và đặt `TEST_DIR` tới thư mục WAV của giảng viên. Đặt `LABEL_DOCX` tới tệp nhãn tương ứng nếu cần. Runtime của notebook hỗ trợ nạp gói v1. Cấu hình mặc định của notebook test và notebook train hiện trỏ tới kế hoạch v2. [Notebook test](../test_v14.ipynb) · [Mã nạp gói](../si_v2/runtime.py) · [Notebook train v2](../train_v14.ipynb)

## 6. Nội dung đưa vào báo cáo và slide

| Phần | Nội dung nên trích | Nguồn |
| --- | --- | --- |
| Kiến trúc | Sơ đồ hai nhánh, MFCC 39D, 52 GMM–HMM, số trạng thái theo R3. Giải thích chọn `α` từ từng WAV và nội suy điểm theo `w`. Ghi `w=0` bên cạnh cấu hình bàn giao. | Sơ đồ ở mục 2 · [Mô hình và cấu hình refit](si_v14/summary.json) |
| Thiết kế thực nghiệm | Sơ đồ `20 người → outer 16/4 → inner 12/4 → refit 20 → test của giảng viên`. Nêu kiểm soát người nói cho nhiễu và dự đoán độc lập từng WAV. | [Phân hoạch](si_v14/protocol_si.json) · [Audit](si_v14/nested/audit.json) · [Compliance](si_v14/refit/compliance.json) |
| Kết quả | Dùng bảng E0/E4/E5a và bảng 5 fold. Nêu 88,37% Top-1 trên nested CV, +13 WAV so với E0 và +4 WAV so với E4. Ghi số lượng nhóm F0 và thời gian đo theo outer. | [Chỉ số CV](si_v14/nested/metrics.csv) · [Lượt thử siêu tham số](si_v14/nested/inner_trials.csv) |
| Hình bắt buộc | Dùng ma trận 52×52 của E5a với chú thích “Nested outer OOF”. Biểu đồ EM hiển thị lịch log-likelihood của 52 HMM thuộc nhánh thường ở gói refit 20 người. Thêm ma trận test chính thức sau khi có dữ liệu. | [Ma trận OOF](si_v14/nested/validation_confusion.png) · [Biểu đồ EM 52 từ](si_v14/refit/em_log_likelihood.png) · [Dữ liệu EM](si_v14/refit/em_log_likelihood.csv) |
