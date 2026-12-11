# Bài 4 · Thực nghiệm nhận dạng từ rời

[Kết quả của lượt chạy đủ năm fold](RESULTS.md).

[R01 · DTW multi-prototype và reranking](R01.md).

[R02 · Gom cụm trạng thái và chia sẻ tham số GMM–HMM](R02.md).

[R03 · Expert cục bộ cho từ dễ nhầm](R03.md).

[R04 · Fine-tuning GMM–HMM khả vi](R04.md).

[R05 · Thích nghi người nói và định tuyến bank](R05.md).

[R06 · Mô hình hóa thời lượng từ và trạng thái](R06.md).

[R07 · Residual MFCC Adapter và cross-speaker contrastive learning](R07.md).

[R08 · Hiệu chỉnh emission của Neural–GMM–HMM](R08.md).

[F01–F03 · Tích hợp, refit và bàn giao mô hình Bài 4](FINAL.md).

[Bàn giao thi Bài 4 · V10 Inductive](EXAM_V10.md).
[M01–M04 · Đối chiếu kỹ thuật trên baseline V12 và V10](MIGRATION.md).

## P01 · Đối soát V0–V13

Hai notebook ở thư mục [bai4](..) là khung của bài. Các phiên bản đã triển khai nằm trong [kien](../kien). Chọn kernel Python của Bài 4 và mở notebook huấn luyện tương ứng. Các đầu vào/đầu ra dưới đây là của notebook gốc. Chạy notebook test tương ứng với mô hình đã refit sau khi có dữ liệu test. V0 có thêm CLI `python bai4/kien/train.py` và `python bai4/kien/word_test.py --help`.

| Phiên bản | Điểm Top-1 đã lưu trên 1.040 WAV | Phương pháp và cách chạy |
| --- | ---: | --- |
| V0 | 776/1.040 · 74,62% | [train.ipynb](../kien/train.ipynb), [test.ipynb](../kien/test.ipynb). MFCC39, ngưỡng cắt cố định, chuẩn hóa toàn cục, lưới GMM–HMM. |
| V1 | 821/1.040 · 78,94% | [train_v1.ipynb](../kien/train_v1.ipynb). Adaptive VAD theo RMS. Notebook huấn luyện chạy lại đối chứng V0 nếu thiếu. Suy luận bằng [test.ipynb](../kien/test.ipynb) và trỏ đến gói V1. |
| V2-C | 850/1.040 · 81,73% | [train_v2.ipynb](../kien/train_v2.ipynb), [test_v2.ipynb](../kien/test_v2.ipynb). So MFCC, log-energy và weighted CMN. Đọc kết quả V1. |
| V3 | 859/1.040 · 82,60% | [train_v3.ipynb](../kien/train_v3.ipynb), [test_v3.ipynb](../kien/test_v3.ipynb). So sàn phương sai, số vòng EM và điều kiện kết thúc. Dùng V2-C làm đối chứng. |
| V4-Both | 899/1.040 · 86,44% | [train_v4.ipynb](../kien/train_v4.ipynb), [test_v4.ipynb](../kien/test_v4.ipynb). Hai bản đổi tốc độ và một bản chèn nền nhiễu cho train. Đọc recipe V3. |
| V5 | 895/1.040 · 86,06% | [train_v5.ipynb](../kien/train_v5.ipynb), [test_v5.ipynb](../kien/test_v5.ipynb). VTLN trên nền V4-Both. |
| V6 | 894/1.040 · 85,96% | [train_v6.ipynb](../kien/train_v6.ipynb), [test_v6.ipynb](../kien/test_v6.ipynb). Bù phổ nhiễu trước MFCC trên nền V4-Both. |
| V7 | 899/1.040 · 86,44% | [train_v7.ipynb](../kien/train_v7.ipynb), [test_v7.ipynb](../kien/test_v7.ipynb). fMLLR chỉ dịch, so với/mang theo gói V4. |
| V8 | 905/1.040 · 87,02% | [train_v8.ipynb](../kien/train_v8.ipynb), [test_v8.ipynb](../kien/test_v8.ipynb). Trộn điểm HMM gốc với HMM VTLN, dùng đối chứng V4. |
| V9 | 901/1.040 · 86,63% | [train_v9.ipynb](../kien/train_v9.ipynb), [test_v9.ipynb](../kien/test_v9.ipynb). Discriminative HMM theo MMI, khởi tạo bằng huấn luyện sinh của V4. |
| V10 | 915/1.040 · 87,98% | [train_v10.ipynb](../kien/train_v10.ipynb), [test_v10.ipynb](../kien/test_v10.ipynb). Lưới số trạng thái theo từ, số Gaussian, cách khởi tạo. Cache MFCC trước CMN và đối chứng V4. |
| V11 | 938/1.040 · 90,19% | [train_v11.ipynb](../kien/train_v11.ipynb), [test_v11.ipynb](../kien/test_v11.ipynb). Chuẩn hóa MFCC theo speaker folder. Dùng cache V4 và cấu hình HMM từ V10. |
| **V12** | **941/1.040 · 90,48%** | [train_v12.ipynb](../kien/train_v12.ipynb), [test_v12.ipynb](../kien/test_v12.ipynb), [hướng dẫn Colab](../kien/V12_COLAB.md). CLI `word_v12.py` có `cache → pilot → pilot-report → grid → independent → report → refit → test`. Các chặng gốc đọc summary V4/V11 và cache. |
| V13 | 938/1.040 · 90,19% argmax, 1.000/1.040 · 96,15% gán một-một | [train_v13.ipynb](../kien/train_v13.ipynb), [test_v13.ipynb](../kien/test_v13.ipynb), [hướng dẫn Colab](../kien/V13_COLAB.md). CLI `word_v13.py` có `cache → score → report → refit → test`; dùng V11 hoặc V12 làm backbone tùy cấu hình. Điểm gán đã lưu dùng V11 và giả định mỗi từ xuất hiện tối đa một lần trong thư mục. |

Điểm trong bảng là số liệu lịch sử của nhóm. V12 là cấu hình kế thừa cho bài toán nhận dạng từng WAV, trong điều kiện được gom WAV không nhãn theo người nói để tính CMN như V11. V13 dùng thêm giả định về sự xuất hiện của từ ở mức cả thư mục. Mốc 86,44% là V4-Both dùng làm đối chứng cho các phiên bản sau.

Các mô-đun có thể dùng lại:

| Mã hiện có | Vai trò |
| --- | --- |
| [word_audio.py](../kien/word_audio.py) | Kiểm tra WAV, đọc nhãn, VAD, MFCC, trích đặc trưng ở train và test. |
| [word_v4.py](../kien/word_v4.py), [word_feature_cache.py](../kien/word_feature_cache.py) | Tăng cường train, cache MFCC39 thô và metadata theo fold, kiểm tra speaker của mẫu nhiễu. |
| [word_hmm.py](../kien/word_hmm.py) | Khởi tạo theo thời gian, GMM–HMM trái sang phải, chuẩn hóa toàn cục, EM và forward scoring. |
| [word_v10.py](../kien/word_v10.py), [word_lexicon.py](../kien/word_lexicon.py) | Công thức chọn số trạng thái theo số âm vị và độ dài train. |
| [word_v11.py](../kien/word_v11.py), [word_v12.py](../kien/word_v12.py) | CMN theo folder, KMeans theo speaker, MAP mean-only, tính ma trận điểm và quyết định D1. |
| [word_evaluation.py](../kien/word_evaluation.py) | Đánh giá Top-1, confusion và thống kê EM cũ. Lớp nghiên cứu nhận ma trận 52 điểm để bổ sung Top-K, margin và chẩn đoán theo nhóm. |

[v12.py](v12.py) nối các hàm sẵn có bằng cấu hình đã chọn, giữ ba bộ HMM của từng fold và điểm từng bộ. [run.py](run.py) điều phối dữ liệu, cache và chấm các phương pháp. [errors.py](errors.py), [feature_analysis.py](feature_analysis.py) và [internals.py](internals.py) là phần phân tích mở rộng.

## P02 · Điều kiện đã khóa

- Corpus gồm đúng 1.040 WAV gốc, 52 nhãn và 20 speaker A–T. [dataset.sha256](dataset.sha256) khóa bản kê gồm tên, speaker, nhãn và SHA-256 của từng WAV cùng SHA-256 của `TextLabels.docx`. Runner ưu tiên `data/bai4/train` theo quy ước cũ. Có thể chọn thư mục train đúng bản bằng `--train`.
- [protocol.json](protocol.json) khóa năm tập validation `ABPR / DFIL / CNQS / EJMT / GHKO`, seed 42. Mỗi fold có 16 speaker train, 4 speaker validation. Train từ 832 WAV gốc cộng bản 0,9×, 1,1× và nhiễu nền 20 dB, tổng 3.328 chuỗi. Tiếng nền lấy từ người khác trong train của chính fold bằng `SeedSequence([42, fold])`. Validation có 208 WAV gốc.
- MFCC lấy ở 16 kHz sau adaptive RMS VAD và pre-emphasis 0,97. Khung 25 ms, bước 10 ms, FFT 512 điểm, 40 dải Mel, 13 hệ số và hai bậc sai phân. Cache dùng MFCC39 trước CMN. V12 trừ mean cả 39 chiều theo speaker và loại bản tăng cường ở train. Với validation, CMN dùng WAV không nhãn theo folder, mặc định từ 5 WAV. Folder nhỏ dùng thống kê pooled của lô test nếu đủ 5, rồi dùng thống kê train khi lô nhỏ hơn 5. `StandardScaler` chỉ fit từ train.
- V12 dùng R3, `max(3, min(3 × số_âm_vị + 4, floor(T_min_train/2)))`, 2 Gaussian đường chéo mỗi trạng thái, chia đều chuỗi theo thời gian để khởi tạo, tách mean ±0,2 độ lệch chuẩn, xác suất khởi tạo 0,8 ở lại và 0,2 tiến, trạng thái cuối hấp thụ. EM tối đa 60 vòng với sàn phương sai 0,05. KMeans 2 cụm từ mean C1–C12 của WAV gốc train. MAP chỉ cập nhật mean, τ=50, 1 vòng. D1 chọn từ có log-likelihood forward cao nhất trên ba bộ. Forward cộng trên mọi trạng thái kết thúc.
- Accuracy tính chung trên các dự đoán ngoài fold là chỉ số chính. Macro-F1 giữ cả 52 nhãn, Top-3/Top-5 và theo speaker là chỉ số phụ. Đo thời gian fit thực trên fold, thời gian tính điểm và WAV-to-score, cùng kích thước checkpoint nén. WAV-to-score đo cả đọc WAV, MFCC/VAD, CMN và tính ma trận điểm sau khi làm ấm thư viện, theo lô 208 WAV. Tin cậy các so sánh thời gian khi dùng cùng môi trường và mức song song.
- Năm fold A–T đã tham gia chọn V12 trong lịch sử. Dùng chúng để chẩn đoán và so sánh có kiểm soát. Để bảo vệ kết luận sau nhiều vòng chọn phương pháp, giữ kín tập test chính thức của giảng viên. Nếu cần chọn cấu hình và ước lượng hiệu quả trên A–T, dùng outer split theo speaker, tune bằng inner folds chỉ từ outer-train, rồi chấm outer fold một lần. Bản runner hiện tại chạy năm fold cố định.

## Chạy và nối phương pháp

Chuẩn bị kernel Bài 4 theo quy ước repo bằng `bash setup.sh bai4`, rồi cài phụ thuộc nghiên cứu bằng Python của môi trường đó:

```powershell
bai4/.venv/Scripts/python.exe -m pip install -r bai4/research/requirements.txt
bai4/.venv/Scripts/python.exe bai4/research/run.py all --jobs 8 --dtw-per-word 20
```

Trên Linux dùng `bai4/.venv/bin/python`. Nếu môi trường do `uv` tạo chưa có pip, dùng `uv pip install --python <python-của-bai4> -r bai4/research/requirements.txt`. Lệnh `--help` liệt kê các chặng `prepare`, `fit`, `inference`, `internals`, `errors`, `features`. `--folds 1` hữu ích để kiểm tra một fold. Các báo cáo của một phần fold có tên thư mục riêng. `--dtw-per-word 20` tính toàn bộ, mặc định lấy 4 WAV/từ bằng seed 42 để chạy nhanh.

P07 dùng một mô-đun Python do nhóm thêm trong `bai4/research` và truyền tên mô-đun qua `--method`. Mô-đun khai báo `NAME`, `SOURCE_FILES` chứa các tệp mã phụ thuộc, `fit(train, protocol, jobs)` trả về dữ liệu có thể lưu bằng joblib và `score(model, validation)` trả về dict chứa `scores` kích thước N × 52 theo mã từ 01–52. Tách tham số của phương pháp vào bản cấu hình riêng truyền bằng `--protocol`. Giữ khóa về tập dữ liệu, fold và seed ở trên. Runner giữ nhãn validation để chấm, còn phương thức `score()` nhận đặc trưng, mã người nói, thư mục và tên clip ẩn mã từ. Bật chặng P06 cho mô hình HMM tương thích giao diện `banks`, `input_features`, `common.scaler` và ma trận `bank_scores` như adapter V12. Thống kê EDA fit trên toàn bộ corpus dành cho phân tích mô tả.

## P03–P06 · Đầu ra và cách đọc

Đầu ra mặc định ở `bai4/outputs/research` và được Git bỏ qua. `features/<id>` giữ cache MFCC của năm fold, tập refit riêng và bản kê dữ liệu. `runs/<id>/foldN` giữ model, log-likelihood và thời gian, với dấu vết fold, tệp và người cho nhiễu. ID cache tách theo dữ liệu, mã tiền xử lý, thư viện và cấu hình. ID lượt huấn luyện thêm phương pháp, mã và siêu tham số. Chỉ nạp checkpoint joblib do nhóm tạo trong môi trường tin cậy.

- **P04** `errors/folds-.../` có Top-K, macro-F1, margin Top-1–Top-2 và điểm từ đúng trừ đối thủ mạnh nhất. Có bảng theo speaker, độ dài, số âm vị, ma trận 52 × 52 và đồ thị lỗi có hướng. Độ dài dùng số khung MFCC sau VAD nhân 10 ms. Số âm vị lấy từ `word_lexicon.py`.
- **P05** `features/<id>/eda/dtw.../` có phân vị từng hệ số MFCC, so sánh khoảng cách của ba loại cặp từ/speaker, PCA và UMAP của vector mean/std MFCC39, cùng ma trận DTW và chỉ số silhouette theo từ, speaker, âm đầu, âm chính, thanh điệu. DTW dùng khoảng cách Euclid của frame đã scale cho EDA, chia tổng chi phí đường đi cho số frame của WAV dài hơn.
- **P06** `internals/folds-.../foldN/parameters.npz` lưu mean và covariance đường chéo theo `state × mixture × 39`, trọng số mixture, transition, xác suất bắt đầu của từng từ trong cả ba bộ. `frames.npz` lưu Viterbi, posterior, emission log-likelihood mức trạng thái, điểm forward và Viterbi. `offsets` trỏ đến các frame của một WAV. Chỉ số state bắt đầu từ 0, cột dư đánh dấu NaN. Ba kênh gồm HMM chung của từ thật, bộ có điểm tốt nhất cho từ thật và bộ suy luận chọn cho từ dự đoán. Nhãn thật chỉ dùng sau khi đã tính điểm.
- `state_occupancy.csv`, `state_summary.csv` và `duration_events.csv` cho phép kiểm tra trạng thái ít dùng. Phân phối thời lượng tách các đoạn cuối bị kiểm duyệt phải vì Viterbi được phép dừng trước trạng thái cuối. `cross_word_neighbors.csv` tìm trạng thái từ khác gần nhất trong từng fold ở bộ chung, bằng KL đối xứng của Gaussian đường chéo xấp xỉ hai thành phần theo moment. Khoảng cách nhỏ cung cấp ứng viên chia sẻ. Muốn đo tác động việc chia sẻ Gaussian cần thí nghiệm trên cùng protocol.
- `train_frames.npz` giữ Viterbi, posterior, emission và điểm forward của HMM chung ứng với từ đúng trên train, kể cả bản tăng cường, với mã `copy_type` để phân biệt các bản có chung đường dẫn. Cache này dành cho phương pháp cần học từ alignment trên train. `frames.npz` là cache validation của cùng fold.
