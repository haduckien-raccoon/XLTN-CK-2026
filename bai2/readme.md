# Bài 2 · Nhận dạng nguyên âm bằng MFCC và K-means

| Phiên bản | Đặc trưng dùng để nhận dạng | Mô hình do notebook xuất |
| --- | --- | --- |
| `v0` (bản gốc) | 13 hệ số MFCC từ c0 đến c12 | `outputs/models/model_v0.npz` |
| `v1` (bản cải tiến) | 13 hệ số MFCC từ c1 đến c13. Bỏ c0 để giảm ảnh hưởng của âm lượng thu. | `outputs/models/model_v1.npz` |

Từ thư mục `bai2`, chạy [train_final.ipynb](train_final.ipynb) rồi [test_final.ipynb](test_final.ipynb). Cả hai phiên bản nhận dạng từng tệp độc lập. Notebook huấn luyện chọn K riêng cho từng bản bằng validation theo người nói và lưu lựa chọn vào `outputs/selection.json`. Notebook kiểm thử nạp hai mô hình rồi ghi kết quả vào `outputs/test/accuracy.csv`.

Cặp `train.ipynb` và `test.ipynb` ghi lại các thí nghiệm trước đây, với mã biến thể riêng. Khi chuyển từ cặp đó sang cặp `*_final.ipynb`, chạy lại từ bước huấn luyện vì hai luồng dùng chung một số đường dẫn kết quả.

## vowel_segmentation.py - Bài 2, Bước 1: phân đoạn nguyên âm / khoảng lặng.

Thuật toán (chọn từ notebook 02A, cấu hình "BT1 Original" / final_tuned): Dual-threshold
    1. Tiền xử lý : mono, float, giữ nguyên Fs, KHÔNG chuẩn hoá biên độ.
    2. Đặc trưng  : log-STE (dB) + spectral centroid chuẩn hoá theo Nyquist,
                      khung 25 ms, bước nhảy 15 ms.
    3. Ngưỡng     : với mỗi đặc trưng, histogram (96 bin) -> làm mượt Gauss (sigma=1)
                      -> chọn cặp đỉnh "prominent separated pair" M1 < M2
                      -> T = (W*M1 + M2)/(W + 1), W = 1.
                      Chiều của centroid (">" hay "<") tự suy ra từ chính file.
                      Khung là nguyên âm khi  E > T_E  AND  centroid (>|<) T_C.
    3b. Ngưỡng kép: khung > T_E là "lõi" chắc chắn là nguyên âm; mở rộng mỗi lõi ra hai
                      phía trong khi log-STE còn > T_low = M1 + alpha_low*(M2 - M1)
                      (bắt được phần khởi phát và đuôi tắt dần mà T_E ở giữa 2 mode bỏ sót).
    3c. Cumulative Boundary Validation (từ notebook 4, boundary_validate_from_bt2, không ZCR):
                      giữ nguyên mọi khung lõi (E > T_E); chọn lại onset trong [a - r, c_s] và
                      offset trong [c_e, b + r] (r = 250 ms) bằng argmax tổng tích luỹ
                      clip((E - T_on|off)/S, ±1.75), T_on = T_low + λ_on(T_E - T_low),
                      T_off = T_low + λ_off(T_E - T_low). Mặc định λ_on = 0, λ_off = 0.875:
                      onset nhận năng lượng yếu (khởi phát dốc), offset khắt khe hơn để cắt
                      đuôi vang/tắt dần sau khi nguyên âm đã hết. λ_off = 0 ~ bản v2.
    4. Hậu xử lý  : median filter (1 khung = tắt)
                      -> bỏ các đoạn quá ngắn (< min_speech_ms, gai nhiễu)
                      -> gộp các đoạn cách nhau < merge_gap_ms
                      -> mỗi file chỉ có 1 nguyên âm nên giữ đoạn có "khối năng lượng"
                         lớn nhất: sum(max(E - T_E, 0)).
    Fallback: nếu không còn đoạn nào, lấy đoạn dài nhất của mặt nạ thô; nếu vẫn không có,
    lấy toàn file và gắn status để kiểm tra tay.

    v2 (sửa lỗi trên dữ liệu thật): MẶC ĐỊNH TẮT cổng spectral centroid (use_centroid=False).
    Với nguyên âm thật, centroid thay đổi mạnh dọc thân nguyên âm (khởi phát /a/ sáng hơn,
    đuôi tắt dần tối hơn...), nên phép AND với ngưỡng centroid chỉ còn giữ lại một mẩu ở mép
    đầu hoặc mép cuối dù log-STE vẫn cao hơn T_E suốt cả nguyên âm. Bây giờ đoạn nguyên âm
    phủ trọn vùng log-STE vượt ngưỡng, kể cả khởi phát và đuôi tắt dần (ngưỡng kép, Chapter 6).

Đầu ra cho mỗi file: t_start, t_end (giây) của nguyên âm + biên 1/3 giữa
(mid_start, mid_end) để Bước 2 trích MFCC.

Dùng trong notebook:
    `from vowel_segmentation import VADConfig, segment_file, segment_dataset
    df = segment_dataset(BASE_DIR, out_dir="outputs/segmentation")`

Dùng từ dòng lệnh:
    `python vowel_segmentation.py --base-dir /media/thaonhi/D/MyUni/sem7/SpeechProcessing/XLTN-CK-2026/bai2/Dataset_vowels --out-dir outputs/segmentation --plot 12`
