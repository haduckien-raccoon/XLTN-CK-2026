# Kết quả thực nghiệm Bài 4

Lượt `v12-9a554d54b42a1a11f901`, cache `ce79ea8565fc2079beca`. Chạy bằng Python 3.12 trên WSL Ubuntu, với các phiên bản ở [requirements.txt](requirements.txt) và 12 tiến trình lúc fit. Báo cáo này dùng toàn bộ 1.040 WAV gốc A–T ngoài fold. Tập test chính thức chưa có.

## P04 · Kết quả V12 tái lập

| Chỉ số | Giá trị |
| --- | ---: |
| Top-1 | 941/1.040 · 90,48% |
| Macro-F1 | 90,50% |
| Top-3 | 1.011/1.040 · 97,21% |
| Top-5 | 1.020/1.040 · 98,08% |
| Tổng thời gian fit 5 fold | 364,3 giây |
| Thời gian tính điểm từ MFCC đã cache | 43,3 ms/WAV |
| Thời gian từ đọc WAV đến ma trận điểm | 59,0 ms/WAV |
| Kích thước gói mỗi fold | 2,97–3,06 MB |

Năm fold lần lượt đạt 202, 177, 185, 201 và 176 trên 208 WAV. Dự đoán của adapter trùng trực tiếp với hàm D1 gốc trên cả 1.040 WAV. Dùng riêng HMM chung đạt 938/1.040. Hai bộ MAP đưa 11 WAV sai thành đúng và làm 8 WAV đúng thành sai, lãi ròng 3 WAV.

Phép đo từ đọc WAV chạy theo lô 208 WAV, giữ nguyên cách tính CMN theo thư mục và đã xác minh cả 52 điểm mỗi WAV khớp điểm từ cache. Một số lần fit phát cảnh báo log-likelihood giảm nhẹ ở bước cuối. Các checkpoint có tham số hữu hạn và tái lập đúng kết quả báo cáo.

- **Xếp lại ứng viên.** Trong 99 lỗi Top-1, 70 WAV còn từ đúng trong Top-3 và 79 WAV còn trong Top-5. Margin Top-1 trừ Top-2 trung vị là 0,91 log-likelihood/khung ở nhóm sai và 5,27 ở nhóm đúng. Các số này mô tả cơ hội cho reranking và chưa đo hiệu quả của một reranker.
- **Người nói.** I đạt 22/52, K đạt 37/52. Hai người chiếm 45/99 lỗi Top-1 và 23/29 mẫu có từ đúng nằm ngoài Top-3. Đây là hai nhóm nên kiểm tra theo speaker trước khi kết luận về hiệu quả của một phương pháp mới.
- **Độ dài và số âm vị.** Nhóm dưới 300 ms đạt 36/45, nhóm 300–<500 ms đạt 603/679, nhóm 500–<700 ms đạt 295/307. Nhóm ≥700 ms chỉ có 9 WAV. Nhóm 2 âm vị đạt 135/160, và nhóm 3 âm vị đạt 692/760. Độ dài là xấp xỉ từ số khung sau VAD.
- **Nhầm lẫn có hướng.** Các cạnh lớn nhất là Một → Mục (4), To → O (3), Một → Bốn (3). Các cặp này có thể làm điểm xuất phát cho phân tích âm học.

## P05 · Cấu trúc không gian MFCC

Đã kiểm tra 47.094 khung MFCC và 540.280 cặp WAV phân biệt trong ma trận DTW (1.040 × 1.040).

| Cặp WAV | Số cặp | Trung vị Euclid trên mean/std | Trung vị DTW |
| --- | ---: | ---: | ---: |
| Cùng từ, khác speaker | 9.880 | 10,81 | 6,74 |
| Khác từ, cùng speaker | 26.520 | 11,58 | 7,26 |
| Khác từ, khác speaker | 503.880 | 12,32 | 7,62 |

Khi chỉ tìm hàng xóm ở speaker khác, tỷ lệ hàng xóm cùng từ là 49,90% với Euclid trên vector mean/std và 62,50% với DTW. Silhouette theo từ lần lượt là −0,007 và 0,019. Silhouette DTW theo speaker, âm đầu, âm chính và thanh đều trong khoảng −0,007 đến 0,001. Hai trục PCA giữ 15,70% phương sai. Dữ liệu cho thấy có hàng xóm cùng từ ở khoảng cách gần trong DTW, đồng thời các lớp còn chồng lấn trên toàn corpus. Các phép đo này fit chuẩn hóa mô tả trên toàn bộ corpus. Muốn dùng DTW để nhận dạng, prototype và thống kê chuẩn hóa phải xuất phát từ train của từng fold.

## P06 · Cấu trúc bên trong V12

Đã xuất tham số của 780 GMM–HMM, 16.640 alignment train và 3.120 lượt alignment validation trên ba kênh. Cache gồm mean, covariance, mixture weight, ma trận chuyển, xác suất bắt đầu, Viterbi, posterior, điểm emission theo frame và thống kê occupancy/thời lượng. Kiểm tra trên đủ năm fold xác nhận posterior cộng thành 1 ở từng frame, số frame khớp offsets, topology giữ trái sang phải, và hai bộ MAP giữ nguyên covariance, trọng số và transition của bộ chung.

| Câu hỏi | Kết quả trên các HMM chung |
| --- | --- |
| Có trạng thái rất ít dùng? | 2/2.940 vị trí trạng thái theo từ và fold chưa từng xuất hiện trên đường Viterbi validation. 3/2.940 có soft occupancy dưới 1%, cả ba là trạng thái cuối. |
| Viterbi thường ở một state bao lâu? | Trung vị của các trung vị theo state là 35 ms, chỉ tính các đoạn đã rời state. |
| Có bao nhiêu WAV dừng trước state cuối? | 180/1.040 ở HMM chung của từ thật. Trong nhóm này 20/180 WAV V12 đoán sai, so với 79/860 ở nhóm đến state cuối. |
| State của các từ khác nhau có gần nhau? | Trung vị KL đối xứng trên mỗi chiều của hàng xóm gần nhất là 0,120. Trung vị trên toàn bộ cặp khác từ theo từng fold nằm trong khoảng 1,181–1,259. |
| Các cặp gần có lặp lại qua fold? | 721 cặp hàng xóm gần nhất hai chiều tính theo fold. Trong các cặp xác định bằng mã từ và số thứ tự state, 91 cặp xuất hiện ở ít nhất 3 fold và 15 cặp xuất hiện ở cả 5 fold. |

Các ứng viên lặp ở cả năm fold gồm Lui–Lưu ở state 0 và 1, Lại–Lặp ở state 1 và 2, Một–Mục ở state 1. Chỉ số state bắt đầu từ 0. Một → Mục cũng là lỗi nhầm xuất hiện nhiều nhất. Khi thử chia sẻ Gaussian, nên đo riêng các cặp dễ nhầm trên held-out và kiểm tra khả năng phân biệt từ. Khoảng cách dùng moment của GMM hai thành phần, nên hai state gần nhau theo phép đo này vẫn có thể có hình dạng mixture khác nhau.

Dữ liệu chưa cho thấy có nhiều state giữa chuỗi bị bỏ hoang. Nhóm kết thúc sớm có tỷ lệ lỗi 11,1%, so với 9,2% ở nhóm đến state cuối. Đây là liên hệ mô tả, chưa xác định được nguyên nhân vì điểm D1 dùng cả ba bộ HMM và chấp nhận mọi trạng thái kết thúc. Khi thử HSMM, dùng phân phối thời lượng train của từng fold và xử lý riêng đoạn cuối bị kiểm duyệt phải.

Thí nghiệm đầu tiên có thể là DTW reranking trong Top-3 với prototype fit từ train. Báo cáo riêng I, K và đếm số lỗi mà từ đúng đã nằm ngoài Top-3 để thấy giới hạn của tập ứng viên. Với state clustering, có thể thử chia sẻ ở các cặp gần nhất xác định từ train của chính fold, rồi kiểm tra mức chia sẻ nào còn giữ được khả năng phân biệt.

Các số đo chi tiết nằm trong `bai4/outputs/research` trên máy đã chạy. [README.md](README.md) mô tả các tệp NPZ, CSV, cấu hình và lệnh tái lập.
