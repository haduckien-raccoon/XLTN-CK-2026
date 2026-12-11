# Bài 4: Kết quả kiểm thử và giải thích

Tập kiểm thử độc lập gồm 260 WAV của 5 người nói U, V, X, Y, Z, mỗi người đủ 52 từ. Tập này có cùng định dạng 16 kHz, mono, PCM16 với tập train; không có tệp clipping hay trùng PCM với train. Các mô hình đã chốt được giữ cố định khi chấm.

| Cấu hình / chế độ | CV đúng | CV Top-1 | Test đúng | Test Top-1 | Δ điểm % |
| --- | --- | --- | --- | --- | --- |
| V10, từng WAV | 915/1.040 | 87,98% | 189/260 | 72,69% | −15,29 |
| E5a cố định, từng WAV | 911/1.040 | 87,60% | 185/260 | 71,15% | −16,44 |
| V12 Inductive, từng WAV | 868/1.040 | 83,46% | 185/260 | 71,15% | −12,31 |
| V12 Batch, theo thư mục | 941/1.040 | 90,48% | 204/260 | 78,46% | −12,02 |

E5a trong bảng là cấu hình cố định có VTLN w=0,5. Mốc nested CV 920/1.040 (88,46%) đo quy trình chọn cấu hình riêng theo fold, nên cần phân biệt với 911/1.040 của cấu hình cố định trên fold cũ. V12 Batch chuẩn hóa bằng nhiều WAV không nhãn trong cùng thư mục; V12 Inductive xử lý từng WAV độc lập. Các mốc V12 là số liệu lịch sử, còn checkpoint test được refit lại đúng cấu hình vì gói cũ không còn trên máy.

Mức giảm gắn với độ lệch âm học giữa các người nói mới. Chỉ báo SNR, tính bằng P99−P10 năng lượng khung, giảm trung vị từ 44,12 xuống 37,83 dB. Đây là chỉ báo tương phản, không phải SNR có tín hiệu sạch tham chiếu. X có chỉ báo thấp nhất 29,81 dB và RMS −41,02 dBFS, đồng thời V10 chỉ đúng 30/52 và E5a đúng 27/52. Tuy nhiên không thể quy lỗi đơn thuần cho âm lượng nhỏ: pipeline đã chuẩn hóa đỉnh và phép nhân gain ×4 giữ nguyên 260 dự đoán V10.

F0 riêng lẻ cũng không giải thích được khoảng giảm. Theo ngưỡng 165 Hz đã dùng trong EDA train, test có 3 giọng F0 cao và 2 thấp. X và Y đều có F0 cao (khoảng 229 và 219 Hz), nhưng V10 chỉ đạt 57,69% và 61,54%. Nhóm F0 cao giảm từ 99,23% ở CV xuống 71,79% ở test; nhóm thấp chỉ giảm từ 76,73% xuống 74,04%. Nếu chỉ đổi tỷ trọng hai nhóm theo test và giữ accuracy CV từng nhóm, accuracy mô tả sẽ là 90,23%, nên cơ cấu giọng cao/thấp không giải thích mức giảm.

Ở Y, 21/52 WAV (40,38%) vượt phân vị 95% khoảng cách MFCC tới mẫu cùng từ của train. Embedding và ngưỡng đều được xây dựng từ train; mẫu train được đối chiếu với prototype đã loại chính mẫu đó. Giữ nguyên checkpoint V12 và chỉ đổi từ mean train sang mean thư mục test tăng kết quả từ 185 lên 204 WAV đúng; riêng Y tăng 28 lên 38/52. Phép đối chiếu này hỗ trợ vai trò của độ lệch đặc trưng theo người nói/điều kiện ghi, nhưng không xác định chính xác loại micro hay vùng miền.

VAD và độ dài có ảnh hưởng cục bộ. Độ dài toàn WAV giảm 1,699 xuống 1,339 s, nhưng vùng tiếng nói chỉ giảm 0,445 xuống 0,430 s. Không có mẫu test nào ít khung hơn số state HMM. Riêng Z có vùng phát âm bằng khoảng 0,739 lần trung vị train cùng từ. Thay vùng cắt V10 bằng VAD EDA v2 cố định từ train chỉ tăng ròng 4 WAV (13 sửa đúng, 9 sai mới), nhỏ hơn nhiều khoảng giảm 15,29 điểm phần trăm. Hai nhánh E5a riêng đạt 184 và 183 WAV, so với 185 của bản trộn; phép trộn VTLN không phải lời giải thích chính cho mức giảm lớn.

Khi E5a nhận sai, 63/75 lỗi (84%) vẫn có từ đúng trong Top-5; với V10 là 57/71 lỗi (80,28%). Các cặp O→To và Ngừng→Dừng cho thấy khó khăn phân biệt các từ gần về âm học, đặc biệt khác phần biên ngắn. Chưa có biên âm vị thủ công để khẳng định phụ âm nào bị mất. Top-k cao cũng không chứng minh mọi nhãn đều đúng; danh sách ngoại lệ cần được nghe lại trước khi kết luận lỗi nhãn/phát âm.

Như vậy, số liệu phù hợp với hạn chế khái quát hóa trước lệch âm học của cohort mới, nổi bật ở X và Y, cùng một số lỗi cắt vùng và phát âm ngắn ở Z. Mỗi từ chỉ có 20 phát âm gốc trong train; tăng cường dữ liệu không thêm người nói độc lập. Với 5 người test, kết quả còn phụ thuộc mạnh vào cohort và chưa cho phép tách tỷ lệ nhân quả của từng yếu tố. Báo cáo giữ nguyên số liệu test đã chốt; các phép đối chiếu trên chỉ dùng để giải thích. Các giả thuyết về thiết bị, giọng địa phương và lỗi nhãn cần kiểm chứng bằng nghe, gắn biên và dữ liệu phát triển mới.

Các bảng và phép đo: `analysis_summary.json`, `speaker_summary.csv`, `f0_standardization.csv`, `diagnostics/*.csv`. Hình nên đưa vào báo cáo: `03_f0_groups_and_accuracy.png`, `07_feature_distribution_shift.png`, `13_fixed_diagnostic_contrasts.png`. Phụ lục EDA đầy đủ và 18 hình nằm trong `REPORT_EDA_TEST.md`.
