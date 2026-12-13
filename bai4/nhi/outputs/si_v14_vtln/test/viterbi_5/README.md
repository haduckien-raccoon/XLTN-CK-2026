# E5a: Viterbi trên 5 mẫu test ngẫu nhiên

E5a classifies with fused Forward scores. Two separate Viterbi paths condition on the final predicted class and the exact selected MAP component/bias. There is no single Viterbi path for score fusion.

Chọn ngẫu nhiên đều 5/260 WAV, không hoàn lại, seed=42, không chọn lại theo đúng/sai. Mô hình E5a VTLN w=0,5 giữ nguyên.

| WAV | Nhãn | Dự đoán E5a | Đúng | α |
| --- | --- | --- | --- | --- |
| Y/Y43.wav | Sáu | Đầu | False | 0.88 |
| X/X10.wav | Ngừng | Ngừng | True | 0.94 |
| Y/Y13.wav | Lui | Lui | True | 0.94 |
| U/U23.wav | Lưu | Lưu | True | 0.98 |
| X/X09.wav | Dừng | Xong | False | 0.90 |

![Tổng quan hai nhánh](viterbi_5_samples.png)

Trục ngang là thời gian sau VAD, mỗi khung cách 10 ms. Trục dọc là state ẩn 1–S. Đoạn ngang: ở lại state; bước lên: tiến state. State không được gán nhãn âm vị. Đường có thể dừng trước state cuối vì topology chấm hiện tại không bắt buộc kết thúc ở state cuối.

Viterbi tối đa hóa xác suất của một chuỗi trạng thái; Forward cộng xác suất các chuỗi trạng thái. Hai điểm không bằng nhau và không thay thế nhau trong gói nhận dạng đã chốt.

Đã kiểm tra: đủ một state/khung; bắt đầu state 1; chỉ tự lặp hoặc tiến 1; tổng điểm đường khớp decoder; Viterbi ≤ Forward; điểm nhánh có MAP khớp scorer E5a; nhãn dự đoán khớp kết quả test cũ; SHA-256 checkpoint giữ nguyên.

[API hmmlearn GMMHMM.decode](https://hmmlearn.readthedocs.io/en/stable/api.html#hmmlearn.hmm.GMMHMM.decode)

## Y/Y43.wav
![Y/Y43.wav](Y43_viterbi.png)

## X/X10.wav
![X/X10.wav](X10_viterbi.png)

## Y/Y13.wav
![Y/Y13.wav](Y13_viterbi.png)

## U/U23.wav
![U/U23.wav](U23_viterbi.png)

## X/X09.wav
![X/X09.wav](X09_viterbi.png)
