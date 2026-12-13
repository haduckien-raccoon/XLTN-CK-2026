# E5a: Viterbi trên 5 mẫu test ngẫu nhiên

E5a uses Viterbi scores for word recognition, VTLN search, and Viterbi-state MAP bias. The plotted two branch paths reconstruct the actual fused score of the winning word. Acoustic weights and w=0.5 are inherited; no test tuning.

Chọn ngẫu nhiên đều 5/260 WAV, không hoàn lại, seed=42, không chọn lại theo đúng/sai. Giữ trọng số acoustic và w=0,5; nhận dạng bằng Viterbi, không chọn từ bằng Forward.

| WAV | Nhãn | Dự đoán E5a | Đúng | α |
| --- | --- | --- | --- | --- |
| Y/Y43.wav | Sáu | Đầu | False | 0.88 |
| X/X10.wav | Ngừng | Ngừng | True | 0.94 |
| Y/Y13.wav | Lui | Lui | True | 0.94 |
| U/U23.wav | Lưu | Lưu | True | 0.98 |
| X/X09.wav | Dừng | Xong | False | 0.90 |

![Tổng quan hai nhánh](viterbi_5_samples.png)

Trục ngang là thời gian sau VAD, mỗi khung cách 10 ms. Trục dọc là state ẩn 1–S. Đoạn ngang: ở lại state; bước lên: tiến state. State không được gán nhãn âm vị. Đường có thể dừng trước state cuối vì topology chấm hiện tại không bắt buộc kết thúc ở state cuối.

Ở bản đã sửa, điểm Viterbi của đường tối ưu (cộng prior MAP, chuẩn hóa theo số khung) được dùng để so sánh 52 từ và trộn hai nhánh. Đường được vẽ chính là đường tạo nên điểm nhận dạng của từ thắng; không phải minh họa sau một quyết định bằng Forward. HMM được học bằng EM như cũ; thích nghi bias khi suy luận dùng căn chỉnh trạng thái Viterbi.

Đã kiểm tra: đủ một state/khung; bắt đầu state 1; chỉ tự lặp hoặc tiến 1; tổng điểm đường khớp decoder; điểm Viterbi cộng MAP tái tạo điểm từng nhánh; hai điểm nhánh tái tạo điểm fusion dùng chọn từ; nhãn dự đoán khớp lần chạy test Viterbi; SHA-256 checkpoint giữ nguyên.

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
