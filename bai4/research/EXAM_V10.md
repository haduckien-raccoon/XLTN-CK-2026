# Bài 4 · Bàn giao V10 Inductive

**Mô hình thi là V10 `R3-M2-split-fixed`.** Mỗi WAV được cắt bằng adaptive VAD, trích MFCC39 và áp Weighted CMN 0,5 trên `C1–C12`. Scaler học từ train. Mỗi từ có một GMM–HMM trái sang phải, số trạng thái theo R3, hai Gaussian đường chéo mỗi trạng thái và sàn phương sai 0,05.

## Cơ sở lựa chọn

Các cấu hình cố định của V10, E5a và F2 trên cùng năm fold gốc đạt lần lượt 915/1.040 (87,98%), 914/1.040 (87,88%) và 913/1.040 (87,79%). Điểm 919/1.040 của E5a trên fold cân bằng F₀ đo quy trình chọn cấu hình riêng theo fold. S1 cố định trong M05 sửa ròng 2 WAV trên V10, giảm 6 WAV đúng ở E5a và giảm 2 ở F2. V10 được chọn vì kết quả của cấu hình cố định và pipeline một bank dễ kiểm tra khi thi. [Kết quả SI của nhóm](../nhi/RESULTS_SI.md).

## Chạy test khi thi

Kích hoạt môi trường Bài 4 và chạy từ thư mục gốc repo. Đặt `--test` tới thư mục WAV giảng viên cung cấp. CLI cũng nhận một đường dẫn `.wav` để kiểm tra nhanh.

```powershell
python bai4/research/exam_v10.py test --test "D:\DuLieuThi\test" --label-docx "D:\DuLieuThi\TextLabels.docx" --output-dir "bai4/outputs/exam/v10/ket-qua-thi"
```

Checkpoint mặc định là `bai4/outputs/exam/v10/model.joblib`. Có thể chuyển checkpoint sang máy thi và dùng `--model` nếu lưu ở vị trí khác. Khi cần tái tạo trên nhánh này, chạy lệnh sau trước buổi thi.

```powershell
python bai4/research/exam_v10.py refit --jobs 4
```

CLI dự đoán độc lập từng WAV và lưu `predictions.csv` cùng Top-5 trước khi đọc nhãn. Nếu có nhãn, CLI đối chiếu mã từ trong tên WAV với thứ tự từ trong tệp Word rồi ghi `test_summary.json`, `test_predictions.csv`, `test_confusion.csv` và `test_confusion.png`. Khi thiếu nhãn, `test_summary.json` ghi trạng thái `unscored` và các dự đoán vẫn được lưu. Có thể để `TextLabels.docx` hoặc `label.docx` ngay trong thư mục test để CLI tự tìm.

## Kiểm tra checkpoint trên Windows

- Đã refit trên A–T với 1.040 WAV gốc và 4.160 chuỗi huấn luyện sau tăng cường. Checkpoint đã nạp lại chứa đủ 52 HMM, scaler MFCC39 và đúng cấu hình V10. Tệp checkpoint và scaler giữ nguyên khi chạy kiểm tra.
- Trên 40 WAV, điểm giữ nguyên với sai số tối đa bằng 0 khi chấm riêng, đảo thứ tự, đổi tên và đổi thư mục. Bỏ metadata nhãn khỏi gói suy luận cũng giữ nguyên điểm kiểm tra.
- Lượt chạy thử trên thư mục 208 WAV từ tập phát triển xuất đủ dự đoán và ma trận 52 × 52. Top-5 khớp khi bỏ tệp nhãn và khi chấm WAV đối chiếu riêng. Kết quả này xác nhận quy trình chạy CLI. Accuracy thi sẽ được tính trên tập giảng viên phát.
- Checkpoint trong thư mục baseline SI cũ có ba tệp nguồn khác phiên bản. Gói bàn giao được tạo lại từ mã hiện tại và kiểm tra hash nguồn khi nạp. Khác biệt xuống dòng CRLF/LF được chuẩn hóa khi đối chiếu hash.

[Checkpoint V10](../outputs/exam/v10/model.joblib) · [Kiểm tra checkpoint](../outputs/exam/v10/model.audit.json) · [Lịch EM](../outputs/exam/v10/em_log_likelihood.png).
