# V13-Assign trên Colab qua VS Code

V13 nhận 52 điểm HMM cho mỗi WAV, giữ argmax làm kết quả chính và báo cáo thêm gán một-một theo thư mục. Giả định của cách gán là mỗi từ xuất hiện tối đa một lần trong thư mục người nói. Hỏi giảng viên trước khi dùng điểm gán làm điểm chính.

## 1. Đặt ZIP và kết nối runtime

1. Nếu Drive đã có `MyDrive/Bai4_V12/bai4_v12.zip`, tải thêm **`bai4_v13.zip`** vào ngay thư mục đó. Gói nhẹ bổ sung mã V13 và HMM V11 đã refit. Nó đọc mã dùng chung, dữ liệu train, cache và đối chứng từ ZIP V12.
2. Nếu muốn upload một file duy nhất, dùng **`bai4_v13_standalone.zip`** thay cho cặp ZIP. Notebook ưu tiên gói standalone khi file này có mặt. Hai file ZIP để nguyên tên và không cần giải nén trên Drive.
3. Mở `train_v13.ipynb` trong VS Code, chọn **Select Kernel → Colab**, dùng runtime **CPU**. Mở Command Palette, chạy **Colab: Mount Google Drive to Server...** rồi chạy ô extension chèn và cấp quyền. [Hướng dẫn extension Colab](https://github.com/googlecolab/colab-vscode/wiki/User-Guide#mounting-google-drive)
4. Chạy hai ô setup. Nếu ZIP ở thư mục khác, đổi `DRIVE_ROOT` trong cả train và test. Setup tạo Python 3.12 riêng bằng gói `uv` từ PyPI. Nó gọi `python -m uv` và có thể tái dùng môi trường V12 từ cùng runtime nếu phiên bản thư viện trùng. Cuối ô cần thấy `3.12.x hmmlearn 0.3.3`.
5. Mặc định V13 đọc kết quả V12 ở `MyDrive/Bai4_V12/outputs/v12/`, dùng chung `outputs/cache/`, và ghi kết quả vào **`MyDrive/Bai4_V12/outputs/v13/`**.

Để đóng gói lại sau khi sửa mã từ máy local, ở thư mục gốc repo chạy `python3 bai4/kien/pack_v13_colab.py`. Thêm `--standalone` để đóng kèm nội dung ZIP V12. Đóng gói cần model, bảng đếm và đồ thị refit V11 đang có trong `bai4/kien/outputs/v11/`.

## 2. Chạy lần lượt và nối tiếp

| Chặng | Việc thực hiện |
| --- | --- |
| `cache` | Xác minh cache thô dùng chung của V4-Both gồm 5 fold và full. Có cache trên Drive thì dùng lại. |
| `score` | Tạo điểm 52 từ và số khung cho 208 WAV held-out ở mỗi fold. HMM chung fit trên 16 người còn lại. Mỗi fold xuất checkpoint ngay khi xong. |
| `report` | Chọn biến thể điểm trên 1.040 dự đoán held-out, đo độ bền, xuất so sánh với argmax và V4-Both. |
| `refit` | Dùng lại HMM đã refit đủ 20 người của V11/V12 nếu hợp lệ. Nếu thiếu, fit trên full cache. Gói V13 mang HMM, cách chuẩn hóa và thiết lập gán. |

- `BACKEND = "auto"` dùng V12 nếu có `validation_summary.json`, V12 đã được chấp nhận và điểm triển khai cao hơn V11. Nếu V12 còn đang chạy, chờ V12 xuất report trước khi chọn auto nếu bạn muốn xét cả V12. `BACKEND = "v11"` cố định V11. `BACKEND = "v12"` yêu cầu V12 đạt điều kiện và báo lỗi nếu chưa có.
- `MAX_NEW = 1` giới hạn một fold mới mỗi lần gọi score. Thấy **Đã lưu 5/5 fold** thì sang report. Số fold luôn cố định là ABPR, DFIL, CNQS, EJMT, GHKO.
- Nếu runtime ngắt, mount lại Drive, chạy setup và chạy lại chặng cũ. Giữ cùng ZIP, `BACKEND` và thư mục Drive. V13 kiểm tra mã lượt trước refit để tránh lấy kết quả report từ backbone khác.
- Gói đầy đủ có HMM V11 đã refit. Sau khi V12 đã hoàn thành trên Drive, V13 có thể dùng lại HMM chung từng fold từ checkpoint V12 nếu mã lượt, cache và thư viện trùng khớp. Khi dùng V12, V13 thích nghi lại MAP của cấu hình được chọn trên từng fold để lấy toàn bộ điểm theo từ.

## 3. Đọc kết quả

- `validation_summary.json` ghi cấu hình backbone, biến thể điểm, accuracy argmax và gán, số WAV đổi nhãn, số sửa đúng/sai thêm, và McNemar hai phía so với V4-Both và với argmax.
- `validation_assign_grid.csv` gồm likelihood theo khung, likelihood thô và log-softmax ở T = 0,5/1/2. Log-softmax trên likelihood thô chỉ cộng hằng số mỗi hàng và nhân với hệ số dương, nên tối ưu gán tương đương likelihood thô. Khi đồng điểm accuracy, thứ tự ưu tiên là likelihood theo khung, likelihood thô rồi log-softmax.
- `validation_robustness.csv` và đồ thị dùng ba seed, bớt 10/20/30% WAV mỗi thư mục, thêm 5 WAV lặp, và bớt 20% rồi thêm 5 WAV lặp. Mỗi kịch bản lấy hoặc lặp hàng của điểm đã lưu để đo riêng bộ giải mã. Với 57 WAV một thư mục, V13 dùng argmax. Kịch bản bớt rồi thêm cho thấy va chạm nhãn khi số WAV vẫn dưới 52.
- `validation_grid.csv` và heatmap giữ lưới nStates × nMixes V11, thêm điểm argmax và gán V13 ở đúng ô HMM nguồn. `validation_confusion.png` là ma trận argmax chính. `validation_assign_confusion.png` là ma trận riêng của gán.
- Model nằm ở `outputs/v13/model.joblib` trên Drive. `em_log_likelihood.png` là đường EM của HMM chung đã refit.

## 4. Test trên Colab hoặc local

**Colab.** Mở `test_v13.ipynb` cùng server và Drive. Mặc định chạy giả lập bằng 1.040 WAV train được chép sang thư mục tạm và đổi mã A–T thành U01–U20. Khi có tập được giao, đặt `SIMULATE = False` và đổi `TEST_DIR`. Mỗi người nói cần thư mục riêng, tên WAV kết thúc bằng mã từ 01–52. Kết quả giả lập nằm riêng ở `simulated_test/`.

**Local.** Tải `model.joblib` từ Drive vào `bai4/kien/outputs/v13/model.joblib`. Mở terminal ở thư mục gốc repo với Python 3.12 và thư viện Bài 4 đã cài, rồi chạy:

```bash
bai4/.venv/bin/python bai4/kien/word_v13.py test \
  --output bai4/kien/outputs/v13 \
  --test-dir "/duong/dan/toi/test"
```

Thay `--test-dir ...` bằng `--simulate` để kiểm tra trước với WAV train local. Test thật cần model, mã nguồn và thư viện Bài 4 cùng WAV test. `test_predictions.csv` có cột `predicted_argmax`, `predicted_assign` và mã của hai dự đoán. `test_timing.json` ghi hai accuracy, số lần đổi nhãn, thời gian giải mã riêng và tổng thời gian.
