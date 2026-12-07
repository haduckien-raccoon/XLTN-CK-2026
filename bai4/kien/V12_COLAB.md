# Chạy V12-SpkCluster trên Colab trong VS Code

Hai notebook nằm ở `bai4/kien/`. `train_v12.ipynb` chạy từng chặng validation và refit. `test_v12.ipynb` đo thời gian, ghi dự đoán từng WAV, accuracy và ma trận nhầm lẫn.

## 1. Chuẩn bị trên máy local

1. Dùng gói `bai4/kien/outputs/colab/bai4_v12.zip` đã tạo. Gói có mã nguồn, 1.040 WAV train, `TextLabels.docx`, kết quả đối chứng V4/V11, dữ liệu F0 từ EDA và 6 file cache thô V4-Both.
2. Trong Google Drive của bạn, tạo thư mục **My Drive → Bai4_V12**. Tải ZIP nguyên vẹn vào thư mục đó với tên **bai4_v12.zip**. Notebook sẽ giải nén trên đĩa runtime.
3. Khi sửa code hoặc thay dữ liệu, tạo lại ZIP từ terminal local ở thư mục gốc repo.

   ```bash
   python3 bai4/kien/pack_v12_colab.py
   ```

   Script lấy train từ `data/bai4/train/` nếu có, hoặc `bai4/Dataset_NhanDangTuRoiRac/train/`. Máy chưa có cache có thể chạy lệnh dưới đây để dựng cache lần đầu trên Colab. Mã đóng gói liệt kê các file validation V4/V11 và F0 EDA cần có.

   ```bash
   python3 bai4/kien/pack_v12_colab.py --without-cache
   ```

## 2. Kết nối Colab và Drive trong VS Code

1. Cài extension chính thức **Google Colab** trong VS Code. Cài **Jupyter** nếu VS Code yêu cầu.
2. Mở file local `bai4/kien/train_v12.ipynb`. Chọn **Select Kernel → Colab → Auto Connect** hoặc **New Colab Server** rồi chọn máy **CPU**. Đăng nhập đúng tài khoản đã tải ZIP. GMM–HMM ở đây chạy bằng CPU. [Hướng dẫn extension Colab](https://github.com/googlecolab/colab-vscode/wiki/User-Guide)
3. Bấm **Ctrl+Shift+P** hoặc **Cmd+Shift+P**, chạy **Colab: Mount Google Drive to Server...**. Chạy ô mà extension chèn và hoàn tất cấp quyền. Có thể dùng nút Colab trên thanh notebook để chọn cùng lệnh. [Mount Drive từ extension](https://github.com/googlecolab/colab-vscode/wiki/User-Guide#mounting-google-drive)
4. Chạy hai ô thiết lập đầu của notebook. Ô đầu in đường dẫn `/content/drive/MyDrive/Bai4_V12/outputs/cache` và `/content/drive/MyDrive/Bai4_V12/outputs/v12`, cùng phiên bản Python và **hmmlearn 0.3.3**. Nếu đặt ZIP ở thư mục khác, đổi `DRIVE_ROOT` trong cả hai notebook.
5. Notebook tạo môi trường Python 3.12 riêng, dùng các phiên bản thư viện đã pin của bài. Với kernel Python khác, ô thiết lập dùng `uv` để lấy Python 3.12. Nếu bước tải Python gặp lỗi, có thể chọn runtime Python 3.12 trên Colab Web, mount cùng Drive rồi tiếp tục bằng cùng notebook. [Phiên bản runtime Colab](https://research.google.com/colaboratory/runtime-version-faq.html) · [Cài Python với uv](https://docs.astral.sh/uv/guides/install-python/)

## 3. Chạy validation lần lượt

Chạy từng ô theo thứ tự. Giữ `JOBS = 2` trên máy CPU thông thường, hoặc đặt `1` nếu thiếu RAM. Các fold chạy nối tiếp. `JOBS` là số mô hình từ được fit song song trong một lượt.

| Ô | Công việc | Khi nào sang ô tiếp |
| --- | --- | --- |
| `cache` | Xác minh hoặc dựng fold1–fold5 và full. ZIP giữ mtime WAV đến nano giây để xác minh cache qua máy khác. | Có đủ 6 file cache trên Drive. |
| `pilot` | K = 2, một vòng MAP, τ = 5/10/20/50. Fit V11 chung riêng trong mỗi fold. | Thấy **Hoàn tất pilot**. |
| `pilot-report` | Xuất `validation_map_pilot.csv` từ đủ 5 fold. | Có thể xem điểm pilot trước khi chạy tiếp. |
| `grid` | Hoàn tất K = 2/3 × τ = 5/10/20/50 × số vòng = 1/2. Chấm D1/D2/D3 từ cùng một lần thích nghi. | Thấy **Hoàn tất grid**. Có 80 checkpoint MAP. |
| `independent` | Fit HMM riêng từng cụm cho K = 2 và 3, dùng cùng cấu hình HMM và scaler chung. | Thấy **Hoàn tất independent**. |
| `report` | Xuất lưới, dự đoán, so sánh McNemar, ma trận nhầm lẫn và quyết định triển khai. | Có `validation_summary.json`. |
| `refit` | Huấn luyện lại trên toàn bộ 20 người nói và xuất model version 3. | Có `model.joblib` và đồ thị EM/MAP. |

### Nối tiếp sau khi ngắt runtime

- Kết quả mỗi cấu hình–fold được ghi vào `outputs/v12/checkpoints/<run_id>/foldN/`. HMM chung cũng được lưu riêng cho từng fold.
- Để giới hạn khối lượng mỗi phiên, đổi `MAX_NEW = 3` rồi chạy lại ô chặng. Ba là số checkpoint cấu hình–fold **mới** tối đa mỗi lần gọi. Nếu thấy thông báo đạt giới hạn, chạy lại **chính ô đó**. Cần hoàn tất pilot trước khi gọi pilot-report.
- Sau khi Colab ngắt, chọn server mới, mount Drive, chạy hai ô thiết lập rồi chạy lại chặng dở. Nếu ngắt giữa một cấu hình–fold, chặng sẽ chạy lại cấu hình đang dở. Các checkpoint đã ghi đầy đủ được dùng lại.
- Giữ cùng ZIP, thư mục Drive và mã lượt chạy khi nối tiếp. Khi đổi mã huấn luyện hoặc chữ ký cache, V12 tạo mã lượt khác. Chạy report trước refit cho lượt mới. Mỗi thư mục đầu ra nên có một runtime ghi tại một thời điểm.

### Đọc kết quả

- `validation_map_grid.csv` có **48 hàng** trên 1.040 WAV validation. `fixed`, `regressed`, `net`, `mcnemar_p` so với V4-Both 899/1.040. Cột `vs_common_*` so với V11 chung fit trong cùng lượt. Cột `vs_v11_*` so với dự đoán V11 đã lưu.
- `validation_independent_grid.csv` có **6 hàng**. Summary ghi cả đối chứng độc lập tốt nhất và đối chứng độc lập cùng K, D với MAP. 
- `cluster_assignment.csv` ghi người nói, cụm và nhóm F0 cho train và validation. `cluster_f0_crosstab.csv` đếm số người nhóm F0 cao/thấp. `validation_by_cluster.csv` tính accuracy theo cụm gần nhất trong từng fold. Đọc ID cụm cùng số fold vì KMeans fit riêng ở mỗi fold. `validation_by_voice_group.csv` gộp theo nhóm F0.
- `validation_grid.csv` và `validation_heatmap.png` ghi lại lưới HMM V11 đã chấm trên cùng fold. Ô HMM được chọn của V11 ghi thêm điểm MAP V12. V12 giữ cố định cấu trúc HMM chung khi tìm K, τ, số vòng và D.
- `validation_confusion.png` là ma trận **52×52** của cấu hình triển khai. `validation_candidate_confusion.png` ghi ứng viên MAP cho cả trường hợp bị loại. `em_log_likelihood.png` ghi EM của mô hình chung sau refit. `map_refit_log_likelihood.png` ghi log-likelihood trước mỗi bước cập nhật mean của MAP.
- V12 được nhận nếu thêm WAV đúng so với cả V11 chung và V11 đã lưu, đồng thời tăng ít nhất 15 WAV đúng so với V4-Both hoặc tăng điểm với McNemar hai phía dưới 0,05. Nếu không đạt, `decision = GLOBAL` dùng mô hình chung. Model vẫn chứa các bộ MAP để đo thời gian ứng viên.
- KMeans, scaler, HMM và MAP chỉ fit trên 16 người train của mỗi fold. N1 và các quyết định D2/D3 dùng WAV chưa gán nhãn của thư mục validation ở bước chuẩn hóa hoặc chọn cụm. D1 và D2 xét cả bộ HMM chung. D3 dùng tâm gần nhất. D1 vẫn dùng thư mục cho bước chuẩn hóa N1.

## 4. Chạy test và lấy kết quả

1. Mở `bai4/kien/test_v12.ipynb`, chọn Colab server và giữ nguyên `DRIVE_ROOT`. Mount Drive nếu chuyển server rồi chạy các ô theo thứ tự.
2. Giữ `SIMULATE = True` để chép 1.040 WAV train sang thư mục tạm, đổi mã A–T thành U01–U20 và chấm cả tập. Kết quả ghi vào `outputs/v12/simulated_test/`. Điểm này kiểm tra quy trình trên dữ liệu mô hình đã học.
3. Khi có tập được giao, đặt mỗi người nói vào một thư mục riêng, ví dụ `MyDrive/Bai4_V12/test/U01/U0101.wav`. Đặt `SIMULATE = False` và trỏ `TEST_DIR` tới thư mục test. Hai chữ số cuối tên WAV là mã từ dùng để chấm. Kết quả ghi vào `outputs/v12/test/`.
4. Mở `test_predictions.csv`, `test_confusion.png` và `test_timing.json` trên Drive. JSON ghi thời gian chuẩn bị đặc trưng, chấm HMM chung, chấm MAP và tổng thời gian. D1/D2 chấm K+1 bộ HMM. D3 chấm mỗi WAV với bộ của cụm đã gán. Tổng thời gian gồm cả xuất kết quả và sao chép WAV trong chế độ giả lập. Có thể tải thư mục `outputs/v12/` về máy local.
