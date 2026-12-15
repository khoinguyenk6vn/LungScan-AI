# Phạm vi đồ án LungScan-AI

## 1. Mục tiêu

LungScan-AI là đồ án học thuật dự kiến gồm hai phần:

1. Phân loại ảnh CT phổi thành `Normal`, `Benign` hoặc `Malignant`.
2. Gợi ý bài báo y khoa liên quan đến chủ đề phổi/CT bằng tìm kiếm văn bản.

Phạm vi dữ liệu hiện có là ảnh 2D IQ-OTH/NCCD Patient-Level Annotated với metadata bệnh nhân. Dataset này **không có bounding box hoặc segmentation mask**, vì vậy bài toán MVP là phân loại ảnh, không phải tự khoanh hay phân đoạn khối u. Grad-CAM, nếu được triển khai, chỉ là cách trực quan hóa vùng đặc trưng ảnh hưởng đến dự đoán, không phải kết quả định vị y khoa.

## 2. Trạng thái triển khai hiện tại

Repo hiện có `.gitignore`, `README.md`, bốn tài liệu trong `docs/`, và cây thư mục khung. Các thư mục `src/`, `scripts/`, `tests/`, `configs/`, `notebooks/`, `data/processed/`, `data/corpus/`, `models/checkpoints/` và `reports/` hiện là khung/thư mục giữ chỗ. Chưa có module huấn luyện, recommender, API, UI, database, dependency file, test suite, fold manifest hay checkpoint.

Dataset IQ-OTH đang ở local tại `data/raw/iq_oth_patient_level/`; dữ liệu bị `.gitignore` loại khỏi Git. Xem chi tiết kiểm tra hiện tại tại [DATASET_AUDIT.md](DATASET_AUDIT.md).

## 3. Pipeline dự kiến cho Module A

1. Nạp `Dataset_Metadata.csv`, chuẩn hóa nhãn (`BENGIN` → `Benign`, `MALIGMNET` → `Malignant`, `NORMAL` → `Normal`) và kiểm tra file tồn tại.
2. Tạo manifest có `Patient_ID`, nhãn, đường dẫn và SHA-256; giữ ảnh gốc nguyên trạng.
3. Gom bệnh nhân có ảnh SHA-256 trùng thành cùng một nhóm chia dữ liệu để tránh bản sao xuất hiện ở hai fold khác nhau.
4. Chia theo nhóm bệnh nhân, ưu tiên stratification; xác minh phân bố từng fold và không rò rỉ nhóm. Tạo validation bên trong phần train, không dùng fold test để chọn siêu tham số.
5. Huấn luyện baseline trước; chỉ sau khi pipeline và số liệu ổn định mới cân nhắc so sánh mô hình pretrained.
6. Báo cáo kết quả theo bệnh nhân là chính, theo ảnh là phụ; nêu rõ giới hạn cỡ mẫu nhỏ của lớp `Benign`.

Chưa chọn thư viện, kiến trúc mô hình cuối, siêu tham số, cách tổng hợp lát cắt thành dự đoán bệnh nhân hay metric chính thức. Những quyết định này cần được ghi lại cùng mã nguồn và kết quả thực nghiệm.

## 4. Pipeline dự kiến cho Module B

Module gợi ý tài liệu chưa được triển khai. Hướng nghiên cứu có thể bắt đầu bằng tìm kiếm từ khóa/TF-IDF, sau đó mới so sánh embedding ngữ nghĩa và xếp hạng kết hợp. Nguồn bài báo, bộ truy vấn đánh giá, nhãn liên quan và công thức xếp hạng cần được xác định trước khi tuyên bố hiệu quả.

Không dùng kết quả phân loại ảnh để đưa ra chẩn đoán hoặc điều trị. Nội dung gợi ý chỉ phục vụ tra cứu tài liệu học thuật.

## 5. Kiến trúc thư mục hiện có

```text
LungScan-AI/
├── configs/                 # hiện có .gitkeep
├── data/
│   ├── raw/                 # IQ-OTH local; bị Git ignore
│   ├── processed/           # hiện có .gitkeep
│   └── corpus/              # hiện có .gitkeep
├── docs/                    # tài liệu dự án
├── models/checkpoints/      # hiện có .gitkeep
├── notebooks/               # hiện có .gitkeep
├── reports/
│   ├── figures/             # hiện có .gitkeep
│   └── metrics/             # hiện có .gitkeep
├── scripts/                 # hiện có .gitkeep
├── src/
│   ├── api/                 # hiện có .gitkeep
│   ├── cv/                  # hiện có .gitkeep
│   ├── data/                # hiện có .gitkeep
│   ├── database/            # hiện có .gitkeep
│   ├── nlp/                 # hiện có .gitkeep
│   ├── recommender/         # hiện có .gitkeep
│   ├── ui/                  # hiện có .gitkeep
│   └── xai/                 # hiện có .gitkeep
└── tests/                   # hiện có .gitkeep
```

Các tên thư mục thể hiện vị trí dự kiến của thành phần; chúng không khẳng định thành phần đã được viết.

## 6. Giới hạn và an toàn

- Đây là sản phẩm nghiên cứu học thuật, không phải thiết bị y tế và không thay thế bác sĩ.
- Confidence của mô hình không đồng nghĩa xác suất mắc bệnh ngoài thực tế.
- Dataset hiện tại chỉ cung cấp nhãn phân loại; không dùng nó để tuyên bố mô hình đã phát hiện vị trí hoặc đường biên khối u.
- Không báo cáo metric cho đến khi chạy pipeline trên split bệnh nhân đã kiểm tra leakage và lưu được kết quả có thể tái lập.
