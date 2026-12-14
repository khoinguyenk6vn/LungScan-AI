# LungScan-AI

**Đồ án môn Trí tuệ nhân tạo:** hệ thống nghiên cứu phân loại ảnh CT phổi và gợi ý tài liệu y khoa.

> Phạm vi học thuật. Hệ thống không phải thiết bị chẩn đoán, không kê đơn và không tư vấn điều trị.

## Khung kiến trúc dự kiến

```mermaid
flowchart TD
    U[Người dùng] --> UI[Streamlit UI]
    UI --> API[FastAPI]
    API --> CV[Phân loại ảnh CT<br/>CNN / ResNet]
    CV --> XAI[Grad-CAM<br/>Heatmap giải thích]
    API --> REC[Gợi ý tài liệu<br/>TF-IDF / Sentence-BERT]
    API --> DB[(SQLite<br/>Lịch sử phân tích)]
    XAI --> UI
    REC --> UI
```

## Phạm vi

- Phân loại ảnh CT thành `Normal`, `Benign` hoặc `Malignant`.
- Dùng Grad-CAM để minh họa vùng ảnh ảnh hưởng đến dự đoán. Heatmap không phải khoanh vùng hay phân đoạn khối u.
- Gợi ý bài báo y khoa liên quan bằng tìm kiếm từ khóa/ngữ nghĩa và xếp hạng lai.
- Detection hoặc segmentation tổn thương chỉ được triển khai khi có dataset với annotation vị trí phù hợp.

## Cấu trúc repository

```text
LungScan-AI/
├── configs/                 # Cấu hình thí nghiệm
├── data/
│   ├── raw/                 # Dataset gốc, không commit
│   ├── processed/           # Dữ liệu đã xử lý, không commit
│   └── corpus/              # Corpus bài báo, không commit
├── docs/                    # Phạm vi, kiến trúc, quy trình nghiên cứu
├── models/checkpoints/      # Trọng số mô hình, không commit
├── notebooks/               # Khám phá và phân tích dữ liệu
├── reports/
│   ├── figures/
│   └── metrics/
├── scripts/                 # Audit và tiện ích chạy độc lập
├── src/
│   ├── data/
│   ├── cv/
│   ├── xai/
│   ├── nlp/
│   ├── recommender/
│   ├── database/
│   ├── api/
│   └── ui/
├── tests/
├── .gitignore
└── README.md
```

## Trạng thái khởi tạo

Repository hiện được giữ ở dạng khung dự án. Mã nguồn, môi trường Python, dataset, kết quả audit và dữ liệu sinh ra cần được thiết lập lại theo quy trình nghiên cứu của nhóm. Không ghi metrics trước khi thực nghiệm.

## Nguyên tắc dữ liệu và thực nghiệm

- Không commit dataset, môi trường ảo, file dữ liệu sinh ra hoặc checkpoint lớn.
- Chia dữ liệu theo bệnh nhân; không để ảnh của cùng bệnh nhân xuất hiện ở train và test.
- Kiểm tra ảnh trùng giữa các bệnh nhân và giữa các nguồn dữ liệu trước khi tạo fold.
- Không dùng test fold để chọn siêu tham số.
- Báo cáo patient-level metrics, kết quả theo từng lớp và giới hạn dữ liệu; không chỉ dựa vào Accuracy.
- Ghi rõ nguồn, giấy phép, preprocessing, class mapping, seed và phiên bản thư viện.

## Bắt đầu

1. Cài Python phiên bản thống nhất trong nhóm và tạo môi trường ảo.
2. Tạo/cập nhật `requirements.txt` theo các thư viện thực sự dùng.
3. Tải dataset vào `data/raw/` theo từng thư mục riêng; giữ nguyên dữ liệu nguồn.
4. Hoàn thành audit, kiểm tra duplicate leakage và tạo fold trước khi huấn luyện.
5. Triển khai pipeline ảnh, đánh giá, Grad-CAM, recommender rồi mới tích hợp API/UI.
