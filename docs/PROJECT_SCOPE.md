# Phạm vi Nghiên cứu & Ranh giới An toàn Khoa học (Project Scope) — LungScan-AI

Tài liệu này chốt rõ ranh giới bài toán y khoa, phạm vi kỹ thuật của hai phân hệ **Module A** và **Module B**, tiêu chí đánh giá công bằng và các tuyên bố an toàn bắt buộc cho đồ án **LungScan-AI** trong khung thời gian MVP 8 tuần (chạy trên cấu hình Python 3.12, CPU 16GB RAM).

---

## 1. Phân định bắt buộc hai bài toán Y khoa

Trong lĩnh vực phân tích ảnh CT phổi bằng AI, việc đánh đồng giữa *phát hiện/định vị nốt phổi* và *phân loại mức độ nghi ngờ ác tính trên lát cắt* dẫn tới sai lệch phương pháp luận và thiết kế đánh giá. Dự án phân tách dứt khoát hai bài toán như sau:

| Tiêu chí | Bài toán A: Pulmonary Nodule Detection | Bài toán B: Malignancy Suspicion Classification |
| :--- | :--- | :--- |
| **Mục tiêu kỹ thuật** | Xác định tọa độ tâm $(x, y, z)$, vẽ khung bao (*Bounding Box*) hoặc phân đoạn đường biên (*Segmentation*) của từng nốt phổi trong thể tích CT 3D. | Phân loại toàn bộ lát cắt CT phổi vào 3 nhóm lâm sàng: `Normal`, `Benign`, `Malignant` (kèm tổng hợp dự đoán cấp bệnh nhân). |
| **Dataset chuẩn** | **LUNA16** (888 CT volumes 3D, 1.186 nốt $\ge 3\text{ mm}$ có tọa độ tâm & đường kính; dẫn xuất từ LIDC-IDRI). | **IQ-OTH/NCCD Patient-Level Annotated** (1.102 lát cắt CT từ 89 bệnh nhân có nhãn `Normal` / `Benign` / `Malignant` và `patient_id`). |
| **Kiến trúc & Chỉ số** | 3D CNN / U-Net / Faster R-CNN; đánh giá bằng đường cong **FROC**, **CPM** hoặc **Dice/IoU**. | 2D CNN (`Custom CNN`, `ResNet50`, `EfficientNetB0`); đánh giá bằng **Accuracy, Balanced Accuracy, Macro F1, ROC-AUC, Sensitivity, Specificity**. |
| **Phạm vi trong LungScan-AI** | **Ngoài phạm vi MVP 8 tuần — Đưa vào *Future Work*** (do dữ liệu trọng tâm không có bounding box/mask và phần cứng CPU không đáp ứng huấn luyện detector 3D). | **Bài toán trọng tâm** — Hoàn thiện đầy đủ pipeline huấn luyện, chống rò rỉ dữ liệu, đánh giá 5-fold, XAI (Grad-CAM) và tích hợp hệ thống. |

---

## 2. Phạm vi Module A — Medical CT Image Analysis & Explainable AI

### 2.1. Dữ liệu và Nguyên tắc chống rò rỉ (*Zero Patient Leakage*)
- **Dữ liệu huấn luyện chính (Primary):** Bộ *IQ-OTH/NCCD Patient-Level Annotated* (`dhzdww85gy/1` — 1.102 ảnh, 89 bệnh nhân).
- **Phân chia dữ liệu:** Sử dụng **5-fold Stratified Patient-Level Cross-Validation** theo `patient_id`. Toàn bộ lát cắt của cùng một bệnh nhân chỉ được nằm trong đúng một tập (`Train`, `Validation` hoặc `Test`) của mỗi fold, có unit test tự động xác minh giao tập `patient_id` bằng rỗng.
- **Kiểm toán nguồn gốc & Ngoại suy:**
  - Bộ *IQ-OTH/NCCD Original* (`bhmdr45bh2`) chỉ dùng kiểm tra trùng lặp SHA-256 (*Provenance Check*), **tuyệt đối không gộp chung** vào tập huấn luyện.
  - Bộ 1.933 ảnh (*Advanced Imaging Techniques for Lung Cancer Diagnosis*) chỉ dùng cho *External Evaluation* sau khi khử trùng lặp SHA-256 và làm sạch xung đột nhãn.

### 2.2. Tiền xử lý, Cân bằng lớp & So sánh mô hình
- **Tiền xử lý chuẩn:** Resize ảnh CT về $224 \times 224$, chuyển đổi sang 3 kênh RGB và chuẩn hóa tensor theo ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`). Augmentation chỉ áp dụng trên tập Train.
- **Xử lý mất cân bằng lớp:** Chỉ áp dụng `WeightedRandomSampler` / Class Weighting **bên trong tập Train** của từng fold; giữ nguyên phân bố tự nhiên của tập Validation/Test.
- **So sánh công bằng 3 kiến trúc:**
  1. `Custom CNN` (Baseline tự thiết kế — đã dựng khung thử nghiệm ở Tuần 1).
  2. `ResNet50` (Mô hình chính — Transfer Learning).
  3. `EfficientNetB0` (Mô hình đối chứng — Transfer Learning).
  Tất cả chạy trên cùng bộ 5 folds, cùng seed và cùng quy trình tiền xử lý.
- **Thước đo đánh giá:** Báo cáo đồng thời **Patient-level metrics** (thước đo chính, tổng hợp xác suất các lát cắt theo `patient_id`) và **Image-level metrics** (thước đo phụ), gồm: *Accuracy, Balanced Accuracy, Macro Precision, Macro Recall, Macro F1, ROC-AUC (OvR), Sensitivity (lớp Malignant), Specificity* và *Confusion Matrix*.

### 2.3. Giải thích mô hình bằng Grad-CAM
- Tích hợp **Grad-CAM** trên tầng tích chập cuối `layer4[-1]` của `ResNet50`, xuất ảnh trực quan 3 cột (*Original – Heatmap – Overlay*).
- Chỉ phục vụ giải thích vùng đặc trưng ảnh hưởng đến phân loại của CNN; **không** diễn giải kết quả Grad-CAM như khung bao phát hiện tổn thương hay mặt nạ phân đoạn y khoa.

---

## 3. Phạm vi Module B — Intelligent Medical Literature Recommendation

### 3.1. Kho dữ liệu bài báo & Xử lý tri thức
- **Nguồn thu thập:** Tự động truy xuất từ **PubMed** và **Europe PMC** qua API chính thức, xây dựng corpus sạch quy mô **500–2.000 bài báo** y khoa.
- **Làm sạch dữ liệu:** Chuẩn hóa văn bản (`Title + Abstract`) và khử trùng lặp triệt để theo **DOI / PMID**.

### 3.2. Thuật toán gợi ý & Ràng buộc nghiệp vụ
- **Phương pháp chính:** Kết hợp truy xuất ngữ nghĩa (**Sentence-BERT + Cosine Similarity**), bộ lọc tri thức cứng (**Knowledge-Based Filtering**: bắt buộc `Organ = Lung`, `Modality = CT` để loại bỏ các bài báo sai cơ quan như MRI não) và xếp hạng lai (**Hybrid Ranking**):
  $$\text{Score}(d) = 0.70 \cdot \text{SemSim}(d) + 0.20 \cdot \text{TopicMatch}(d) + 0.10 \cdot \text{ModalityMatch}(d)$$
- **Tính minh bạch:** Mọi bài báo gợi ý phải hiển thị kèm **DOI/PMID** xác thực và **lý do gợi ý** (mức khớp chủ đề/ngữ nghĩa).
- **Đối chứng định lượng:** So sánh 3 phương pháp (`TF-IDF + Cosine`, `Sentence-BERT + Cosine`, `Hybrid Recommendation`) trên cùng một tập **$\ge 30$ truy vấn chuẩn hóa** được các thành viên gán nhãn độc lập mức độ liên quan (`0`, `1`, `2`), sử dụng 4 chỉ số: **Precision@5, Recall@5, NDCG@5, MRR**.
- **Ràng buộc loại trừ bắt buộc:**
  - **Không sử dụng Collaborative Filtering** (hệ thống gợi ý theo ngữ cảnh ảnh CT và tri thức chuyên ngành, không dựa trên lịch sử hành vi người dùng).
  - **Tuyệt đối không** kê đơn thuốc, lựa chọn thuốc, đề xuất liều lượng hay tư vấn phác đồ điều trị cá nhân.

---

## 4. Phạm vi Tích hợp Hệ thống (Backend, Database & UI)

- **Backend API:** `FastAPI` đảm nhận kiểm tra định dạng/tính hợp lệ file ảnh tải lên (chống crash với file hỏng/sai định dạng) và điều phối inference CV + Grad-CAM + Hybrid Recommender.
- **Database:** `SQLite / SQL Server` lưu trữ corpus bài báo, embeddings/metadata (`DOI/PMID`), lịch sử phân tích (`Analysis_Logs`) và nhật ký gợi ý (`Recommendation_Logs`).
- **Frontend UI:** `Streamlit` gồm đủ 9 màn hình: *Home, Upload CT, Image Analysis, Prediction Result, Grad-CAM Visualization, Recommended Articles, Article Detail, Analysis History, About / Disclaimer*.

---

## 5. Tuyên bố An toàn Y khoa & Giới hạn Mô hình

1. **Mục đích học thuật:** `LungScan-AI` là sản phẩm nghiên cứu học thuật môn Trí tuệ nhân tạo, **không phải thiết bị y tế được chứng nhận**, **không** có chức năng chẩn đoán lâm sàng và **không** thay thế ý kiến chuyên môn của bác sĩ.
2. **Ý nghĩa chỉ số Confidence:** Xác suất dự đoán (`Confidence`) chỉ phản ánh độ tự tin của bộ phân loại trên phân bố tập dữ liệu huấn luyện, **không phải xác suất bệnh nhân thực sự mắc ung thư**.
3. **Giới hạn của Grad-CAM:** Bản đồ nhiệt Grad-CAM chỉ biểu thị mức độ đóng góp không gian thô của vùng đặc trưng lên điểm logit đầu ra của CNN, **không phải** vị trí chính xác, khung bao (*bounding box*) hay vùng phân đoạn (*segmentation*) khối u.
4. **Giới hạn dữ liệu & phần cứng:** Lớp `Benign` trong Dataset 1 chỉ có 15 bệnh nhân (115 ảnh), dẫn đến phương sai cao khi ước lượng hiệu năng lớp lành tính; toàn bộ thực nghiệm phải tối ưu để chạy ổn định trên CPU 16GB RAM (không có GPU NVIDIA).
