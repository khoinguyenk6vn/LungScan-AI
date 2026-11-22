# LungScan-AI

**Hệ thống phân tích hình ảnh CT hỗ trợ phát hiện ung thư bằng AI và gợi ý tài liệu y khoa thông minh**  
*(AI-Based Medical CT Image Analysis and Intelligent Medical Literature Recommendation System)*

> **Tuyên bố miễn trừ trách nhiệm y khoa (Medical Disclaimer):**  
> Dự án này là đồ án nghiên cứu học thuật môn Trí tuệ nhân tạo, **không** phải thiết bị y tế được chứng nhận. Hệ thống **không** có chức năng chẩn đoán lâm sàng, **không** thay thế ý kiến chuyên môn của bác sĩ, và **không** đưa ra đơn thuốc hay phác đồ điều trị cá nhân. Xác suất dự đoán (Confidence) của mô hình là mức độ tự tin trên tập dữ liệu huấn luyện, không phải xác suất bệnh nhân thực sự mắc ung thư. Bản đồ nhiệt Grad-CAM chỉ trực quan hóa vùng đặc trưng ảnh hưởng đến quyết định phân loại, không phải khung bao (bounding box) hay phân đoạn tổn thương chính xác.

---

## 1. Tổng quan & Phạm vi nghiên cứu

Hệ thống tích hợp **Computer Vision**, **Explainable AI (XAI)**, **Natural Language Processing (NLP)** và **Hybrid Recommender Systems** thành một ứng dụng hoàn chỉnh gồm hai phân hệ chính:

1. **Module A – Medical CT Image Analysis:** Phân loại lát cắt CT phổi thành 3 nhóm (`Normal`, `Benign`, `Malignant`) bằng kiến trúc mạng nơ-ron tích chập sâu (`Custom CNN`, `ResNet50`, `EfficientNetB0`) và giải thích vùng chú ý của mô hình thông qua thuật toán **Grad-CAM**.
2. **Module B – Intelligent Medical Literature Recommendation:** Tự động truy xuất, lọc tri thức chuyên ngành và xếp hạng các bài báo khoa học (từ PubMed / Europe PMC) liên quan trực tiếp đến kết quả phân tích CT bằng **Sentence-BERT**, **Cosine Similarity**, **Knowledge-Based Filtering** và **Hybrid Ranking** *(không sử dụng Collaborative Filtering)*.

### Phân định ranh giới bài toán Y khoa
| Tiêu chí | Bài toán A: Pulmonary Nodule Detection | Bài toán B: Malignancy Suspicion Classification |
| :--- | :--- | :--- |
| **Mục tiêu** | Xác định tọa độ tâm $(x, y, z)$, khung bao (Bounding Box) hoặc phân đoạn vùng nốt phổi. | Phân loại toàn bộ lát cắt CT theo 3 lớp: `Normal`, `Benign`, `Malignant`. |
| **Dataset chuẩn** | LUNA16 (888 CT volumes 3D, 1.186 nốt có tọa độ & đường kính). | **IQ-OTH/NCCD Patient-Level Annotated** (Dataset chính của đồ án). |
| **Phạm vi dự án** | **Ngoài phạm vi MVP 8 tuần** (đưa vào mục *Future Work*). | **Bài toán trọng tâm** hoàn thành và đánh giá thực nghiệm đầy đủ. |

---

## 2. Kiến trúc tổng thể hệ thống

```text
+-----------------------------------------------------------------------+
|                        USER INTERFACE (Streamlit)                     |
|  [Home] [Upload CT] [Prediction & Grad-CAM] [Papers] [History] [About]|
+-----------------------------------+-----------------------------------+
                                    | HTTP / REST (JSON + Multipart Image)
                                    v
+-----------------------------------------------------------------------+
|                         FASTAPI BACKEND (API Gateway)                 |
|  - Kiểm tra định dạng/kích thước ảnh  - Điều phối luồng CV & RecSys   |
+-------------------+-----------------------------------+---------------+
                    |                                   |
                    v                                   v
+-----------------------------------+   +-------------------------------+
|    MODULE A: MEDICAL CV ENGINE    |   | MODULE B: RECOMMENDER ENGINE  |
|                                   |   |                               |
| 1. Preprocessing (Resize 224x224, |   | 1. Context Query Builder      |
|    Grayscale -> 3-Ch, Normalize)  |   |    (Từ nhãn dự đoán & từ khóa)|
| 2. Inference (ResNet50 Best Fold) |-->| 2. Knowledge-Based Filter     |
|    -> Nhãn + Xác suất 3 lớp       |   |    (Hard filter: Organ=Lung,  |
| 3. Grad-CAM (layer4[-1])          |   |     Modality=CT)              |
|    -> Heatmap + Ảnh Overlay       |   | 3. Sentence-BERT Embeddings   |
+-------------------+---------------+   |    + Cosine Similarity        |
                    |                   | 4. Hybrid Ranking Score       |
                    |                   |    (0.70 Sem + 0.20 Topic     |
                    |                   |     + 0.10 Modality)          |
                    |                   +---------------+---------------+
                    |                                   |
                    +-----------------+-----------------+
                                      |
                                      v
+-----------------------------------------------------------------------+
|                    DATABASE (SQLite / SQL Server)                     |
|  - Analysis_Logs (Hash ảnh, Nhãn dự đoán, Xác suất, Đường dẫn GradCAM)|
|  - Articles_Corpus & Knowledge_Base (Metadata, DOI/PMID, Embeddings)  |
|  - Recommendation_Logs (Truy vấn, Top-K bài báo, Điểm số, Lý do gợi ý)|
+-----------------------------------------------------------------------+
```

---

## 3. Nguồn dữ liệu & Quy tắc thực nghiệm

### 3.1. Danh sách Dataset
1. **IQ-OTH/NCCD Patient-Level Annotated** *(Ưu tiên số 1 – Primary Dataset)*: 1.102 ảnh CT từ 89 bệnh nhân (`Normal`: 41 BN / 420 ảnh; `Benign`: 15 BN / 115 ảnh; `Malignant`: 33 BN / 567 ảnh). Dùng cho huấn luyện và đánh giá **5-fold Stratified Patient-Level Cross-Validation**.
2. **IQ-OTH/NCCD Original** *(Đối chiếu nguồn gốc – Provenance Check)*: 1.190 ảnh / 110 trường hợp. Dùng để kiểm tra trùng lặp SHA-256 với Dataset 1; **tuyệt đối không gộp chung** để tránh rò rỉ dữ liệu.
3. **Advanced Imaging Techniques for Lung Cancer Diagnosis** *(External Evaluation)*: 1.933 ảnh CT. Dùng để kiểm thử khả năng thích nghi miền dữ liệu sau khi hoàn tất huấn luyện.
4. **Lung Cancer CT Scan Image for Federated Learning** *(Supplementary)*: 3.200 ảnh grayscale kích thước $224 \times 224$. Chỉ dùng kiểm thử mở rộng sau khi xác minh nguồn gốc và loại bỏ ảnh trùng.

### 3.2. Nguyên tắc đánh giá khoa học
* **Chống rò rỉ dữ liệu (Zero Patient Leakage):** Toàn bộ lát cắt CT của cùng một `patient_id` chỉ nằm trong đúng một tập (`Train`, `Validation` hoặc `Test`) trong mỗi fold. Báo cáo kết quả cấp bệnh nhân (**Patient-level metrics**) làm thước đo chính và cấp lát cắt (**Image-level metrics**) làm thước đo phụ.
* **So sánh công bằng:**
  * **Module A (CNN):** So sánh `Custom CNN` (Baseline), `ResNet50` (Chính) và `EfficientNetB0` (Đối chứng) trên cùng 5 folds với các chỉ số: *Accuracy, Macro Precision, Macro Recall, Macro F1, ROC-AUC, Sensitivity (lớp Malignant), Specificity* và *Confusion Matrix*.
  * **Module B (Recommender):** So sánh `TF-IDF + Cosine Similarity`, `Sentence-BERT + Cosine Similarity` và `Hybrid Recommendation` trên cùng tập 500–2.000 bài báo y khoa và tối thiểu 30 truy vấn chuẩn hóa với các chỉ số: *Precision@5, Recall@5, NDCG@5* và *MRR*.

---

## 4. Cấu trúc thư mục dự án

```text
LungScan-AI/
├── configs/                # Cấu hình siêu tham số, random seed, đường dẫn model
├── data/                   # Dữ liệu thô, dữ liệu tiền xử lý, corpus bài báo (không commit)
│   ├── raw/
│   ├── processed/
│   └── corpus/
├── docs/                   # Tài liệu nghiên cứu, audit dữ liệu và tiến độ hàng tuần
│   ├── DATASET_AUDIT.md
│   ├── LITERATURE_REVIEW.md
│   ├── PROJECT_SCOPE.md
│   ├── TEAM_ASSIGNMENT.md
│   └── WEEK_PROGRESS.md
├── models/checkpoints/     # Trọng số mô hình đã huấn luyện (không commit)
├── notebooks/              # Jupyter Notebooks khám phá dữ liệu & trực quan hóa
├── reports/                # Biểu đồ thực nghiệm, Confusion Matrix và bảng CSV kết quả
│   ├── figures/
│   └── metrics/
├── scripts/                # Các script chạy độc lập (Dataset Audit, thu thập bài báo)
├── src/                    # Mã nguồn chính của hệ thống
│   ├── data/               # Data loader, preprocessing, patient-level splitting
│   ├── cv/                 # Custom CNN, ResNet50, EfficientNetB0, train & evaluate
│   ├── xai/                # Grad-CAM visualization
│   ├── nlp/                # PubMed/Europe PMC crawler, text cleaning, Sentence-BERT
│   ├── recommender/        # TF-IDF, Semantic Search, Knowledge Base, Hybrid Ranking
│   ├── database/           # Quản lý kết nối và mô hình dữ liệu SQLite / SQL Server
│   ├── api/                # FastAPI REST endpoints
│   └── ui/                 # Giao diện web Streamlit
└── tests/                  # Kiểm thử tự động (chống rò rỉ dữ liệu & kiểm thử API)
```

---

## 5. Hướng dẫn cài đặt môi trường (Windows / VS Code)

Dự án sử dụng **Python 3.12** (tránh dùng Python 3.15 do chưa tương thích hoàn toàn với hệ sinh thái PyTorch và PyYAML).

```powershell
# 1. Clone repository
git clone https://github.com/khoinguyenk6vn/LungScan-AI.git
cd LungScan-AI

# 2. Tạo và kích hoạt môi trường ảo với Python 3.12
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

# 3. Cài đặt thư viện
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 6. Phân công vai trò nhóm (4 Thành viên)

| Thành viên | Vai trò chính | Phạm vi phụ trách kỹ thuật |
| :--- | :--- | :--- |
| **Thành viên 1** | **Data Engineering & CV Baseline Lead** | Dataset Audit (IQ-OTH/NCCD & kiểm tra trùng lặp SHA-256), pipeline tiền xử lý ảnh CT, phân chia dữ liệu Patient-Level 5-fold, xây dựng & huấn luyện `Custom CNN` baseline, EDA và phân tích lỗi dữ liệu. |
| **Thành viên 2** | **Deep Learning & Explainable AI (XAI) Lead** | Huấn luyện & đánh giá công bằng `ResNet50` (mô hình chính) và `EfficientNetB0` (đối chứng), tính toán metrics cấp bệnh nhân/lát cắt, tích hợp `Grad-CAM` (`layer4[-1]`) và tối ưu inference CV + XAI. |
| **Thành viên 3** | **NLP & Hybrid Recommender Lead** | Thu thập & làm sạch corpus 500–2.000 bài báo (PubMed/Europe PMC), khử trùng lặp DOI/PMID, triển khai `TF-IDF` baseline, `Sentence-BERT`, `Knowledge Base`, `Hybrid Ranking` và đánh giá bộ 30 truy vấn. |
| **Thành viên 4** | **Backend, Database, Frontend & Integration Lead** | Thiết kế cơ sở dữ liệu (`SQLite`/`SQL Server`), phát triển REST API (`FastAPI`), xây dựng giao diện web (`Streamlit` đủ 9 màn hình), viết unit/integration tests và điều phối báo cáo/demo tổng thể. |

*(Cả 4 thành viên cùng tham gia đọc & tóm tắt 9 bài báo khoa học bắt buộc, gán nhãn đánh giá độ liên quan cho bộ truy vấn Recommender, viết báo cáo khoa học 15 chương và chuẩn bị thuyết trình bảo vệ).*

---

## 7. Kế hoạch triển khai & Nghiệm thu 8 tuần

### Tuần 1: Research, Thiết lập môi trường & Dataset Audit
* **Mục tiêu:** Hiểu rõ bài toán, đọc 9 bài báo khoa học bắt buộc, thiết lập repository chuẩn và kiểm toán toàn diện dữ liệu trước khi lập trình mô hình.
* **Công việc từng thành viên:**
  * *TV1:* Tải IQ-OTH/NCCD Patient-Level, chạy `scripts/audit_dataset.py`, đối chiếu số liệu thực tế với công bố Mendeley (kể cả kiểm tra trùng với bản Original) và viết `docs/DATASET_AUDIT.md`.
  * *TV2:* Đọc 3 bài báo đầu về CV/Y khoa (LIDC-IDRI, LUNA16, ResNet); viết phần Computer Vision trong `docs/LITERATURE_REVIEW.md`.
  * *TV3:* Đọc 3 bài báo về XAI & NLP (Grad-CAM, Sentence-BERT, SPECTER); viết phần XAI & Biểu diễn văn bản trong `docs/LITERATURE_REVIEW.md`.
  * *TV4:* Đọc 3 bài báo về Health Recommender Systems, Emati và Leakage-Free Evaluation; hoàn thiện cấu trúc Git, `.gitignore`, `docs/PROJECT_SCOPE.md`, `docs/TEAM_ASSIGNMENT.md` và `docs/WEEK_PROGRESS.md`.
* **Sản phẩm bàn giao:** `scripts/audit_dataset.py`, `docs/DATASET_AUDIT.md`, `docs/LITERATURE_REVIEW.md`, `docs/PROJECT_SCOPE.md`, `docs/TEAM_ASSIGNMENT.md`, `docs/WEEK_PROGRESS.md`.
* **Tiêu chí nghiệm thu:**
  * [ ] Môi trường `.venv` (Python 3.12) chạy ổn định; `git status` xác nhận thư mục `data/` và `models/checkpoints/` bị chặn bởi `.gitignore`.
  * [ ] Xác minh xong số lượng ảnh, bệnh nhân, định dạng file, kích thước, số kênh màu và mã băm SHA-256 tìm ảnh trùng lặp.
  * [ ] Hoàn tất tóm tắt đầy đủ 9 bài báo kèm DOI/URL chính xác, không có citation giả.

### Tuần 2: Tiền xử lý ảnh CT & Chia dữ liệu Patient-Level
* **Mục tiêu:** Xây dựng pipeline đọc ảnh, chuẩn hóa dữ liệu và phân chia 5-fold Stratified Cross-Validation theo cấp bệnh nhân không rò rỉ dữ liệu.
* **Công việc từng thành viên:**
  * *TV1:* Viết `src/data/preprocessing.py` (resize $224 \times 224$, chuyển grayscale sang 3 kênh màu, chuẩn hóa pixel, augmentation chỉ áp dụng cho tập Train) và `src/data/dataset_loader.py`.
  * *TV2:* Trực quan hóa mẫu ảnh CT của cả 3 lớp (`Normal`, `Benign`, `Malignant`), kiểm tra phân phối số lát cắt trên mỗi bệnh nhân và lập báo cáo EDA (`notebooks/01_dataset_exploration.ipynb`).
  * *TV3:* Thiết kế bộ từ khóa truy vấn PubMed/Europe PMC và cấu trúc bảng metadata + Knowledge Base cho Module B.
  * *TV4:* Viết `src/data/splitting.py` chia 5-fold Stratified theo `patient_id` và viết unit test `tests/test_no_patient_leakage.py`.
* **Sản phẩm bàn giao:** `src/data/preprocessing.py`, `src/data/dataset_loader.py`, `src/data/splitting.py`, `tests/test_no_patient_leakage.py`, các file chia fold trong `data/processed/`.
* **Tiêu chí nghiệm thu:**
  * [ ] `DataLoader` nạp batch ảnh CT thành công đúng kích thước tensor $(B, 3, 224, 224)$ và đúng ánh xạ nhãn.
  * [ ] `pytest tests/test_no_patient_leakage.py` đạt 100%: giao của tập `patient_id` giữa Train, Validation và Test ở mọi fold phải bằng rỗng.

### Tuần 3: Xây dựng & Huấn luyện Mô hình Baseline (Custom CNN)
* **Mục tiêu:** Hoàn thành mô hình CNN tự thiết kế đầu tiên làm mốc tham chiếu (Baseline) và thiết lập chuẩn đánh giá cấp bệnh nhân.
* **Công việc từng thành viên:**
  * *TV1:* Xây dựng `src/cv/custom_cnn.py` (`Conv2D -> BatchNorm -> ReLU -> MaxPool -> Dropout -> FC`), viết `src/cv/train.py` và chạy huấn luyện trên đủ 5 folds.
  * *TV2:* Viết `src/cv/evaluate.py` tính toán đồng thời Image-level metrics và Patient-level metrics (tổng hợp xác suất các lát cắt theo `patient_id`, tính Sensitivity lớp Malignant và Specificity).
  * *TV3:* Viết `scripts/fetch_papers.py` thu thập dữ liệu bài báo từ PubMed & Europe PMC E-utilities/REST API.
  * *TV4:* Thiết lập file cấu hình `configs/cv_config.yaml` (cố định random seed, learning rate, batch size) và xuất biểu đồ Loss/Accuracy, Confusion Matrix cho Custom CNN.
* **Sản phẩm bàn giao:** `src/cv/custom_cnn.py`, `src/cv/train.py`, `src/cv/evaluate.py`, `configs/cv_config.yaml`, `reports/metrics/baseline_metrics.csv`.
* **Tiêu chí nghiệm thu:**
  * [ ] Huấn luyện hoàn tất 5 folds mà không dùng tập Test để tinh chỉnh siêu tham số.
  * [ ] Xuất đầy đủ Confusion Matrix, đường cong Training/Validation Loss và bảng chỉ số chi tiết từng lớp (nêu rõ giới hạn cỡ mẫu của lớp `Benign`).

### Tuần 4: Huấn luyện Transfer Learning (ResNet50 & EfficientNetB0) và So sánh mô hình
* **Mục tiêu:** Triển khai mô hình chính `ResNet50` và mô hình đối chứng `EfficientNetB0` trên cùng điều kiện thực nghiệm để chọn ra mô hình tối ưu.
* **Công việc từng thành viên:**
  * *TV1:* Thực hiện phân tích lỗi (Error Analysis) trên các ca dự đoán nhầm của `Custom CNN` và kiểm tra tính nhất quán dữ liệu giữa các fold.
  * *TV2:* Xây dựng `src/cv/resnet50.py` và `src/cv/efficientnet.py` (pretrained ImageNet, xử lý mất cân bằng lớp bằng Class Weighting / WeightedRandomSampler trên tập Train, Early Stopping, LR Scheduler); chạy thực nghiệm 5 folds và lưu checkpoint tốt nhất.
  * *TV3:* Hoàn thiện corpus 500–2.000 bài báo sạch (`src/nlp/text_preprocessing.py`, loại trùng theo DOI/PMID) và xây dựng `src/recommender/tfidf_recommender.py`.
  * *TV4:* Tổng hợp kết quả cả 3 mô hình vào bảng `reports/metrics/model_comparison.csv`, vẽ đường cong ROC (OvR) và thiết kế lược đồ cơ sở dữ liệu (`src/database/models.py`).
* **Sản phẩm bàn giao:** `src/cv/resnet50.py`, `src/cv/efficientnet.py`, `reports/metrics/model_comparison.csv`, `src/recommender/tfidf_recommender.py`, các biểu đồ ROC & Confusion Matrix.
* **Tiêu chí nghiệm thu:**
  * [ ] Cả 3 mô hình (`Custom CNN`, `ResNet50`, `EfficientNetB0`) chạy trên cùng một bộ 5 folds, cùng seed và cùng quy trình tiền xử lý.
  * [ ] Có đầy đủ chỉ số so sánh công bằng (không chỉ dựa vào Accuracy) và lưu thành công checkpoint tốt nhất của ResNet50.

### Tuần 5: Explainable AI (Grad-CAM) & Embeddings NLP (Sentence-BERT)
* **Mục tiêu:** Tích hợp giải thích trực quan Grad-CAM cho ResNet50 và sinh vector biểu diễn ngữ nghĩa bằng Sentence-BERT cho kho bài báo y khoa.
* **Công việc từng thành viên:**
  * *TV1:* Chuẩn hóa hàm inference của `ResNet50` trả về nhãn dự đoán, vector xác suất 3 lớp và feature maps.
  * *TV2:* Xây dựng `src/xai/gradcam.py` trích xuất gradient tại tầng `layer4[-1]`, sinh ảnh heatmap overlay lên lát cắt CT gốc và trực quan hóa 3 cột (*Original – Heatmap – Overlay*).
  * *TV3:* Triển khai `src/nlp/sentence_embedding.py` (lưu rõ tên model và version trong `configs/recsys_config.yaml`) và `src/recommender/semantic_recommender.py`.
  * *TV4:* Xây dựng lớp quản lý cơ sở dữ liệu `src/database/db_manager.py` (SQLite/SQL Server) để lưu trữ corpus bài báo và lịch sử phân tích CT.
* **Sản phẩm bàn giao:** `src/xai/gradcam.py`, `src/nlp/sentence_embedding.py`, `src/recommender/semantic_recommender.py`, `src/database/db_manager.py`, `configs/recsys_config.yaml`.
* **Tiêu chí nghiệm thu:**
  * [ ] Sinh được ảnh overlay Grad-CAM rõ nét từ ResNet50, không báo lỗi chiều tensor và không gán nhãn Grad-CAM là segmentation/detection.
  * [ ] Corpus đạt 500–2.000 bài báo sạch, không trùng lặp DOI/PMID, sinh embeddings tái lập được.

### Tuần 6: Hệ gợi ý lai (Hybrid Recommendation) & Đánh giá thực nghiệm NLP
* **Mục tiêu:** Hoàn thiện Knowledge Base, công thức Hybrid Ranking và đánh giá định lượng 3 thuật toán gợi ý trên tập truy vấn chuẩn hóa.
* **Công việc từng thành viên:**
  * *TV1:* Tham gia gán nhãn độc lập mức độ liên quan (`0`: Không liên quan, `1`: Liên quan một phần, `2`: Liên quan rõ ràng) cho bộ 30 truy vấn đánh giá.
  * *TV2:* Cùng TV1 gán nhãn độc lập bộ tối thiểu 30 truy vấn chuyên ngành và thống nhất các trường hợp bất đồng.
  * *TV3:* Xây dựng `src/recommender/knowledge_base.py` (lọc cứng theo `Organ=Lung`, `Modality=CT`), `src/recommender/hybrid_ranking.py` ($\text{Score}(d) = 0.70 \cdot \text{SemSim}(d) + 0.20 \cdot \text{TopicMatch}(d) + 0.10 \cdot \text{ModalityMatch}(d)$ kèm giải thích lý do gợi ý), thử nghiệm điều chỉnh trọng số và chạy `src/recommender/evaluation.py`.
  * *TV4:* Xây dựng khung giao diện `src/ui/app.py` (Streamlit) với đầy đủ 9 màn hình chức năng và kết nối thử nghiệm với Database.
* **Sản phẩm bàn giao:** `src/recommender/knowledge_base.py`, `src/recommender/hybrid_ranking.py`, `src/recommender/evaluation.py`, `reports/metrics/recommendation_metrics.csv`.
* **Tiêu chí nghiệm thu:**
  * [ ] Bộ lọc tri thức loại bỏ triệt để các bài báo sai cơ quan (ví dụ: MRI não) khỏi danh sách đề xuất cho CT phổi.
  * [ ] Xuất bảng so sánh `TF-IDF + Cosine`, `Sentence-BERT + Cosine` và `Hybrid Recommendation` qua 4 chỉ số: `Precision@5`, `Recall@5`, `NDCG@5` và `MRR` trên cùng 30 queries.

### Tuần 7: Xây dựng Backend (FastAPI), Frontend (Streamlit) & Tích hợp Hệ thống
* **Mục tiêu:** Đóng gói toàn bộ động cơ CV, XAI và Hybrid Recommender thành ứng dụng web hoàn chỉnh có lưu trữ lịch sử phân tích.
* **Công việc từng thành viên:**
  * *TV1:* Kiểm thử các trường hợp biên (Edge cases: file ảnh hỏng, ảnh không phải CT, dung lượng lớn) và đảm bảo thông điệp miễn trừ trách nhiệm hiển thị đầy đủ.
  * *TV2:* Đóng gói dịch vụ inference hợp nhất `ResNet50 + Grad-CAM` tối ưu thời gian phản hồi cho API.
  * *TV3:* Tích hợp dịch vụ `Hybrid Recommender` vào luồng kết quả phân tích ảnh CT, đảm bảo mọi bài báo trả về đều có DOI/PMID và lý do đề xuất rõ ràng.
  * *TV4:* Hoàn thiện REST API với `src/api/main.py` (FastAPI), kết nối End-to-End với `src/ui/app.py` (Streamlit 9 màn hình) và chạy bộ kiểm thử `tests/test_api_endpoints.py`.
* **Sản phẩm bàn giao:** `src/api/main.py`, `src/ui/app.py`, `tests/test_api_endpoints.py`, tài liệu đặc tả API.
* **Tiêu chí nghiệm thu:**
  * [ ] Giao diện Streamlit hoạt động thông suốt đủ 9 mục: *Home, Upload CT, Image Analysis, Prediction Result, Grad-CAM Visualization, Recommended Articles, Article Detail, Analysis History, About / Disclaimer*.
  * [ ] API xử lý an toàn khi người dùng tải lên file ảnh lỗi/không hợp lệ; ứng dụng không bị treo khi inference.

### Tuần 8: Kiểm thử tổng thể, Hoàn thiện Báo cáo khoa học & Chuẩn bị Bảo vệ
* **Mục tiêu:** Rà soát toàn bộ tính chính xác khoa học, chống rò rỉ dữ liệu, hoàn thiện báo cáo 15 chương và kịch bản thuyết trình demo.
* **Công việc từng thành viên:**
  * *TV1:* Rà soát toàn bộ log thực nghiệm để đảm bảo không có patient leakage, kiểm thử đánh giá chéo nguồn (External Evaluation nếu áp dụng) và viết chương *Dataset Description & Experimental Setup*.
  * *TV2:* Hoàn thiện chương *Methodology, CNN Architecture, Grad-CAM & CV Results* kèm đầy đủ biểu đồ thực nghiệm.
  * *TV3:* Hoàn thiện chương *Related Work, NLP, Hybrid Recommendation & RecSys Results*.
  * *TV4:* Chạy kiểm thử End-to-End toàn hệ thống, viết chương *Introduction, Problem Statement, System Architecture, Limitations & Conclusion*, thiết kế Slide thuyết trình và chuẩn bị kịch bản Demo.
* **Sản phẩm bàn giao:** Mã nguồn hoàn chỉnh trên GitHub, Báo cáo đồ án đầy đủ 15 mục, Slide thuyết trình, Hướng dẫn sử dụng và Kịch bản Demo.
* **Tiêu chí nghiệm thu:**
  * [ ] Toàn bộ 15 chương báo cáo nhất quán số liệu thực tế với các file CSV trong `reports/metrics/`.
  * [ ] Hệ thống chạy demo trực tiếp ổn định qua đầy đủ các ca kiểm thử (`Normal`, `Benign`, `Malignant`) kèm giải thích Grad-CAM và danh sách bài báo liên quan.
