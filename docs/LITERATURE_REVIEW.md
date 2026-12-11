# Tổng quan Tài liệu Khoa học (Literature Review) — LungScan-AI

Tài liệu tổng hợp và phân tích **9 công trình nghiên cứu khoa học nền tảng** phục vụ thiết kế hai phân hệ của **LungScan-AI**: **Module A (Medical CT Image Analysis & XAI)** và **Module B (NLP & Hybrid Medical Literature Recommendation)**, cùng chuẩn đánh giá chống rò rỉ dữ liệu cấp bệnh nhân (*Zero Patient Leakage*).

---

## Phần I: Computer Vision, Dữ liệu CT Phổi & Explainable AI

### Bài báo 1: LIDC-IDRI (2011)
- **Tác giả:** Armato III, S. G., McLennan, G., Bidaut, L., et al.
- **Năm:** 2011
- **Tên bài:** *The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A Completed Reference Database of Lung Nodules on CT Scans*
- **Venue/Journal:** Medical Physics, 38(2), 915–931
- **DOI / URL:** DOI: `10.1118/1.3528204` | URL: `https://pmc.ncbi.nlm.nih.gov/articles/PMC3041807/`

1. **Vấn đề nghiên cứu:** Thiếu hụt bộ dữ liệu CT ngực đa trung tâm đủ lớn, có quy trình gán nhãn chuẩn hóa bởi nhiều bác sĩ chuyên khoa để phát triển và đối chứng công bằng các hệ thống hỗ trợ phát hiện/chẩn đoán nốt phổi (CAD).
2. **Dataset sử dụng:** Bộ dữ liệu CT ngực thu thập từ 7 trung tâm học thuật và 8 công ty chẩn đoán hình ảnh với tổng cộng **1.018 ca CT** (từ 1.010 bệnh nhân), chứa **7.371 tổn thương** được ít nhất 1 trong 4 bác sĩ đánh dấu.
3. **Thuật toán:** Quy trình gán nhãn đồng thuận 2 pha (không phải mô hình ML): Pha 1 đọc mù độc lập (*blinded read*) bởi 4 bác sĩ X-quang ngực; Pha 2 đọc mở (*unblinded read*) cho phép xem nhãn ẩn danh của đồng nghiệp để hiệu chỉnh hoặc giữ nguyên nhận định mà không ép buộc đồng thuận tuyệt đối.
4. **Kiến trúc:** Hệ thống chuẩn hóa lưu trữ ảnh DICOM kết hợp tệp XML lưu tọa độ đường bao (*contour*) 2D cho nốt $\ge 3\text{ mm}$, tọa độ tâm cho nốt $< 3\text{ mm}$, và 9 đặc tính định tính/bán định lượng (như *subtlety, spiculation, texture, malignancy*).
5. **Phương pháp xử lý dữ liệu:** Phân tách 2.669 tổn thương $\ge 3\text{ mm}$ để vẽ đường bao chi tiết từng lát cắt và chấm điểm đặc trưng; chuẩn hóa định dạng DICOM và ẩn danh thông tin bệnh nhân.
6. **Phương pháp đánh giá:** Đánh giá độ biến thiên giữa các bác sĩ (*inter-reader variability*) và thống kê phân bố kích thước, mức độ đồng thuận (1/4 đến 4/4 bác sĩ) trên toàn bộ 7.371 tổn thương.
7. **Kết quả chính:** Xây dựng thành công cơ sở dữ liệu tham chiếu chuẩn quốc tế công khai (TCIA) với 1.018 ca CT và 2.669 tổn thương $\ge 3\text{ mm}$ có đường bao phân đoạn và đặc tính mô tả chi tiết.
8. **Hạn chế:** Độ dày lát cắt giữa các máy CT không đồng nhất (nhiều ca > 2.5 mm), không có nhãn xác nhận sinh thiết mô bệnh học cho toàn bộ nốt, và dữ liệu thể tích 3D nặng không phù hợp huấn luyện nhanh trên cấu hình CPU hạn chế.
9. **Những gì áp dụng vào đồ án LungScan-AI:** Cung cấp cơ sở khoa học để phân định ranh giới bài toán trong `PROJECT_SCOPE.md`: bài toán *Nodule Detection/Segmentation* (cần đường bao và tọa độ 3D như LIDC-IDRI) được tách riêng sang *Future Work*, trong khi MVP tập trung vào phân loại lát cắt 3 lớp trên IQ-OTH/NCCD.

---

### Bài báo 2: LUNA16 (2017)
- **Tác giả:** Setio, A. A. A., Traverso, A., De Bel, T., et al.
- **Năm:** 2017
- **Tên bài:** *Validation, Comparison, and Combination of Algorithms for Automatic Detection of Pulmonary Nodules in CT Images: The LUNA16 Challenge*
- **Venue/Journal:** Medical Image Analysis, 42, 1–13
- **DOI / URL:** DOI: `10.1016/j.media.2017.06.015` | URL: `https://pubmed.ncbi.nlm.nih.gov/28732268/`

1. **Vấn đề nghiên cứu:** Các thuật toán phát hiện nốt phổi tự động trước đây được đánh giá trên tập dữ liệu và tiêu chí khác nhau nên không thể so sánh khách quan; cần một chuẩn benchmark thống nhất từ LIDC-IDRI để đo lường cả phát hiện ứng viên và giảm dương tính giả (*False Positive Reduction*).
2. **Dataset sử dụng:** **LUNA16**, trích xuất từ LIDC-IDRI sau khi lọc các ca có độ dày lát cắt $> 2.5\text{ mm}$ hoặc lát cắt bị thiếu/không đồng đều, còn **888 ca CT** với **1.186 nốt phổi chuẩn** ($\ge 3\text{ mm}$, được ít nhất $3/4$ bác sĩ đồng thuận).
3. **Thuật toán:** Đánh giá hai bài toán con: (1) *Complete Nodule Detection* (phát hiện toàn diện từ CT thô) và (2) *False Positive Reduction* (phân loại các tọa độ ứng viên cho trước bằng CNN đa góc nhìn 2D/3D), đồng thời nghiên cứu kết hợp đa mô hình (*ensemble*).
4. **Kiến trúc:** Chủ yếu sử dụng mạng nơ-ron tích chập sâu (2D multi-view CNN, 3D ConvNet, U-Net/ResNet-based detectors) xử lý các khối cắt (*patches*) quanh tọa độ ứng viên.
5. **Phương pháp xử lý dữ liệu:** Chuẩn hóa dữ liệu thành định dạng `.mhd`/`.raw`, áp dụng mặt nạ phân đoạn phổi (*lung segmentation masks*), trích xuất *patches* đa tỷ lệ quanh tọa độ tâm $(x, y, z)$, và chia cố định **10-fold cross-validation theo từng ca CT**.
6. **Phương pháp đánh giá:** Sử dụng đường cong **FROC** (*Free-Response Receiver Operating Characteristic*) và chỉ số **CPM** (*Competition Performance Metric* — độ nhạy trung bình tại 7 ngưỡng dương tính giả: $1/8, 1/4, 1/2, 1, 2, 4, 8$ FP/scan).
7. **Kết quả chính:** Kết hợp nhiều thuật toán phát hiện ứng viên đạt độ nhạy **98.3%** (1.166/1.186 nốt); các mô hình CNN kết hợp cho FP reduction đạt độ nhạy $> 95\%$ ở mức dưới $1.0$ dương tính giả mỗi ca CT.
8. **Hạn chế:** Tập trung vào định vị tọa độ nốt phổi ($\ge 3\text{ mm}$) chứ không phân loại 3 trạng thái lâm sàng (`Normal`, `Benign`, `Malignant`) ở cấp bệnh nhân; chi phí tính toán 3D cao.
9. **Những gì áp dụng vào đồ án LungScan-AI:** Củng cố thiết kế *10-fold/5-fold cross-validation* tách biệt hoàn toàn theo ca/bệnh nhân, đồng thời khẳng định lý do đưa bài toán định vị tọa độ nốt phổi (LUNA16) vào phần *Future Work* để đảm bảo tính trung thực phạm vi nghiên cứu.

---

### Bài báo 3: ResNet (2016)
- **Tác giả:** He, K., Zhang, X., Ren, S., & Sun, J.
- **Năm:** 2016
- **Tên bài:** *Deep Residual Learning for Image Recognition*
- **Venue/Journal:** Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 770–778
- **DOI / URL:** URL: `https://openaccess.thecvf.com/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf`

1. **Vấn đề nghiên cứu:** Khi mạng CNN càng sâu, quá trình tối ưu gặp hiện tượng suy giảm độ chính xác (*degradation problem* — sai số huấn luyện tăng lên chứ không chỉ do overfitting) và triệt tiêu đạo hàm (*vanishing gradients*).
2. **Dataset sử dụng:** ImageNet (ILSVRC 2012: 1,28 triệu ảnh train, 50.000 ảnh val, 1.000 lớp), CIFAR-10 (50.000 train / 10.000 test, 10 lớp), PASCAL VOC và MS COCO.
3. **Thuật toán:** Học phần dư (*Residual Learning*) — thay vì ép các tầng xếp chồng học trực tiếp ánh xạ $\mathcal{H}(x)$, mạng học hàm phần dư $\mathcal{F}(x) := \mathcal{H}(x) - x$ và cộng trực tiếp đầu vào qua kết nối tắt (*shortcut/identity connection*): $y = \mathcal{F}(x, \{W_i\}) + x$.
4. **Kiến trúc:** Các khối phần dư cơ bản (2 tầng $3\times 3$ cho ResNet-18/34) và khối *Bottleneck* ($1\times 1 \rightarrow 3\times 3 \rightarrow 1\times 1$ cho **ResNet-50/101/152**), kết hợp Batch Normalization, ReLU, Global Average Pooling và tầng Fully Connected cuối.
5. **Phương pháp xử lý dữ liệu:** Chuẩn hóa ảnh theo trung bình/độ lệch chuẩn kênh màu RGB, thay đổi kích thước ngắn nhất ngẫu nhiên (*scale augmentation*), cắt ảnh $224 \times 224$, lật ngang ngẫu nhiên và biến đổi màu chuẩn ImageNet.
6. **Phương pháp đánh giá:** Đánh giá Top-1 / Top-5 error trên tập validation/test của ImageNet, độ chính xác trên CIFAR-10 và mAP cho phát hiện vật thể trên COCO/PASCAL VOC.
7. **Kết quả chính:** ResNet-152 đạt Top-5 error **3.57%** trên ImageNet (vô địch ILSVRC 2015), giảm chi phí tính toán hơn VGG dù sâu gấp nhiều lần và dễ dàng hội tụ khi tăng chiều sâu.
8. **Hạn chế:** Khi chuyển sang ảnh y khoa (như CT phổi cỡ mẫu nhỏ), phiên bản gốc 1.000 lớp cần thay thế đầu ra, tinh chỉnh tốc độ học và dễ quá khớp nếu không kiểm soát augmentation/regularization.
9. **Những gì áp dụng vào đồ án LungScan-AI:** Làm **mô hình chính (Primary Model: `ResNet50`)** của Module A nhờ trích xuất đặc trưng ổn định qua Transfer Learning từ ImageNet, chuẩn đầu vào $224 \times 224$ 3 kênh và tương thích trực tiếp với **Grad-CAM** tại tầng tích chập cuối `layer4[-1]`.

---

### Bài báo 4: Grad-CAM (2017)
- **Tác giả:** Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D.
- **Năm:** 2017
- **Tên bài:** *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*
- **Venue/Journal:** Proceedings of the IEEE International Conference on Computer Vision (ICCV), 618–626
- **DOI / URL:** URL: `https://openaccess.thecvf.com/content_ICCV_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html`

1. **Vấn đề nghiên cứu:** Các mô hình CNN sâu hoạt động như "hộp đen", khó giải thích vùng ảnh nào dẫn tới dự đoán; phương pháp CAM trước đó bắt buộc phải thay đổi kiến trúc bằng Global Average Pooling ngay trước lớp softmax và retrain lại mạng.
2. **Dataset sử dụng:** ImageNet (ILSVRC), PASCAL VOC 2007/2012, MS COCO và tập đánh giá niềm tin người dùng (*human trust studies*).
3. **Thuật toán:** *Gradient-weighted Class Activation Mapping* — tính đạo hàm của điểm logit lớp mục tiêu $y^c$ theo các bản đồ đặc trưng (*feature maps*) $A^k$ ở tầng tích chập cuối, thực hiện Global Average Pooling theo chiều không gian để thu trọng số tầm quan trọng $\alpha_k^c$, rồi lấy tổ hợp tuyến tính qua hàm $\text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$.
4. **Kiến trúc:** Áp dụng hậu kiểm (*post-hoc*) lên mọi kiến trúc CNN bất kỳ (VGG, ResNet, DenseNet, VQA/Image Captioning) mà không cần sửa cấu trúc mạng hay huấn luyện lại; có thể kết hợp Guided Backpropagation thành *Guided Grad-CAM*.
5. **Phương pháp xử lý dữ liệu:** Chuẩn hóa ảnh đầu vào đúng quy trình tiền xử lý của mạng nền, nội suy song tuyến (*bilinear upsampling*) bản đồ nhiệt từ kích thước feature map cuối (ví dụ $7\times 7$ ở ResNet50) lên kích thước ảnh gốc $224\times 224$ để phủ (*overlay*).
6. **Phương pháp đánh giá:** Đánh giá định vị yếu (*weakly-supervised localization error* trên ILSVRC), tính nhất quán với nhận diện người dùng, thử nghiệm *sanity checks* độ tin cậy và phát hiện thiên lệch dữ liệu (*dataset bias*).
7. **Kết quả chính:** Grad-CAM tạo giải thích trực quan phân biệt theo từng lớp (*class-discriminative*), vượt CAM về tính tổng quát kiến trúc và cải thiện đáng kể khả năng con người tin tưởng/kiểm tra lỗi mô hình.
8. **Hạn chế:** Độ phân giải không gian phụ thuộc kích thước feature map cuối (thô, không có độ chính xác biên mức pixel); **chỉ là bản đồ chú ý giải thích đặc trưng**, không thay thế khung bao phát hiện (*bounding box*) hay phân đoạn (*segmentation*).
9. **Những gì áp dụng vào đồ án LungScan-AI:** Tích hợp vào `src/xai/gradcam.py` tại tầng `layer4[-1]` của `ResNet50` để sinh trực quan hóa 3 cột (*Original – Heatmap – Overlay*) trên giao diện Streamlit, kèm chú thích miễn trừ rõ ràng rằng Grad-CAM không phải là phân đoạn tổn thương.

---

## Phần II: NLP, Embeddings & Hệ gợi ý Tài liệu Y khoa

### Bài báo 5: Sentence-BERT (2019)
- **Tác giả:** Reimers, N., & Gurevych, I.
- **Năm:** 2019
- **Tên bài:** *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*
- **Venue/Journal:** Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP), 3982–3992
- **DOI / URL:** URL: `https://aclanthology.org/D19-1410/`

1. **Vấn đề nghiên cứu:** BERT gốc yêu cầu đưa cả cặp văn bản vào cùng lúc (*Cross-Encoder*), gây bùng nổ chi phí tính toán $O(N^2)$ (tìm cặp tương đồng nhất trong 10.000 câu mất ~65 giờ), không thể dùng cho tìm kiếm ngữ nghĩa thời gian thực hay gom cụm quy mô lớn.
2. **Dataset sử dụng:** Huấn luyện trên tập suy luận ngôn ngữ tự nhiên **SNLI** (~570.000 cặp câu) và **MNLI** (~433.000 cặp câu); đánh giá trên các bộ **STS** (STS12–16, STS-B, SICK-R) và bộ tác vụ SentEval.
3. **Thuật toán:** Sử dụng kiến trúc mạng **Siamese và Triplet** tinh chỉnh trên BERT/RoBERTa để học không gian vector câu độc lập, tối ưu bằng hàm mất mát phân loại (trên $[u, v, |u - v|]$), hàm hồi quy Cosine Similarity hoặc Triplet Loss.
4. **Kiến trúc:** Hai nhánh Transformer chia sẻ trọng số (*weight-tied Siamese BERT*), theo sau là tầng gộp (*Mean Pooling* mặc định, Max Pooling hoặc `[CLS]`) tạo embedding kích thước cố định (ví dụ 768 chiều) so sánh trực tiếp bằng **Cosine Similarity**.
5. **Phương pháp xử lý dữ liệu:** Tokenize văn bản theo chuẩn WordPiece/BPE của BERT/RoBERTa, chuẩn hóa câu cặp từ SNLI/MNLI và ánh xạ nhãn tương đồng về dải $[0, 1]$ cho STS.
6. **Phương pháp đánh giá:** Hệ số tương quan hạng **Spearman** ($\rho$) trên các bộ benchmark STS và độ chính xác trên 7 tác vụ phân loại chuyển giao SentEval, kèm đo thời gian suy luận (*inference latency*).
7. **Kết quả chính:** Giảm thời gian tìm cặp tương đồng trong 10.000 câu từ **~65 giờ xuống còn ~5 giây** mà vẫn vượt trội các phương pháp embedding câu trước đó (như InferSent, Universal Sentence Encoder) trên các bộ STS.
8. **Hạn chế:** Mô hình SBERT tổng quát huấn luyện trên ngữ liệu phổ thông có thể kém nhạy với thuật ngữ chuyên sâu y sinh nếu không chọn biến thể chuyên miền hoặc không kết hợp bộ lọc tri thức.
9. **Những gì áp dụng vào đồ án LungScan-AI:** Là bộ mã hóa ngữ nghĩa cốt lõi cho **Module B** (`src/nlp/sentence_embedding.py` & `src/recommender/semantic_recommender.py`), tính trước embedding cho kho 500–2.000 bài báo PubMed/Europe PMC và truy xuất nhanh bằng Cosine Similarity.

---

### Bài báo 6: SPECTER (2020)
- **Tác giả:** Cohan, A., Feldman, S., Beltagy, I., Downey, D., & Weld, D. S.
- **Năm:** 2020
- **Tên bài:** *SPECTER: Document-level Representation Learning using Citation-informed Transformers*
- **Venue/Journal:** Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL), 2270–2282
- **DOI / URL:** URL: `https://aclanthology.org/2020.acl-main.207/`

1. **Vấn đề nghiên cứu:** Các mô hình ngôn ngữ như BERT/SciBERT chỉ tối ưu ở mức token hoặc câu (*masked language modeling*), thiếu tín hiệu liên kết giữa các tài liệu khoa học nên biểu diễn cấp toàn văn bản (*document-level*) còn hạn chế khi khuyến nghị hoặc phân loại bài báo.
2. **Dataset sử dụng:** Huấn luyện trên ~146.000 bài báo truy vấn (kèm đồ thị trích dẫn từ Semantic Scholar); đánh giá trên bộ benchmark **SciDocs** mới gồm 7 tác vụ (phân loại chủ đề MAG/MeSH, dự đoán trích dẫn, gợi ý bài báo liên quan...).
3. **Thuật toán:** Tiền huấn luyện Transformer bằng tín hiệu **đồ thị trích dẫn (*citation graph*)** thông qua hàm mất mát **Triplet Margin Loss** $L = \max(d(P^Q, P^+) - d(P^Q, P^-) + m, 0)$ kéo bài báo nguồn gần bài báo được trích dẫn và đẩy xa bài báo âm tính (dễ và khó).
4. **Kiến trúc:** Khởi tạo từ **SciBERT** (12 tầng Transformer chuyên văn bản khoa học), đầu vào ghép `[CLS] Title [SEP] Abstract`, lấy vector ẩn cuối cùng của `[CLS]` làm biểu diễn tài liệu 768 chiều (không cần fine-tune lại cho tác vụ xuôi).
5. **Phương pháp xử lý dữ liệu:** Chuẩn hóa cặp `(Title, Abstract)`, khai thác trích dẫn trực tiếp làm mẫu dương và chọn mẫu âm ngẫu nhiên lẫn mẫu âm khó (*hard negatives* — trích dẫn gián tiếp bậc 2).
6. **Phương pháp đánh giá:** Đánh giá trên toàn bộ 7 tác vụ của **SciDocs** bằng các chỉ số chuẩn xếp hạng/phân loại: **nDCG**, **MAP**, Macro-F1 và Accuracy.
7. **Kết quả chính:** Đạt kết quả dẫn đầu trên SciDocs (vượt SciBERT, Sent2Vec và các phương pháp dựa trên đồ thị đơn thuần) mà không cần tinh chỉnh riêng theo từng tác vụ.
8. **Hạn chế:** Chỉ dùng *Title + Abstract* (chưa xử lý toàn văn Full-text), và phụ thuộc vào độ phủ đồ thị trích dẫn khi huấn luyện; bài báo mới chưa có trích dẫn khó tận dụng tín hiệu citation trực tiếp trong lúc pretrain.
9. **Những gì áp dụng vào đồ án LungScan-AI:** Định hướng cách biểu diễn tài liệu khoa học bằng cách kết hợp **Tiêu đề + Tóm tắt (`Title + Abstract`)**, làm cơ sở chọn mô hình embedding khoa học/y sinh (hoặc đối chứng Sentence-BERT/SPECTER) và áp dụng chuẩn đánh giá xếp hạng (`NDCG@5`, `MRR`, `Precision@5`, `Recall@5`).

---

### Bài báo 7: Health Recommender Systems Scoping Review (2023)
- **Tác giả:** Sun, Y., Zhou, J., Ji, M., Pei, L., & Wang, Z.
- **Năm:** 2023
- **Tên bài:** *Development and Evaluation of Health Recommender Systems: Systematic Scoping Review and Evidence Mapping*
- **Venue/Journal:** Journal of Medical Internet Research (JMIR), 25, e38184
- **DOI / URL:** DOI: `10.2196/38184` | URL: `https://www.jmir.org/2023/1/e38184/`

1. **Vấn đề nghiên cứu:** Hệ gợi ý y tế (HRS) phát triển nhanh nhưng thiếu cái nhìn tổng hợp về phương pháp kỹ thuật, mức độ tích hợp tri thức/người dùng và quy trình đánh giá hiệu quả thực tế.
2. **Dataset sử dụng:** Tổng quan hệ thống (*Scoping Review*) theo chuẩn PRISMA-ScR trên 6 cơ sở dữ liệu học thuật đến 30/06/2022, sàng lọc và phân tích **51 nghiên cứu HRS** đạt tiêu chuẩn.
3. **Thuật toán:** Thống kê và lập bản đồ bằng chứng (*Evidence Mapping*) đối chiếu các họ thuật toán gợi ý: *Hybrid Filtering* (23/51 nghiên cứu), *Content-Based*, *Knowledge-Based*, *Collaborative Filtering* và *Rule-Based*.
4. **Kiến trúc:** Phân loại kiến trúc triển khai HRS (ứng dụng di động, hệ thống web, tích hợp hồ sơ/tri thức miền và cơ chế giải thích gợi ý).
5. **Phương pháp xử lý dữ liệu:** Áp dụng quy trình lọc trùng lặp tài liệu, trích xuất độc lập bởi nhiều nhà nghiên cứu theo các trục: miền ứng dụng, kỹ thuật gợi ý, yếu tố cá nhân hóa và phương pháp đánh giá.
6. **Phương pháp đánh giá:** Phân tích định lượng tỷ lệ các nghiên cứu dùng đánh giá ngoại tuyến (*offline algorithmic evaluation*: 62.7% — 32/51) so với đánh giá có người dùng tham gia (*human-centered/clinical evaluation*: 33.3% — 17/51).
7. **Kết quả chính:** **Hệ gợi ý lai (*Hybrid Recommender Systems*)** là hướng tiếp cận phổ biến và hiệu quả nhất trong y tế (23/51 nghiên cứu); chỉ 19.6% (10/51) thiết kế tích hợp rõ ưu tiên người dùng ngay từ đầu và phần lớn thiếu chuẩn đánh giá thống nhất.
8. **Hạn chế:** Vì là bài tổng quan phạm vi (*scoping review*), nghiên cứu không thực hiện meta-analysis gộp chỉ số định lượng đồng nhất và không kiểm định trực tiếp một hệ thống phần mềm cụ thể.
9. **Những gì áp dụng vào đồ án LungScan-AI:** Khẳng định lựa chọn **Hybrid Recommendation** (kết hợp *Semantic Similarity + Knowledge-Based Filtering + Topic/Modality Matching*), loại bỏ *Collaborative Filtering* (do bài toán dựa trên ngữ cảnh ca ảnh chứ không có lịch sử hành vi nhiều người dùng) và thiết kế đánh giá định lượng ngoại tuyến minh bạch trên ≥ 30 truy vấn có gán nhãn bởi nhiều thành viên.

---

### Bài báo 8: Emati (2022)
- **Tác giả:** Kart, Ö., Mestiashvili, A., Lachmann, K., Kwasnicki, R., & Schroeder, M.
- **Năm:** 2022
- **Tên bài:** *Emati: A Recommender System for Biomedical Literature Based on Supervised Learning*
- **Venue/Journal:** Database (Oxford), 2022, baac104
- **DOI / URL:** DOI: `10.1093/database/baac104` | URL: `https://pubmed.ncbi.nlm.nih.gov/36484479/`

1. **Vấn đề nghiên cứu:** Hàng nghìn bài báo y sinh xuất bản mỗi tuần trên PubMed/arXiv khiến nhà nghiên cứu quá tải thông tin; cần một hệ gợi ý tài liệu y sinh hoạt động độc lập với số lượng người dùng (khắc phục vấn đề *cold-start* của lọc cộng tác).
2. **Dataset sử dụng:** Corpus bài báo y sinh tự động thu thập và cập nhật liên tục từ **PubMed** và **arXiv** theo danh sách chủ đề/lĩnh vực của từng người dùng.
3. **Thuật toán:** Tiếp cận gợi ý dựa trên nội dung (*Content-Based*) kết hợp học có giám sát (*Supervised Learning*), so sánh giữa **TF-IDF + Multinomial Naïve Bayes** và **Fine-tuned BERT** để phân loại bài báo liên quan/không liên quan và xuất điểm xác suất xếp hạng.
4. **Kiến trúc:** Pipeline gồm bộ thu thập tự động (*Crawler/Updater*), bộ tiền xử lý văn bản (Title + Abstract), mô-đun phân loại/tính điểm xác suất (`TF-IDF+NB` hoặc `BERT`), và giao diện web/tìm kiếm cá nhân hóa xếp hạng lại kết quả PubMed/arXiv.
5. **Phương pháp xử lý dữ liệu:** Chuẩn hóa dữ liệu thư mục PubMed/arXiv, loại bỏ bài trùng lặp theo định danh bài báo, trích xuất đặc trưng TF-IDF hoặc token hóa cho BERT từ tiêu đề và tóm tắt.
6. **Phương pháp đánh giá:** So sánh trực tiếp mô hình truyền thống (**TF-IDF + Multinomial Naïve Bayes**) với mô hình Transformer (**Fine-tuned BERT**) về độ chính xác phân loại và điểm xác suất xếp hạng trên tập bài báo được gán nhãn.
7. **Kết quả chính:** Chứng minh hệ gợi ý nội dung y sinh không phụ thuộc số lượng người dùng vận hành ổn định trên PubMed/arXiv, cung cấp điểm tin cậy/xếp hạng rõ ràng cho từng bài báo đề xuất.
8. **Hạn chế:** Phụ thuộc vào nhãn phản hồi (relevant/irrelevant) do người dùng cung cấp ban đầu để huấn luyện bộ phân loại riêng, chưa có tầng lọc tri thức cứng (*Knowledge Base*) theo cơ quan và phương thức chẩn đoán hình ảnh (`Organ=Lung`, `Modality=CT`).
9. **Những gì áp dụng vào đồ án LungScan-AI:** Học hỏi cách thu thập và làm sạch corpus từ **PubMed / Europe PMC** (loại trùng theo **DOI/PMID**), thiết kế so sánh baseline **TF-IDF** với **Sentence-BERT** và **Hybrid Ranking**, đồng thời trả về lý do gợi ý cùng định danh DOI/PMID minh bạch.

---

### Bài báo 9: Leakage-Free Patient-Level Evaluation Protocol (2026)
- **Tác giả:** Ahmad, A., Hashmi, M. U., Azam, M., Sarwar, R., & Ali, M.
- **Năm:** 2026
- **Tên bài:** *A Leakage-Free, Patient-Level Evaluation Protocol for Multi-Class Lung CT Diagnosis*
- **Venue/Journal:** Engineering Reports (Wiley), 8(9), e71054
- **DOI / URL:** DOI: `10.1002/eng2.71054` | URL: `https://onlinelibrary.wiley.com/doi/10.1002/eng2.71054`

1. **Vấn đề nghiên cứu:** Nhiều nghiên cứu trước đây dùng bộ dữ liệu CT phổi (như IQ-OTH/NCCD) nhưng chia dữ liệu ngẫu nhiên ở **cấp lát cắt (*slice-level*)**, khiến các lát cắt lân cận của cùng một bệnh nhân xuất hiện ở cả tập Train và Test (*data leakage*), làm kết quả báo cáo bị thổi phồng giả tạo ($>98\%$).
2. **Dataset sử dụng:** Bộ dữ liệu **IQ-OTH/NCCD** gồm **110 bệnh nhân** phân loại đa lớp (`Normal`, `Benign`, `Malignant`).
3. **Thuật toán:** Thiết lập giao thức đánh giá nghiêm ngặt **5-fold Stratified Patient-Level Cross-Validation** có kiểm tra tự động đảm bảo tập `patient_id` giữa các tập tách biệt hoàn toàn (*patient-disjoint*), áp dụng để đánh giá công bằng các mô hình CNN.
4. **Kiến trúc:** Đối chứng 3 kiến trúc CNN chuẩn qua Transfer Learning gồm **ResNet50**, **DenseNet121** và **EfficientNetB3**.
5. **Phương pháp xử lý dữ liệu:** Chuẩn hóa lát cắt CT, tách nhóm hoàn toàn theo `patient_id` trước khi cân bằng lớp hay tăng cường dữ liệu, và tổng hợp dự đoán từ lát cắt lên cấp bệnh nhân.
6. **Phương pháp đánh giá:** Tuân thủ các chuẩn báo cáo AI y khoa **CLAIM** và **TRIPOD+AI**, đo đồng thời Accuracy cấp bệnh nhân, AUC và các chỉ số công bằng theo từng fold không rò rỉ.
7. **Kết quả chính:** Dưới giao thức chống rò rỉ cấp bệnh nhân nghiêm ngặt, các mô hình đạt độ chính xác thực tế từ **81.3% đến 83.1%** với **AUC > 0.87** — thấp hơn rõ rệt so với các con số bị thổi phồng khi chia ngẫu nhiên theo lát cắt, chứng minh mức độ ảnh hưởng nghiêm trọng của *slice-level leakage*.
8. **Hạn chế:** Tập trung vào bài toán phân loại CT 3 lớp và chuẩn đánh giá lâm sàng chứ chưa kết nối với hệ thống giải thích XAI trực quan hoàn chỉnh hay hệ gợi ý tài liệu y khoa theo ngữ cảnh dự đoán.
9. **Những gì áp dụng vào đồ án LungScan-AI:** Là chuẩn phương pháp luận xương sống của toàn dự án: bắt buộc dùng **Dataset 1 có `patient_id`** cho 5-fold Stratified Patient-Level CV, viết unit test tự động kiểm tra giao tập `patient_id` bằng rỗng, báo cáo song song **Patient-level metrics** (chính) và **Image-level metrics** (phụ), và chỉ giải thích/so sánh trên mốc thực tế chống rò rỉ.

---

## Phần III: Tổng hợp Khoảng trống Nghiên cứu & Định hướng Tích hợp vào LungScan-AI

| Khoảng trống từ các công trình trước | Giải pháp tích hợp trong LungScan-AI |
| :--- | :--- |
| **1. Rò rỉ dữ liệu bệnh nhân khi chia slice-level** trên IQ-OTH/NCCD (được chỉ rõ trong *Ahmad et al., 2026*) và trùng lặp ảnh giữa các nguồn | Áp dụng **kiểm toán SHA-256** phát hiện trùng lặp, tách dữ liệu theo **5-fold Stratified Patient-Level CV** trên Dataset 1 (`dhzdww85gy/1`), có unit test kiểm tra `patient_id` không giao nhau và tách riêng Dataset 3 để *External Evaluation*. |
| **2. Hộp đen mô hình CNN & hiểu nhầm Grad-CAM** (*He et al., 2016*; *Selvaraju et al., 2017*; *Armato et al., 2011*) | Huấn luyện đối chứng công bằng `Custom CNN`, `ResNet50`, `EfficientNetB0`; tích hợp **Grad-CAM** tại `layer4[-1]` hiển thị 3 cột (*Original – Heatmap – Overlay*) nhưng phân định rõ đây không phải bounding box hay segmentation (như LIDC-IDRI/LUNA16). |
| **3. Mất cân bằng lớp nghiêm trọng ở lớp `Benign`** (chỉ 15 BN / 115 ảnh trong Dataset 1) | Sử dụng `WeightedRandomSampler` / Class Weighting **chỉ trong tập Train** từng fold, kết hợp Data Augmentation và đánh giá bằng *Balanced Accuracy, Macro F1, Sensitivity (Malignant), Specificity, ROC-AUC*. |
| **4. Khoảng cách giữa kết quả ảnh CT và tài liệu y khoa liên quan** (*Reimers & Gurevych, 2019*; *Cohan et al., 2020*; *Kart et al., 2022*; *Sun et al., 2023*) | Xây dựng **Module B** kết nối trực tiếp nhãn dự đoán từ Module A vào **Knowledge-Based Filter** (`Organ=Lung`, `Modality=CT`) + **Sentence-BERT Cosine Similarity** + **Hybrid Ranking** (`0.70 SemSim + 0.20 TopicMatch + 0.10 ModalityMatch`), hiển thị lý do gợi ý và DOI/PMID xác thực, đánh giá trên ≥ 30 truy vấn chuẩn hóa bằng `Precision@5, Recall@5, NDCG@5, MRR`. |
