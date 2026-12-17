# Nhật ký thực nghiệm MRI gối

Bảng tạo từ [registry.csv](registry.csv). Mở mã lượt để xem notebook. Dấu — nghĩa là chưa có thông tin hoặc không áp dụng.

Điểm Public và Private là điểm Kaggle. CV và OOF là BCE trên dữ liệu huấn luyện. Xem nguồn và chú thích trước khi so sánh.

| Mã lượt | Ngày | Trạng thái | Head hoặc tác vụ | Nhãn | Public | Private |
|---|---|---|---|---|---:|---:|
| [PREP-MRI](../pipeline/01_preprocessing.ipynb) | 2026-12-10 | Đã chạy | Cache MRI | — | — | — |
| [PREP-LABEL](../pipeline/01_label_preparation.ipynb) | — | Đã chạy | Trích nhãn từ Report | Y và W | — | — |
| [NB02](../pipeline/02_cache_check.ipynb) | — | Đã chuẩn bị | Kiểm tra cache | — | — | — |
| [EXP01-NB04](../experiments/exp01_fusion/04_predict.ipynb) | 2026-12-13 | Đã chạy | Ensemble 5 fold | Mix5 | 0.818 | 0.812 |
| [EXP01B-NB03](../experiments/exp01_fusion/03_train_cv.ipynb) | 2026-12-13 | Đã chạy | Concat + Attention MIL | Mix5 | — | — |
| [EXP02-NB05](../experiments/exp02_finetune/05_coatnet2_fast.ipynb) | — | Đã chuẩn bị | Gated Attention MIL | labels.npz | — | — |
| [EXP02-NB06](../experiments/exp02_finetune/06_convnext_tiny_fast.ipynb) | 2026-12-17 | Đã khởi chạy | Gated Attention MIL | labels.npz | — | — |
| [EXP03-NB09](../experiments/exp03_feature_fusion/09_feature_fusion.ipynb) | 2026-12-15 | Đã chạy | Concat + BiLSTM Attention | Mix5 + Gold58 | 0.948 | 0.935 |
| [EXP04-NB10](../experiments/exp04_late_fusion/10_three_heads.ipynb) | 2026-12-16 | Đã chạy | BiLSTM Attention + MIL + Transformer | Mix5 + Gold58 | 0.955 | 0.945 |
| [EXP05-NB11](../experiments/exp05_join_late_fusion/11_three_branches.ipynb) | 2026-12-16 | Đã chạy | 3 nhánh BiLSTM Attention | Mix5 + Gold58 | — | — |
| [NB12](../experiments/nb12_report_labels/12_report_labels.ipynb) | — | Đã báo điểm | BiLSTM Attention + MIL + Transformer | labels.npz | 0.935 | 0.915 |

## Cấu hình

| Mã lượt | Backbone | Chia tập | Loss | Epoch tối đa | Seed | CV BCE | OOF BCE |
|---|---|---|---|---:|---:|---:|---:|
| PREP-MRI | — | — | — | — | — | — | — |
| PREP-LABEL | — | — | — | — | 2026 | — | — |
| NB02 | — | — | — | — | — | — | — |
| EXP01-NB04 | CoAtNet-2 + ConvNeXt-Tiny | Test | — | — | — | — | — |
| EXP01B-NB03 | CoAtNet-2 + ConvNeXt-Tiny | 5 fold, giữ riêng Gold58 | Masked Soft BCE | 30 | 42 | 0.383616 | 0.383578 |
| EXP02-NB05 | CoAtNet-2 | Fold 0, giữ riêng Gold58 | Weighted Soft BCE | 25 | 42 | — | — |
| EXP02-NB06 | ConvNeXt-Tiny | Fold 0, giữ riêng Gold58 | Weighted Soft BCE | 25 | 42 | — | — |
| EXP03-NB09 | CoAtNet-2 + ConvNeXt-Small (G36) | 4.397 ca, không validation | Masked Soft BCE | 12 | 42 | — | — |
| EXP04-NB10 | CoAtNet-2 + ConvNeXt-Small (G36) | 4.397 ca, không validation | Masked Soft BCE | 12 | 42 | — | — |
| EXP05-NB11 | CoAtNet-2 + ConvNeXt-Small (G36) | 4.397 ca, không validation | Masked Soft BCE | 12 | 42 | — | — |
| NB12 | CoAtNet-2 + ConvNeXt-Small (G36) | 4.397 ca, không validation | Weighted Soft BCE | 12 | 42 | — | — |

## Nguồn và lưu ý

Các đường dẫn tương đối tính từ thư mục `RSNA experiment` trên Drive. Ô nguồn trống ứng với bản lấy từ máy.

### PREP-MRI

- **Ghi chú** · Bản chạy có SHARD_IDS = [0, 1]. Dùng 8 cặp từ [0, 1] tới [14, 15] để tạo đủ 16 shard. Cache cb203595b7a04c901c78.
- **Notebook gốc** · `10_12_26_00_preprocessing/preprocessing.ipynb`

### PREP-LABEL

- **Ghi chú** · Không có ngày chạy chính xác. Tệp labels.npz chứa 4.407 ca, 12 nhãn và trọng số. Fold cho NB05 và NB06 lấy từ cache.
- **Notebook gốc** · `10_12_26_00_preprocessing/01_label_preparation.ipynb`
- **Kết quả** · `10_12_26_00_preprocessing/labels.npz`

### NB02

- **Ghi chú** · Bản tiện ích trên máy. Cấu hình mặc định dùng shard 0 để kiểm tra nhanh.

### EXP01-NB04

- **Ghi chú** · NB04 kiểm tra mã băm của 5 head trong 2026-12-12_cv5. Không ghép với ZIP của EXP01B.
- **Nguồn điểm** · Excel, dòng EXP01 dùng checkpoint 12/12. Điểm của lượt gốc.
- **Notebook gốc** · `13_12_26_exp01_fusion/13_12_26_prediction.ipynb`

### EXP01B-NB03

- **Ghi chú** · Trích từ config.csv trong ZIP. Epoch tốt nhất của fold 0–4 lần lượt là 14, 12, 15, 12, 7. Checkpoint thuộc 2026-12-13_EXP01B_cv5.
- **Notebook gốc** · `13_12_26_exp01_fusion/fusion.ipynb`
- **Kết quả** · `13_12_26_exp01_fusion/results.zip`

### EXP02-NB05

- **Ghi chú** · Bản Fast trên máy. Đã kiểm thử CPU. Chưa có kết quả Kaggle của bản này.

### EXP02-NB06

- **Ghi chú** · Bản Fast trên máy. Đã thấy log Kaggle ở epoch 1. Chưa đối chiếu kết quả cuối. Thời lượng phiên đặt 6,5 giờ.

### EXP03-NB09

- **Ghi chú** · Tên thư mục trong ZIP là 2026-12-15_EXP05_bilstm_attention. Mã EXP03 theo thư mục Drive. NB11 dùng last_head.pt của lượt này.
- **Nguồn điểm** · Ảnh Kaggle sau hạn · fusion top3 team model V1
- **Notebook gốc** · `15_12_26_exp03_feature_fusion/feature-fusion-top3-team-model.ipynb`
- **Kết quả** · `15_12_26_exp03_feature_fusion/results.zip`

### EXP04-NB10

- **Ghi chú** · Trung bình xác suất của ba head trên cùng đặc trưng ghép. NB12 cần thư mục rsna_features của NB10.
- **Nguồn điểm** · Ảnh Kaggle sau hạn · join late fusion 3 head V1. Ghép theo tên và cấu hình.
- **Notebook gốc** · `16_12_26_exp04-late_fusion/16_12_26_late_fusion.ipynb`
- **Kết quả** · `16_12_26_exp04-late_fusion/late_fusion.zip`

### EXP05-NB11

- **Ghi chú** · Huấn luyện 2 head riêng và dùng lại head NB09. Ảnh Kaggle có một bản Fork đạt Public 0.953 và Private 0.941. Chưa xác nhận Fork là NB11 nên để trống hai cột điểm.
- **Notebook gốc** · `16_12_26_exp05_join_late_fusion/16_12_26join-late-fusion.ipynb`
- **Kết quả** · `16_12_26_exp05_join_late_fusion/join_late_fusion.zip`

### NB12

- **Ghi chú** · Bản mã trên máy. Dùng đặc trưng của NB10, thay nguồn nhãn và cách tính loss. Chưa gán số EXP trên Drive.
- **Nguồn điểm** · Người thực hiện báo điểm NB12, chưa có bản chạy trên Drive.
