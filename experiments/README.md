# Nhật ký thực nghiệm MRI gối

Bảng tạo từ [registry.csv](registry.csv). Mở mã lượt để xem notebook hoặc tải HTML về xem ngoại tuyến. Dấu — nghĩa là chưa có thông tin hoặc không áp dụng.

Điểm Public và Private là điểm Kaggle. CV và OOF là BCE trên dữ liệu huấn luyện. Xem nguồn và chú thích trước khi so sánh.

| Mã lượt | HTML | Ngày chạy | Trạng thái | Head hoặc tác vụ | Nhãn | Public | Private |
|---|---|---|---|---|---|---:|---:|
| [PREP-MRI](../experiments/10_12_26_00_preprocessing/10_12_26_preprocessing.ipynb) | [Xem HTML](../experiments/10_12_26_00_preprocessing/10_12_26_preprocessing.html) | 2026-12-10 | Đã chạy | Cache MRI | — | — | — |
| [PREP-LABEL](../experiments/10_12_26_00_preprocessing/10_12_26_01_label_preparation.ipynb) | [Xem HTML](../experiments/10_12_26_00_preprocessing/10_12_26_01_label_preparation.html) | — | Đã chạy | Trích nhãn từ Report | Y và W | — | — |
| [EXP01-NB04](../experiments/13_12_26_exp01_fusion/13_12_26_prediction.ipynb) | [Xem HTML](../experiments/13_12_26_exp01_fusion/13_12_26_prediction.html) | 2026-12-13 | Đã chạy | Ensemble 5 fold | Mix5 | 0.818 | 0.812 |
| [EXP01B-NB03](../experiments/13_12_26_exp01_fusion/13_12_26_fusion.ipynb) | [Xem HTML](../experiments/13_12_26_exp01_fusion/13_12_26_fusion.html) | 2026-12-13 | Đã chạy | Concat + Attention MIL | Mix5 | — | — |
| [EXP03-NB09](../experiments/15_12_26_exp03_feature_fusion/15_12_26_feature-fusion-top3-team-model.ipynb) | [Xem HTML](../experiments/15_12_26_exp03_feature_fusion/15_12_26_feature-fusion-top3-team-model.html) | 2026-12-15 | Đã chạy | Concat + BiLSTM Attention | Mix5 + Gold58 | 0.948 | 0.935 |
| [EXP04-NB10](../experiments/16_12_26_exp04-late_fusion/16_12_26_late_fusion.ipynb) | [Xem HTML](../experiments/16_12_26_exp04-late_fusion/16_12_26_late_fusion.html) | 2026-12-16 | Đã chạy | BiLSTM Attention + MIL + Transformer | Mix5 + Gold58 | 0.955 | 0.945 |
| [EXP05-NB11](../experiments/16_12_26_exp05_join_late_fusion/16_12_26_join-late-fusion.ipynb) | [Xem HTML](../experiments/16_12_26_exp05_join_late_fusion/16_12_26_join-late-fusion.html) | 2026-12-16 | Đã chạy | 3 nhánh BiLSTM Attention | Mix5 + Gold58 | — | — |
| [EXP06-NB12](../experiments/17_12_26_exp06_fork_exp04_new_label/17_12_26_feature-fusion-and-late-fusion.ipynb) | [Xem HTML](../experiments/17_12_26_exp06_fork_exp04_new_label/17_12_26_feature-fusion-and-late-fusion.html) | 2026-12-17 | Đã chạy | BiLSTM Attention + MIL + Transformer | labels.npz + Gold58 | 0.935 | 0.915 |
| [exp02_convnext_fold0](../experiments/17_12_26_exp02_fine_tunning/17_12_26_convnext_tiny_fine_tunning.ipynb) | [Xem HTML](../experiments/17_12_26_exp02_fine_tunning/17_12_26_convnext_tiny_fine_tunning.html) | 2026-12-17 | Đã chạy | Gated Attention MIL | labels.npz (Y, W) | — | — |
| [exp02_coatnet](../experiments/20_12_26_exp02_coatnet/20_12_26_nb05b_coatnet2_cv5_v1.ipynb) | [Xem HTML](../experiments/20_12_26_exp02_coatnet/20_12_26_nb05b_coatnet2_cv5_v1.html) | 2026-12-20 | Đã chạy | Gated Attention MIL | labels.npz (Y, W) | — | — |
| [exp02_convnext](../experiments/20_12_26_exp02_convnext/20_12_26_nb06b_convnext_tiny_cv5_v1.ipynb) | [Xem HTML](../experiments/20_12_26_exp02_convnext/20_12_26_nb06b_convnext_tiny_cv5_v1.html) | 2026-12-20 | Đã chạy | Gated Attention MIL | labels.npz (Y, W) | — | — |
| [exp02_convnext_pred](../experiments/20_12_26_exp02_convnext_prediction/20_12_26_nb13b_convnext_tiny_fold0_v2.ipynb) | [Xem HTML](../experiments/20_12_26_exp02_convnext_prediction/20_12_26_nb13b_convnext_tiny_fold0_v2.html) | 2026-12-20 | Đã chạy | Gated Attention MIL · dự đoán | — | — | — |

## Cấu hình

| Mã lượt | Backbone | Chia tập | Loss | Epoch tối đa | Seed | CV BCE | OOF BCE |
|---|---|---|---|---:|---:|---:|---:|
| PREP-MRI | — | — | — | — | — | — | — |
| PREP-LABEL | — | — | — | — | 2026 | — | — |
| EXP01-NB04 | CoAtNet-2 + ConvNeXt-Tiny | Test | — | — | — | — | — |
| EXP01B-NB03 | CoAtNet-2 + ConvNeXt-Tiny | 5 fold, giữ riêng Gold58 | Masked Soft BCE | 30 | 42 | 0.383616 | 0.383578 |
| EXP03-NB09 | CoAtNet-2 + ConvNeXt-Small (G36) | 4.397 ca, không validation | Masked Soft BCE | 12 | 42 | — | — |
| EXP04-NB10 | CoAtNet-2 + ConvNeXt-Small (G36) | 4.397 ca, không validation | Masked Soft BCE | 12 | 42 | — | — |
| EXP05-NB11 | CoAtNet-2 + ConvNeXt-Small (G36) | 4.397 ca, không validation | Masked Soft BCE | 12 | 42 | — | — |
| EXP06-NB12 | CoAtNet-2 + ConvNeXt-Small (G36) | 4.397 ca, không validation | Weighted Soft BCE | 12 | 42 | — | — |
| exp02_convnext_fold0 | ConvNeXt-Tiny | Fold 0 · 3.486 train, 853 validation | Weighted Soft BCE | 25 | 42 | — | — |
| exp02_coatnet | CoAtNet-2 | 1/5 fold hoàn tất · fold 1 tạm dừng | Weighted Soft BCE | 25 | 42 | — | — |
| exp02_convnext | ConvNeXt-Tiny | 5/5 fold · 4.339 ca OOF, giữ riêng 58 Gold | Weighted Soft BCE | 25 | 42 | 0.616310 | 0.616277 |
| exp02_convnext_pred | ConvNeXt-Tiny | Test mẫu · 3 ca | — | — | — | — | — |

## Nguồn và lưu ý

Các đường dẫn tương đối tính từ thư mục `RSNA experiment` trên Drive.

### PREP-MRI

- **Ghi chú** · Bản chạy có SHARD_IDS = [0, 1]. Dùng 8 cặp từ [0, 1] tới [14, 15] để tạo đủ 16 shard. Cache cb203595b7a04c901c78.
- **Notebook gốc** · `10_12_26_00_preprocessing/preprocessing.ipynb`

### PREP-LABEL

- **Ghi chú** · Không có ngày chạy chính xác. Tệp labels.npz chứa 4.407 ca, 12 nhãn và trọng số. Fold cho NB05 và NB06 lấy từ cache.
- **Notebook gốc** · `10_12_26_00_preprocessing/01_label_preparation.ipynb`
- **Kết quả** · `10_12_26_00_preprocessing/labels.npz`

### EXP01-NB04

- **Ghi chú** · NB04 kiểm tra mã băm của 5 head trong 2026-12-12_cv5. Không ghép với ZIP của EXP01B.
- **Nguồn điểm** · Excel, dòng EXP01 dùng checkpoint 12/12. Điểm của lượt gốc.
- **Notebook gốc** · `13_12_26_exp01_fusion/13_12_26_prediction.ipynb`
- **Kết quả** · `13_12_26_exp01_fusion/13_12_26_prediction_v2.zip`

### EXP01B-NB03

- **Ghi chú** · Trích từ config.csv trong ZIP. Epoch tốt nhất của fold 0–4 lần lượt là 14, 12, 15, 12, 7. Checkpoint thuộc 2026-12-13_EXP01B_cv5.
- **Notebook gốc** · `13_12_26_exp01_fusion/fusion.ipynb`
- **Kết quả** · `13_12_26_exp01_fusion/results.zip`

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

### EXP06-NB12

- **Ghi chú** · NB12 dùng lại đặc trưng NB10, học ba head trên 4.339 ca có nhãn từ báo cáo và 58 ca Gold, rồi lấy trung bình xác suất. So với EXP04, Public AUC giảm 0,020 và Private AUC giảm 0,030. Cả nhãn và cách tính loss đều thay đổi. Chưa lưu output riêng của phiên này trên Drive.
- **Nguồn điểm** · Nhật ký RSNA_Knee_Experiment_Log, dòng EXP06. Điểm do tác giả cung cấp.
- **Notebook gốc** · `17_12_26_exp06_fork_exp04_new_label/17_12_26_feature-fusion-and-late-fusion.ipynb`

### exp02_convnext_fold0

- **Ghi chú** · NB06 dừng sớm sau 8 epoch. Epoch 3 có wBCE kiểm định thấp nhất (0,620347). Xem thư mục fold_0 trong ZIP NB06B. Mã lần chạy 2026-12-17_NB06_FastW_train_fold0 và lịch sử loss, thời gian cả 8 epoch khớp bản ngày 17/12. Chưa tải được ZIP riêng từ phiên NB06 gốc.
- **Notebook gốc** · `17_12_26_exp02_fine_tunning/17_12_26_convnext_tiny_fine_tunning.ipynb`
- **Kết quả** · `20_12_26_exp02_convnext/20_12_26_nb06b_convnext_tiny_cv5_v1.zip`

### exp02_coatnet

- **Ghi chú** · NB05B v1 giữ fold 0 (epoch 3, wBCE 0,623068). Fold 1 dừng theo thời gian ở ca 3.080/3.452 của epoch 13. Tốt nhất tạm thời ở epoch 8 (0,627316). Chưa có điểm CV hay OOF toàn bộ. Nguồn phat1912/nb05b-coatnet2-cv5-pyspark/1. Đã đối chiếu 853 mã ca kiểm định fold 0, tất cả đều khớp với fold 0 của NB06B.
- **Notebook gốc** · `20_12_26_exp02_coatnet/20_12_26_nb05b_coatnet2_cv5_v1.ipynb`
- **Kết quả** · `20_12_26_exp02_coatnet/20_12_26_nb05b_coatnet2_cv5_v1.zip`

### exp02_convnext

- **Ghi chú** · NB06B v1 dùng PySpark chuẩn bị cache. Epoch tốt nhất của fold 0–4 lần lượt là 3, 25, 4, 3 và 3. Hai cột BCE ghi giá trị có trọng số. Nguồn t13nph4t/nb06b-convnext-tiny-cv5-pyspark/1.
- **Notebook gốc** · `20_12_26_exp02_convnext/20_12_26_nb06b_convnext_tiny_cv5_v1.ipynb`
- **Kết quả** · `20_12_26_exp02_convnext/20_12_26_nb06b_convnext_tiny_cv5_v1.zip`

### exp02_convnext_pred

- **Ghi chú** · NB13B chạy trực tiếp best_model.pt của NB06B fold 0, epoch 3. Tệp submission.csv có 3 dòng và 12 xác suất mỗi ca. Phiên này không huấn luyện. Nguồn phat1912/check-backbone-fine-tune-quality/2.
- **Notebook gốc** · `20_12_26_exp02_convnext_prediction/20_12_26_nb13b_convnext_tiny_fold0_v2.ipynb`
- **Kết quả** · `20_12_26_exp02_convnext_prediction/20_12_26_nb13b_convnext_tiny_fold0_v2.zip`
