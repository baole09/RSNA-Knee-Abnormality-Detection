# RSNA Knee Abnormality Detection

[Nhật ký thực nghiệm](experiments/README.md) · [Bảng CSV](experiments/registry.csv) · [Chuẩn bị dữ liệu](experiments/10_12_26_00_preprocessing/) · [Các bản tham khảo](notebooks/references/)

Mỗi dòng trong nhật ký dẫn tới đúng notebook, thông số, nguồn điểm và vị trí kết quả trên Google Drive. Bản chạy gốc nằm trong `G:\My Drive\RSNA experiment`. Thư mục `experiments/` chỉ chứa các lượt có bản chạy trên Drive. Tệp `.ipynb` giữ nguyên từng byte của bản gốc. Tệp `.html` cùng tên hiển thị mã, log và hình đã lưu, không chạy lại notebook.

Ngày `DD_MM_YY` trong tên file theo thư mục gốc. Ngày chạy trong bảng chỉ ghi khi có thông tin xác nhận. Notebook trích nhãn không có mốc giờ chạy. Hai cột `sha256` và `html_sha256` dùng để kiểm tra bản gốc và HTML.

## Chọn notebook

| Mục tiêu | Notebook | Đầu vào cần chú ý |
|---|---|---|
| Tạo cache ảnh | [01 · Tiền xử lý](experiments/10_12_26_00_preprocessing/10_12_26_preprocessing.ipynb) | Ảnh DICOM của cuộc thi. Bản lưu chạy cặp shard 0 và 1. Chạy tám cặp liên tiếp tới 14 và 15 để tạo đủ 16 shard. |
| Chuẩn bị nhãn | [01 · Trích nhãn báo cáo](experiments/10_12_26_00_preprocessing/10_12_26_01_label_preparation.ipynb) | Xuất `labels.npz` chứa nhãn Y và trọng số W. Đây là bước độc lập với tiền xử lý ảnh. |
| Đánh giá 5 fold | [03 · EXP01B](experiments/13_12_26_exp01_fusion/13_12_26_fusion.ipynb) | Cache, Mix5 và hai backbone ImageNet. W&B mặc định online, lấy khóa từ Kaggle Secrets. |
| Dự đoán từ EXP01 | [04 · Ensemble](experiments/13_12_26_exp01_fusion/13_12_26_prediction.ipynb) | Dùng 5 checkpoint của `2026-12-12_cv5`. Bản này kiểm tra mã băm từng head, còn ZIP đi kèm NB03 là lượt EXP01B khác. |
| Fine-tune ConvNeXt-Tiny | [06 · Fold 0](experiments/17_12_26_exp02_fine_tunning/17_12_26_convnext_tiny_fine_tunning.ipynb) và [06B · 5 fold](experiments/20_12_26_exp02_convnext/20_12_26_nb06b_convnext_tiny_cv5_v1.ipynb) | 16 shard và `labels.npz`. NB06B v1 đã có đủ 4.339 dự đoán ngoài fold. |
| Fine-tune CoAtNet-2 | [05B · Bản 1](experiments/20_12_26_exp02_coatnet/20_12_26_nb05b_coatnet2_cv5_v1.ipynb) | Đã xong fold 0. Checkpoint fold 1 lưu giữa epoch 13. |
| Dự đoán từ ConvNeXt-Tiny | [13B · Fold 0](experiments/20_12_26_exp02_convnext_prediction/20_12_26_nb13b_convnext_tiny_fold0_v2.ipynb) | Dùng ảnh test và `fold_0/best_model.pt` của NB06B, xuất `submission.csv`. |
| Ghép đặc trưng G36 | [09 · Một head](experiments/15_12_26_exp03_feature_fusion/15_12_26_feature-fusion-top3-team-model.ipynb) hoặc [10 · Ba head](experiments/16_12_26_exp04-late_fusion/16_12_26_late_fusion.ipynb) | Dữ liệu cuộc thi, cache, G36 và Mix5. Cả hai notebook tự học head rồi dự đoán. |
| Kết hợp ba nhánh | [11 · Ensemble](experiments/16_12_26_exp05_join_late_fusion/16_12_26_join-late-fusion.ipynb) | Gắn thêm `last_head.pt` từ NB09. NB11 học hai nhánh riêng. |
| Học ba head với nhãn báo cáo | [12 · EXP06](experiments/17_12_26_exp06_fork_exp04_new_label/17_12_26_feature-fusion-and-late-fusion.ipynb) | Gắn dữ liệu cuộc thi, trọng số G36, thư mục `rsna_features` của NB10 và `labels.npz`. NB12 học lại ba head rồi xuất `submission.csv`. |

### Đọc kết quả

- **EXP** là nhóm thí nghiệm trên Drive, **NB** là số notebook. NB09 ghi `EXP05` trong tên output cũ nhưng thuộc EXP03 theo Drive. Đường dẫn gốc vẫn được giữ để NB11 tìm đúng head.
- **EXP02** dùng BCE có trọng số. [Tiến độ CoAtNet-2](experiments/20_12_26_exp02_coatnet/20_12_26_cv_progress.csv) và [kết quả 5 fold ConvNeXt-Tiny](experiments/20_12_26_exp02_convnext/20_12_26_cv_progress.csv) ghi riêng từng fold. Các ZIP trên Drive giữ cấu trúc thư mục Kaggle, kèm tệp JSON chứa danh sách và mã băm để kiểm tra.
- **NB09–12** học trên 4.397 ca có ảnh, gồm 58 ca Gold. Các lượt này không có tập validation riêng. Điểm Kaggle sau hạn chỉ dùng để đối chiếu kết quả, không dùng thay cho đánh giá độc lập.
- Sáu notebook từ thư mục `code/` cũ được giữ nguyên trong [khám phá dữ liệu](notebooks/exploration/) và [tham khảo](notebooks/references/). Chúng có thể dùng đường dẫn hoặc thư viện của môi trường gốc.

## Ghi thêm một lần chạy

1. Lưu bản Kaggle đã chạy và tệp kết quả trong một thư mục mới trên Drive. Lệnh nhập giữ tên thư mục và thêm ngày vào tên notebook lẫn HTML, tránh lặp ngày. Giữ bản trước để đối chiếu.
2. Từ thư mục gốc repo, dùng Python 3.10 trở lên. Cài phụ thuộc cho lệnh nhập bằng `python -m pip install nbconvert nbformat beautifulsoup4`. Ví dụ dưới đây minh họa một lần chạy mới, cần thay tên tệp và ngày cho phù hợp.

```powershell
python tools/experiments.py add EXP07-NB13 "18_12_26_exp07/nb13.ipynb" --date 2026-12-18 --artifact "18_12_26_exp07/results.zip"
```

3. Bổ sung cấu hình và kết quả trong [registry.csv](experiments/registry.csv). Cột `id` là duy nhất. Dùng `prepared`, `started`, `completed`, `reported` hoặc `failed` cho `status`. Điền `score_source` khi có điểm. Để trống giá trị chưa đo. Nếu chạy lại, dùng mã mới và thư mục mới, chẳng hạn `EXP07-NB13-V2`.
4. Cập nhật bảng và kiểm tra trước khi commit.

```powershell
python tools/experiments.py render
python tools/experiments.py check
python tools/experiments.py check --drive "G:\My Drive\RSNA experiment"
python -m unittest discover -s tests
```

Lệnh `add` đọc từ thư mục Drive mặc định ở trên, có thể đổi bằng `--drive` hoặc biến `RSNA_EXPERIMENT_DIR`. Dùng dấu `/` cho đường dẫn tương đối trong bảng. Lệnh `check` kiểm tra cả hai mã băm và liên kết giữa HTML với notebook mà không cần Drive. Thêm `--drive` để đối chiếu SHA-256 của từng notebook gốc, nội dung từng ô và sự hiện diện của tệp kết quả. Lệnh này không giải nén tệp ZIP.

## Môi trường và dữ liệu

- Khi import lên Kaggle, gắn lại nguồn ở **Add Input** theo ô cấu hình của từng notebook. Kiểm tra tên chủ sở hữu và đường dẫn trên tài khoản đang dùng. Giữ các notebook chứa dữ liệu riêng tư ở chế độ Private.
- `requirements.txt` phục vụ phân tích dữ liệu trên máy. Các notebook GPU dùng môi trường Kaggle với PyTorch, timm và các thư viện ghi trong từng notebook. Để chạy trích nhãn trên máy, đặt `RSNA_PROJECT_ROOT` tới thư mục repo và `RSNA_DATA_ROOT` tới nơi có CSV cùng hai thư mục `train_series` và `test_series`.
- Các tệp trong `data/` đã được Git theo dõi từ trước. **Giữ repo riêng tư.** Bằng chứng tiền xử lý có ảnh MRI minh họa và mã ca từ lần chạy. Kiểm tra quyền sử dụng dữ liệu trước khi chia sẻ. Không thêm dữ liệu thô, khóa API hoặc trọng số vào Git.
