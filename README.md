# RSNA Knee Abnormality Detection

[Nhật ký thực nghiệm](experiments/README.md) · [Bảng CSV](experiments/registry.csv) · [Chuẩn bị dữ liệu](experiments/10_12_26_00_preprocessing/) · [Các bản tham khảo](notebooks/references/)

Mỗi dòng trong nhật ký dẫn tới đúng notebook, thông số, nguồn điểm và vị trí kết quả trên Google Drive. Bản chạy gốc nằm trong `G:\My Drive\RSNA experiment`. Repo giữ mã và mô tả từng ô. Các bản nhập từ Drive đã bỏ output, lịch sử thực thi và thông tin phiên Kaggle.

## Chọn notebook

| Mục tiêu | Notebook | Đầu vào cần chú ý |
|---|---|---|
| Tạo cache ảnh | [01 · Tiền xử lý](experiments/10_12_26_00_preprocessing/preprocessing.ipynb) | Ảnh DICOM của cuộc thi. Bản lưu chạy cặp shard 0 và 1. Chạy tám cặp liên tiếp tới 14 và 15 để tạo đủ 16 shard. |
| Chuẩn bị nhãn | [01 · Trích nhãn báo cáo](experiments/10_12_26_00_preprocessing/01_label_preparation.ipynb) | Xuất `labels.npz` chứa nhãn Y và trọng số W. Đây là bước độc lập với tiền xử lý ảnh. |
| Đánh giá 5 fold | [03 · EXP01B](experiments/13_12_26_exp01_fusion/fusion.ipynb) | Cache, Mix5 và hai backbone ImageNet. W&B mặc định online, lấy khóa từ Kaggle Secrets. |
| Dự đoán từ EXP01 | [04 · Ensemble](experiments/13_12_26_exp01_fusion/13_12_26_prediction.ipynb) | Dùng 5 checkpoint của `2026-12-12_cv5`. Bản này kiểm tra mã băm từng head, còn ZIP đi kèm NB03 là lượt EXP01B khác. |
| Fine-tune fold 0 | [05 · CoAtNet-2](experiments/17_12_26_exp02_finetune/05_RSNA_CoAtNet2_Report_Fast.ipynb) và [06 · ConvNeXt-Tiny](experiments/17_12_26_exp02_finetune/06_RSNA_ConvNeXt_Tiny_Report_Fast.ipynb) | Cache, `labels.npz` và trọng số ImageNet. Hai lượt độc lập, có thể học tiếp bằng `last.pt` tương ứng. |
| Ghép đặc trưng G36 | [09 · Một head](experiments/15_12_26_exp03_feature_fusion/feature-fusion-top3-team-model.ipynb) hoặc [10 · Ba head](experiments/16_12_26_exp04-late_fusion/16_12_26_late_fusion.ipynb) | Dữ liệu cuộc thi, cache, G36 và Mix5. Cả hai notebook tự học head rồi dự đoán. |
| Kết hợp ba nhánh | [11 · Ensemble](experiments/16_12_26_exp05_join_late_fusion/16_12_26join-late-fusion.ipynb) | Gắn thêm `last_head.pt` từ NB09. NB11 học hai nhánh riêng. |
| Thay nhãn cho ba head | [12 · Nhãn báo cáo](experiments/16_12_26_nb12_report_labels/12_RSNA_G36_3_heads_Report_Labels.ipynb) | Dùng `rsna_features` từ NB10, `labels.npz`, dữ liệu cuộc thi và G36. |

### Đọc kết quả

- **EXP** là nhóm thí nghiệm trên Drive, **NB** là số notebook. NB09 ghi `EXP05` trong tên output cũ nhưng thuộc EXP03 theo Drive. Đường dẫn gốc vẫn được giữ để NB11 tìm đúng head.
- **NB09–12** học trên 4.397 ca có ảnh, gồm 58 ca Gold. Các lượt này không có tập validation riêng. Điểm Kaggle sau hạn chỉ dùng để đối chiếu kết quả, không dùng thay cho đánh giá độc lập.
- **NB05 và NB06** dùng 3.486 ca train, 853 ca validation và giữ riêng 58 ca Gold. So sánh loss giữa các lần chạy cần cùng bộ nhãn, trọng số và cách chia tập.
- **Bản trên máy** gồm NB05 Fast, NB06 Fast và NB12. Ngày trong tên thư mục của ba bản này lấy theo ngày tạo file trên máy. Các bản từ Drive giữ nguyên tên thư mục và tên file gốc. Trạng thái trong bảng là lần ghi nhận gần nhất.
- Sáu notebook từ thư mục `code/` cũ được giữ nguyên trong [khám phá dữ liệu](notebooks/exploration/) và [tham khảo](notebooks/references/). Chúng có thể dùng đường dẫn hoặc thư viện của môi trường gốc.

## Ghi thêm một lần chạy

1. Lưu bản Kaggle đã chạy và tệp kết quả trong một thư mục mới trên Drive. Lệnh nhập giữ nguyên tên thư mục có ngày và tên tệp dưới `experiments/`. Giữ bản trước để đối chiếu.
2. Từ thư mục gốc repo, dùng Python 3.10 trở lên. Ví dụ dưới đây minh họa một lần chạy mới, cần thay tên tệp và ngày cho phù hợp.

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

Các lệnh quản lý chỉ dùng thư viện chuẩn. Lệnh `add` đọc từ thư mục Drive mặc định ở trên, có thể đổi bằng `--drive` hoặc biến `RSNA_EXPERIMENT_DIR`. Dùng dấu `/` cho đường dẫn tương đối trong bảng. Lệnh `check` chạy được khi không kết nối Drive. Thêm `--drive` để đối chiếu SHA-256 của từng notebook gốc, nội dung từng ô và sự hiện diện của tệp kết quả. Lệnh này không giải nén tệp ZIP.

## Môi trường và dữ liệu

- Khi import lên Kaggle, gắn lại nguồn ở **Add Input** theo ô cấu hình của từng notebook. Kiểm tra tên chủ sở hữu và đường dẫn trên tài khoản đang dùng. Giữ các notebook chứa dữ liệu riêng tư ở chế độ Private.
- `requirements.txt` phục vụ phân tích dữ liệu trên máy. Các notebook GPU dùng môi trường Kaggle với PyTorch, timm và các thư viện ghi trong từng notebook. Để chạy trích nhãn trên máy, đặt `RSNA_PROJECT_ROOT` tới thư mục repo và `RSNA_DATA_ROOT` tới nơi có CSV cùng hai thư mục `train_series` và `test_series`.
- Các tệp trong `data/` đã được Git theo dõi từ trước. Không thêm dữ liệu bệnh nhân, nhãn trích xuất, khóa API, bộ nhớ đệm ảnh hay trọng số vào Git. Kiểm tra quyền sử dụng dữ liệu trước khi chia sẻ repo.
