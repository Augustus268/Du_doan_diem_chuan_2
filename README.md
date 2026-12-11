# Xây dựng Mô hình Dự báo Điểm chuẩn Trường Đại học Mỏ - Địa chất (HUMG) dựa trên Phân tích Xu hướng Xét tuyển Đại học tại Việt Nam

Dự án Khoa học Dữ liệu & Học máy khai thác **6.329.028 bản ghi điểm thi tốt nghiệp THPTQG (2021–2026)** kết hợp **Chỉ tiêu tuyển sinh (`chi_tieu`)** và lịch sử điểm chuẩn **Trường Đại học Mỏ - Địa chất (HUMG)** nhằm phân tích xu hướng xét tuyển đại học dưới tác động của Chương trình GDPT 2018, mô hình hóa cân bằng Cung – Cầu bách phân vị Miền Bắc và dự báo điểm chuẩn trúng tuyển cho toàn bộ **53 ngành/chương trình đào tạo** (48 ngành Đại trà + 5 chương trình Kỹ sư tài năng STEM).

---

## Cấu trúc Thư mục Dự án

```text
du_doan_diem_chuan/
│
├── data/
│   ├── raw/           # Điểm chuẩn & Chỉ tiêu chính thức 53 ngành HUMG (2021-2026), điểm thi THPTQG, mã 34 tỉnh mới
│   ├── interim/       # Parquet điểm thi chuẩn hóa (giữ NaN, lọc điểm liệt), kho ECDF 40 tổ hợp (.npz)
│   └── processed/     # Ma trận đặc trưng Cung-Cầu (252×56), tập Train/Test, dự báo 2026 & gói model .joblib
│
├── notebooks/
│   ├── 1.0_crawl_data.ipynb         # Module Crawler/Parser HTML, xử lý Excel đa sheet 2025, đồng bộ 63->34 tỉnh & kiểm toán
│   ├── 2.0_eda_diem_chuan.ipynb     # EDA 5 phần trên 3 trụ cột (Điểm thi 12 môn/40 tổ hợp × Chỉ tiêu × Điểm chuẩn)
│   └── 3.0_model_training.ipynb     # Ablation 11 mô hình, phân rã CV Folds, chẩn đoán phần dư & tư vấn Điều 7 Bộ GD&ĐT
│
├── reports/
│   ├── figures/       # Bộ 20+ biểu đồ phân tích chuyên sâu độ phân giải 300 DPI
│   ├── final_report.md# Báo cáo tổng kết phương pháp, giải thích chỉ số và kết quả thực nghiệm 2026
│   └── Bao_cao_Toan_dien_Chi_tiet_Du_an_HUMG_2021_2026.docx # Báo cáo Word toàn diện 7 chương
│
├── src/
│   ├── data_processing.py  # Làm sạch 6,33 triệu bản ghi, gộp phân môn Công nghệ/KTPL, nén ECDF 3.001 mốc & tạo 22 đặc trưng
│   └── predictor.py        # Kiến trúc AnchorResidualPredictor (Empirical Bayes), Huber/Ensemble & tư vấn xét tuyển
│
├── templates/
│   └── index.html     # Giao diện Web nhập 12 môn THPTQG, chọn chế độ mô hình (Huber / Ensemble) cho 53 ngành HUMG
├── app.py             # Ứng dụng Web tư vấn tuyển sinh kép (Python WSGI + Jinja2 trực tiếp & Streamlit)
├── README.md          # Hướng dẫn cài đặt, vận hành dự án và giải thích thuật toán
└── requirements.txt   # Danh sách thư viện Python cần thiết
```

---

## Giải thích Thuật toán & Kết quả Thực nghiệm Cốt lõi

1. **Khử nhiễu phổ điểm 6,33 triệu thí sinh & Đồng bộ vùng tuyển sinh Miền Bắc:**
   - Giải nén luồng XML đa sheet cho tệp Excel 2025 (`Sheet1` + `Sheet2`), bảo toàn `NaN` cho các môn không dự thi (khắc phục sai số nghiêm trọng của `fillna(0)`), lọc điểm liệt (`<= 1.0`), kết hợp đầy đủ phân môn Công nghệ (`TECH = CNCN.fillna(CNNN)`) và GDKT&PL (`CIVIC = KTPL.fillna(GDCD)`) trên **40 mã tổ hợp (`A00..X27`, `D78`)**.
   - Đồng bộ chuẩn xác tệp thí sinh Miền Bắc (`3.062.987` thí sinh từ Hà Nội đến Hà Tĩnh) xuyên qua kỳ sáp nhập hành chính từ 63 tỉnh/thành (`2021–2025`) sang 34 tỉnh/thành (`2026`: `592.301` thí sinh).
2. **Điểm neo Thống kê Cân bằng Cung – Cầu (`Quota-Aware Statistical Anchor`):**
   - Kết hợp hàm phân phối tích lũy thực nghiệm 3.001 mốc trên tệp thí sinh không trùng lặp của từng ngành với tốc độ biến thiên chỉ tiêu $Q_{i,t} / Q_{i,t-1}$ và tiên nghiệm phân vị `P75` cho 5 chương trình Kỹ sư tài năng STEM mở mới (30 chỉ tiêu/ngành).
3. **Học Phần dư Kháng nhiễu & Điều chuẩn Empirical Bayes (`AnchorResidualPredictor`):**
   - Thẩm định nghiêm ngặt bằng **3-Fold Expanding Window CV (`2022–2025`, 170 mẫu)** và kiểm định độc lập ngoài mẫu trên **53 ngành thực tế năm 2026** (`0%` rò rỉ dữ liệu tương lai).
   - Thực nghiệm đối chứng (*Ablation Study*) chứng minh toàn bộ **7/7 mô hình tích hợp Chỉ tiêu** đều đánh bại cả 4 mô hình không dùng Chỉ tiêu:
     - **`Huber_Quota_Residual` (Hạng 1 Test 2026 – Mặc định trên Web App):** Đạt **Test MAE = `1.3022` điểm** (**`1.2430` điểm** trên 48 ngành Đại trà lịch sử), **$R^2 = 0.6274$** (tăng gấp **2,4 lần** so với Baseline không chỉ tiêu) và **`54.72%` số ngành (29/53 ngành)** dự báo sai số `<= ±1.0` điểm.
     - **`Optimal_Quota_Ensemble` (Hạng 1 CV 2023–2025 – Tùy chọn chuyển đổi trên Web App):** Đạt **CV MAE = `1.6438` điểm**, **Test MAE = `1.3888` điểm** ($R^2 = 0.6059$) và giảm hơn **60% sai số** trên nhóm 5 chương trình Kỹ sư tài năng STEM mở mới (`4.01đ -> 1.59đ`).

---

## Hướng dẫn Cài đặt & Chạy Dự án

### 1. Cài đặt thư viện
```powershell
cd du_doan_diem_chuan
pip install -r requirements.txt
```

### 2. Chạy tự động Pipeline xử lý dữ liệu & huấn luyện
```powershell
python -m src.data_processing
```
Hoặc mở lần lượt 3 file đã có sẵn kết quả thực thi trong thư mục `notebooks/` bằng VS Code hoặc JupyterLab:
1. `notebooks/1.0_crawl_data.ipynb`
2. `notebooks/2.0_eda_diem_chuan.ipynb`
3. `notebooks/3.0_model_training.ipynb`

### 3. Khởi chạy Ứng dụng Web Tư vấn & Dự báo Điểm chuẩn HUMG 2026 (53 Ngành)
```powershell
python app.py
```
Sau đó truy cập `http://127.0.0.1:8050` trên trình duyệt để nhập điểm 12 môn thi THPTQG, chuyển đổi giữa 2 mô hình `Huber Quota Residual` / `Optimal Quota Ensemble`, tự động quy đổi điểm ưu tiên theo Điều 7 Bộ GD&ĐT và xem khuyến nghị xác suất trúng tuyển (hoặc chạy `streamlit run app.py` nếu muốn dùng giao diện Streamlit).
