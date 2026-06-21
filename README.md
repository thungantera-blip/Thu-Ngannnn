# 📈 Ứng Dụng Tối Ưu Hóa Danh Mục Đầu Tư (Portfolio Optimization) Bằng Học Máy LSTM-GRU

Ứng dụng web Streamlit giúp tối ưu hóa danh mục đầu tư chứng khoán Việt Nam dựa trên mô hình học sâu kết hợp **LSTM** (Long Short-Term Memory) và **GRU** (Gated Recurrent Unit), áp dụng hàm mất mát Sharpe cải tiến (Sharpe-loss + Entropy penalty).

Ứng dụng được chuyển đổi và phát triển dựa trên kết quả nghiên cứu và chạy thử nghiệm từ Jupyter Notebook `KLTN_Final - Final.ipynb`.

---

## 🚀 Các Tính Năng Chính

1. **Tải Dữ Liệu Tự Động**: Tải dữ liệu lịch sử giá cổ phiếu theo các nhóm ngành (Thép, Ngân hàng, Bất động sản, Bán lẻ, Chứng khoán, v.v.) trực tiếp thông qua thư viện `vnstock` (nguồn KBS).
2. **Chọn Cổ Phiếu Tối Ưu**: Tính toán tỷ suất Sharpe (Sharpe Ratio) trong giai đoạn Huấn luyện (Train) để lọc ra Top $N$ cổ phiếu hoạt động tốt nhất làm danh mục tối ưu hóa.
3. **Huấn Luyện Mô Hình Học Sâu**: Chuẩn bị dữ liệu chuỗi thời gian (time-series sequences) với các chỉ báo kỹ thuật (RSI, MA Ratio, Volatility, Momentum) và huấn luyện mô hình LSTM-GRU trực tiếp trên giao diện web.
4. **Phân Bổ Tỷ Trọng Danh Mục**: Dự đoán tỷ trọng phân bổ động của danh mục theo từng ngày trong giai đoạn Kiểm thử (Test).
5. **Đánh Giá Hiệu Năng (Backtesting)**: Tính toán các chỉ số hiệu suất của danh mục tối ưu hóa (Lợi nhuận năm, Độ lệch chuẩn năm, Sharpe Ratio) và so sánh với danh mục phân bổ đều (Equal Weight).

---

## 🛠️ Yêu Cầu Hệ Thống

Để chạy ứng dụng, máy tính của bạn cần cài đặt **Python 3.9 - 3.11**.

---

## 💻 Hướng Dẫn Cài Đặt và Chạy Local

### Bước 1: Clone hoặc tải mã nguồn về máy tính
Tải thư mục chứa mã nguồn này về máy tính của bạn.

### Bước 2: Tạo môi trường ảo (Virtual Environment)
Mở terminal hoặc Command Prompt tại thư mục dự án và chạy lệnh:
```bash
# Trên Windows:
python -m venv .venv
.venv\Scripts\activate

# Trên macOS/Linux:
python3 -m venv .venv
source .venv/bin/activate
```

### Bước 3: Cài đặt các thư viện cần thiết
Chạy lệnh sau để cài đặt tất cả các thư viện trong file `requirements.txt`:
```bash
pip install -r requirements.txt
```

### Bước 4: Chạy ứng dụng Streamlit
Khởi chạy ứng dụng bằng lệnh:
```bash
streamlit run app.py
```
Trình duyệt web sẽ tự động mở trang ứng dụng tại địa chỉ `http://localhost:8501`.

---

## ☁️ Hướng Dẫn Deploy lên Streamlit Community Cloud

Bạn có thể tải ứng dụng này lên GitHub và deploy miễn phí lên Streamlit Cloud theo các bước sau:

1. **Đẩy mã nguồn lên GitHub**:
   - Tạo một repository mới trên GitHub (ở chế độ Public).
   - Đẩy toàn bộ các tệp tin trong thư mục này lên repository đó (bao gồm `app.py`, `requirements.txt`, `industry_tickers.py`, `README.md`).

2. **Deploy trên Streamlit Cloud**:
   - Truy cập trang [Streamlit Community Cloud](https://share.streamlit.io/) và đăng nhập bằng tài khoản GitHub của bạn.
   - Nhấn **New app**.
   - Chọn repository GitHub chứa dự án của bạn, nhánh `main` (hoặc `master`), và tệp chạy chính là `app.py`.
   - Nhấn **Deploy**. Hệ thống của Streamlit sẽ tự động đọc tệp `requirements.txt`, cài đặt các thư viện (bao gồm Tensorflow và Vnstock) và khởi chạy ứng dụng cho bạn.
