# RoadChange 360° — Giám sát biến động cung đường (Insta360 + Xe máy + GPS)

Hệ thống phát hiện thay đổi dọc cung đường từ camera **Insta360** gắn trên xe máy (kèm GPS), tối ưu cho **MacBook Air M1 8GB RAM** bằng cách chạy **tuần tự theo từng pha (subprocess)** + hậu kiểm thông minh bằng **VLM (Gemini API)** và xuất kết quả lên **Web Dashboard**.

---

## Cấu trúc dự án

```text
road-change-360/
├── data/
│   ├── baseline/               # Video + GPS 3 ngày trước (.mp4/.insv + .gpx/.csv/.srt)
│   └── current/                # Video + GPS hôm nay
├── pipeline/
│   ├── config.py               # Cấu hình góc nhìn 360°, ngưỡng GPS, quản lý RAM MPS
│   ├── geo_utils.py            # Đọc GPX/CSV/SRT/ExifTool, lấy mẫu theo khoảng cách 2.5m
│   ├── projection.py           # Chiếu Equirectangular -> 4 góc phẳng & chuyển .insv
│   ├── 01_extract_views.py     # Bước 1: Trích keyframe & cắt Mặt đường / Trước / Trái / Phải
│   ├── 02_match_and_align.py   # Bước 2: Khớp GPS + VPR + Căn chỉnh Homography (ORB/RANSAC)
│   ├── 03_filter_candidates.py # Bước 3: Phễu lọc local (SSIM/LAB + tùy chọn YOLOv8n/DINOv2)
│   └── 04_vlm_verify.py        # Bước 4: Hậu kiểm Gemini VLM, gom cụm DBSCAN & lưu SQLite
├── backend/
│   ├── database.py             # SQLite lưu chuyến kiểm tra & sự kiện
│   └── main.py                 # FastAPI server cho API & Web Dashboard
├── frontend/
│   ├── index.html              # Giao diện Leaflet + Slider Trước/Sau + Pannellum 360°
│   ├── styles.css
│   └── app.js
└── scripts/
    ├── generate_demo_data.py   # Tạo 2 video 360° + GPX giả lập để kiểm thử ngay
    ├── run_pipeline.py         # Chạy nối tiếp Bước 1 -> Bước 4
    └── test_e2e.py             # Kiểm thử Backend API & ảnh 360°
```

---

## 1. Cài đặt môi trường trên Mac Air M1 8GB

Mở Terminal tại thư mục dự án:

```bash
# Kích hoạt môi trường ảo đã tạo sẵn
source .venv/bin/activate

# (Khuyên cài thêm khi dùng file gốc .insv từ Insta360)
brew install ffmpeg exiftool

# (Tùy chọn) Nếu muốn chạy thêm YOLOv8n + DINOv2-small local trên chip M1 (MPS)
pip install -r requirements-ai.txt
```

### Cấu hình Gemini API Key (Cách 1 — Hậu kiểm VLM)
```bash
cp .env.example .env
# Mở file .env và điền GEMINI_API_KEY=...
```
*(Nếu chưa có key, hệ thống tự động chạy ở chế độ `local_heuristic` để bạn test toàn bộ pipeline & giao diện web bình thường).*

---

## 2. Chạy thử ngay với dữ liệu Demo 360° giả lập

```bash
source .venv/bin/activate

# 1. Tạo 2 video 360° (3 ngày trước & hôm nay) kèm file GPX giả lập
python scripts/generate_demo_data.py

# 2. Chạy toàn bộ pipeline 4 bước (xuất vào SQLite cho Web)
python scripts/run_pipeline.py --run-id demo_run --run-name "Demo Cung đường 360°"

# 3. Khởi động Web Dashboard
uvicorn backend.main:app --reload --port 8000
```

Sau đó mở trình duyệt tại: **http://127.0.0.1:8000**

---

## 3. Sử dụng trực tiếp trên Web (Không cần nhập tay) & Public lên Internet

### A. Tải lên trực tiếp từ trình duyệt
1. Khởi động Web server: `uvicorn backend.main:app --host 0.0.0.0 --port 8000`
2. Mở **http://127.0.0.1:8000**, bấm **"+ Tải lên & Phân tích mới"** ngay trên thanh trên cùng.
3. Chọn cặp video 360° + GPS (hoặc file `.insv` có sẵn GPS), hệ thống sẽ tự chạy nền qua 4 bước với thanh tiến trình trực tiếp rồi hiển thị lên bản đồ.

### B. Public link cho giảng viên / người ngoài truy cập
- **Cách 1 (Nhanh nhất — Demo từ máy Mac Air M1 của bạn qua Cloudflare Tunnel):**
  ```bash
  brew install cloudflared
  cloudflared tunnel --url http://127.0.0.1:8000
  ```
  Cloudflare sẽ cấp ngay 1 đường link HTTPS công khai (`https://....trycloudflare.com`) để giảng viên vào upload video và xem kết quả trực tiếp mà vẫn tận dụng được GPU M1 của bạn.
- **Cách 2 (Deploy 24/7 bằng Docker — ví dụ Hugging Face Spaces / VPS):**
  Dự án đã có sẵn [Dockerfile](Dockerfile). Chỉ cần tạo Docker Space (CPU 16GB RAM miễn phí trên Hugging Face Spaces), đẩy mã nguồn lên và cài biến môi trường `GEMINI_API_KEY` trong phần Settings.
