FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libimage-exiftool-perl \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r requirements.txt

# Lưu ý: Để public nhẹ trên server CPU (không GPU), dùng OpenCV + Gemini VLM (không cần requirements-ai.txt).
# Nếu server có RAM >= 8GB và muốn bật thêm YOLOv8n + DINOv2, bỏ comment dòng dưới:
# COPY requirements-ai.txt .
# RUN pip install --no-cache-dir -r requirements-ai.txt

COPY . .

RUN mkdir -p /app/backend/static/events /app/workspace /app/data/baseline /app/data/current

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
