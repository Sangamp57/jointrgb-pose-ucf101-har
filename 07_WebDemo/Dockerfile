FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Build from the HAR project root:
#   docker build -f 07_WebDemo/Dockerfile -t har-demo .
COPY 07_WebDemo/requirements_docker.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements_docker.txt

COPY 07_WebDemo/ .
COPY 05_Models/final_r2plus1d_18/split_1/best.pt checkpoints/final_r2plus1d_18/split_1/best.pt
COPY 05_Models/pose_baseline/split_1/best.pt checkpoints/pose_baseline/split_1/best.pt
COPY 05_Models/pose_baseline/split_1/best.pt.json checkpoints/pose_baseline/split_1/best.pt.json

EXPOSE 7860

CMD ["uvicorn", "app_web:app", "--host", "0.0.0.0", "--port", "7860"]
