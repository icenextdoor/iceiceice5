FROM python:3.10-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 YOLOV6_DIR=/opt/YOLOv6
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends git curl ffmpeg libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Pin the upstream implementation and install its runtime requirements.
RUN git clone --depth 1 --branch 0.4.0 https://github.com/meituan/YOLOv6.git /opt/YOLOv6 || git clone --depth 1 https://github.com/meituan/YOLOv6.git /opt/YOLOv6
RUN pip install --no-cache-dir -r /opt/YOLOv6/requirements.txt
# CPU-only torch avoids pulling CUDA libraries into the web container.
# YOLOv6 0.4.0 checkpoints use full-model pickle objects. PyTorch 2.6 changed
# torch.load's default to weights_only=True, which breaks these trusted upstream
# checkpoints. Keep the known-compatible CPU build pinned.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.5.1+cpu torchvision==0.20.1+cpu
RUN python -c "import torch, torchvision, requests; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'requests', requests.__version__)"
RUN mkdir -p /app/weights /data/models /tmp/yolov6_uploads /tmp/yolov6_outputs
RUN curl -fL --retry 5 --retry-delay 2 https://github.com/meituan/YOLOv6/releases/download/0.4.0/yolov6n.pt -o /app/weights/yolov6n.pt
COPY . .
ENV MODEL_WEIGHTS=/app/weights/yolov6n.pt MODEL_DIR=/data/models
EXPOSE 8080
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
