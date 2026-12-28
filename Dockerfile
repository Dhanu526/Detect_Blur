FROM python:3.12-slim

# git installs CLIP; libgl1 and libglib2.0-0 are needed by OpenCV
RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY Detect_Blur_Script.py .

# Mount your video folder here; outputs and some model files are saved in it
WORKDIR /data
ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "/app/Detect_Blur_Script.py"]
CMD ["--help"]
