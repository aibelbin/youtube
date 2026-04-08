FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# CPU-only — no GPU on this machine
ENV CUDA_VISIBLE_DEVICES=""
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ENV OLLAMA_KEEP_ALIVE=0

# Model cache dirs → point to mounted volume so downloads persist
ENV OLLAMA_MODELS=/app/models/ollama
ENV HF_HOME=/app/models/hf_cache

# System dependencies
RUN apt-get update && apt-get install -y \
    python3.11 \
    python3.11-dev \
    python3-pip \
    python3-venv \
    ffmpeg \
    cmake \
    build-essential \
    libopenblas-dev \
    libavformat-dev \
    libavcodec-dev \
    libavdevice-dev \
    libavutil-dev \
    libavfilter-dev \
    libswscale-dev \
    libswresample-dev \
    pkg-config \
    curl \
    wget \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama (binary only, no systemd service needed)
RUN curl -fsSL https://ollama.com/install.sh | sh

# Make python3.11 the default python3
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

WORKDIR /app

# CPU-only PyTorch first — smaller download, no CUDA wheels
RUN pip3 install --no-cache-dir \
    torch \
    torchaudio \
    --index-url https://download.pytorch.org/whl/cpu

# numpy<2 MUST be pinned before audiocraft (audiocraft breaks on numpy 2.x)
RUN pip3 install --no-cache-dir "numpy<2"

# stable-diffusion-cpp-python compiled for CPU only (no CUBLAS, no Metal)
RUN CMAKE_ARGS="-DSD_CUBLAS=OFF -DSD_METAL=OFF" \
    pip3 install --no-cache-dir stable-diffusion-cpp-python

# audiocraft (MusicGen)
RUN pip3 install --no-cache-dir audiocraft

# Remaining pipeline dependencies
RUN pip3 install --no-cache-dir \
    ollama \
    feedparser \
    diffusers \
    transformers \
    accelerate \
    imageio \
    imageio-ffmpeg \
    sentencepiece \
    "huggingface_hub[cli]"

# Copy pipeline source files
COPY pipeline.py \
     step1_gemma.py \
     step2_flux.py \
     step3_musicgen.py \
     step4_assemble.py \
     ./

# Copy jobs dir skeleton (gitkeep only — json files excluded by .dockerignore)
COPY jobs/ ./jobs/

# Copy entrypoint
COPY run_loop.sh ./
RUN chmod +x run_loop.sh

# Create runtime dirs (volumes will overlay these at runtime)
RUN mkdir -p /app/output /app/flux /app/audio /app/models

ENTRYPOINT ["/app/run_loop.sh"]
