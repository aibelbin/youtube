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
# Ubuntu 24.04 ships Python 3.12 as python3 — no versioned python3.11 package available
RUN apt-get update && apt-get install -y \
    python3 \
    python3-dev \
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
    zstd \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama (binary only, no systemd service needed)
RUN curl -fsSL https://ollama.com/install.sh | sh

WORKDIR /app

# Ubuntu 24.04 uses PEP 668 — need --break-system-packages for system pip in Docker
# This is safe inside a container where we own the entire environment.

# CPU-only PyTorch first — smaller download, no CUDA wheels
RUN pip3 install --no-cache-dir --break-system-packages \
    torch \
    torchaudio \
    --index-url https://download.pytorch.org/whl/cpu

# numpy<2 MUST be pinned before audiocraft (audiocraft breaks on numpy 2.x)
RUN pip3 install --no-cache-dir --break-system-packages "numpy<2"

# stable-diffusion-cpp-python — CPU only, disable WebM (submodule missing cmake includes in tarball)
# MAKEFLAGS=-j2 limits parallel compile jobs to avoid OOM during build in memory-constrained environments
RUN CMAKE_ARGS="-DSD_CUBLAS=OFF -DSD_METAL=OFF -DSD_WEBM=OFF" MAKEFLAGS="-j2" \
    pip3 install --no-cache-dir --break-system-packages stable-diffusion-cpp-python

# audiocraft (MusicGen)
# audiocraft declares torch==2.1.0 and xformers (CUDA-only) as exact deps — use --no-deps
# to skip incompatible version pinning. We already have torch from the CPU wheel step above.
# Install audiocraft's actual runtime deps manually (only the ones not already present).
RUN pip3 install --no-cache-dir --break-system-packages \
    --only-binary=thinc,spacy \
    "thinc==8.3.13" \
    "spacy==3.8.14" \
    "av==11.0.0" \
    einops \
    flashy \
    "hydra-core>=1.1" \
    hydra_colorlog \
    julius \
    num2words \
    encodec \
    demucs \
    librosa \
    torchmetrics \
    xformers
RUN pip3 install --no-cache-dir --break-system-packages --no-deps audiocraft

# Remaining pipeline dependencies
RUN pip3 install --no-cache-dir --break-system-packages \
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
