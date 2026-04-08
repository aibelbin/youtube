#!/usr/bin/env bash
set -euo pipefail

MODELS_DIR="/app/models"
OUTPUT_DIR="/app/output"
FLUX_MODELS_DIR="${MODELS_DIR}/flux"

log() {
    echo "[$(date '+%Y-%m-%dT%H:%M:%S')] $*"
}

# ── Start Ollama daemon ─────────────────────────────────────────────────────
log "Starting Ollama daemon..."
ollama serve &
OLLAMA_PID=$!

# Ensure Ollama is killed when this script exits (container stop, error, etc.)
trap 'log "Shutting down Ollama..."; kill $OLLAMA_PID 2>/dev/null || true' EXIT

# Wait until Ollama API responds
log "Waiting for Ollama to be ready..."
until curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; do
    sleep 2
done
log "Ollama ready."

# ── Pull Gemma model ────────────────────────────────────────────────────────
if ! ollama list 2>/dev/null | grep -q "gemma4:e4b-it-q8_0"; then
    log "Pulling gemma4:e4b-it-q8_0 (~11GB, first run only)..."
    ollama pull gemma4:e4b-it-q8_0
    log "Gemma pull complete."
else
    log "Gemma already present, skipping pull."
fi

# ── Download FLUX models ────────────────────────────────────────────────────
mkdir -p "${FLUX_MODELS_DIR}"

download_if_missing() {
    local dest="$1"
    local repo="$2"
    local filename="$3"
    if [ ! -f "${dest}/${filename}" ]; then
        log "Downloading ${filename} from ${repo}..."
        huggingface-cli download "${repo}" "${filename}" \
            --local-dir "${dest}" \
            --local-dir-use-symlinks False
        log "Downloaded ${filename}."
    else
        log "${filename} already present, skipping."
    fi
}

download_if_missing "${FLUX_MODELS_DIR}" \
    "city96/FLUX.1-schnell-gguf" \
    "flux1-schnell-Q4_K_S.gguf"

download_if_missing "${FLUX_MODELS_DIR}" \
    "city96/t5-v1_1-xxl-encoder-gguf" \
    "t5-v1_1-xxl-encoder-Q4_K_M.gguf"

download_if_missing "${FLUX_MODELS_DIR}" \
    "black-forest-labs/FLUX.1-schnell" \
    "ae.safetensors"

# NOTE: If ae.safetensors download fails with a 401 error, the
# black-forest-labs/FLUX.1-schnell repo requires a HuggingFace account.
# Fix: add HF_TOKEN to docker-compose.yml environment section:
#   - HF_TOKEN=hf_your_token_here
# Get a token at: https://huggingface.co/settings/tokens

log "All models ready. Entering generation loop (batch size: 5)..."

# ── Infinite generation loop ────────────────────────────────────────────────
BATCH=0

while true; do
    BATCH=$((BATCH + 1))
    TIMESTAMP=$(date '+%Y-%m-%dT%H-%M-%S')-batch${BATCH}

    log "=========================================="
    log "BATCH ${BATCH} starting (timestamp: ${TIMESTAMP})"
    log "=========================================="

    # Restart Ollama if it crashed
    if ! kill -0 $OLLAMA_PID 2>/dev/null; then
        log "Ollama daemon died. Restarting..."
        ollama serve &
        OLLAMA_PID=$!
        until curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; do
            sleep 2
        done
        log "Ollama restarted."
    fi

    # Clean up temp files from previous batch
    log "Cleaning up temp files from previous batch..."
    rm -f /app/flux/*.png 2>/dev/null || true
    rm -f /app/audio/*.wav 2>/dev/null || true
    find /app/jobs -name "job_*.json" -delete 2>/dev/null || true

    # Run pipeline
    if python3 /app/pipeline.py --count 5; then
        log "Batch ${BATCH} pipeline succeeded. Renaming outputs..."
        for i in 1 2 3 4 5; do
            src="${OUTPUT_DIR}/final_short_${i}.mp4"
            dst="${OUTPUT_DIR}/final_short_${TIMESTAMP}_${i}.mp4"
            if [ -f "${src}" ]; then
                mv "${src}" "${dst}"
                log "  Saved: $(basename "${dst}")"
            else
                log "  WARNING: expected ${src} but file not found."
            fi
        done
        log "Batch ${BATCH} complete. Sleeping 5s before next batch..."
        sleep 5
    else
        log "ERROR: Batch ${BATCH} failed (exit code $?). Sleeping 30s before retry..."
        sleep 30
    fi
done
