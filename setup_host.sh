#!/usr/bin/env bash
set -euo pipefail

# ── Bible Devotional Pipeline — Host Setup ──────────────────────────────────
# Run this once on a fresh Ubuntu Server 24.04 PC.
# Usage: bash setup_host.sh <your-git-repo-url>
# Example: bash setup_host.sh https://github.com/yourname/Youtube.git
# ────────────────────────────────────────────────────────────────────────────

REPO_URL="${1:-}"
REPO_DIR="/home/ubuntu/youtube-pipeline"
OUTPUT_DIR="/home/ubuntu/youtube-output"
MODELS_DIR="/home/ubuntu/youtube-models"

if [ -z "${REPO_URL}" ]; then
    echo "Usage: bash setup_host.sh <git-repo-url>"
    echo "Example: bash setup_host.sh https://github.com/yourname/Youtube.git"
    exit 1
fi

echo "=== Bible Devotional Pipeline — Host Setup ==="
echo ""

# ── Install Docker Engine ───────────────────────────────────────────────────
if ! command -v docker &> /dev/null; then
    echo "Installing Docker Engine..."
    curl -fsSL https://get.docker.com | sh
    sudo usermod -aG docker "$USER"
    echo ""
    echo "IMPORTANT: Docker group added. You need to log out and back in,"
    echo "then re-run this script for Docker permissions to take effect."
    echo ""
    echo "Run: logout"
    echo "Then SSH back in and run: bash setup_host.sh ${REPO_URL}"
    exit 0
fi

echo "Docker found: $(docker --version)"

# ── Verify Docker Compose ───────────────────────────────────────────────────
if ! docker compose version &> /dev/null; then
    echo "ERROR: Docker Compose plugin not found."
    echo "Install Docker Engine >= 24.0 using: curl -fsSL https://get.docker.com | sh"
    exit 1
fi

echo "Docker Compose found: $(docker compose version)"

# ── Create host directories ─────────────────────────────────────────────────
echo ""
echo "Creating host directories..."
mkdir -p "${OUTPUT_DIR}"
mkdir -p "${MODELS_DIR}/flux"
mkdir -p "${MODELS_DIR}/ollama"
mkdir -p "${MODELS_DIR}/hf_cache"
echo "  ${OUTPUT_DIR}   ← finished videos land here"
echo "  ${MODELS_DIR}   ← downloaded models (persists across image upgrades)"

# ── Clone or update repo ────────────────────────────────────────────────────
echo ""
if [ -d "${REPO_DIR}/.git" ]; then
    echo "Repo already cloned. Pulling latest..."
    git -C "${REPO_DIR}" pull
else
    echo "Cloning repo to ${REPO_DIR}..."
    git clone "${REPO_URL}" "${REPO_DIR}"
fi

# ── Build image and launch ──────────────────────────────────────────────────
echo ""
echo "Building Docker image (first build takes 10-20 min)..."
cd "${REPO_DIR}"
docker compose build

echo ""
echo "Starting pipeline container..."
docker compose up -d

echo ""
echo "=== Setup complete! ==="
echo ""
echo "The pipeline is now running in the background."
echo "First run will download ~20GB of models — this takes 45-90 minutes."
echo ""
echo "Useful commands:"
echo "  Watch live logs:       docker compose -f ${REPO_DIR}/docker-compose.yml logs -f"
echo "  Stop the pipeline:     docker compose -f ${REPO_DIR}/docker-compose.yml down"
echo "  Restart the pipeline:  docker compose -f ${REPO_DIR}/docker-compose.yml restart"
echo "  Check output videos:   ls -lh ${OUTPUT_DIR}"
echo ""
echo "Plug in a USB drive and copy videos from: ${OUTPUT_DIR}"
