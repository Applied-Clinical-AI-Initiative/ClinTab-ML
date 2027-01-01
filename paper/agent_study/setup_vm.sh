#!/usr/bin/env bash
# Sets up a Linux GPU machine for the assistant study: Ollama, a Python
# environment with the app's packages, and the study's models (gpu_study.py).
# Run it from the repository folder:
#
#     bash paper/agent_study/setup_vm.sh
#
# Installing Ollama asks for your sudo password. The downloads come to about
# 110 GB, so check the disk has room first (df -h).
set -euo pipefail
cd "$(dirname "$0")/../.."

OLLAMA_URL="${CLINTAB_OLLAMA_URL:-http://127.0.0.1:11434}"

echo "== GPUs"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total --format=csv
else
    echo "No NVIDIA GPU found (nvidia-smi is missing). The models will run on the CPU, slowly."
fi

echo "== Ollama"
if ! command -v ollama >/dev/null 2>&1; then
    curl -fsSL https://ollama.com/install.sh | sh
fi
ollama --version
# the installer starts Ollama as a service; start it by hand if it isn't answering
if ! curl -fs "$OLLAMA_URL/api/tags" >/dev/null 2>&1; then
    echo "Starting ollama serve (log in ollama.log)"
    nohup ollama serve > ollama.log 2>&1 &
    for _ in $(seq 1 30); do
        curl -fs "$OLLAMA_URL/api/tags" >/dev/null 2>&1 && break
        sleep 1
    done
fi
curl -fs "$OLLAMA_URL/api/tags" >/dev/null || { echo "Ollama isn't answering at $OLLAMA_URL"; exit 1; }

echo "== Python"
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
fi
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements-agent.txt

echo "== Models"
.venv/bin/python paper/agent_study/gpu_study.py --pull
.venv/bin/python paper/agent_study/gpu_study.py --list

echo
echo "Ready. Try one quick run first, then the whole study:"
echo "  .venv/bin/python paper/agent_study/gpu_study.py --only qwen3-14b --tasks readmission --repeats 1"
echo "  .venv/bin/python paper/agent_study/gpu_study.py"
