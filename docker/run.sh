#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Build docker image
echo "Building docker image..."
docker build -t latency_bench -f "${PROJECT_ROOT}/docker/Dockerfile" "${PROJECT_ROOT}"

# Run docker container
echo "Running latency benchmark pipeline in Docker..."
docker run --rm -it \
    -v "${PROJECT_ROOT}:/workspace" \
    -w /workspace \
    --network host \
    latency_bench bash -c "
        
        mkdir -p build && cd build &&
        cmake -GNinja .. &&
        ninja && cd .. &&
        bash scripts/download_model.sh &&
        bash scripts/download_vtest.sh &&
        ./build/latency_bench --video vtest.avi --duration_sec 10 --out test_run &&
        python3 scripts/summarize.py --csv results/raw/test_run.csv &&
        cat results/summary/test_run_summary.md
    "
