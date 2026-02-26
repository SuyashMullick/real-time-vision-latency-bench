#!/bin/bash
set -e
VIDEO_PATH=$1
OUT_NAME=${2:-benchmark_out}
if [ -z "$VIDEO_PATH" ]; then
    echo "Usage: $0 <path_to_video> [out_name]"
    exit 1
fi
docker run --rm -v "$(pwd):/workspace" -w /workspace --network host latency_bench bash -c "
    ./build/latency_bench --video $VIDEO_PATH --out $OUT_NAME &&
    python3 scripts/summarize.py --csv results/raw/$OUT_NAME.csv
"
