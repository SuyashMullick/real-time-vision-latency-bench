#!/bin/bash
set -e
CAMERA_ID=$1
if [ -z "$CAMERA_ID" ]; then
    CAMERA_ID=0
fi
docker run --rm -it -v "$(pwd):/workspace" -w /workspace --network host --device=/dev/video$CAMERA_ID latency_bench bash -c "
    
    ./build/latency_bench --camera $CAMERA_ID --out benchmark_out &&
    python3 scripts/summarize.py --csv results/raw/benchmark_out.csv
"
