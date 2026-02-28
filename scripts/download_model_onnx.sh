#!/usr/bin/env bash
set -e

# Creates the ONNX exported model of YOLOv8 for ONNX Runtime (CUDA/CPU) usage
mkdir -p models
cd models

echo "Downloading ultralytics YOLOv8n weights..."
wget -nc https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt || true

echo "Exporting YOLOv8n to ONNX..."
cat << 'EOF' > export_onnx.py
from ultralytics import YOLO
import sys

# Load model
try:
    model = YOLO("yolov8n.pt")
except Exception as e:
    print(f"Failed to load model: {e}")
    sys.exit(1)

# Export to ONNXformat
try:
    success = model.export(format="onnx", imgsz=640, dynamic=False)
    print(f"Export successful: {success}")
except Exception as e:
    print(f"Export failed: {e}")
    sys.exit(1)
EOF

python3 export_onnx.py
rm export_onnx.py

echo "ONNX Model ready at models/yolov8n.onnx"
