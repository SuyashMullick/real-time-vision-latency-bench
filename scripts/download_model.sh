#!/bin/bash
set -e

mkdir -p models
cd models

# If the IR model already exists, skip
if [ -f "yolov8n.xml" ] && [ -f "yolov8n.bin" ]; then
    echo "YOLOv8n OpenVINO model already exists."
    exit 0
fi

echo "Exporting YOLOv8n to OpenVINO format..."
yolo export model=yolov8n.pt format=openvino imgsz=640

if [ -d "yolov8n_openvino_model" ]; then
    mv yolov8n_openvino_model/yolov8n.xml .
    mv yolov8n_openvino_model/yolov8n.bin .
    rm -rf yolov8n_openvino_model
fi

echo "Model downloaded and converted successfully."
