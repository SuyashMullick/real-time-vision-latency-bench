#pragma once

#include <string>
#include <vector>
#include <memory>
#include <opencv2/opencv.hpp>
#include "timing/trace.h"

struct PipelineConfig {
    std::string source; // video path or "camera:<id>"
    int duration_sec = 30;
    int warmup_sec = 3;
    bool realtime = false;
    bool pin = false;
    int buffers = 8;
    float conf = 0.35f;
    float iou = 0.3f;
    std::string out_name;
    std::string model_path = "models/yolov8n.xml";
};

struct BoundingBox {
    float x1, y1, x2, y2;
    float conf;
    int class_id;
    int track_id = -1; // -1 if not tracked
};

struct FrameData {
    uint64_t frame_id = 0;
    cv::Mat image;              // Preallocated for capture
    cv::Mat preprocessed_image; // Preallocated blob for inference / CHW format
    
    cv::Mat blob; // Added for ONNX GPU compatibility
    std::vector<float> inference_out; // Added for ONNX GPU compatibility
    
    std::vector<BoundingBox> detections; 
    std::vector<BoundingBox> tracks;
    
    float yaw_rate_cmd = 0.0f;
    float pitch_rate_cmd = 0.0f;
    
    timing::FrameTrace trace;
};

class Pipeline {
public:
    explicit Pipeline(const PipelineConfig& config);
    ~Pipeline();

    void run();

private:
    PipelineConfig config_;
    
    // We use PIMPL to hide the implementation details of threading and queues
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
