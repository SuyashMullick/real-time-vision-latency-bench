#include "capture.h"
#include <iostream>

CaptureStage::CaptureStage(const PipelineConfig& config) : config_(config) {}

CaptureStage::~CaptureStage() {
    if (cap_.isOpened()) {
        cap_.release();
    }
}

bool CaptureStage::init() {
    if (config_.source.find("camera:") == 0) {
        int cam_id = std::stoi(config_.source.substr(7));
        cap_.open(cam_id, cv::CAP_V4L2);
        if (!cap_.isOpened()) cap_.open(cam_id); // fallback
    } else {
        cap_.open(config_.source);
    }

    if (!cap_.isOpened()) {
        std::cerr << "CaptureStage Error: Could not open source " << config_.source << "\n";
        return false;
    }

    fps_ = cap_.get(cv::CAP_PROP_FPS);
    if (fps_ <= 0.0) fps_ = 30.0;
    
    total_frames_ = static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_COUNT));

    std::cout << "Capture initialized: " << config_.source 
              << " (" << fps_ << " FPS)\n";
              
    return true;
}

bool CaptureStage::process(FrameData* frame) {
    frame->trace.t_capture_start = timing::now();

    bool success = cap_.read(frame->image);
    
    frame->trace.t_capture_end = timing::now();
    return success;
}
