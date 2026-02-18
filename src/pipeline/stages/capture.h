#pragma once
#include "../pipeline.h"
#include <opencv2/opencv.hpp>

class CaptureStage {
public:
    explicit CaptureStage(const PipelineConfig& config);
    ~CaptureStage();

    bool init();
    
    // Blocking read into the pre-allocated frame. Returns false on EOF/error.
    bool process(FrameData* frame);

    double get_fps() const { return fps_; }
    int get_total_frames() const { return total_frames_; }

private:
    PipelineConfig config_;
    cv::VideoCapture cap_;
    double fps_ = 30.0;
    int total_frames_ = -1;
};
