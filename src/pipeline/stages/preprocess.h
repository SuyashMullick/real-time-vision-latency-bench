#pragma once
#include "../pipeline.h"
#include <opencv2/opencv.hpp>

class PreprocessStage {
public:
    explicit PreprocessStage(const PipelineConfig& config);
    
    // Resize and normalize frame for YOLOv8 (640x640)
    void process(FrameData* frame);

private:
    PipelineConfig config_;
    cv::Size target_size_{640, 640};
};
