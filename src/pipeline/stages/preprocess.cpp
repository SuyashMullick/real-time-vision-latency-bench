#include "preprocess.h"
#include <opencv2/dnn.hpp>

PreprocessStage::PreprocessStage(const PipelineConfig& config) : config_(config) {}

void PreprocessStage::process(FrameData* frame) {
    frame->trace.t_preprocess_start = timing::now();

    // YOLOv8 expects 1x3x640x640 float32, RGB, normalized 0-1
    // blobFromImage handles resize, BGR2RGB (swapRB=true), scaling (1./255.) and NCHW format
    cv::dnn::blobFromImage(
        frame->image, 
        frame->preprocessed_image, 
        1.0 / 255.0, 
        target_size_, 
        cv::Scalar(0, 0, 0), 
        true, // swapRB
        false // crop
    );

    frame->trace.t_preprocess_end = timing::now();
}
