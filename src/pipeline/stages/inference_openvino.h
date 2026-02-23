#pragma once
#include "../pipeline.h"
#include <openvino/openvino.hpp>

class InferenceStage {
public:
    explicit InferenceStage(const PipelineConfig& config);
    ~InferenceStage() = default;

    bool init();
    void process(FrameData* frame);

private:
    /// Parses YOLOv8 output tensor into bounding boxes
    void postprocess(FrameData* frame, const float* output_data, const ov::Shape& output_shape);

    PipelineConfig config_;
    ov::Core core_;
    ov::CompiledModel compiled_model_;
    ov::InferRequest infer_request_;
};
