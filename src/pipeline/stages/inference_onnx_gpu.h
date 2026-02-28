#pragma once
#include "pipeline/pipeline.h"
#include <memory>

class InferenceStage {
public:
    explicit InferenceStage(const PipelineConfig& config);
    ~InferenceStage();

    bool init();
    void process(FrameData* frame);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    PipelineConfig config_;
};
