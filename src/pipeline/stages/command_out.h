#pragma once
#include "../pipeline.h"
#include "../timing/stats.h"

class CommandOutStage {
public:
    explicit CommandOutStage(const PipelineConfig& config, timing::StatsCollector& stats);
    
    // Computes control commands based on highest confidence track and records latency
    void process(FrameData* frame);

private:
    PipelineConfig config_;
    timing::StatsCollector& stats_;
};
