#include "command_out.h"
#include <iostream>

CommandOutStage::CommandOutStage(const PipelineConfig& config, timing::StatsCollector& stats)
    : config_(config), stats_(stats) {}

void CommandOutStage::process(FrameData* frame) {
    // 1. Find the highest confidence track
    const BoundingBox* best_track = nullptr;
    float max_conf = -1.0f;
    for (const auto& trk : frame->tracks) {
        if (trk.conf > max_conf) {
            max_conf = trk.conf;
            best_track = &trk;
        }
    }

    // 2. Compute command from the best track
    if (best_track) {
        float cx = (best_track->x1 + best_track->x2) / 2.0f;
        float cy = (best_track->y1 + best_track->y2) / 2.0f;
        
        float w = static_cast<float>(frame->image.cols);
        float h = static_cast<float>(frame->image.rows);
        
        if (w <= 0.0f || h <= 0.0f) {
            w = 640.0f; // fallback
            h = 480.0f;
        }
        
        // Normalized coordinates from -1 to 1 (0,0 is center)
        float nx = (cx / w) * 2.0f - 1.0f;
        float ny = (cy / h) * 2.0f - 1.0f;
        
        // Proportional constants
        const float k_yaw = 0.8f;
        const float k_pitch = 0.6f;
        
        frame->yaw_rate_cmd = nx * k_yaw;
        frame->pitch_rate_cmd = ny * k_pitch;
    } else {
        frame->yaw_rate_cmd = 0.0f;
        frame->pitch_rate_cmd = 0.0f;
    }

    // 3. Update trace before saving
    frame->trace.yaw_rate_cmd = frame->yaw_rate_cmd;
    frame->trace.pitch_rate_cmd = frame->pitch_rate_cmd;
    
    // Command published metric (end of pipeline)
    frame->trace.t_command_published = timing::now();

    // Write command to stdout (single line)
    // Avoid noisy output during warmup (we don't drop warmup from stdout explicitly, but stats writer will write everything)
    std::cout << "CMD frame=" << frame->frame_id 
              << " yaw=" << frame->yaw_rate_cmd 
              << " pitch=" << frame->pitch_rate_cmd << "\n";

    // 4. Save to stats
    stats_.add_trace(frame->trace);
}
