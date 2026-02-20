#pragma once
#include <chrono>
#include <cstdint>

namespace timing {

using TimePoint = std::chrono::steady_clock::time_point;

inline TimePoint now() {
    return std::chrono::steady_clock::now();
}

inline int64_t to_us(TimePoint t) {
    auto duration = t.time_since_epoch();
    return std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
}

inline int64_t diff_us(TimePoint start, TimePoint end) {
    return std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
}

struct FrameTrace {
    uint64_t frame_id = 0;
    
    TimePoint t_capture_start;
    TimePoint t_capture_end;
    TimePoint t_preprocess_start;
    TimePoint t_preprocess_end;
    TimePoint t_infer_start;
    TimePoint t_infer_end;
    TimePoint t_track_start;
    TimePoint t_track_end;
    TimePoint t_command_published;

    int num_detections = 0;
    int num_tracks = 0;
    
    // Command variables for logging
    float yaw_rate_cmd = 0.0f;
    float pitch_rate_cmd = 0.0f;
};

} // namespace timing
