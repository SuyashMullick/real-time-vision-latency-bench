#include "stats.h"
#include <fstream>
#include <iostream>

namespace timing {

void StatsCollector::add_trace(const FrameTrace& trace) {
    std::lock_guard<std::mutex> lock(mutex_);
    traces_.push_back(trace);
}

void StatsCollector::add_dropped() {
    dropped_frames_.fetch_add(1, std::memory_order_relaxed);
}

void StatsCollector::save_csv(const std::string& filepath, const std::string& command_filepath) {
    std::ofstream out(filepath);
    if (!out.is_open()) {
        std::cerr << "Failed to open " << filepath << " for writing CSV.\n";
        return;
    }

    out << "frame_id,"
        << "t_capture_start_us,t_capture_end_us,"
        << "t_preprocess_start_us,t_preprocess_end_us,"
        << "t_infer_start_us,t_infer_end_us,"
        << "t_track_start_us,t_track_end_us,"
        << "t_command_published_us,"
        << "preprocess_dur_us,inference_dur_us,tracking_dur_us,"
        << "num_detections,num_tracks,latency_total_us\n";

    std::ofstream cmd_out(command_filepath);
    if (cmd_out.is_open()) {
        cmd_out << "frame_id,yaw_rate_cmd,pitch_rate_cmd\n";
    }

    // Don't lock during disk I/O, we assume this is called at the end
    for (const auto& tr : traces_) {
        // Compute derived metrics
        int64_t capture_start = to_us(tr.t_capture_start);
        int64_t capture_end = to_us(tr.t_capture_end);
        int64_t prep_start = to_us(tr.t_preprocess_start);
        int64_t prep_end = to_us(tr.t_preprocess_end);
        int64_t infer_start = to_us(tr.t_infer_start);
        int64_t infer_end = to_us(tr.t_infer_end);
        int64_t track_start = to_us(tr.t_track_start);
        int64_t track_end = to_us(tr.t_track_end);
        int64_t pub_end = to_us(tr.t_command_published);

        int64_t prep_dur = diff_us(tr.t_preprocess_start, tr.t_preprocess_end);
        int64_t infer_dur = diff_us(tr.t_infer_start, tr.t_infer_end);
        int64_t track_dur = diff_us(tr.t_track_start, tr.t_track_end);
        int64_t latency_total = diff_us(tr.t_capture_end, tr.t_command_published);

        out << tr.frame_id << ","
            << capture_start << "," << capture_end << ","
            << prep_start << "," << prep_end << ","
            << infer_start << "," << infer_end << ","
            << track_start << "," << track_end << ","
            << pub_end << ","
            << prep_dur << "," << infer_dur << "," << track_dur << ","
            << tr.num_detections << "," << tr.num_tracks << "," << latency_total << "\n";

        if (cmd_out.is_open()) {
            cmd_out << tr.frame_id << "," << tr.yaw_rate_cmd << "," << tr.pitch_rate_cmd << "\n";
        }
    }
}

void StatsCollector::save_json(const std::string& filepath, 
                               const std::string& git_commit,
                               const std::string& input_source,
                               const std::string& cli_params) {
    std::ofstream out(filepath);
    if (!out.is_open()) {
        std::cerr << "Failed to open " << filepath << " for writing JSON.\n";
        return;
    }
    
    out << "{\n"
        << "  \"git_commit\": \"" << git_commit << "\",\n"
        << "  \"input_source\": \"" << input_source << "\",\n"
        << "  \"cli_params\": \"" << cli_params << "\",\n"
        << "  \"frames_dropped\": " << dropped_frames_.load() << "\n"
        << "}\n";
}

} // namespace timing
