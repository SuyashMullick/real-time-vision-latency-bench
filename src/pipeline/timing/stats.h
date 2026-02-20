#pragma once
#include <string>
#include <vector>
#include <mutex>
#include <atomic>
#include "trace.h"

namespace timing {

class StatsCollector {
public:
    void add_trace(const FrameTrace& trace);
    void add_dropped();
    void save_csv(const std::string& filepath, const std::string& command_filepath);
    void save_json(const std::string& filepath, 
                   const std::string& git_commit,
                   const std::string& input_source,
                   const std::string& cli_params);

private:
    std::mutex mutex_;
    std::vector<FrameTrace> traces_;
    std::atomic<uint64_t> dropped_frames_{0};
};

} // namespace timing
