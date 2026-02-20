#include "pipeline.h"
#include "messaging/spsc_ring.h"
#include "timing/stats.h"
#include "stages/capture.h"
#include "stages/preprocess.h"
#ifdef USE_GPU_BACKEND
#include "stages/inference_onnx_gpu.h"
#else
#include "stages/inference_openvino.h"
#endif
#include "stages/tracker_sort.h"
#include "stages/command_out.h"

#include <thread>
#include <atomic>
#include <iostream>
#include <system_error>

#ifdef __linux__
#include <pthread.h>
#endif

// Set thread affinity and realtime priority
void set_thread_params(pthread_t thread, int core_id, bool realtime) {
#ifdef __linux__
    // Affinity
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id % std::thread::hardware_concurrency(), &cpuset);
    if (pthread_setaffinity_np(thread, sizeof(cpu_set_t), &cpuset) != 0) {
        std::cerr << "Warning: Failed to set thread affinity for core " << core_id << "\n";
    }

    // Realtime scheduling
    if (realtime) {
        struct sched_param param;
        param.sched_priority = 80;
        if (pthread_setschedparam(thread, SCHED_FIFO, &param) != 0) {
            std::cerr << "Warning: Failed to set SCHED_FIFO priority for core " << core_id 
                      << ". Run with sudo?\n";
        }
    }
#endif
}

struct Pipeline::Impl {
    PipelineConfig config;
    std::vector<FrameData> frames;
    
    // Queues
    SPSCRingBuffer<FrameData*> q_free;
    SPSCRingBuffer<FrameData*> q_cap2prep;
    SPSCRingBuffer<FrameData*> q_prep2inf;
    SPSCRingBuffer<FrameData*> q_inf2trk;

    // Threads
    std::thread t_capture;
    std::thread t_preprocess;
    std::thread t_inference;
    std::thread t_tracker;

    std::atomic<bool> running{true};
    timing::StatsCollector stats;

    Impl(const PipelineConfig& cfg)
        : config(cfg),
          q_free(cfg.buffers),
          q_cap2prep(cfg.buffers),
          q_prep2inf(cfg.buffers),
          q_inf2trk(cfg.buffers) {
        frames.resize(cfg.buffers);
        for (int i = 0; i < cfg.buffers; ++i) {
            q_free.push(&frames[i]);
        }
    }
};

Pipeline::Pipeline(const PipelineConfig& config)
    : config_(config), impl_(std::make_unique<Impl>(config)) {}

Pipeline::~Pipeline() {
    impl_->running = false;
    if (impl_->t_capture.joinable()) impl_->t_capture.join();
    if (impl_->t_preprocess.joinable()) impl_->t_preprocess.join();
    if (impl_->t_inference.joinable()) impl_->t_inference.join();
    if (impl_->t_tracker.joinable()) impl_->t_tracker.join();
}

void Pipeline::run() {
    CaptureStage capture(config_);
    PreprocessStage preprocess(config_);
    InferenceStage inference(config_);
    TrackerStage tracker(config_);
    CommandOutStage command(config_, impl_->stats);

    if (!capture.init() || !inference.init()) {
        std::cerr << "Pipeline init failed.\n";
        return;
    }

    auto start_time = timing::now();
    uint64_t frame_count = 0;

    impl_->t_capture = std::thread([this, &capture, &start_time, &frame_count]() {
        if (config_.pin || config_.realtime) set_thread_params(pthread_self(), 0, config_.realtime);
        
        while (true) {
            auto now = timing::now();
            int64_t elapsed_us = timing::diff_us(start_time, now);
            if (config_.duration_sec > 0 && elapsed_us > config_.duration_sec * 1000000LL) {
                while (!impl_->q_cap2prep.push(nullptr)) std::this_thread::yield();
                break;
            }

            FrameData* frame = nullptr;
            if (impl_->q_free.pop(frame)) {
                frame->frame_id = frame_count++;
                frame->trace.frame_id = frame->frame_id; // Added consistency fixation
                if (!capture.process(frame)) {
                    while (!impl_->q_free.push(frame)) std::this_thread::yield();
                    while (!impl_->q_cap2prep.push(nullptr)) std::this_thread::yield();
                    break;
                }
                if (!impl_->q_cap2prep.push(frame)) {
                    impl_->stats.add_dropped();
                    while (!impl_->q_free.push(frame)) std::this_thread::yield();
                }
            } else {
                std::this_thread::yield();
            }
        }
    });

    impl_->t_preprocess = std::thread([this, &preprocess]() {
        if (config_.pin || config_.realtime) set_thread_params(pthread_self(), 1, config_.realtime);
        while (true) {
            FrameData* frame = nullptr;
            if (impl_->q_cap2prep.pop(frame)) {
                if (frame == nullptr) {
                    while (!impl_->q_prep2inf.push(nullptr)) std::this_thread::yield();
                    break;
                }
                preprocess.process(frame);
                while (!impl_->q_prep2inf.push(frame)) std::this_thread::yield();
            } else {
                std::this_thread::yield();
            }
        }
    });

    impl_->t_inference = std::thread([this, &inference]() {
        if (config_.pin || config_.realtime) set_thread_params(pthread_self(), 2, config_.realtime);
        while (true) {
            FrameData* frame = nullptr;
            if (impl_->q_prep2inf.pop(frame)) {
                if (frame == nullptr) {
                    while (!impl_->q_inf2trk.push(nullptr)) std::this_thread::yield();
                    break;
                }
                inference.process(frame);
                while (!impl_->q_inf2trk.push(frame)) std::this_thread::yield();
            } else {
                std::this_thread::yield();
            }
        }
    });

    impl_->t_tracker = std::thread([this, &tracker, &command]() {
        if (config_.pin || config_.realtime) set_thread_params(pthread_self(), 3, config_.realtime);
        while (true) {
            FrameData* frame = nullptr;
            if (impl_->q_inf2trk.pop(frame)) {
                if (frame == nullptr) break;
                tracker.process(frame);
                command.process(frame);
                while (!impl_->q_free.push(frame)) std::this_thread::yield();
            } else {
                std::this_thread::yield();
            }
        }
    });

    // Wait for pipeline to finish
    impl_->t_capture.join();
    impl_->t_preprocess.join();
    impl_->t_inference.join();
    impl_->t_tracker.join();

    std::cout << "Pipeline completed successfully.\n";

    // Write final stats
    std::string csv_path = "results/raw/" + config_.out_name + ".csv";
    std::string cmd_path = "results/raw/commands_" + config_.out_name + ".csv";
    std::string json_path = "results/raw/" + config_.out_name + "_meta.json";
    
    impl_->stats.save_csv(csv_path, cmd_path);
    impl_->stats.save_json(json_path, "UNKNOWN_COMMIT", config_.source, "");
    
    std::cout << "Results saved to " << csv_path << "\n";
}
