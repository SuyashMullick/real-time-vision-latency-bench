#include "pipeline/pipeline.h"
#include <iostream>
#include <string>
#include <chrono>

void print_usage() {
    std::cout << "Usage: latency_bench --video <path> [OPTIONS]\n"
              << "       latency_bench --camera <id> [OPTIONS]\n"
              << "Options:\n"
              << "  --duration_sec <int> Duration to run in seconds (default 30)\n"
              << "  --warmup_sec <int>   Warmup duration in seconds (default 3)\n"
              << "  --realtime           Attempt to set real-time priority (SCHED_FIFO)\n"
              << "  --pin                Attempt to pin threads to cores 0..3\n"
              << "  --buffers <int>      Number of frame buffers (default 8)\n"
              << "  --conf <float>       Confidence threshold (default 0.35)\n"
              << "  --iou <float>        NMS IOU threshold (default 0.3)\n"
              << "  --out <run_name>     Output name for CSV (default timestamp)\n";
}

int main(int argc, char** argv) {
    PipelineConfig config;
    
    // Default output name based on timestamp
    auto now = std::chrono::system_clock::now();
    config.out_name = "run_" + std::to_string(std::chrono::system_clock::to_time_t(now));

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--video" && i + 1 < argc) {
            config.source = argv[++i];
        } else if (arg == "--camera" && i + 1 < argc) {
            config.source = "camera:" + std::string(argv[++i]);
        } else if (arg == "--duration_sec" && i + 1 < argc) {
            config.duration_sec = std::stoi(argv[++i]);
        } else if (arg == "--warmup_sec" && i + 1 < argc) {
            config.warmup_sec = std::stoi(argv[++i]);
        } else if (arg == "--realtime") {
            config.realtime = true;
        } else if (arg == "--pin") {
            config.pin = true;
        } else if (arg == "--buffers" && i + 1 < argc) {
            config.buffers = std::stoi(argv[++i]);
        } else if (arg == "--conf" && i + 1 < argc) {
            config.conf = std::stof(argv[++i]);
        } else if (arg == "--iou" && i + 1 < argc) {
            config.iou = std::stof(argv[++i]);
        } else if (arg == "--out" && i + 1 < argc) {
            config.out_name = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage();
            return 1;
        }
    }

    if (config.source.empty()) {
        std::cerr << "Error: Must specify --video or --camera.\n";
        print_usage();
        return 1;
    }

#ifdef USE_GPU_BACKEND
    std::cout << "Starting End-to-End Vision Latency Benchmark (ONNX Runtime CUDA)\n";
#else
    std::cout << "Starting End-to-End Vision Latency Benchmark (OpenVINO CPU)\n";
#endif

    Pipeline pipeline(config);
    pipeline.run();

    return 0;
}
