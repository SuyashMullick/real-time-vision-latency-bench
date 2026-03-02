# Architecture Summary: End-to-End Vision Latency Benchmark

## System Overview
This project implements a multi-stage, zero-copy (or minimized copy) pipeline designed to benchmark latency for vision processing tasks from raw video ingestion to actionable commands.

The system is composed of four principal stages distributed across exactly four hardware thread bindings:
1. **Capture**: Grabs frames using OpenCV's `VideoCapture`.
2. **Preprocess**: Prepares the raw `cv::Mat` for the DNN via `cv::dnn::blobFromImage` (Normalizing, resizing to 640x640, BGR-to-RGB).
3. **Inference**: Uses OpenVINO asynchronous/synchronous core functionality to feed the preprocessed tensor into a pre-converted ONNX/IR `YOLOv8n` model and then processes it using NMS for object bounding boxes.
4. **Tracker and Command Output**: Feeds the NMS-processed boxes to a C++ implemented SORT (Kalman Filter + Hungarian Algorithm) multi-object tracker. Tracks with sufficient maturity (hits) are filtered and the one with highest confidence calculates a proportional control command (`yaw` / `pitch`).

## Threading and Communication
Between each isolated thread exists a **Single-Producer, Single-Consumer (SPSC) Ring Buffer**.
- These lock-free containers minimize context switching latency compared to standard `std::mutex` bound queues.
- Frames follow an Object Pool pattern: a fixed number of `FrameData` pointers (default 8) are passed between stages and recycled through a `q_free` ring buffer to drastically minimize heap allocations in the hot path.

### Lifecycle of a Frame:
1. Thread 1 pops from `q_free`. Reads image. Pushes to `q_cap2prep`.
2. Thread 2 pops from `q_cap2prep`. Resizes to blob. Pushes to `q_prep2inf`.
3. Thread 3 pops from `q_prep2inf`. Infer & post-process. Pushes to `q_inf2trk`.
4. Thread 4 pops from `q_inf2trk`. Tracks, calculates command, traces statistics. Repushes to `q_free`.

To mitigate deadlock on exit (i.e. if `duration_sec` terminates early or EOF is hit), a `nullptr` token is cascaded through the queues to unblock and terminate waiting consumers.

## Scheduling Requirements
If the `--realtime` and `--pin` flags are supplied:
The pipeline invokes `pthread_setaffinity_np` allocating Thread N to CPU Core N (modulo logical threads), and invokes `pthread_setschedparam` utilizing `SCHED_FIFO` to priority 80.
*(Note: requires sufficient elevated capabilities (`root` or `CAP_SYS_NICE`). If unpermitted, logs a warning but proceeds natively.)*
