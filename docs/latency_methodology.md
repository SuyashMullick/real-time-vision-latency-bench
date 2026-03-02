# Methodology: Measuring End-to-End Vision Latency

## What Does This Measure?

The **end-to-end vision** latency budget calculates the exact duration spanning between:
- Event A: The start of a frame being emitted by a physical capture device (or equivalently video buffer in testing) into RAM.
- Event B: The conclusion of command issuance (e.g., yaw and pitch signals emitted to standard out or communication fabric).

This excludes arbitrary display latencies or network latencies downstream of the perception/tracking pipeline.

## Points of Measurement

All tracking occurs intrinsically in the pipeline utilizing exactly defined points of `std::chrono::steady_clock`:

- `t_capture_start`: Capture thread prepares reading input source.
- `t_capture_end`: Block copy is concluded and the `cv::Mat` is fully composed.
- `t_preprocess_start`: Resizing thread extracts the pointer payload.
- `t_preprocess_end`: Input blob is formulated and normalized into a tensor.
- `t_infer_start`: OpenVINO backend kicks off the forward pass.
- `t_infer_end`: Post-processing logic resolves the outputs via NMS.
- `t_track_start`: NMS bounding boxes map over Hungarian assignment in Kalman matrix tracking.
- `t_track_end`: Tracker state vector resolves.
- `t_command_published`: Command `yaw_rate_cmd` and `pitch_rate_cmd` derived and emitted.

## Derivations
- **`latency_total`** = `t_command_published` - `t_capture_end` <br/>
  *We measure from `capture_end` strictly because blocking behavior when polling a camera creates significant variability in `t_capture_start`. Thus, `capture_end` denotes the instant a new frame enters actionable existence.*
- **Stage Times**: Deltas between each stage's strict start and end timestamp.
- **Queue Wait**: Any unseen latency is directly inferred by the sum of delays jumping from one thread's queue backoff over to the receiving thread's execution cycle (e.g. `t_infer_start - t_preprocess_end`).

Because metrics are logged synchronously at the tail of the final thread, I/O for tracing is excluded from interfering with primary pipeline throughput stats. Warmup thresholds (typically 3s equivalent data frames) are aggressively dropped when formulating median statistics (e.g., `p50`, `p95`) in summarize scripts to isolate OS-level threading penalties that arise during early stage ramp-ups (JIT, loading library dependencies).

## CPU Throttling Validation

During heavy continuous analysis blocks (30+ seconds at high fps ingest targets), aggressive thermal throttling inevitably creates latency bubbles. This is tracked clearly via shifting latency budget histograms in percentile logs. The `--realtime` flags aim to prevent userspace scheduling preemption, but pure hardware speedstep throttling is out of band for purely software adjustments.
