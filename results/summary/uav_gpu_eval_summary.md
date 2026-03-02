# Benchmark Summary: uav_gpu_eval

## Throughput
- Including warmup: 45.69 FPS
- Excluding warmup: 64.04 FPS

## Latency Budget Percentiles (us) [Excluding Warmup if available]
| Stage | p50 | p95 | p99 |
|-------|-----|-----|-----|
| Latency_total | 81247 | 85159 | 85353 |
| Preprocess | 3914 | 4418 | 4464 |
| Inference | 9398 | 11305 | 12564 |
| Tracking | 1346 | 2484 | 2491 |
