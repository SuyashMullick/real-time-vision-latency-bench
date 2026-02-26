# Benchmark Summary: test_run

## Throughput
- Including warmup: 2.73 FPS
- Excluding warmup: 1.45 FPS

## Latency Budget Percentiles (us) [Excluding Warmup if available]
| Stage | p50 | p95 | p99 |
|-------|-----|-----|-----|
| Latency_total | 4094159 | 4889258 | 4911383 |
| Preprocess | 5744 | 10661 | 12258 |
| Inference | 350190 | 771535 | 899973 |
| Tracking | 192 | 584 | 983 |
