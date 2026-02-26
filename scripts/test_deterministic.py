#!/usr/bin/env python3
import subprocess
import sys
import os
import csv
import statistics

def parse_run(csv_path):
    latencies = []
    # min_time for warmup 3 seconds = 3M us
    min_start_us = None
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            start_us = int(row['t_capture_start_us'])
            if min_start_us is None:
                min_start_us = start_us
            
            if start_us > min_start_us + 3000000:
                latencies.append(int(row['latency_total_us']))
    
    if len(latencies) == 0:
        # Fallback if video is shorter than 3s
        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                latencies.append(int(row['latency_total_us']))
                
    if len(latencies) == 0:
        return 0
        
    return statistics.median(latencies)

def main():
    print("Evaluating pipeline determinism...")
    
    print("Running pipeline run 1...")
    subprocess.run(["build/latency_bench", "--video", "vtest.avi", "--out", "det1", "--duration_sec", "5"], check=True)
    
    if not os.path.exists("results/raw/det1.csv"):
        print("Run 1 failed to produce CSV")
        sys.exit(1)
        
    p50_1 = parse_run("results/raw/det1.csv")

    print("\nRunning pipeline run 2...")
    subprocess.run(["build/latency_bench", "--video", "vtest.avi", "--out", "det2", "--duration_sec", "5"], check=True)
    
    if not os.path.exists("results/raw/det2.csv"):
        print("Run 2 failed to produce CSV")
        sys.exit(1)
        
    p50_2 = parse_run("results/raw/det2.csv")

    diff = abs(p50_1 - p50_2) / max(p50_1, p50_2)
    print(f"\n====================================")
    print(f"Run 1 p50: {p50_1:.0f} us")
    print(f"Run 2 p50: {p50_2:.0f} us")
    print(f"Difference: {diff * 100:.2f}%")
    print(f"====================================")

    if diff > 0.20:
        print("FAIL: Replay runs are too non-deterministic (diff > 20%)")
        sys.exit(1)
    else:
        print("PASS: Replay runs match within tolerance.")

if __name__ == '__main__':
    main()
