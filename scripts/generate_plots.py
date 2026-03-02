#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys

def main():
    csv_path = "results/raw/uav_gpu_eval.csv"
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    # Filter out frame 0 (warmup/init) for cleaner visualization
    df = df[df['frame_id'] > 0]
    
    output_dir = "docs"
    os.makedirs(output_dir, exist_ok=True)

    # 1. End-to-End Latency Jitter Plot
    plt.figure(figsize=(10, 6))
    plt.plot(df.index, df['latency_total_us'] / 1000.0, label='End-to-End Latency', color='#1f77b4', linewidth=1.5)
    plt.axhline(y=df['latency_total_us'].median() / 1000.0, color='r', linestyle='--', label='Median Latency')
    plt.title('End-to-End Latency Determinism (GPU Acceleration)')
    plt.xlabel('Frame Processed')
    plt.ylabel('Latency (ms)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(os.path.join(output_dir, "latency_jitter.png"), dpi=150)
    plt.close()

    # 2. Pipeline Stage Breakdown (Box-plot)
    plt.figure(figsize=(10, 6))
    stages = {
        'Preprocess': df['preprocess_dur_us'] / 1000.0,
        'Inference': df['inference_dur_us'] / 1000.0,
        'Tracking': df['tracking_dur_us'] / 1000.0
    }
    plt.boxplot(stages.values(), labels=stages.keys(), patch_artist=True, 
                boxprops=dict(facecolor='#aec7e8', color='#1f77b4'),
                medianprops=dict(color='r'))
    plt.title('Pipeline Stage Latency Distribution')
    plt.ylabel('Time (ms)')
    plt.grid(axis='y', alpha=0.3)
    plt.savefig(os.path.join(output_dir, "stage_breakdown.png"), dpi=150)
    plt.close()

    print(f"Plots generated in {output_dir}/")

if __name__ == "__main__":
    main()
