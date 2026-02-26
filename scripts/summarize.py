#!/usr/bin/env python3
import argparse
import pandas as pd
import json
import os

def main():
    parser = argparse.ArgumentParser(description="Summarize latency benchmark CSV")
    parser.add_argument("--csv", required=True, help="Path to raw CSV file")
    args = parser.parse_args()

    csv_path = args.csv
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    
    if len(df) == 0:
        print("CSV is empty.")
        return

    # Percentiles
    percentiles = [0.50, 0.95, 0.99]
    metrics = ['latency_total_us', 'preprocess_dur_us', 'inference_dur_us', 'tracking_dur_us']
    
    summary = df[metrics].quantile(percentiles).to_dict()

    # Compute throughput
    total_time_us = df['t_command_published_us'].max() - df['t_capture_start_us'].min()
    num_frames = len(df)
    throughput = (num_frames / total_time_us) * 1e6 if total_time_us > 0 else 0

    # Without warmup (skip first 3 seconds)
    warmup_end_time = df['t_capture_start_us'].min() + 3 * 1e6
    df_no_warmup = df[df['t_capture_start_us'] > warmup_end_time]
    
    throughput_nw = 0
    if len(df_no_warmup) > 0:
        total_time_nw_us = df_no_warmup['t_command_published_us'].max() - df_no_warmup['t_capture_start_us'].min()
        if total_time_nw_us > 0:
            throughput_nw = (len(df_no_warmup) / total_time_nw_us) * 1e6
            summary_nw = df_no_warmup[metrics].quantile(percentiles).to_dict()
            summary = summary_nw # update summary to use non-warmup stats

    # Writing summary to Markdown
    basename = os.path.basename(csv_path).replace('.csv', '')
    summary_dir = os.path.join(os.path.dirname(os.path.dirname(csv_path)), 'summary')
    os.makedirs(summary_dir, exist_ok=True)
    out_md = os.path.join(summary_dir, f"{basename}_summary.md")

    with open(out_md, 'w') as f:
        f.write(f"# Benchmark Summary: {basename}\n\n")
        
        f.write("## Throughput\n")
        f.write(f"- Including warmup: {throughput:.2f} FPS\n")
        f.write(f"- Excluding warmup: {throughput_nw:.2f} FPS\n\n")
        
        f.write("## Latency Budget Percentiles (us) [Excluding Warmup if available]\n")
        f.write("| Stage | p50 | p95 | p99 |\n")
        f.write("|-------|-----|-----|-----|\n")
        
        for m in metrics:
            name = m.replace('_dur_us', '').replace('_us', '').capitalize()
            p50 = summary[m][0.50]
            p95 = summary[m][0.95]
            p99 = summary[m][0.99]
            f.write(f"| {name} | {p50:.0f} | {p95:.0f} | {p99:.0f} |\n")

    print(f"Summary generated: {out_md}")

if __name__ == '__main__':
    main()
