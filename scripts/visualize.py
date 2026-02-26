#!/usr/bin/env python3
import sys
import os
import cv2
import csv

def main():
    if len(sys.argv) < 3:
        print("Usage: python3 visualize.py <video_path> <run_name>")
        sys.exit(1)

    video_path = sys.argv[1]
    run_name = sys.argv[2]

    tracks_csv = ""
    stats_csv = ""
    if "/" in run_name:
        tracks_csv = f"{run_name}_tracks.csv"
        stats_csv = f"{run_name}.csv"
    else:
        tracks_csv = f"results/raw/{run_name}_tracks.csv"
        stats_csv = f"results/raw/{run_name}.csv"

    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        sys.exit(1)
    if not os.path.exists(tracks_csv):
        print(f"Error: Tracks CSV not found: {tracks_csv}")
        sys.exit(1)
    if not os.path.exists(stats_csv):
        print(f"Error: Stats CSV not found: {stats_csv}")
        sys.exit(1)

    # Load stats into a lookup by frame_id
    stats = {}
    with open(stats_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            fid = int(row['frame_id'])
            stats[fid] = {
                'latency_us': int(row['latency_total_us']),
                'yaw': float(row.get('yaw', 0.0)), 
                'pitch': float(row.get('pitch', 0.0))
            }

    # Load tracks into a lookup by frame_id
    tracks = {}
    with open(tracks_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            fid = int(row['frame_id'])
            if fid not in tracks:
                tracks[fid] = []
            tracks[fid].append({
                'id': int(row['track_id']),
                'x1': float(row['x1']),
                'y1': float(row['y1']),
                'x2': float(row['x2']),
                'y2': float(row['y2'])
            })

    # Setup Video Player
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Failed to open video: {video_path}")
        sys.exit(1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps == 0:
        fps = 30 # Fallback

    out_path = f"annotated_{run_name}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    print(f"Processing {video_path}...")
    frame_id = 1
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Draw Tracks
        if frame_id in tracks:
            for tb in tracks[frame_id]:
                x1, y1 = int(tb['x1']), int(tb['y1'])
                x2, y2 = int(tb['x2']), int(tb['y2'])
                tr_id = tb['id']
                
                # Draw box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw ID label
                label = f"ID: {tr_id}"
                (txt_w, txt_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y1 - txt_h - 5), (x1 + txt_w, y1), (0, 255, 0), -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Draw Stats
        if frame_id in stats:
            s = stats[frame_id]
            lat_ms = s['latency_us'] / 1000.0
            yaw, pitch = s['yaw'], s['pitch']
            
            # HUD overlay
            hud_text = [
                f"Frame: {frame_id}",
                f"Latency (End-to-End): {lat_ms:.2f} ms",
                f"Cmd Yaw: {yaw:.4f}",
                f"Cmd Pitch: {pitch:.4f}"
            ]
            
            y_offset = 30
            for line in hud_text:
                cv2.putText(frame, line, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                y_offset += 30
                
            # Draw Center Target Reticle Based on Yaw/Pitch Output vs Frame Center
            # Just visualizing tracking vector simply scaled to frame size for debug representation
            cx = int(width / 2 + (yaw * width / 2))
            cy = int(height / 2 + (pitch * height / 2))
            
            # Crosshair
            cv2.line(frame, (cx - 20, cy), (cx + 20, cy), (0, 0, 255), 2)
            cv2.line(frame, (cx, cy - 20), (cx, cy + 20), (0, 0, 255), 2)
            cv2.circle(frame, (cx, cy), 15, (0, 0, 255), 1)

        out.write(frame)
        frame_id += 1

    cap.release()
    out.release()
    print(f"Done. Saved to {out_path}")

if __name__ == '__main__':
    main()
