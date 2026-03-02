#!/usr/bin/env python3
import cv2
import os
import sys

def main():
    if len(sys.argv) < 3:
        print("Usage: python3 make_video.py <input_dir> <output_file>")
        sys.exit(1)

    input_dir = sys.argv[1]
    output_file = sys.argv[2]
    fps = 10

    images = sorted([img for img in os.listdir(input_dir) if img.endswith(".jpg")])
    if not images:
        print(f"No JPG images found in {input_dir}")
        sys.exit(1)

    first_image = cv2.imread(os.path.join(input_dir, images[0]))
    height, width, layers = first_image.shape

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(output_file, fourcc, fps, (width, height))

    print(f"Writing {len(images)} frames to {output_file} at {fps} FPS...")
    for image in images:
        video.write(cv2.imread(os.path.join(input_dir, image)))

    cv2.destroyAllWindows()
    video.release()
    print("Done!")

if __name__ == "__main__":
    main()
