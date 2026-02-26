#!/bin/bash
set -e
if [ ! -f "vtest.avi" ]; then
    echo "Downloading sample video vtest.avi..."
    wget -q https://raw.githubusercontent.com/opencv/opencv/master/samples/data/vtest.avi -O vtest.avi
fi
