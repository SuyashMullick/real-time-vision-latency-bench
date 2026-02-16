FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    ninja-build \
    wget \
    curl \
    git \
    python3 \
    python3-pip \
    python3-venv \
    libopencv-dev \
    python3-opencv \
    pkg-config \
    gnupg2 \
    && rm -rf /var/lib/apt/lists/*

# Install OpenVINO using APT
RUN wget https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB && \
    apt-key add GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB && \
    echo "deb https://apt.repos.intel.com/openvino/2024 ubuntu24 main" | tee /etc/apt/sources.list.d/intel-openvino-2024.list && \
    apt-get update && \
    apt-get install -y openvino-2024.5.0 && \
    rm -rf /var/lib/apt/lists/*

# Setup python environment for dependencies like ultralytics to download/convert models
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir ultralytics openvino openvino-dev pandas numpy opencv-python-headless
