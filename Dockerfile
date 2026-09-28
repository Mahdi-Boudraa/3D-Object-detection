FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /workspace/3D_DETECTION

# Install system dependencies required for OpenCV and Matplotlib rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    git \
    && rm -rf /var/lib/apt-get/lists/*

# Install required Python packages
RUN pip install --no-cache-dir \
    "numpy<2.0.0" \
    matplotlib \
    tqdm \
    shapely \
    scipy \
    pillow \
    torchvision

RUN pip install --no-cache-dir openmim && \
    mim install "mmcv>=2.0.0rc4"

# Copy project files into the image
COPY src/ /workspace/3D_DETECTION/src/
COPY model/ /workspace/3D_DETECTION/model/
COPY data/ /workspace/3D_DETECTION/data/
COPY test.py train.py visualise.py /workspace/3D_DETECTION/

# Set default execution to run your visualization script
CMD ["python", "visualise.py"]