#!/usr/bin/env bash

set -e

mkdir -p models
mkdir -p detectors
mkdir -p utils

python -m pip install --upgrade pip

python -m pip install \
    opencv-python \
    mediapipe \
    numpy

wget -O models/face_detection_yunet_2023mar.onnx \
https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx

wget -O models/face_landmarker.task \
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task

touch detectors/__init__.py
touch utils/__init__.py

echo "Done."