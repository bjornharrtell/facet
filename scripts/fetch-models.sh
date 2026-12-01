#!/bin/sh
# Download YuNet (detector) and SFace (embedder) from OpenCV Zoo.
set -e
mkdir -p models && cd models
base=https://github.com/opencv/opencv_zoo/raw/main/models
curl -sSLO $base/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl -sSLO $base/face_recognition_sface/face_recognition_sface_2021dec.onnx
