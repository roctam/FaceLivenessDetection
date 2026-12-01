# Face Liveness Detection

## Project Overview

A real-time face liveness detection system developed for CSAI-3210 Assignment 2: Fool the Camera.

The system uses a mobile phone camera to classify detected faces as REAL or FAKE.

## Technologies

- Python
- PyTorch
- OpenCV
- MobileNetV3 Small
- ImageNet pretrained weights
- Camo Camera
- NVIDIA CUDA

## Attack Types

- Printed photographs
- Digital photographs displayed on screens
- Video replay attacks

## Model Performance

- Training images: 317
- Validation images: 106
- Training accuracy: 100%
- Best validation accuracy: 81.13%
- Training epochs: 12
- Classification threshold: 0.5

Independent test evaluation was not completed. The limited dataset and the difference between training and validation accuracy indicate overfitting.

## Installation

Install the dependencies:

`pip install -r requirements.txt`

Copy `config.example.py` to `config.py` and configure the camera index.

## Execution

- `python collect.py` with the required collection arguments
- `python train.py` to train the model
- `python evaluate.py` to evaluate a complete dataset
- `python live.py` to launch real-time detection

## Privacy

Facial images and trained model weights are excluded from the public repository for privacy protection.

## AI Assistance

ChatGPT was used to assist with code development, debugging and documentation.