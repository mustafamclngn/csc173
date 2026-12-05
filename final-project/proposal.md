# CSC173 Deep Computer Vision Project Proposal

**Student:** Muhammad Mustafa M. Macalangan, 2023-0971  
**Date:** December 04, 2026

## 1. Project Title

Trash Sorting Assistant: Real-Time Waste Detection and Bin Recommendation for Household Segregation

## 2. Problem Statement

Many Filipinos are sometimes unsure which type of trash an item goes to. Many communities also require households in a subdivision or a village to segregate their wastes into different categories: recyclable, non-recyclable, compostable, and special waste, in order not to mix these up. This project builds a camera-based trash detector that finds waste items in an image or live webcam video and tells the user which bin each item belongs to. It is aimed at households and schools, using packaging common locally, such as sachets, snack wrappers and bottles, as a real-world test.

## 3. Objectives

- Develop and train a deep computer vision model (fine-tuned YOLO11 detector) to successfully detect and categorize trash to its proper bin. (TBU)
- Implement a complete training pipeline: data preprocessing and class-to-bin mapping, model training, validation, and evaluation on a held-out test split.
- Measure the gap between public dataset images and real photos of local household waste taken by the author.
- Run in real time on a standard laptop camera and provide a live demo that successfully categorizes the given item to its correct bin.

## 4. Dataset Plan

- **Source:** [kaggle.com/datasets/vencerlanz09/taco-dataset-yolo-format](https://www.kaggle.com/datasets/vencerlanz09/taco-dataset-yolo-format). TACO (Trash Annotations in Context) dataset, YOLO format.
- **Classes:** 4 target bins following RA 9003: recyclable, biodegradable (compostable), residual (non-recyclable), special waste.
- **Acquisition:** download a public dataset exported in YOLO format without augmentation. Add own test set of 20 or more photos per bin of items whose bin is known, taken with varied backgrounds and lighting.

## 5. Technical Approach

- **Architecture sketch:**

```
camera / image -> YOLO11 detector -> class-to-bin mapping -> temporal smoothing -> bin suggestion overlay
```

- **Model:** YOLO11s fine-tuned from COCO-pretrained weights (transfer learning), with YOLO11n for a size and speed comparison. Input 640 x 640, built-in augmentation (mosaic, color jitter, flips, scaling), early stopping.
- **Framework:** PyTorch with Ultralytics; OpenCV for the live demo.
- **Hardware:** Google Colab (T4 GPU) for training; local Ryzen 7 5600H and a standard laptop webcam.
- **Evaluation:** per-bin precision, recall and AP, mAP@0.5, confusion matrix, inference time, image-level accuracy on own photos, and an ablation of model size and of temporal smoothing.

## 6. Expected Challenges & Mitigations

- **Challenge:** Public dataset images look different from local household waste (domain gap).
  **Solution:** own-photo test set of local packaging, fine-tuning with a few own photos if the gap is large.
