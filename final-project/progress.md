# CSC173 Deep Computer Vision Project Progress Report

**Student:** Muhammad Mustafa M. Macalangan, 2023-0971\
**Date:** 12/13/26\
**Repository:** https://github.com/mustafamclngn/trash-sorting-assistant-real-time-waste-detection

## Current Status

| Milestone | Status | Notes |
|---|---|---|
| Dataset preparation | Done | TACO + Mendeley mapped to 3 bins |
| Initial training | Done | YOLO11s, 40 epochs on a local RTX 3060 Laptop GPU |
| Baseline evaluation | Done | COCO model without fine-tuning vs fine-tuned |
| Live webcam demo | Working | person filter and sorting zone added after testing |
| Final model and demo video | Pending | see Next Steps |
| Final README | In progress | results added, abstract/conclusion not final |

## 1. Dataset Progress

- **Datasets:** TACO v3 in YOLO format (Roboflow, CC BY 4.0) and the Trash Detection Dataset (Mendeley Data, CC BY 4.0).
- **Classes:** the original classes (18 in TACO, 6 in Mendeley) are mapped to 3 bins following RA 9003: recyclable, biodegradable, residual. "Unlabeled litter" is ignored. Special waste is not included because neither dataset has examples of it.
- **Train/Val/Test split:** kept as provided by each dataset: 7,663 train, 2,712 validation and 605 test images.
- **Boxes per bin (train / val / test):** recyclable 15,260 / 4,721 / 1,907; biodegradable 13,024 / 4,450 / 1,545; residual 7,059 / 2,374 / 190.
- **Preprocessing applied:** class-to-bin relabeling (`src/prepare_data.py`), resize to 640x640, YOLO augmentation during training (mosaic, color changes, flips, scaling).

**Demo preview:** ![Demo examples](images/demo_examples.jpg)
*Live webcam results: vegetable scraps → biodegradable, plastic bottle → recyclable, coffee sachet and plastic
wrapper → residual.*

## 2. Training Progress

**Training Curves (so far):** ![Training Curve](images/results.png)

The losses are still going down and mAP is still going up at epoch 40, so the model has not fully converged yet.

**Current Metrics (test split, 605 images):**

| Model | mAP@0.5 | Precision | Recall |
|---|---|---|---|
| Baseline: YOLO11s pretrained on COCO, no fine-tuning | 0.134 | 0.517 | 0.040 |
| YOLO11s fine-tuned (current) | 0.519 | 0.744 | 0.419 |

Per bin (Ultralytics evaluation): recyclable 0.557, biodegradable 0.521, residual 0.434 mAP@0.5 (overall 0.504). Inference: 6.3 ms per image on the RTX 3060.

![Confusion Matrix](images/confusion_matrix.png)

## 3. Challenges Encountered & Solutions

| Issue | Status | Resolution |
|---|---|---|
| No single dataset has all bins | Fixed | Combined TACO (recyclable + residual) with the Mendeley dataset (biodegradable) |
| Free Colab GPU limit and disconnects during training | Fixed | Moved training to my own laptop GPU (RTX 3060, batch size 8) |
| Live demo labeled me and objects on the wall as recyclable | Fixed | Added a person filter (small COCO model) and a sorting zone in the middle of the screen |
| Retraining with whole-frame boxes removed did not improve results | Documented | Kept the original data; handled the problem in the demo instead |
| Local snack wrappers and sachets are rarely detected | Ongoing | Residual training data is outdoor litter (TACO); will be reported as a limitation |
| No special waste data | Documented | Project uses 3 bins; listed as a limitation |

## 4. Next Steps (Before Final Submission)

- [ ] Train longer (curves were still improving at epoch 40) and compare with the current model
- [ ] Record the demo video
- [ ] Finish the README (abstract, discussion, conclusion, architecture diagram)
- [ ] Upload the final model weights and link them in the README
