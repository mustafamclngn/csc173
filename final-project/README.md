# Trash Sorting Assistant: Real-Time Waste Detection and Bin Recommendation for Household Segregation
**CSC173 Intelligent Systems Final Project**  
*Mindanao State University - Iligan Institute of Technology*  
**Student:** Muhammad Mustafa M. Macalangan, 2023-0971\
Project Repository: https://github.com/mustafamclngn/csc173/tree/main/final-project \
[![Python](https://img.shields.io/badge/Python-3.14-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.14-orange)](https://pytorch.org) [![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO11-purple)](https://github.com/ultralytics/ultralytics)

## Abstract
Many households are unsure which bin an item belongs to, even though RA 9003 asks them to separate waste into
recyclable, biodegradable and residual waste. This project builds a Trash Sorting Assistant that detects waste
items in a photo or live webcam video and tells the user which of three bins each item belongs to. No public
dataset labels waste by bin, so we combine two public detection datasets, TACO and the Mendeley Trash Detection
Dataset, and map their 24 material classes to the three bins. A COCO-pretrained YOLO11s is fine-tuned on 7,663
images on a laptop GPU. On the 605-image test split the fine-tuned model reaches mAP@0.5 = 0.519, compared with
0.134 for the same model without fine-tuning; Ultralytics' evaluation gives mAP@0.5 = 0.504 and
mAP@0.5:0.95 = 0.322. Testing with a webcam showed that the model labels people and objects in the room as
recyclable, so the demo adds a person filter and a central sorting zone. The model also missed real vegetable scraps,
because the dataset's biodegradable images are stock photos of whole fruit, so the demo adds a zero-shot YOLO-World
helper for food. The demo runs at about 9 to 23 frames per second. The result is a working real-time assistant that sorts bottles, wrappers, sachets and vegetable scraps on a laptop
webcam, and shows that the mismatch between public datasets and real household scenes is the main challenge.

## Table of Contents
- [Trash Sorting Assistant: Real-Time Waste Detection and Bin Recommendation for Household Segregation](#trash-sorting-assistant-real-time-waste-detection-and-bin-recommendation-for-household-segregation)
  - [Abstract](#abstract)
  - [Table of Contents](#table-of-contents)
  - [Introduction](#introduction)
    - [Problem Statement](#problem-statement)
    - [Objectives](#objectives)
  - [Related Work](#related-work)
  - [Methodology](#methodology)
    - [Dataset](#dataset)
    - [Architecture](#architecture)
    - [Training Code Snippet](#training-code-snippet)
  - [Experiments \& Results](#experiments--results)
    - [Metrics](#metrics)
    - [Demo](#demo)
  - [Discussion](#discussion)
  - [Ethical Considerations](#ethical-considerations)
  - [Conclusion](#conclusion)
  - [Installation](#installation)
  - [References](#references)

## Introduction
### Problem Statement
Many Filipinos are unsure which type of trash an item goes to. Communities, subdivisions and villages often require
households to segregate their waste into recyclable, compostable, residual and special waste so these are not mixed
up [7]. Packaging that is common locally, such as sachets, snack wrappers and plastic bottles, makes the choice
harder. This project builds a camera-based detector that finds waste items in an image or live webcam video and
tells the user which bin each item belongs to, aimed at households and schools.

### Objectives
- Fine-tune a YOLO11 object detector to find waste items and assign each one to the correct bin.
- Build a complete pipeline: class-to-bin mapping, training, validation and evaluation on a held-out test split.
- Compare the fine-tuned model with a baseline: the same model without fine-tuning.
- Run in real time on a standard laptop webcam with a live bin recommendation.

![Demo examples](images/demo_examples.jpg)
*Live webcam results: vegetable scraps → biodegradable, plastic bottle → recyclable, coffee sachet and plastic
wrapper → residual.*

## Related Work
- **Object detection.** YOLO treats detection as a single regression pass over the image and runs in real time [1].
  We use Ultralytics YOLO11 [2], a recent version of this family.
- **Waste datasets.** TACO contains litter photographed in real environments with bounding boxes for 60 categories [3].
  TrashNet classifies single, centered objects into material classes for recycling [8]. The Trash Detection Dataset
  on Mendeley Data [4] adds bounding boxes for biodegradable waste and household recyclables.
- **Transfer learning.** Features learned on a large dataset such as COCO [5] transfer to new tasks with limited
  data [6], which makes fine-tuning possible with a few thousand images.
- **Open-vocabulary detection.** YOLO-World detects objects named by text prompts without training on them [9]. We
  use it only in the demo as a helper for food waste.
- **Gap.** Existing waste datasets and models predict the material (plastic, metal, paper) or one object per photo.
  This project predicts the decision a household actually makes, which bin, following RA 9003 [7], combines two
  datasets to cover the bins, and adds rules that make the detector usable on a live webcam with a person in view.

## Methodology
### Dataset
- **Sources:** TACO v3 in YOLO format from Roboflow Universe (`divya-lzcld/taco-mqclx`, CC BY 4.0) [3] and the Trash
  Detection Dataset from Mendeley Data (CC BY 4.0) [4].
- **Class-to-bin mapping (`src/bins.py`):** TACO's 18 classes and Mendeley's 6 classes are mapped to 3 bins, for
  example bottle, can, cardboard and paper → recyclable; plastic bag/wrapper, styrofoam, straw and cigarette →
  residual; biodegradable → biodegradable. "Unlabeled litter" is ignored. Special waste (batteries, bulbs,
  electronics) is not included because neither dataset has examples of it.
- **Split:** the train / valid / test splits of each dataset are kept as provided: 7,663 / 2,712 / 605 images.
  Training images with no objects left after the mapping are dropped.
- **Boxes per bin (train / valid / test):** recyclable 15,260 / 4,721 / 1,907; biodegradable 13,024 / 4,450 / 1,545;
  residual 7,059 / 2,374 / 190.
- **Preprocessing:** labels rewritten from material classes to bin ids (`src/prepare_data.py`); images resized to
  640x640 by YOLO.
- **Augmentation (Ultralytics defaults):** mosaic (turned off for the last 10 epochs), HSV color jitter (hue 0.015,
  saturation 0.7, value 0.4), translation 0.1, scale 0.5, horizontal flip 0.5.
![Dataset Sample](images/dataset_sample.jpg)
*Training batch with bin labels (0 = recyclable, 1 = biodegradable, 2 = residual). Images from TACO [3] and the
Mendeley Trash Detection Dataset [4].*

### Architecture
```mermaid
flowchart LR
    A[Webcam frame] --> B[YOLO11s fine-tuned<br>3 bins]
    A --> C[YOLO-World<br>food words]
    A --> D[YOLO11n<br>people]
    B --> E[Filters: box size,<br>person overlap, sorting zone]
    C --> E
    D --> E
    E --> F[Biggest box]
    F --> G[Vote over 8 frames]
    G --> H[Bin + tip on screen]
```

- **Pipeline:** webcam frame → YOLO11s (bins), YOLO-World (food) and YOLO11n (people) → filters (box size, person overlap, sorting
  zone) → biggest remaining box → confidence-weighted vote over the last 8 frames → bin and tip shown on screen.
- **Detector:** YOLO11s [2] (9.4 M parameters), COCO-pretrained, all layers fine-tuned.
- **Head:** YOLO11 detection head with 3 classes (the bins) instead of COCO's 80.
- **Demo rules (`src/demo.py`):** boxes larger than 60% of the frame are ignored; boxes overlapping a person found
  by a COCO-pretrained YOLO11n with IoU above 0.4 are removed; only items at least 70% inside a central sorting zone
  are sorted; the answer is a confidence-weighted vote over 8 frames.
- **Food helper (demo only):** a pretrained YOLO-World model (`yolov8s-worldv2`) [9] is given food words such as
  cucumber, ginger, garlic, chili pepper, fruit peel and food scraps (`FOOD_WORDS` in `src/config.py`). Anything it
  finds with confidence 0.20 or more is labeled biodegradable, and it wins over a trash box on the same object
  (IoU above 0.5). It is not trained and is not part of the evaluation. `--no-food` turns it off.
- **Baseline:** the same YOLO11s with COCO weights and no fine-tuning, with its waste-like classes (bottle, cup,
  banana, ...) mapped to bins so it can be scored the same way.

| Parameter | Value |
|-----------|-------|
| Input size | 640 x 640 |
| Batch size | 8 |
| Optimizer | AdamW (chosen automatically by Ultralytics), momentum 0.9 |
| Learning rate | 0.001429, 3 warm-up epochs, linear decay |
| Weight decay | 0.0005 |
| Epochs | 40 (best epoch 39 by validation mAP), early-stopping patience 15 |
| Loss | box (CIoU) + classification (BCE) + distribution focal loss |
| Random seed | 0 |
| Hardware | NVIDIA RTX 3060 Laptop GPU (6 GB), about 1.4 hours |

### Training Code Snippet
```python
# src/train.py (excerpt)
model = YOLO("yolo11s.pt")                       # COCO-pretrained
model.train(data="data/dataset.yaml", epochs=40, imgsz=640, batch=8,
            patience=15, seed=0, device=0)
```

## Experiments & Results
### Metrics
All results are on the test split (605 images, never used for training or model selection), from `src/evaluate.py`.

Baseline vs fine-tuned (both scored with the same function: AP at IoU 0.5 per bin, averaged over the bins;
precision and recall at confidence 0.25):

| Model | Recyclable AP50 | Biodegradable AP50 | Residual AP50 | **mAP@0.5** | Precision | Recall |
|---|---|---|---|---|---|---|
| Baseline: YOLO11s (COCO), no fine-tuning | 0.149 | 0.242 | 0.010 | **0.134** | 0.517 | 0.040 |
| Ours: YOLO11s fine-tuned | 0.580 | 0.555 | 0.423 | **0.519** | 0.744 | 0.419 |

Fine-tuned model, Ultralytics evaluation:

| Bin | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| Recyclable | 0.629 | 0.511 | 0.557 | 0.397 |
| Biodegradable | 0.760 | 0.428 | 0.521 | 0.255 |
| Residual | 0.650 | 0.421 | 0.434 | 0.313 |
| **All** | 0.680 | 0.453 | **0.504** | 0.322 |

Inference: 6.3 ms per image on the RTX 3060. The live demo runs at about 9 to 23 frames per second with the food
helper on. All metrics above are for the fine-tuned YOLO11s alone; the YOLO-World food helper is not included.
The two evaluations differ slightly (0.519 vs 0.504) because they match predictions to boxes in slightly different
ways; the baseline comparison uses the same function for both models.

![Training Curve](images/results.png)
![Confusion Matrix](images/confusion_matrix.png)
![Test Predictions](images/test_predictions.jpg)

### Demo
Demo video: [CSC173_Macalangan_Final.mp4](demo/CSC173_Macalangan_Final.mp4)

## Discussion
- **Strengths:**
  - Fine-tuning raised mAP@0.5 from 0.134 to 0.519. The COCO baseline finds only 4% of the waste (recall 0.040),
    because COCO has classes like bottle and cup but nothing for wrappers, cans or cardboard.
  - High precision (0.744): when the model names a bin it is usually right. The confusion matrix shows few
    mix-ups between bins; most errors are missed items.
  - Fast enough for real time on a laptop GPU.
- **Limitations:**
  - Low recall (0.419): many items are missed, especially small or crumpled ones.
  - Residual waste has the fewest examples (190 test boxes) and comes only from TACO's outdoor litter photos, so
    local snack wrappers and sachets held up to a webcam are rarely detected.
  - No special waste data, so the model has 3 bins instead of RA 9003's 4.
  - The biodegradable training images are close-up stock photos of whole fruit and vegetables on white backgrounds,
    not real food waste. The fine-tuned model scored 0.00 on real vegetable scraps on the webcam, so the demo relies
    on the YOLO-World helper for this bin.
  - The training data has no images of people or rooms without trash; without the demo rules the model labels a
    person close to the camera, or a picture on the wall, as recyclable.
  - Training curves were still improving at epoch 40, so the model may not have fully converged.
- **Insights:**
  - Test scores and real-world behavior can differ a lot. Biodegradable scored AP50 0.555 on the test set but
    0.00 on real vegetable scraps, because the test images are the same kind of stock photos as the training images.
  - Simple rules around the model (person filter, sorting zone, frame voting) fixed most of the webcam mistakes
    without retraining.
  - Zero-shot detection (YOLO-World) can fill a gap in the training data, but it should be reported separately so
    the fine-tuning results stay honest.

## Ethical Considerations
- **Bias:** both datasets contain few Philippine products, and residual waste is under-represented, so the
  assistant works worse on local packaging such as sachets. Results are reported per bin so these gaps are visible.
- **Wrong advice:** a wrong answer can put an item in the wrong bin. The tool is an aid; local collection rules
  come first.
- **Privacy:** the demo processes webcam frames on the computer and does not save or upload them, except
  screenshots the user takes. The person detector is used only to ignore people, never to identify them.
- **Misuse:** a waste detector could be used to monitor what households throw away. The project is intended only
  for self-help and education.
- **Licenses:** TACO and the Mendeley Trash Detection Dataset are CC BY 4.0 and are credited in the references.

## Conclusion
This project fine-tuned YOLO11s on two public datasets mapped to RA 9003 bins and raised mAP@0.5 from 0.134 to
0.519 over the COCO baseline. With a person filter, a sorting zone, frame voting and a YOLO-World food helper, the
assistant sorts common household waste live on a laptop webcam. The main lesson is that the training data must look
like the place where the model is used: household photos of local packaging and food scraps would improve it most.\
Future directions:\
(1) add special waste and more local items such as sachets and snack wrappers;\
(2) add background images of people and rooms from many places so the model itself stops mistaking them for waste;\
(3) run the model on a phone or Raspberry Pi at a segregation station.

## Installation
1. Clone repo: `git clone https://github.com/mustafamclngn/trash-sorting-assistant-real-time-waste-detection.git`
2. Create an environment (Windows, Python 3.14): `py -3.14 -m venv .venv` then `.venv\Scripts\activate.bat`
3. Install PyTorch with GPU support: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130`
4. Install deps: `pip install -r requirements.txt`
5. Demo with the trained model: download `best.pt` from *(link to be updated)* into `models/`, then
   `python src/demo.py` (keys: q quit, s screenshot, d show/hide score panel)
6. Train it yourself:
   - copy `.env.example` to `.env` and add your Roboflow API key, then `python src/download_taco.py`
   - download the Trash Detection Dataset from Mendeley Data [4] and put the folder that contains `data.yaml`
     in `data/raw/mendeley/`
   - `python src/prepare_data.py`, `python src/train.py`, `python src/evaluate.py`

**requirements.txt:**
ultralytics, opencv-python, pyyaml, numpy, roboflow, CLIP (for the YOLO-World food helper; the first demo run
downloads its weights) plus PyTorch with CUDA, installed separately

**Repository layout:**
```
src/     config.py bins.py download_taco.py prepare_data.py train.py evaluate.py demo.py test_own_photos.py
docs/    proposal.md  progress.md
images/  figures for this README
demo/    demo video
```

## References
[1] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You only look once: Unified, real-time object detection," in *Proc. CVPR*, 2016.  
[2] G. Jocher and J. Qiu, "Ultralytics YOLO11," 2024. [Online]. Available: https://github.com/ultralytics/ultralytics  
[3] P. F. Proença and P. Simões, "TACO: Trash annotations in context for litter detection," arXiv:2003.06975, 2020.  
[4] Trash Detection Dataset, Mendeley Data, https://data.mendeley.com/datasets/z732f9pwxt *(full citation to be updated)*  
[5] T.-Y. Lin et al., "Microsoft COCO: Common objects in context," in *Proc. ECCV*, 2014.  
[6] J. Yosinski, J. Clune, Y. Bengio, and H. Lipson, "How transferable are features in deep neural networks?" in *Proc. NeurIPS*, 2014.  
[7] Republic Act No. 9003, Ecological Solid Waste Management Act of 2000, Philippines.  
[8] M. Yang and G. Thung, "Classification of trash for recyclability status," CS229 Project Report, Stanford University, 2016.  
[9] T. Cheng, L. Song, Y. Ge, W. Liu, X. Wang, and Y. Shan, "YOLO-World: Real-time open-vocabulary object detection," in *Proc. CVPR*, 2024.  

## Github Pages  
View the project repository: https://github.com/mustafamclngn/trash-sorting-assistant-real-time-waste-detection
