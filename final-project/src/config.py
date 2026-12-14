# settings for the whole project
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

# folders
RAW_TACO_DIR = PROJECT_DIR / "data" / "raw" / "taco"
RAW_MENDELEY_DIR = PROJECT_DIR / "data" / "raw" / "mendeley"
BINS_DIR = PROJECT_DIR / "data" / "bins"
DATASET_YAML = PROJECT_DIR / "data" / "dataset.yaml"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
OWN_TEST_DIR = PROJECT_DIR / "own_test"
BEST_MODEL = MODELS_DIR / "best.pt"

# TACO dataset on roboflow
ROBOFLOW_WORKSPACE = "divya-lzcld"
ROBOFLOW_PROJECT = "taco-mqclx"
ROBOFLOW_VERSION = 3

# training
BASE_MODEL = "yolo11s.pt"
EPOCHS = 40
IMAGE_SIZE = 640
BATCH_SIZE = 8  # fits in my 6GB gpu, use 4 if out of memory
PATIENCE = 15  # early stopping
SEED = 0
WORKERS = 4

# demo settings
CONFIDENCE = 0.30
MAX_BOX_AREA = 0.60  # ignore boxes bigger than 60% of the frame
SMOOTHING_FRAMES = 8  # vote over last 8 frames
# used to ignore people
PERSON_MODEL = "yolo11n.pt"
PERSON_IOU = 0.4
SORTING_ZONE = (0.25, 0.15, 0.75, 0.90)  # left, top, right, bottom

# zero-shot helper for food, since the dataset only has stock photos of fruit
FOOD_MODEL = "yolov8s-worldv2.pt"
FOOD_WORDS = ["vegetable", "fruit", "cucumber", "ginger", "garlic", "onion", "chili pepper",
              "bell pepper", "tomato", "carrot", "potato", "banana peel", "fruit peel",
              "food scraps", "leftover food", "eggshell", "leaves"]
FOOD_CONFIDENCE = 0.20
