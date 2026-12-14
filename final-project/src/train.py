import shutil

import torch
from ultralytics import YOLO

import config


def main():
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found. Check the PyTorch install step in the README.")
    print("Training on:", torch.cuda.get_device_name(0))

    # start from the COCO pretrained model and fine-tune it on our bins
    model = YOLO(config.BASE_MODEL)
    model.train(
        data=str(config.DATASET_YAML),
        epochs=config.EPOCHS,
        imgsz=config.IMAGE_SIZE,
        batch=config.BATCH_SIZE,
        patience=config.PATIENCE,
        seed=config.SEED,
        workers=config.WORKERS,
        device=0,
        project=str(config.RESULTS_DIR),
        name="train",
        exist_ok=True,
    )

    # copy the best epoch to models/best.pt
    config.MODELS_DIR.mkdir(exist_ok=True)
    shutil.copy(config.RESULTS_DIR / "train" / "weights" / "best.pt", config.BEST_MODEL)
    print("Best model copied to", config.BEST_MODEL)


# needed on windows because of the dataloader workers
if __name__ == "__main__":
    main()
