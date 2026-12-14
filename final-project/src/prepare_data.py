# converts TACO and Mendeley labels into our 3 bins
import shutil
from collections import Counter

import yaml

import config
from bins import BINS, bin_of

# roboflow folder name -> yolo split name
SPLITS = {"train": "train", "valid": "val", "test": "test"}


def read_class_names(dataset_dir):
    with open(dataset_dir / "data.yaml") as f:
        names = yaml.safe_load(f)["names"]
    if isinstance(names, dict):  # some exports use {0: name}
        names = [names[i] for i in sorted(names)]
    return names


def convert_dataset(name, src_dir):
    class_names = read_class_names(src_dir)
    dst_dir = config.BINS_DIR / name
    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    print(f"\n=== {name} ===")
    for class_name in class_names:
        print(f"  {class_name:24s} -> {bin_of(class_name) or '(ignored)'}")

    counts = Counter()
    for folder in SPLITS:
        image_dir = src_dir / folder / "images"
        if not image_dir.exists():
            continue
        (dst_dir / folder / "images").mkdir(parents=True)
        (dst_dir / folder / "labels").mkdir(parents=True)

        for image_path in sorted(image_dir.iterdir()):
            # label format: class x_center y_center width height
            label_path = src_dir / folder / "labels" / (image_path.stem + ".txt")
            new_lines = []
            if label_path.exists():
                for line in label_path.read_text().splitlines():
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    bin_name = bin_of(class_names[int(parts[0])])
                    if bin_name is None:
                        continue
                    # replace the class id with the bin id
                    new_lines.append(" ".join([str(BINS.index(bin_name))] + parts[1:5]))
                    counts[(folder, bin_name)] += 1

            # skip train images with no objects left
            if folder == "train" and not new_lines:
                continue
            shutil.copy2(image_path, dst_dir / folder / "images" / image_path.name)
            (dst_dir / folder / "labels" / (image_path.stem + ".txt")).write_text("\n".join(new_lines))

    print("  boxes per bin (train / valid / test):")
    for b in BINS:
        print(f"    {b:14s} {[counts[(f, b)] for f in SPLITS]}")
    return dst_dir


def main():
    datasets = {"taco": config.RAW_TACO_DIR, "mendeley": config.RAW_MENDELEY_DIR}
    for name, folder in datasets.items():
        if not (folder / "data.yaml").exists():
            raise SystemExit(f"Missing dataset: {folder} (it needs a data.yaml file). See README.")

    converted = [convert_dataset(name, folder) for name, folder in datasets.items()]

    # dataset.yaml lists the folders of both datasets
    dataset_config = {"names": {i: b for i, b in enumerate(BINS)}}
    for folder, split in SPLITS.items():
        dataset_config[split] = [str(d / folder / "images") for d in converted]
    with open(config.DATASET_YAML, "w") as f:
        yaml.safe_dump(dataset_config, f, sort_keys=False)
    print("\nWrote", config.DATASET_YAML)


if __name__ == "__main__":
    main()
