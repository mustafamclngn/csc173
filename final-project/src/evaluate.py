# evaluates the model on the test split and compares it to the baseline
import json

import numpy as np
import yaml
from ultralytics import YOLO

import config
from bins import BINS

# for the baseline: map the few waste-like COCO classes to our bins
COCO_TO_BIN = {
    "bottle": "recyclable", "wine glass": "recyclable", "book": "recyclable",
    "cup": "residual", "fork": "residual", "knife": "residual", "spoon": "residual", "bowl": "residual",
    "banana": "biodegradable", "apple": "biodegradable", "orange": "biodegradable",
    "broccoli": "biodegradable", "carrot": "biodegradable", "sandwich": "biodegradable",
    "hot dog": "biodegradable", "pizza": "biodegradable", "donut": "biodegradable", "cake": "biodegradable",
}


def test_images():
    with open(config.DATASET_YAML) as f:
        folders = yaml.safe_load(f)["test"]
    images = []
    for folder in folders:
        images += sorted(str(p) for p in config.PROJECT_DIR.joinpath(folder).glob("*")
                         if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return images


# reads the label file and converts boxes to pixels
def true_boxes(image_path, width, height):
    label_path = image_path.replace("/images/", "/labels/").replace("\\images\\", "\\labels\\")
    label_path = label_path.rsplit(".", 1)[0] + ".txt"
    boxes = []
    try:
        lines = open(label_path).read().splitlines()
    except FileNotFoundError:
        lines = []
    for line in lines:
        p = line.split()
        if len(p) >= 5:
            c, x, y, w, h = int(p[0]), *map(float, p[1:5])
            boxes.append((c, (x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height))
    return boxes


# overlap between two boxes (0 to 1)
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# area under the precision-recall curve, 101 points like ultralytics
def average_precision(is_correct, scores, n_true):
    if n_true == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-np.array(scores))
    correct = np.array(is_correct, dtype=float)[order]
    tp = np.cumsum(correct)
    fp = np.cumsum(1 - correct)
    recall = tp / n_true
    precision = tp / (tp + fp)
    precision = np.concatenate([[1.0], precision, [0.0]])
    recall = np.concatenate([[0.0], recall, [1.0]])
    precision = np.flip(np.maximum.accumulate(np.flip(precision)))
    points = np.linspace(0, 1, 101)
    area = getattr(np, "trapezoid", None) or np.trapz
    return float(area(np.interp(points, recall, precision), points))


# same scoring for both models so the comparison is fair
def score_model(model, class_to_bin):
    images = test_images()
    results_per_image = []
    for start in range(0, len(images), 16):  # 16 at a time, otherwise gpu runs out of memory
        batch = images[start:start + 16]
        for r in model.predict(batch, conf=0.001, imgsz=config.IMAGE_SIZE, verbose=False):
            h, w = r.orig_shape
            preds = []
            for box in r.boxes:
                b = class_to_bin.get(r.names[int(box.cls)])
                if b is not None:
                    preds.append((BINS.index(b), float(box.conf), *map(float, box.xyxy[0])))
            results_per_image.append((true_boxes(r.path, w, h), preds))

    table = {}
    for k, b in enumerate(BINS):
        is_correct, scores, n_true = [], [], 0
        for truth, preds in results_per_image:
            truth_k = [t[1:] for t in truth if t[0] == k]
            n_true += len(truth_k)
            used = [False] * len(truth_k)
            for p in sorted([p for p in preds if p[0] == k], key=lambda p: -p[1]):
                best, best_j = 0.0, -1
                for j, t in enumerate(truth_k):
                    if not used[j] and iou(p[2:], t) > best:
                        best, best_j = iou(p[2:], t), j
                hit = best >= 0.5  # correct if IoU >= 0.5
                if hit:
                    used[best_j] = True
                is_correct.append(hit)
                scores.append(p[1])
        is_correct, scores = np.array(is_correct, bool), np.array(scores)
        shown = scores >= 0.25  # precision/recall at conf 0.25
        table[b] = {
            "boxes": n_true,
            "AP50": average_precision(is_correct, scores, n_true),
            "precision": float(is_correct[shown].mean()) if shown.any() else 0.0,
            "recall": float(is_correct[shown].sum() / n_true) if n_true else float("nan"),
        }
    table["all"] = {m: float(np.nanmean([table[b][m] for b in BINS])) for m in ("AP50", "precision", "recall")}
    return table


def as_markdown(title, table):
    rows = [f"**{title}**", "", "| Bin | Boxes | AP50 | Precision | Recall |", "|---|---|---|---|---|"]
    for b in BINS + ["all"]:
        r = table[b]
        rows.append(f"| {b} | {r.get('boxes', '')} | {r['AP50']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} |")
    return "\n".join(rows)


def main():
    config.RESULTS_DIR.mkdir(exist_ok=True)
    model = YOLO(str(config.BEST_MODEL))

    # official ultralytics results + confusion matrix
    m = model.val(data=str(config.DATASET_YAML), split="test", imgsz=config.IMAGE_SIZE,
                  batch=config.BATCH_SIZE, project=str(config.RESULTS_DIR), name="test", exist_ok=True)
    official = ["**Fine-tuned YOLO11s, test split (Ultralytics)**", "",
                "| Bin | Precision | Recall | mAP50 | mAP50-95 |", "|---|---|---|---|---|"]
    for i, c in enumerate(m.box.ap_class_index):
        official.append(f"| {BINS[int(c)]} | {m.box.p[i]:.3f} | {m.box.r[i]:.3f} | {m.box.ap50[i]:.3f} | {m.box.ap[i]:.3f} |")
    official.append(f"| **all** | {m.box.mp:.3f} | {m.box.mr:.3f} | {m.box.map50:.3f} | {m.box.map:.3f} |")
    speed = m.speed["inference"]

    print("\nScoring the baseline (COCO model, no fine-tuning)...")
    baseline = score_model(YOLO(config.BASE_MODEL), COCO_TO_BIN)
    print("Scoring our fine-tuned model...")
    ours = score_model(model, {b: b for b in BINS})

    report = "\n\n".join([
        "\n".join(official),
        f"Inference speed: {speed:.1f} ms per image on this computer's GPU.",
        as_markdown("Baseline: YOLO11s pretrained on COCO, no fine-tuning", baseline),
        as_markdown("Ours: YOLO11s fine-tuned on our bins", ours),
    ])
    (config.RESULTS_DIR / "metrics.md").write_text(report)
    (config.RESULTS_DIR / "metrics.json").write_text(json.dumps({"baseline": baseline, "ours": ours}, indent=2))
    print("\n" + report)
    print("\nSaved results/metrics.md and the plots in results/test/")


if __name__ == "__main__":
    main()
