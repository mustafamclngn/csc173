# live webcam demo
# keys: q = quit, s = screenshot, d = show/hide score panel
import argparse
import time
from collections import Counter, deque

import cv2
from ultralytics import YOLO

import config
from bins import BINS, BIN_COLORS, BIN_TIPS


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# uses the small coco model to find people (class 0)
def find_people(person_model, frame):
    result = person_model.predict(frame, conf=0.4, classes=[0], verbose=False)[0]
    return [tuple(map(float, box.xyxy[0])) for box in result.boxes]


# yolo-world finds food by name, everything it finds is biodegradable
def load_food_model():
    food_model = YOLO(config.FOOD_MODEL)
    food_model.set_classes(config.FOOD_WORDS)
    return food_model


def find_food(food_model, frame):
    result = food_model.predict(frame, conf=config.FOOD_CONFIDENCE, verbose=False)[0]
    return [("biodegradable", float(box.conf), *map(float, box.xyxy[0])) for box in result.boxes]


def min_conf(bin_name):
    return config.FOOD_CONFIDENCE if bin_name == "biodegradable" else config.CONFIDENCE


# returns (bin, conf, x1, y1, x2, y2) for each detected item
def find_items(model, frame, people=(), food_model=None):
    result = model.predict(frame, conf=0.05, imgsz=config.IMAGE_SIZE, verbose=False)[0]
    frame_area = frame.shape[0] * frame.shape[1]
    items = []
    for box in result.boxes:
        x1, y1, x2, y2 = map(float, box.xyxy[0])
        if (x2 - x1) * (y2 - y1) > config.MAX_BOX_AREA * frame_area:
            continue  # too big, usually the whole scene
        if any(iou((x1, y1, x2, y2), person) > config.PERSON_IOU for person in people):
            continue  # this box is a person, not trash
        items.append((result.names[int(box.cls)], float(box.conf), x1, y1, x2, y2))
    if food_model is None:
        return items

    food = []
    for it in find_food(food_model, frame):
        box = it[2:]
        if (box[2] - box[0]) * (box[3] - box[1]) > config.MAX_BOX_AREA * frame_area:
            continue
        if any(iou(box, person) > config.PERSON_IOU for person in people):
            continue
        food.append(it)
    # if food and trash boxes are on the same object, trust the food one
    items = [it for it in items if not any(iou(it[2:], f[2:]) > 0.5 for f in food)]
    return items + food


def zone_pixels(frame):
    h, w = frame.shape[:2]
    left, top, right, bottom = config.SORTING_ZONE
    return left * w, top * h, right * w, bottom * h


# true if at least 70% of the box is inside the sorting zone
def in_zone(item, zone):
    x1, y1, x2, y2 = item[2:]
    ix = max(0.0, min(x2, zone[2]) - max(x1, zone[0]))
    iy = max(0.0, min(y2, zone[3]) - max(y1, zone[1]))
    box_area = max((x2 - x1) * (y2 - y1), 1e-6)
    return ix * iy / box_area >= 0.7


# the item being shown = biggest box (closest to the camera)
def main_item(items, zone=None):
    visible = [it for it in items if it[1] >= min_conf(it[0]) and (zone is None or in_zone(it, zone))]
    if not visible:
        return None
    return max(visible, key=lambda it: (it[4] - it[2]) * (it[5] - it[3]))


# votes over the last few frames so the answer does not flicker
class Smoother:

    def __init__(self, n_frames):
        self.history = deque(maxlen=n_frames)

    def update(self, item):
        self.history.append(item)
        votes = Counter()
        for it in self.history:
            if it is not None:
                votes[it[0]] += it[1]  # weighted by confidence
        if not votes:
            return None
        winner, weight = votes.most_common(1)[0]
        return winner if weight >= 0.9 else None


def draw(frame, items, item, answer, show_panel, fps, zone=None):
    if zone is not None:
        cv2.rectangle(frame, (int(zone[0]), int(zone[1])), (int(zone[2]), int(zone[3])), (255, 255, 255), 1)
        cv2.putText(frame, "hold the item here", (int(zone[0]) + 5, int(zone[1]) + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    for bin_name, conf, x1, y1, x2, y2 in items:
        if conf < min_conf(bin_name):
            continue
        if zone is not None and not in_zone((bin_name, conf, x1, y1, x2, y2), zone):
            continue
        color = BIN_COLORS[bin_name]
        thickness = 4 if (bin_name, conf, x1, y1, x2, y2) == item else 2
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
        cv2.putText(frame, f"{bin_name} {conf:.2f}", (int(x1), max(15, int(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    h, w = frame.shape[:2]
    if show_panel:  # fps and best score per bin
        best = {b: max([it[1] for it in items if it[0] == b], default=0.0) for b in BINS}
        x0 = w - 240
        cv2.rectangle(frame, (x0, 0), (w, 30 + 22 * len(BINS)), (0, 0, 0), -1)
        cv2.putText(frame, f"FPS {fps:.1f}", (x0 + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        for i, b in enumerate(BINS):
            y = 42 + 22 * i
            cv2.rectangle(frame, (x0 + 110, y - 12), (x0 + 110 + int(80 * best[b]), y + 2), BIN_COLORS[b], -1)
            cv2.putText(frame, b, (x0 + 8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.putText(frame, f"{best[b]:.2f}", (x0 + 195, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    if answer:  # bin bar at the bottom
        cv2.rectangle(frame, (0, h - 50), (w, h), BIN_COLORS[answer], -1)
        cv2.putText(frame, f"{answer.upper()}: {BIN_TIPS[answer]}", (10, h - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(config.BEST_MODEL))
    parser.add_argument("--image", help="test one photo instead of the webcam")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--no-rules", action="store_true",
                        help="turn off the person filter and the sorting zone (to show the difference)")
    parser.add_argument("--no-food", action="store_true", help="turn off the yolo-world food helper")
    args = parser.parse_args()
    model = YOLO(args.model)
    person_model = None if args.no_rules else YOLO(config.PERSON_MODEL)
    food_model = None if args.no_food else load_food_model()

    if args.image:
        frame = cv2.imread(args.image)
        people = find_people(person_model, frame) if person_model else []
        items = find_items(model, frame, people, food_model)
        item = main_item(items)
        out = args.image.rsplit(".", 1)[0] + "_result.jpg"
        cv2.imwrite(out, draw(frame, items, item, item[0] if item else None, True, 0.0))
        print("Answer:", item[0] if item else "nothing found", "- saved", out)
        return

    camera = cv2.VideoCapture(args.camera)
    smoother = Smoother(config.SMOOTHING_FRAMES)
    show_panel, fps, last_time, shots = True, 0.0, time.time(), 0
    while True:
        ok, frame = camera.read()
        if not ok:
            print("Could not read from the webcam.")
            break
        people = find_people(person_model, frame) if person_model else []
        items = find_items(model, frame, people, food_model)
        zone = None if args.no_rules else zone_pixels(frame)
        item = main_item(items, zone)
        answer = smoother.update(item)

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - last_time, 1e-6)
        last_time = now

        shown = draw(frame, items, item, answer, show_panel, fps, zone)
        cv2.imshow("Trash Sorting Assistant", shown)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            shots += 1
            name = f"screenshot_{int(now)}.jpg"
            cv2.imwrite(name, shown)
            print("saved", name)
        if key == ord("d"):
            show_panel = not show_panel
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
