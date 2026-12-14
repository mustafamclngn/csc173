# checks the model on my own photos in own_test/<bin>/
import cv2
from ultralytics import YOLO

import config
from bins import BINS
from demo import find_items, main_item


def main():
    model = YOLO(str(config.BEST_MODEL))
    columns = BINS + ["nothing"]
    confusion = {b: {c: 0 for c in columns} for b in BINS}
    wrong = []

    for true_bin in BINS:
        folder = config.OWN_TEST_DIR / true_bin
        for photo in sorted(folder.glob("*")) if folder.exists() else []:
            if photo.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            # same choice as the demo: biggest confident box
            item = main_item(find_items(model, cv2.imread(str(photo))))
            predicted = item[0] if item else "nothing"
            confusion[true_bin][predicted] += 1
            if predicted != true_bin:
                wrong.append((photo.name, true_bin, predicted))

    total = sum(sum(row.values()) for row in confusion.values())
    if total == 0:
        raise SystemExit("No photos found. Put them in own_test/recyclable, own_test/biodegradable, own_test/residual.")
    correct = sum(confusion[b][b] for b in BINS)

    # results table
    lines = ["| True bin \\ Predicted | " + " | ".join(columns) + " | Correct |",
             "|---" * (len(columns) + 2) + "|"]
    for b in BINS:
        n = sum(confusion[b].values())
        lines.append(f"| {b} | " + " | ".join(str(confusion[b][c]) for c in columns) +
                     f" | {confusion[b][b]}/{n} |")
    report = "\n".join(lines) + f"\n\nOverall accuracy on own photos: {correct}/{total} = {correct / total:.1%}\n"
    report += "\nWrong photos:\n" + "\n".join(f"- {n}: is {t}, model said {p}" for n, t, p in wrong)

    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "own_photos.md").write_text(report)
    print(report)
    print("\nSaved results/own_photos.md")


if __name__ == "__main__":
    main()
