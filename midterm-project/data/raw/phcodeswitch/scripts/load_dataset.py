"""
Load the self-contained PhCodeSwitch Cebu-Davao dataset.

The dataset ships as anonymized log-mel spectrogram features plus
transcripts, so nothing needs to be downloaded separately and the raw
recordings are never exposed.

Example (Python):
    import sys
    sys.path.insert(0, "scripts")
    from load_dataset import load_dataset, load_features

    items = load_dataset()                # list of records
    mel = load_features("S021_0001")      # np.ndarray float32, shape (n_mels, n_frames)

CLI:
    python scripts/load_dataset.py --info
    python scripts/load_dataset.py --preview S021_0001 preview.png
"""

import argparse
import json
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FEATURE_DIR = DATA_DIR / "audio_features"
METADATA_PATH = DATA_DIR / "metadata.json"
CONFIG_PATH = DATA_DIR / "feature_config.json"


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_metadata() -> list[dict]:
    with open(METADATA_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_dataset() -> list[dict]:
    return load_metadata()


def load_features(stem: str) -> np.ndarray:
    """Return log-mel spectrogram in dB, shape (n_mels, n_frames)."""
    path = FEATURE_DIR / f"{stem}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"No features for '{stem}' at {path}")
    with np.load(path, allow_pickle=False) as data:
        stored = data["mel"].astype(np.float32)
        scale = float(data["scale"])
        cfg = load_config()
        low_db, _ = cfg["storage"]["value_range_db"]
    return stored / scale + low_db


def feature_path(stem: str) -> Path:
    return FEATURE_DIR / f"{stem}.npz"


def render_preview(stem: str, out_path: Path, max_width: int = 2000):
    mel = load_features(stem)
    if mel.size == 0:
        raise ValueError(f"No frames for '{stem}'")
    if mel.shape[1] > max_width:
        step = int(np.ceil(mel.shape[1] / max_width))
        mel = mel[:, ::step]
    img = (mel - mel.min()) / max(mel.max() - mel.min(), 1e-6)
    img = (img * 255).astype(np.uint8)
    img = np.flipud(img)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(max(mel.shape[1] / 100, 4), 4))
        ax.imshow(img, aspect="auto", origin="upper", cmap="magma")
        ax.set_title(f"{stem}  ({mel.shape[1]} frames)")
        ax.set_xlabel("frame (hop = config.hop_length)")
        ax.set_ylabel("mel bin")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    except ImportError:
        out_path.write_bytes(img.tobytes())
        out_path.with_suffix(".pnm").write_text(
            f"P2\n{img.shape[1]} {img.shape[0]}\n255\n" +
            "\n".join(" ".join(str(int(v)) for v in row) for row in img))


def main():
    parser = argparse.ArgumentParser(description="Load/inspect the PhCodeSwitch feature dataset")
    parser.add_argument("--info", action="store_true", help="Print dataset summary")
    parser.add_argument("--preview", nargs=2, metavar=("STEM", "OUT_PNG"),
                        help="Render a preview PNG of one utterance's features")
    args = parser.parse_args()

    if args.info:
        items = load_dataset()
        speakers = {i["speaker_id"] for i in items}
        duration = sum(i.get("duration", 0) for i in items)
        print(f"Utterances: {len(items)}")
        print(f"Speakers:   {len(speakers)}")
        print(f"Duration:   {duration / 3600:.3f} h ({duration:.0f} s)")
        print(f"Example:    {items[0]}")
        print(f"\nLoad features with:  mel = load_features('{items[0]['stem']}')")
    elif args.preview:
        stem, out = args.preview
        render_preview(stem, Path(out))
        print(f"Wrote preview: {out}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
