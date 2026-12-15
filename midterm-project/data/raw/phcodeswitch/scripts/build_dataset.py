"""
Build the self-contained PhCodeSwitch Cebu-Davao dataset.

Converts the original audio recordings into anonymized, abstracted
log-mel spectrogram features that live entirely inside this repository.
The raw recordings are never copied into this project, so there is no
separate audio download and no direct access to the original speech.

Usage:
  python scripts/build_dataset.py <source_dir> [--workers N]

  source_dir : directory containing the original audio files, e.g.
               ../phcodeswitch-ceb-dvo/audio_data

Outputs (all under data/):
  audio_features/<stem>.npz   compressed int16 log-mel features per utterance
  transcripts.txt             pipe-separated filename|transcript
  metadata.json               per-utterance records (anonymized)
  dataset_stats.json          anonymized summary statistics
  feature_config.json         exact feature extraction parameters
  metadata_debug.json         includes original file names (NOT committed)

The mapping from anonymized speaker IDs to original names is written only
when --with-speaker-mapping is passed; it is kept out of version control
to protect speaker privacy.
"""

import argparse
import json
import subprocess
import sys
from collections import OrderedDict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torchaudio

SR = 16000
N_MELS = 80
N_FFT = 400
WIN_LENGTH = 400
HOP_LENGTH = 160
F_MIN = 0.0
F_MAX = 8000.0
TOP_DB = 80.0
SCALE = 100.0  # int16 quantization: stored = round((db + TOP_DB) * SCALE)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FEATURE_DIR = DATA_DIR / "audio_features"

_MEL = None


def get_mel_transform():
    global _MEL
    if _MEL is None:
        _MEL = torchaudio.transforms.MelSpectrogram(
            sample_rate=SR,
            n_fft=N_FFT,
            win_length=WIN_LENGTH,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            f_min=F_MIN,
            f_max=F_MAX,
            power=2.0,
        )
    return _MEL


def decode_audio(path: Path):
    """Decode any audio container to mono float32 at 16 kHz via ffmpeg."""
    if not path.is_file() or path.stat().st_size == 0:
        return None
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-i", str(path),
        "-map", "a:0", "-vn",
        "-ac", "1", "-ar", str(SR), "-f", "f32le", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=60)
    except (subprocess.SubprocessError, OSError) as e:
        print(f"  WARN: ffmpeg failed to run for {path.name}: {e}", file=sys.stderr)
        return None
    if proc.returncode != 0:
        return None
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if audio.size == 0:
        return None
    return audio


def compute_log_mel(audio: np.ndarray) -> np.ndarray:
    wav = torch.from_numpy(np.ascontiguousarray(audio).astype(np.float32)).unsqueeze(0)
    spec = get_mel_transform()(wav).squeeze(0)
    amin = 1e-10
    db = 10.0 * torch.log10(torch.clamp(spec, min=amin))
    db = db - db.max()
    db = torch.maximum(db, torch.full_like(db, -TOP_DB))
    return db.numpy().astype(np.float32)


def quantize(db: np.ndarray) -> np.ndarray:
    stored = np.rint((db + TOP_DB) * SCALE)
    stored = np.clip(stored, 0, 32767).astype(np.int16)
    return stored


def extract_speaker_from_stem(stem: str) -> str:
    parts = stem.split("_")
    if parts[0].isdigit():
        return stem
    return parts[0]


def load_original_records(source_dir: Path) -> list[dict]:
    records: dict[str, dict] = {}
    transcript_file = source_dir / "transcripts.txt"
    if transcript_file.is_file():
        with open(transcript_file, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line or "|" not in line:
                    continue
                stem, text = line.split("|", 1)
                stem, text = stem.strip(), text.strip()
                for ext in ["", ".wav", ".mp3"]:
                    candidate = stem + ext if ext else stem
                    full = source_dir / candidate
                    if full.is_file():
                        records[full.name] = {
                            "path": str(full),
                            "filename": full.name,
                            "text": text,
                            "speaker": extract_speaker_from_stem(stem),
                        }
                        break

    metadata_file = source_dir / "metadata.json"
    if metadata_file.is_file():
        with open(metadata_file, encoding="utf-8-sig") as f:
            meta = json.load(f)
        entries = meta if isinstance(meta, list) else meta.get("recordings", [])
        for entry in entries:
            fname = entry.get("filename", "")
            text = entry.get("text", "")
            full = source_dir / fname
            if full.is_file() and fname not in records:
                records[fname] = {
                    "path": str(full),
                    "filename": fname,
                    "text": text,
                    "speaker": extract_speaker_from_stem(Path(fname).stem),
                }
    return list(records.values())


def rebuild_mapping(source_dir: Path):
    """Recreate anonymized IDs from the original sources when metadata_debug.json is absent."""
    records = load_original_records(source_dir)
    speaker_order: list[str] = []
    speaker_seen: set[str] = set()
    for r in records:
        if r["speaker"] not in speaker_seen:
            speaker_seen.add(r["speaker"])
            speaker_order.append(r["speaker"])
    speaker_order.sort(key=lambda s: (-sum(1 for r2 in records if r2["speaker"] == s), s))
    speaker_ids = {spk: f"S{i:03d}" for i, spk in enumerate(speaker_order, 1)}

    counters: dict[str, int] = {}
    entries = []
    for r in records:
        counters[r["speaker"]] = counters.get(r["speaker"], 0) + 1
        seq = counters[r["speaker"]]
        stem = f"{speaker_ids[r['speaker']]}_{seq:04d}"
        entries.append({
            "stem": stem,
            "filename": stem + ".wav",
            "text": r["text"],
            "speaker_id": speaker_ids[r["speaker"]],
            "original_filename": r["filename"],
            "original_speaker": r["speaker"],
        })
    return entries, {v: k for k, v in speaker_ids.items()}


def load_entries(source_dir: Path):
    """Load anonymized entry records, preferring the existing debug mapping."""
    debug_path = DATA_DIR / "metadata_debug.json"
    if debug_path.is_file():
        with open(debug_path, encoding="utf-8-sig") as f:
            raw = json.load(f)
        entries = [{
            "stem": e.get("stem", Path(e["filename"]).stem),
            "filename": e["filename"],
            "text": e.get("text", ""),
            "speaker_id": e.get("speaker_id", ""),
            "original_filename": e.get("original_filename", ""),
            "original_speaker": e.get("original_speaker", ""),
        } for e in raw]
        return entries, {}
    return rebuild_mapping(source_dir)


def process_one(entry: dict, source_dir: Path, idx: int, total: int):
    original = Path(entry["original_filename"])
    src = source_dir / original
    result = dict(entry)
    audio = decode_audio(src)
    if audio is None:
        result["error"] = "empty_or_undecodable"
        return result
    result["duration"] = len(audio) / SR
    db = compute_log_mel(audio)
    stored = quantize(db)
    dst = FEATURE_DIR / f"{entry['stem']}.npz"
    np.savez_compressed(dst, mel=stored, scale=SCALE, sr=SR, hop=HOP_LENGTH)
    result["num_frames"] = int(stored.shape[1])
    return result


def main():
    parser = argparse.ArgumentParser(description="Build the self-contained PhCodeSwitch dataset")
    parser.add_argument("source_dir", type=str,
                        help="Original audio directory (e.g., ../phcodeswitch-ceb-dvo/audio_data)")
    parser.add_argument("--workers", type=int, default=8, help="Parallel decode workers")
    parser.add_argument("--with-speaker-mapping", action="store_true",
                        help="Also write data/speaker_mapping.json (original names; NOT committed)")
    args = parser.parse_args()

    source = Path(args.source_dir)
    if not source.is_dir():
        sys.exit(f"Source directory not found: {source}")

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    entries, rebuilt_mapping = load_entries(source)
    print(f"Loaded {len(entries)} entries from dataset metadata")

    speaker_file_counters: Counter[str] = Counter()
    included = []
    excluded = []
    total = len(entries)

    def _run(idx_entry):
        idx, entry = idx_entry
        if (idx + 1) % 200 == 0 or idx + 1 == total:
            print(f"  [{idx + 1}/{total}] {entry['stem']}", flush=True)
        return process_one(entry, source, idx, total)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_run, (i, e)) for i, e in enumerate(entries)]
        for fut in as_completed(futures):
            result = fut.result()
            if result.get("error"):
                excluded.append(result)
                print(f"  EXCLUDED {result['stem']}: {result['error']}")
            else:
                included.append(result)
                speaker_file_counters[result["speaker_id"]] += 1

    included.sort(key=lambda e: (e["speaker_id"], e["stem"]))
    excluded.sort(key=lambda e: (e["speaker_id"], e["stem"]))

    total_duration = sum(e["duration"] for e in included)
    print(f"\nIncluded {len(included)} utterances, excluded {len(excluded)}")

    transcript_path = DATA_DIR / "transcripts.txt"
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write("\n".join(f"{e['stem']}|{e['text']}" for e in included) + "\n")
    print(f"Wrote: {transcript_path} ({len(included)} lines)")

    metadata_path = DATA_DIR / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump([{
            "filename": e["stem"] + ".wav",
            "stem": e["stem"],
            "text": e["text"],
            "speaker_id": e["speaker_id"],
            "duration": round(e["duration"], 3),
            "num_frames": e["num_frames"],
        } for e in included], f, indent=2, ensure_ascii=False)
    print(f"Wrote: {metadata_path} ({len(included)} entries)")

    config = {
        "name": "PhCodeSwitch Cebu-Davao log-mel features",
        "version": "2.0.0",
        "description": "Anonymized, abstracted acoustic features extracted from the original "
                       "recordings. The raw audio is not distributed; these features are the "
                       "audio included with this repository.",
        "extraction": {
            "toolkit": "torchaudio",
            "transform": "MelSpectrogram",
            "sample_rate": SR,
            "n_fft": N_FFT,
            "win_length": WIN_LENGTH,
            "hop_length": HOP_LENGTH,
            "n_mels": N_MELS,
            "f_min": F_MIN,
            "f_max": F_MAX,
            "power": 2.0,
            "power_to_db_ref": "per-utterance peak",
            "top_db": TOP_DB,
        },
        "storage": {
            "format": "npz",
            "files": "data/audio_features/{stem}.npz",
            "array_key": "mel",
            "dtype": "int16",
            "scale": SCALE,
            "value_range_db": [-TOP_DB, 0.0],
            "reconstruction": "db = (mel.astype(np.float32) / scale) + min_db  (min_db = value_range_db[0])",
            "frame_time_seconds": HOP_LENGTH / SR,
        },
    }
    with open(DATA_DIR / "feature_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"Wrote: {DATA_DIR / 'feature_config.json'}")

    debug_path = DATA_DIR / "metadata_debug.json"
    with open(debug_path, "w", encoding="utf-8") as f:
        json.dump([{
            "filename": e["stem"] + ".wav",
            "stem": e["stem"],
            "text": e["text"],
            "speaker_id": e["speaker_id"],
            "duration": round(e.get("duration", 0), 3),
            "original_filename": e["original_filename"],
            "original_speaker": e.get("original_speaker", ""),
        } for e in sorted(included + excluded, key=lambda e: (e["stem"], e["speaker_id"]))],
            f, indent=2, ensure_ascii=False)
    print(f"Wrote: {debug_path} (local verification only; not committed)")

    if args.with_speaker_mapping and rebuilt_mapping:
        mapping = {
            "version": "1.0.0",
            "description": "Maps anonymized speaker IDs to original names. "
                           "Stored locally only; do not commit.",
            "mapping": rebuilt_mapping,
        }
        with open(DATA_DIR / "speaker_mapping.json", "w", encoding="utf-8") as f:
            json.dump(mapping, f, indent=2, ensure_ascii=False)
        print(f"Wrote: {DATA_DIR / 'speaker_mapping.json'} (original names)")

    speaker_summary = sorted(
        ({"speaker_id": sid, "file_count": cnt} for sid, cnt in speaker_file_counters.items()),
        key=lambda s: s["speaker_id"],
    )
    stats = {
        "total_audio_files": len(included),
        "total_speakers": len(speaker_summary),
        "total_duration_hours": round(total_duration / 3600, 3),
        "total_duration_seconds": int(total_duration),
        "total_feature_bytes_mb": round(
            sum(p.stat().st_size for p in FEATURE_DIR.glob("*.npz")) / (1024 * 1024), 1),
        "excluded_empty_or_corrupt": len(excluded),
        "speakers": speaker_summary,
    }
    with open(DATA_DIR / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"Wrote: {DATA_DIR / 'dataset_stats.json'}")

    print("\nDone.")
    print(f"  Utterances included:  {len(included)}")
    print(f"  Excluded (no audio):  {len(excluded)}")
    print(f"  Speakers:             {len(speaker_summary)}")
    print(f"  Duration:             {stats['total_duration_hours']} hours")
    print(f"  Feature size:         {stats['total_feature_bytes_mb']} MB")
    print(f"  Features in:          {FEATURE_DIR}")


if __name__ == "__main__":
    main()
