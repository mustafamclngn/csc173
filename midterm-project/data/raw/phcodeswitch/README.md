# PhCodeSwitch Cebu-Davao Dataset

Anonymized, self-contained dataset for Cebuano-English code-switched
Automatic Speech Recognition (ASR).

## What's included

Everything needed to work with the dataset lives in this repository —
**no separate audio download is required**.

- **5,138 utterances** from **123 anonymized speakers** (11.15 hours of speech)
- `data/audio_features/*.npz` — compressed **log-mel spectrogram features**
  for every utterance (the abstracted audio, see below)
- `data/transcripts.txt` — pipe-separated `filename|transcript`
- `data/metadata.json` — per-utterance records (filename, stem, text,
  speaker_id, duration, num_frames)
- `data/feature_config.json` — exact feature extraction parameters
- `data/dataset_stats.json` — anonymized summary statistics
- `scripts/load_dataset.py` — load features and transcripts
- `scripts/build_dataset.py` — (owner-only) rebuild the dataset from the
  original recordings

## Loading

```python
import sys
sys.path.insert(0, "scripts")
from load_dataset import load_dataset, load_features

items = load_dataset()              # list of records
mel = load_features("S021_0001")    # np.ndarray float32, shape (80, n_frames)
```

Or on the command line:

```bash
python scripts/load_dataset.py --info
python scripts/load_dataset.py --preview S021_0001 preview.png
```

## Audio abstraction and anonymization

The original voice recordings are **not** distributed. Instead, every
utterance is stored as a **log-mel spectrogram** (the standard acoustic
input used by modern ASR pipelines), extracted at 16 kHz with 80 mel bands
and a 10 ms frame hop (see `data/feature_config.json` for the full
parameter set and the exact de-quantization formula).

Because the repository contains features — not playable audio — there is
**no direct access** to the recordings: they cannot be listened to,
downloaded, or linked back to a speaker's voice. Features are also fully
anonymized: speaker identity exists only as opaque IDs (`S001`–`S123`).

The mapping from anonymized IDs back to original speaker names is kept
out of the repository. `data/speaker_mapping.json` and
`data/metadata_debug.json` are only produced locally (and gitignored)
when rebuilding, for the dataset owner's verification.

## Notes on data quality

The original source contained 456 empty (0-byte) recording files. These
were excluded from the dataset, and the remaining published utterance IDs
(`S{ID}_{SEQ}`) were left unchanged.

## Rebuilding from the original recordings (owners only)

The original audio is *not* in this repository. If you have the original
`audio_data/` directory, rebuild the anonymized feature dataset with:

```bash
python scripts/build_dataset.py /path/to/original/audio_data --workers 8
```

This decodes every recording (WAV, MP3, WebM/Opus, MP4/AAC), extracts
log-mel features, and regenerates `transcripts.txt`, `metadata.json`, and
`dataset_stats.json`. Pass `--with-speaker-mapping` to also write the
ID→name mapping locally.

## License

This dataset is released for non-commercial research and educational use.
