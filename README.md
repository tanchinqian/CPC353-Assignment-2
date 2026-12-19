# CPC353 Assignment 2: Speaker Change Detection

## Setup

Open this folder in VS Code or Jupyter and select a Python 3 kernel. The notebook expects these paths relative to the assignment folder:

- `IEMOCAP/Session1/` through `IEMOCAP/Session5/`, each with dialogue WAVs under `dialog/wav/`.
- `reference/` with one matching RTTM annotation file per recording.

Install the packages needed for data preparation, F0, and MFCC in a notebook cell using the selected kernel:

```python
%pip install numpy librosa soundfile praat-parselmouth
```

## Run data preparation and feature extraction

1. Open `CPC353-Assignment-2.ipynb`. Start with the imports and configuration cell below the install cell.
2. Run **1. Data Preparation** in order. It saves mono 16 kHz WAVs, creates speaker-change labels on a 10 ms grid, and splits Sessions 1–3 for training, Session 4 for validation, and Session 5 for testing.
3. Run the code cell under **2.1 Fundamental frequency and MFCCs**. It extracts F0 and 13 MFCC coefficients per label row. Stop after this cell for an F0/MFCC-only run. Sections 2.2 and 2.3 require WavLM.

## Outputs

- `prepared_data/mono/` contains the converted dialogue audio.
- `prepared_data/features/*_acoustic.npz` contains the `f0` and `mfcc` arrays.
- `prepared_data/train.json`, `valid.json`, and `test.json` contain the labels and paths to the prepared audio and features.

Keep the IEMOCAP recordings, virtual environment, and generated outputs local when committing project files.
