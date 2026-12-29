# CPC353 Assignment 2 | Speaker change detection

Open [CPC353-Assignment-2.ipynb](CPC353-Assignment-2.ipynb) to read the report, inspect the code and view the saved outputs. The project detects when a different person starts speaking in IEMOCAP dialogues. It compares pitch (F0), MFCCs and frozen WavLM features using a TensorFlow LSTM with attention.

## Reading the notebook

- Section 1 turns the RTTM annotations into reference changes and 10 ms binary labels.
- Section 2 extracts F0, MFCC and WavLM features and shows samples from training and testing.
- Section 3 describes the classifier, trains five controlled runs and defines the event scoring.
- Section 4 reports the test results, analyses timestamped errors, runs follow-up checks and discusses the findings.

Session 4 selects the model, score threshold and minimum gap between events. Session 5 is the test set. Each prediction can match one reference change within 0.50 s.

| Run | Window | Lookahead | Validation F1 | Test F1 |
|---|---:|---:|---:|---:|
| F0 | 0.2 s | 0 ms | 0.371 | 0.346 |
| MFCC | 0.2 s | 0 ms | 0.349 | 0.320 |
| **WavLM (selected)** | 0.2 s | 0 ms | **0.491** | **0.484** |
| MFCC | 0.4 s | 0 ms | 0.389 | 0.345 |
| MFCC | 0.2 s | 50 ms | 0.388 | 0.363 |

Predicting a change every 1.00 s without using the audio scores 0.332 on validation and 0.344 on test.

## Running the notebook

The saved outputs came from Python 3.14 and TensorFlow 2.22.1 on an NVIDIA GPU under WSL Ubuntu. Open the repository folder as the working directory.

1. Place the dialogue WAV files in `IEMOCAP/Session1/dialog/wav/` through `IEMOCAP/Session5/dialog/wav/` and the matching RTTM files in `reference/`.
2. Run the notebook from top to bottom. The first WavLM run may download [Microsoft WavLM Base](https://huggingface.co/microsoft/wavlm-base).

To reuse saved features and models, start at Section 3 and skip the training cell in Section 3.1. The other cells load the five models from `prepared_data/models/`. The follow-up cell in Section 4.4 trains one extra MFCC model and saves it under a new name.

## Local files

| Location | Contents |
|---|---|
| `prepared_data/mono/` | Single-channel 16 kHz audio |
| `prepared_data/features/` | F0, MFCC and WavLM arrays |
| `prepared_data/train.json`, `valid.json`, `test.json` | Labels, reference events and feature paths for each split |
| `prepared_data/models/` | Keras models and feature scalers |

Git ignores the recordings, annotations, prepared data and local virtual environment.
