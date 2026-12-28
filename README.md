# CPC353 Assignment 2 | Speaker change detection

Open [CPC353-Assignment-2.ipynb](CPC353-Assignment-2.ipynb) to read the report, inspect the code and view the saved outputs. The project compares pitch (F0), MFCCs and frozen WavLM features on IEMOCAP dialogues using a TensorFlow LSTM with attention.

## Reading the results

- Sections 1 and 2 explain how the audio, RTTM annotations and speech features line up on a 10 ms grid.
- Section 3 describes the Lab 6 adaptation and trains the four baseline models. Expand the training logs to inspect individual epochs.
- Section 4 compares the models, explains timing errors and evaluates the selected two-second MFCC model (E10). Section 5 gives the conclusion.
- Appendices A to E contain supporting experiments and checks across recordings and seeds. Appendix F compares all 14 configurations and lists the two additional E10 runs.

E10 achieved 45.02% event F1 on Session 4 and 38.99% on Session 5 at a cutoff of 0.28. Each prediction can match one reference within 250 ms. The confusion matrices score individual frames before matching, so their counts differ from the event results.

## Running the notebook

Use a Python 3.12 kernel in Jupyter or VS Code. Open the repository folder as the working directory. The notebook includes installation cells for the audio libraries, NumPy, Matplotlib, PyTorch, Transformers and TensorFlow 2.20.0. Restart the kernel if prompted.

1. Place the original dialogue WAV files in `IEMOCAP/Session1/dialog/wav/` through `IEMOCAP/Session5/dialog/wav/`. Place the matching RTTM files in `reference/`. For example, `Ses01F_impro01.wav` pairs with `reference/Ses01F_impro01.rttm`.
2. Run Sections 1 and 2 in order. The first WavLM run may download [Microsoft WavLM Base](https://huggingface.co/microsoft/wavlm-base). Rerunning Section 1 recreates the split files, so run Section 2 again to restore their feature paths.
3. Run Sections 3 and 4, then the appendix in order to reproduce the full log. Each training cell replaces the saved files for that configuration. Training and scoring full recordings can take several hours on a CPU.

If the prepared data are already available, start at Section 3. The notebook needs the three JSON files and both feature files per recording. Appendix A also reads the prepared mono recordings. Section 3.6 explains how to reuse baseline checkpoints.

## Local files

| Location | Contents |
|---|---|
| `prepared_data/mono/` | Single-channel 16 kHz audio |
| `prepared_data/features/` | Acoustic features and WavLM embeddings with their time indices |
| `prepared_data/train.json` | Sessions 1 to 3 for training and normalisation |
| `prepared_data/valid.json` | Session 4 for model and threshold selection |
| `prepared_data/test.json` | Session 5 for evaluation |
| `prepared_data/models/` | Keras checkpoints, CSV logs and JSON training histories |

Git ignores the recordings, annotations, prepared data and local virtual environment. The submission is the notebook with its saved outputs.
