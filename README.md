# HassaTransJO
A neural machine translation project focused on Jordanian Arabic dialect, fine-tuned on Levantine data to translate between Arabic dialects and English.
# Hassa — Jordanian Dialect Translator
<img width="1920" height="1020" alt="UITRANS" src="https://github.com/user-attachments/assets/f126d481-f0f3-4b3b-9edd-cd8c54673aac" />



**Hassa** is a neural machine translation project focused on translating Jordanian Arabic dialect to English and English back to Arabic dialect. Lebanese, Palestinian, and Syrian examples are included to expose the models to a wider range of Levantine language patterns.

> This repository describes a fine-tuning project. It does not claim that the models were trained from random initialization or that held-out test performance has been measured.

## Project overview

The project fine-tunes two Marian encoder–decoder Transformer models:

| Direction | Starting checkpoint | Fine-tuned model folder |
|---|---|---|
| Arabic dialect → English | `Helsinki-NLP/opus-mt-ar-en` | `models/dialect_to_english/` |
| English → Arabic dialect | `Helsinki-NLP/opus-mt-en-ar` | `models/english_to_dialect/` |

Each direction has its own checkpoint and training run. The application loads the locally saved fine-tuned weights for translation.

## Dataset

The translation corpus contains paired source and target sentences, with country labels for four Levantine varieties. The reported training and development counts are:

| Split | Jordan (JO) | Lebanon (LB) | Palestine (PS) | Syria (SY) | Total |
|---|---:|---:|---:|---:|---:|
| Train | 5,491 | 8,895 | 14,923 | 6,066 | 35,375 |
| Development | 1,113 | 1,118 | 1,110 | 1,119 | 4,460 |

The `train` split updates model weights. The `dev` split is used to monitor training. Keep `test` separate and use it once for final evaluation after selecting the model.

The project data was prepared as paired text (for example, `source` and `target` fields; some source records may also use a `messages` conversation format). Use the format expected by the dataset loader in `train.py`. Do not publish the original dataset, private conversation data, or model checkpoints unless you have permission to redistribute them.

## Training results

The supplied training log reports three epochs and 6,633 steps for each direction. Development evaluation loss decreased over all three epochs:

| Direction | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|
| Arabic → English | 1.2618 | 1.2049 | 1.1938 |
| English → Arabic | 2.0729 | 1.9495 | 1.9246 |

Both runs finished successfully and saved model folders. The log reports CPU runtimes of approximately **11 h 57 min** for Arabic → English and **4 h 1 min** for English → Arabic. These values are specific to the recorded run and machine. Evaluation loss is not a translation-quality score; no BLEU, chrF, or held-out test result is reported here.

## Run the application

Use a Python environment with the project's dependencies installed and both fine-tuned model folders present:

```bash
python -m venv .venv
```

Activate the environment, then install the repository dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start the desktop application from the project root:

```bash
python app.py
```

The application supports text translation in both directions. Model files are loaded from the local `models/` folders; the first run may require an internet connection if the base tokenizer/configuration has not been cached. For an offline demo, download/cache required model assets in advance and keep the fine-tuned folders available locally.

## Fine-tune the models

After placing the dataset in the layout expected by `train.py`, start training with:

```bash
python train.py
```

Training downloads the OPUS-MT starting checkpoints if they are not cached, fine-tunes each direction using the training and development splits, and writes checkpoints under `models/`. Training on CPU can take many hours. A CUDA-enabled NVIDIA GPU can accelerate training when the installed PyTorch build and drivers support it; an AMD integrated graphics adapter is not automatically a CUDA device.

Do not stop a run before it saves a usable checkpoint. To resume after an interruption, use the checkpoint-resume behavior configured in `train.py` and confirm the run log identifies the intended checkpoint.

## Speech input (experimental)

The project includes an optional microphone transcription component based on Whisper. Speech recognition is separate from the text translation models: it converts spoken audio into text, after which the translation model can process that text. Microphone permissions and the audio dependencies listed in `requirements.txt` are required. Audio transcription quality may vary for dialect speech; it should be reviewed independently from translation quality.

## Evaluation plan

The development loss in this README comes from the recorded training run. A final evaluation should use the untouched test set and report appropriate translation metrics such as BLEU and chrF, alongside a human review of Jordanian dialect examples. Do not use test data to tune model weights or choose training settings.

## Responsible use and limitations

- The main target is Jordanian dialect, while the training data also contains Lebanese, Palestinian, and Syrian examples.
- Dialect spelling varies between speakers; a single reference translation may not capture every valid phrasing.
- A falling development loss does not by itself establish that translations are fluent, accurate, or safe.
- The supplied run log does not include held-out test metrics or a human evaluation.
- Verify licenses and redistribution terms for the corpus, pretrained checkpoints, and any saved model weights before publishing them.

## Suggested repository layout

```text
.
├── app.py
├── audio_asr.py
├── model.py
├── train.py
├── requirements.txt
├── datasets/
│   └── translation_data/
│       ├── train/
│       ├── dev/
│       └── test/
└── models/
    ├── dialect_to_english/
    └── english_to_dialect/
```

The exact dataset filenames and accepted formats are determined by the data-loading code in `train.py`. Keep large datasets, temporary training outputs, virtual environments, and private audio outside version control; commit only files that are appropriate to share.

## Acknowledgements
This project builds on the OPUS-MT Marian checkpoints published by Helsinki-NLP and uses the Transformers ecosystem for model training and inference.


This project builds on the OPUS-MT Marian checkpoints published by Helsinki-NLP and uses the Transformers ecosystem for model training and inference.
