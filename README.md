# Hieroglyph spacing

Transformer-based model that predicts word boundaries in tokenized hieroglyphic text: for each token it outputs 0 (not end of word) or 1 (end of word). Data is space-separated tokens with `_` marking word boundaries in the gold data.

## Environment

The code uses **Keras 2** with **TensorFlow 2.15** (legacy SavedModel format). Create and use the conda env from `environment.yml`:

```bash
cd /path/to/encoder_only_hiero_space_detection
conda env create -f environment.yml
conda activate hier_keras2
```

If the env already exists and you want to update it:

```bash
conda env update -f environment.yml --prune
```

The env includes: Python 3.11, TensorFlow 2.15, numpy &lt;2, streamlit, pandas, matplotlib, scikit-learn.

## Config (gitignored)

Model path and name are read from **config.json**, which is **gitignored**. Use the example file as a template:

1. Copy `config.example.json` to `config.json`.
2. Set paths and, if needed, model/training parameters (see below).

**Paths (required):**
- **MODEL_ROOT** – directory where the trained model and its artifacts live (e.g. `.../Transformer_encoder_only`).
- **MODEL_NAME** – name of the model (no path, no extension); the loader expects the saved model at `{MODEL_ROOT}/{MODEL_NAME}` and the Data pickle at `{MODEL_ROOT}/{MODEL_NAME}_data/{MODEL_NAME}_data.plk`.

**Model and training parameters (optional):**  
These must match the model you train or load. If omitted, `config_loader` uses its own defaults.

| Key | Example / default | Description |
|-----|-------------------|-------------|
| embed_dim | 64 | Embedding size per token |
| num_heads | 16 | Number of attention heads |
| ff_dim | 128 | Hidden size in transformer feed-forward layer |
| maxlen | 128 | Max sequence length (tokens per line) |
| step | 64 | Sliding-window step (training) |
| batch_size | 128 | Training batch size |
| epochs | 0 | Epochs per repeat |
| repeat | 0 | Number of fit repeats (total epochs = epochs × repeat) |
| optimizer | "adam" | Keras optimizer |
| loss_function | "binary_crossentropy" | Keras loss |

**config.json structure** (same as `config.example.json`):

```json
{
  "MODEL_ROOT": "/path/to/your/Transformer_encoder_only",
  "MODEL_NAME": "t2b_emb64_ff128_h16",
  "embed_dim": 64,
  "num_heads": 16,
  "ff_dim": 128,
  "maxlen": 128,
  "step": 64,
  "batch_size": 128,
  "epochs": 0,
  "repeat": 0,
  "optimizer": "adam",
  "loss_function": "binary_crossentropy"
}
```

All scripts that need the model (`main.py`, `test_model.py`, `print_all_mistakes.py`, `plot_training_graphs.py`) load paths via **config_loader.py**, which reads `config.json` from the project root. If `config.json` is missing you get an error asking you to copy `config.example.json` to `config.json`.

## Data

Data source: [Ramses Trl](https://gitlab2.cnam.fr/rosmorse/ramses-trl) (CNAM GitLab).

- **data/** – Corpus files:
  - `src-sep-train.txt`, `src-sep-val.txt`, `src-sep-test.txt`: tokenized lines with `_` as word boundary.
  - `src-test.txt`: test input without word boundaries (used by `test_model.py`).

## Train the model

From the project root with `hier_keras2` activated:

```bash
python main.py
```

In `main.py` you can set:

- **`new`** – `1` to train a new model, `0` to load an existing one.
- **`new_class_d`** – `1` to rebuild tokenization/labels from data, `0` to reuse saved Data object.
- **config.json** – Set `MODEL_ROOT`, `MODEL_NAME`, and optionally model/training parameters (see [Config](#config-gitignored)).
- **`training_file_name`**, **`validation_file_name`**, **`test_file_name`** – Data paths (in `main.py`).

The script saves the model and a Data object under `root`; adjust paths there to match your setup.

## Run evaluation / inference

After training (or with an existing model at `root`):

```bash
python test_model.py
```

This loads the trained model, runs it on `data/src-test.txt`, prints metrics (accuracy, precision, recall, F1, edit distance, confusion matrix), shows source / gold / prediction for the first 15 lines, and writes predictions to **outputs/pred-sep-test.txt**.

Ensure `config.json` has the correct `MODEL_ROOT` and `MODEL_NAME`; optionally adjust `test_file_name` and `target_sep_file` in `test_model.py` if you use different data paths.

## Scripts overview

### Training and model

- **main.py** – Trains or loads the transformer, prepares data (tokenization, binary labels), fits the model, runs a short test. Saves/loads model and Data under `root`.
- **model_file.py** – Encoder-only transformer (embedding, multi-head attention, feed-forward, time-distributed sigmoid). No paths or I/O.

### Evaluation and analysis

- **test_model.py** – Load model, run on test file, compute metrics, write **outputs/pred-sep-test.txt**.
- **print_all_mistakes.py** – Run predictions and print every mistake (sentence/token index, gold vs predicted, lines).
- **letter_counts.py** – Character/word-level mistake analysis → **outputs/letter_results.csv**, **outputs/words_results.csv**, **outputs/words_results_1.csv**.
- **char_counts.py** – Character-level mistake counts → **outputs/output_chars.csv**.
- **dumb_dataset.py** – Word-level mistake analysis → **outputs/output.csv**, **outputs/output_1.csv**, **outputs/mygraf.pdf**.
- **plot_training_graphs.py** – Plot training history (accuracy, loss, precision/recall, F1) → **outputs/training_curves.pdf**.

## Outputs

CSV and PDF outputs go to **outputs/**; the directory is created if missing.

## Paths

Scripts use **config.json** for the model directory and name (see [Config](#config-gitignored)). Data file names can be changed at the top of `main.py` and `test_model.py` if needed.
