# Movie Review Sentiment Analyzer

A movie review sentiment classifier built with a Bi-directional LSTM (Bi-LSTM) in PyTorch. It is trained on IMDB and SST-2 reviews and served through a Gradio web interface. The app runs two model variants side by side, a **max-pooling** model and an **attention** model, so you can compare their predictions and see which words the attention model focused on.

![App screenshot](docs/screenshot.png)
<!-- Optional: save your screenshot as docs/screenshot.png and keep this line, or delete it. -->

---

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running the App](#running-the-app)
- [Using the Web Interface](#using-the-web-interface)
- [Training the Models](#training-the-models)
- [Evaluation](#evaluation)
- [Configuration](#configuration)
- [Example Inputs](#example-inputs)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## Features

- **Binary sentiment classification**: Labels a movie review as *Positive* or *Negative*, with a confidence score.
- **Two models side by side**: A max-pooling Bi-LSTM and an attention-based Bi-LSTM, shown together for comparison.
- **Agreement check**: Reports whether both models give the same label or disagree.
- **Attention visualization**: Highlights the words the attention model weighted most heavily. Darker yellow means more attention.
- **Uncertainty handling**: Scores between 0.35 and 0.65 are described as uncertain or mixed (see [How It Works](#how-it-works)).
- **Clickable examples**: Preset reviews to try the models quickly, including mixed and sarcastic cases.
- **Graceful errors**: A missing checkpoint shows a message in the output instead of crashing the app.

---

## Project Structure

```
centiment update file/
├── app.py                           # Gradio web app (entry point)
├── Phase_1_Preprocessing/
│   ├── data_preprocessing.py        # Text cleaning, tokenization, dataset preparation
│   ├── vocab_mix.pkl                # Saved vocabulary built from the training data
│   └── __pycache__/
├── Phase_2_Model_Training/
│   ├── model.py                     # Bi-LSTM model definitions (max-pooling and attention)
│   ├── train.py                     # Training loop, saves checkpoints
│   ├── checkpoints/                 # Saved model weights (.pt / .pth)
│   └── __pycache__/
├── Phase_3_Inference_Evaluation/
│   ├── inference.py                 # predict_sentiment(): loads models and runs predictions
│   ├── evaluate.py                  # Accuracy and metric evaluation on the test set
│   └── __pycache__/
├── plots/                           # Training curves and evaluation charts
└── venv/                            # Local virtual environment (not for version control)
```

### What each part does

| Path | Purpose |
|------|---------|
| `app.py` | Builds the Gradio interface, calls `predict_sentiment` for both models, formats the output, and renders the attention highlights. |
| `Phase_1_Preprocessing/` | Cleans raw review text and converts it into token IDs using the saved vocabulary. |
| `Phase_2_Model_Training/` | Defines the models, trains them, and saves the checkpoints. |
| `Phase_3_Inference_Evaluation/` | Loads trained checkpoints and returns predictions. Also includes evaluation scripts. |
| `plots/` | Output from training and evaluation, such as loss and accuracy curves. |

---

## How It Works

### Pipeline

```
Raw review text
      │
      ▼
Preprocessing (Phase 1)   → clean text, tokenize, map tokens to IDs using vocab_mix.pkl
      │
      ▼
Bi-LSTM encoder           → reads the sequence forward and backward
      │
      ├── Max-pooling head → takes the maximum over time steps → classifier → probability
      └── Attention head   → learns a weight per token → weighted sum → classifier → probability
      │
      ▼
predict_sentiment()       → returns (label, positive_probability, tokens, attention_weights)
      │
      ▼
app.py                    → displays results, agreement, confidence, and highlights
```

### Model details

- **Architecture**: Bi-directional LSTM. `TODO: number of layers, hidden size, embedding dimension`
- **Pooling variant**: Takes the maximum value across time steps for each feature, so the model picks out the strongest signal anywhere in the review.
- **Attention variant**: Computes a score for each token, normalizes the scores, and builds a weighted summary of the sequence. These per-token weights drive the highlight display.
- **Output**: A single probability that the review is positive. The negative score is `1 − probability`.

### Interpreting the output

| Positive probability | Shown as |
|----------------------|----------|
| ≥ 0.65 | Positive |
| 0.35 – 0.65 | Uncertain / Mixed |
| ≤ 0.35 | Negative |

The **Prediction** box shows the label and the raw probability, for example `Positive (positive probability: 0.87)`.

The **Agreement** line at the top of the results says:
- `Both models agree: Positive` (or Negative), when both labels match
- `The models disagree: maxpool = ..., attention = ...`, when they differ

### Attention highlighting

The attention model's token weights are normalized by the largest weight. Tokens below about 8% of the maximum are shown in plain text. Higher-weight tokens get a yellow background whose opacity matches their weight. Hovering over a highlighted word shows its exact weight.

> **Note:** The highlight shows where the attention model focused. It is not a complete explanation of why the model made its prediction.

---

## Requirements

- **Python**: 3.9 or newer (`TODO: confirm the version you tested with`)
- **Operating system**: Windows, macOS, or Linux
- **Hardware**: CPU is enough for inference. A GPU speeds up training.

### Python packages

| Package | Used for |
|---------|----------|
| `gradio` | Web interface |
| `torch` | Model definition, training, and inference |
| `numpy` | Numerical operations |
| `TODO` | Add any other packages imported by `data_preprocessing.py`, `train.py`, or `evaluate.py` |

---

## Installation

### 1. Clone or download the project

```bash
cd "C:\sure trust\centiment update file"    # Windows
# or
cd path/to/centiment-update-file            # macOS / Linux
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

- **Windows (PowerShell):** `venv\Scripts\Activate.ps1`
- **Windows (Command Prompt):** `venv\Scripts\activate.bat`
- **macOS / Linux:** `source venv/bin/activate`

If PowerShell blocks the activation script, run this once in the same window:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
```

### 3. Install dependencies

Use `python -m pip` so packages install into the active environment:

```bash
python -m pip install gradio
python -m pip install torch
python -m pip install numpy
```

For a CPU-only PyTorch build (smaller download, no NVIDIA GPU needed):

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

If you have a `requirements.txt`, use:

```bash
python -m pip install -r requirements.txt
```

### 4. Check the model checkpoints

`predict_sentiment` loads trained weights from `Phase_2_Model_Training/checkpoints/` and the vocabulary from `Phase_1_Preprocessing/vocab_mix.pkl`. Both must exist before predictions will work. If a checkpoint is missing, the app shows a `FileNotFoundError` message in the Prediction box.

---

## Running the App

From the project root (the folder that contains `app.py`):

```bash
python app.py
```

When the app starts, the terminal shows:

```
* Running on local URL:  http://127.0.0.1:7860
```

Open that address in your browser.

### Optional settings

To use a different port, edit the last line of `app.py`:

```python
demo.launch(server_port=7861)
```

To create a temporary public link for sharing (requires internet access):

```python
demo.launch(share=True)
```

> Only use `share=True` for testing. Anyone with the link can use your app while it's running.

---

## Using the Web Interface

1. **Type a review** into the *Movie review* box, or click one of the example reviews below the buttons.
2. **Click Analyze.** Results appear after a short delay.
3. **Read the results:**
   - **Agreement line**: Whether the two models match.
   - **Max-pooling model**: Prediction and confidence bars.
   - **Attention model**: Prediction and confidence bars.
   - **Highlighted words**: Tokens the attention model focused on.
4. **Click Clear** to reset the input and all outputs.

If you submit an empty review, the app asks you to write one first.

---

## Training the Models

Training is handled in Phase 1 and Phase 2.

### Step 1: Preprocess the data

```bash
python Phase_1_Preprocessing/data_preprocessing.py
```

This cleans the text, builds the vocabulary, and saves it to `vocab_mix.pkl`. `TODO: state whether this step needs to run before training or whether the existing vocab_mix.pkl is enough.`

### Step 2: Train

```bash
python Phase_2_Model_Training/train.py
```

Training saves model checkpoints to `Phase_2_Model_Training/checkpoints/`. `TODO: list the command-line options, if any, and the default settings`

| Setting | Value |
|---------|-------|
| Datasets | IMDB movie reviews + Stanford Sentiment Treebank (SST-2) |
| Epochs | `TODO` |
| Batch size | `TODO` |
| Learning rate | `TODO` |
| Optimizer | `TODO` |
| Max sequence length | `TODO` |

### Datasets

- **IMDB**: Long-form movie reviews labeled positive or negative.
- **SST-2**: Short movie-review phrases from the Stanford Sentiment Treebank, labeled positive or negative.

Training on both datasets gives the model exposure to long reviews and short, informal phrases.

`TODO: add dataset sizes after the train/validation/test split, and where the data is stored or how to download it.`

---

## Evaluation

Run the evaluation script from the project root:

```bash
python Phase_3_Inference_Evaluation/evaluate.py
```

Training and evaluation charts are saved to `plots/`.

| Model | Accuracy | F1 score | Notes |
|-------|----------|----------|-------|
| Max-pooling Bi-LSTM | `TODO` | `TODO` | |
| Attention Bi-LSTM | `TODO` | `TODO` | |

---

## Configuration

| Setting | Location | Default |
|---------|----------|---------|
| Server port | `app.py`, `demo.launch(...)` | `7860` |
| Public share link | `app.py`, `demo.launch(share=...)` | `False` |
| Example reviews | `app.py`, `EXAMPLES` list | 7 examples |
| Highlight threshold | `app.py`, `highlight_html()`, `a < 0.08` | 8% of max weight |
| Text-color cutoff | `app.py`, `highlight_html()`, `a > 0.4` | 40% of max weight |
| Model checkpoints | `Phase_2_Model_Training/checkpoints/` | `TODO: file names` |
| Vocabulary | `Phase_1_Preprocessing/vocab_mix.pkl` | |

---

## Example Inputs

These examples are built into the app. Click any of them to load it into the review box.

| Review | What it tests |
|--------|---------------|
| `I didn't hate it, but I wouldn't watch it again.` | Negation and mild, mixed sentiment |
| `not good` | Short negative phrase |
| `boring` | Single negative word |
| `The plot was predictable, but the acting was brilliant.` | Mixed review with a contrast word |
| `I expected this to be bad, but it was surprisingly wonderful.` | Expectation reversal |
| `This movie was absolutely fantastic, I loved every minute!` | Clear positive |
| `Terrible film. Boring plot and awful acting.` | Clear negative |

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'gradio'` | Activate the venv, then run `python -m pip install gradio`. |
| `ModuleNotFoundError: No module named 'torch'` | Run `python -m pip install torch`. Use the CPU index URL if you have no NVIDIA GPU. |
| `ModuleNotFoundError: No module named 'Phase_3_Inference_Evaluation'` | Run `python app.py` from the project root, not from a subfolder. |
| `FileNotFoundError` in the Prediction box | A checkpoint or `vocab_mix.pkl` is missing. Train the models or check the paths in `inference.py`. |
| Port 7860 already in use | Change the port in `demo.launch(server_port=...)`, or stop the other process. |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process` in the same PowerShell window. |
| Pip installs into the wrong Python | Use `python -m pip ...` instead of `pip ...`. |

---

## Limitations

- **Binary labels only.** The model does not detect neutral reviews, though the "Uncertain / Mixed" band partly covers this.
- **Sarcasm and irony.** Sarcastic reviews are often misclassified. Examples like "Oh great, another two hours I'll never get back" may be read incorrectly.
- **Training domain.** The model is trained on movie reviews and short phrases. It may perform poorly on product reviews, tweets, or other domains.
- **Vocabulary limits.** Words not in `vocab_mix.pkl` are treated as unknown, which can affect predictions on slang, misspellings, or new terms.
- **Attention is not explanation.** The highlighted words show where the attention model focused, not the full reasoning behind the prediction.
- **Review length.** Very long inputs may be truncated to the maximum sequence length. `TODO: confirm the limit.`

---

## Future Improvements

- Add a neutral class or a three-way classifier.
- Fine-tune a pretrained transformer model (for example, DistilBERT) and compare it with the Bi-LSTM.
- Add batch prediction from a CSV file.
- Save user feedback on predictions to improve the model over time.
- Containerize the app with Docker for easier deployment.
- Add unit tests for preprocessing and inference.

---

## License

`TODO: add your license, for example MIT. Note that the IMDB and SST-2 datasets have their own license terms.`

---

## Acknowledgments

- [Gradio](https://gradio.app/) for the web interface
- [PyTorch](https://pytorch.org/) for the deep learning framework
- The authors of the IMDB and Stanford Sentiment Treebank datasets