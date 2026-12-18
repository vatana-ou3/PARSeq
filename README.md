# Khmer Handwriting OCR (PARSeq-style)

A PARSeq-style text recognition model for **Khmer handwriting** (with some English). It is a year-4 Computer Vision course project.

It recognises one cropped image of text: a word, a phrase, or (after fine-tuning) a full handwritten line. It does not read whole pages.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1B3uoLB2bekUm5TNg90bh-NBTwLPV5ovF)

## Results

Character error rate (CER) on held-out test sets. Lower is better. *Cluster CER* counts a whole Khmer cluster (a base consonant with its subscripts and vowel signs, e.g. `ស្ត្រី`) as one unit. It is stricter, and recent Khmer OCR papers use it.

### Words and phrases (public datasets)

| Run | SoyVitou test (307) | LaySopanha test (398) |
|---|---|---|
| Run 1: baseline, 30 epochs | 0.195 | 0.230 |
| **Run 2**: + PARSeq normalisation, aspect-ratio padding, 60 epochs, EMA, label smoothing | **0.155** (cluster 0.184, exact 41.0%) | **0.130** (cluster 0.180, exact 48.5%) |

Run 2 trained in 53 minutes on a laptop RTX 3050 (4 GB). For comparison, a CRNN-CTC model pretrained on 4M synthetic lines reaches 14.4% cluster CER on the same SoyVitou test set. Ours is 18.4%.

### Full handwritten lines (course dataset)

Run 2 was fine-tuned on the CV course's line-level dataset, with the input widened to 64×512. This dataset is **not included** in this repo: it is for course use only.

| Gold test (217 lines) | CER | Cluster CER | Exact match |
|---|---|---|---|
| Greedy decoding | 0.243 | 0.309 | 14.7% |
| **Beam search (width 10, length-normalised)** | **0.195** | **0.255** | 14.7% |

The model and the beam settings were chosen on the validation split only. The run-2 model without fine-tuning scores 0.525 CER on the validation lines.

### Line model on all test sets

The line model also reads words better than run 2. Likely reasons: less squeezing at 64×512, more training, and more writers.

| Line model (64×512, beam 10) | CER | Cluster CER | Exact match |
|---|---|---|---|
| Gold lines (217, unseen writers) | 0.195 | 0.255 | 14.7% |
| SoyVitou words (307) | 0.101 | 0.129 | 46.9% |
| LaySopanha words (398) | 0.079 | 0.113 | 52.8% |

With greedy decoding, the line model scores 0.119 on SoyVitou and 0.091 on LaySopanha.

### Final model: + 20k synthetic lines

The final model is trained the same way, with **20,000 synthetic Khmer lines** (`make_synth.py`) in 25% of each batch. These are Wikipedia text and number lines rendered in 227 Khmer fonts. Every score below is on **real handwriting**.

| Beam 10 | Line model | **Final model (+ synthetic)** |
|---|---|---|
| Gold val lines (194, unseen writers): CER | 0.168 | **0.153** |
| Gold val lines: cluster CER | 0.213 | **0.194** |
| SoyVitou test: CER / cluster CER | 0.101 / 0.129 | **0.095 / 0.122** |
| LaySopanha test: CER / cluster CER | 0.079 / 0.113 | **0.071 / 0.104** |

**Final model on the gold test** (217 lines, 6 writers unseen in training and val), scored once after choosing on val:

| Beam 10 | CER | Cluster CER | WER | Exact match |
|---|---|---|---|---|
| Line model | 0.195 | 0.255 | – | 14.7% |
| **Final model** | **0.168** | **0.224** | **0.413** | **18.4%** |

WER for the final model on the other sets: gold val 0.359, SoyVitou 0.283, LaySopanha 0.230.

**About WER:** Khmer writes no spaces between words (spaces only mark phrases), so references and predictions are first split into words with the [khmer-nltk](https://github.com/VietHoang1512/khmer-nltk) segmenter. The segmenter can split a misspelled word into several pieces, so WER is only comparable to results that use the same segmenter.

### Tried and not kept: text-only decoder pretraining

We pretrained the decoder on 30M characters of Khmer Wikipedia with a blank image input, then fine-tuned as above. (The script, `train_lm.py`, was removed after this experiment; it is in the git history, commit `217a6e8`.)
- Language modelling improved: next-character accuracy went from 29% to 47%.
- But the decoder stopped using the image: gold val CER with images went from 0.525 to 0.888.
- Fine-tuning closed most of that gap but stalled 0.02–0.03 behind the final model (val CER 0.293 vs 0.264 at epoch 20), so the run was stopped.
- Mixing real image batches into the text pretraining would likely be needed.

On SoyVitou the final model's cluster CER is 12.2%, below the 14.4% of the CRNN-CTC model above.

## Model

| Part | Details |
|---|---|
| Encoder | ViT (timm) initialised from **PARSeq-tiny** weights: patch 4×8, dim 192, 12 layers. Positional embeddings resampled for the input size: **64×256** for words/phrases (16×32 patches), **64×512** for full lines (16×64). |
| Decoder | 1-layer autoregressive transformer decoder with cross-attention to the image features |
| Tokenizer | character level, 188 tokens (184 characters + BOS/EOS/PAD/UNK) |
| Size | 6.14 M parameters (6.24 M at 64×512) |
| Decoding | batched beam search (width 10, length normalisation 1.0) for testing; greedy for validation during training. In `train_local.py` only; the notebook still decodes greedily. |

### Training recipe (run 2)
- Inputs are normalised to [-1, 1], as in PARSeq's pretraining.
- Images keep their aspect ratio: they are scaled to 64 px high and padded with white on the right.
- Handwriting-style augmentation: affine, elastic, perspective, stroke width, colour, blur.
- AdamW with separate learning rates (encoder 3e-4, decoder 1e-3), OneCycle, 60 epochs.
- No weight decay on norms, biases and embeddings; label smoothing 0.1.
- An **EMA** of the weights (decay 0.999) is validated and saved.

## Data

| Source | Type | Used for |
|---|---|---|
| [SoyVitou/khmer-handwritten-dataset-4.2k](https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k) | handwriting | train / val / test (its own split) |
| [LaySopanha/Khmer-Handwritten-Dataset](https://github.com/LaySopanha/Khmer-Handwritten-Dataset) | handwriting | train / val / test, **split by page** (seed 42) |
| [Kimang18/khmer-hanuman-small-images](https://huggingface.co/datasets/Kimang18/khmer-hanuman-small-images) | printed (Hanuman font) | train only |
| CV course line dataset (`khmer_hw_ocr_v1.0_gold`, not public) | handwritten lines | line fine-tuning, split by writer |
| Synthetic lines from `make_synth.py` ([Khmer Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) text, CC BY-SA 4.0) | rendered lines | train only (final model) |

Training set: 6,669 handwriting images and 3,374 printed images. Validation and test sets contain handwriting only.

### How the training data is mixed

Printed text is easy for the model, and too much of it would make the model ignore handwriting. A `WeightedRandomSampler` keeps printed images at a **fixed 30% of every batch** (`PRINTED_RATIO = 0.3`). Plain shuffling would set that share by dataset size instead.

For line fine-tuning, gold lines fill 50% of every batch, and the word/phrase data fills the rest. In the final model, synthetic lines take 25% of each batch and the word/phrase data the remaining 25%.

### Synthetic lines (`make_synth.py`)
- **Text:** Khmer Wikipedia cut into line-sized pieces between whole clusters, plus 30% number lines (ranges in brackets, list numbering, dates, percentages; Arabic and Khmer digits).
- **Shaping:** with **HarfBuzz** and drawing with **FreeType**, because Pillow on Windows cannot shape Khmer.
- **Font checks:**
  - real Khmer OpenType support (COENG becomes a subscript);
  - real Khmer digits and blank spaces;
  - an audit by the trained model;
  - a visual review of every font.
- **Leakage guard:** no line shares a 20-character piece of text with the course dataset's val/test labels.

### Label cleaning

- Unicode NFC.
- Subscript ដ → subscript ត, because they look identical.
- Curly quotes and dashes normalised.
- Zero-width characters removed.
- Labels longer than 80 characters dropped.

## How to run

### Setup
```bash
pip install -r requirements.txt    # PyTorch with CUDA: install it first from pytorch.org
```
All commands below are run from the repo root. The datasets go in `dataset/` and the trained models in `model/PARSeq/runs/` (both are git-ignored; see [Repository layout](#repository-layout)).

### Colab (notebook)
1. Open `model/PARSeq/PARSeq.ipynb` in Google Colab and select a GPU runtime.
2. **Runtime → Run all.**
   - Part 1 trains on printed text.
   - Part 2 trains on handwriting with the run-2 recipe: about 2 h 40 min for 60 epochs on a T4.
3. Allow Google Drive access when asked. The best checkpoint is saved to `MyDrive/khmer_ocr/best_hw_model.pt`, so it survives a runtime reset.

**Testing without retraining:** run every cell except the Part 2 training cell, then run the **Test** cell. It loads the checkpoint from Drive.

The saved cell outputs in the notebook are from run 1. Run-2 results come from `src/train_local.py`, which uses the same code.

LaySopanha stores its images and labels in Git LFS. The notebook installs `git-lfs` and runs `git lfs pull` for you.

### Local GPU (`src/train_local.py`)
Part 2 as a plain script, for a local GPU. It is a script rather than a notebook because Windows DataLoader workers cannot import classes defined in a notebook. It reads the merged dataset made by `dataset/build_dataset.py` (unzipped to `dataset/khmer_ocr_dataset/`).

```bash
python src/train_local.py --data dataset/khmer_ocr_dataset --out model/PARSeq/runs/run2               # train (run 2)
python src/train_local.py --data dataset/khmer_ocr_dataset --out model/PARSeq/runs/run2 --test-only   # test (beam 10 by default; --beam 1 = greedy)
python src/train_local.py --data dataset/khmer_ocr_dataset --gold dataset/khmer_hw_ocr_v1.0_gold \
    --init model/PARSeq/runs/run2/best_hw_model.pt --img-width 512 --epochs 80 --lr-scale 0.3 \
    --out model/PARSeq/runs/gold512                                                                  # fine-tune on lines
```

Synthetic data and the final model (`km_wiki.parquet` is the Khmer split `20231101.km` of [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia); download it first, it is not kept in the project):
```bash
python src/make_synth.py --wiki km_wiki.parquet --charset src/charset.txt --gold dataset/khmer_hw_ocr_v1.0_gold \
    --audit-model model/PARSeq/runs/gold512_e80/best_hw_model.pt --out dataset/synth20k --n 20000
python src/train_local.py --data dataset/khmer_ocr_dataset --gold dataset/khmer_hw_ocr_v1.0_gold --synth dataset/synth20k \
    --init model/PARSeq/runs/run2/best_hw_model.pt --img-width 512 --epochs 80 --lr-scale 0.3 \
    --out model/PARSeq/runs/gold512_synth --workers 2
```

- **Metrics:** CER, cluster CER, WER and exact match. WER uses `khmer-nltk` (in `requirements.txt`), also during training, since it is computed at every validation. `--test-only` also saves the predictions next to the scores (`--results` sets the file name).
- **Pause and resume:** press Ctrl+C once, or create `<out>/STOP` for a run in the background. The current step finishes, the full state is saved to `last.pt`, and rerunning the same command continues from that exact step. Checkpoints are written atomically.
- **Gold mode:** with `--gold`, training stops before the test set. You pick the model on val, then score test once with `--test-only`.
- **Memory:** each DataLoader worker is a separate process holding the datasets. If the PC runs low on RAM, use `--workers 2`; the training speed stays about the same.

### Reading your own handwriting (`src/predict.py`)
Each image should contain **one** cropped line, phrase or word, roughly horizontal. Whole pages are not supported.
```bash
python src/predict.py my_line.jpg                    # prints the recognised text
python src/predict.py my_folder/ --out results.csv   # every image in a folder, saved to CSV
```
By default it uses `model/PARSeq/runs/gold512_synth/best_hw_model.pt` with beam search (width 10). Weights are not in this repo; train them first, or point `--model` at a checkpoint.

### Web demo (`src/app.py`, Gradio)
```bash
python src/app.py            # opens http://127.0.0.1:7860
python src/app.py --share    # also creates a temporary public link (72 h)
```
- **Upload or camera:** a photo, a pasted image, or the webcam, plus example images from `src/demo_examples/`.
- **Draw:** write a line of Khmer with the mouse or a pen.
- Shows the recognised text, the image as the model sees it (64×512), and the decoding time.
- A slider switches between greedy decoding and beam width 10.
- About 0.1 s per image on a laptop RTX 3050.
- This repo includes only the synthetic example images. Put your own line images in `src/demo_examples/` to show more.

## Repository layout

```
├── README.md
├── requirements.txt
├── .gitignore
├── report.md                     full project report: data, architecture, training, results, future work
├── progress.md                   detailed log of every technical decision, bug fix and result
├── dataset/
│   ├── build_dataset.py          merges the three public datasets into one zip with the notebook's splits and label cleaning
│   ├── dataset_readme.md         README template that goes inside that zip
│   ├── khmer_ocr_dataset/        (not in git) SoyVitou + LaySopanha + printed, from build_dataset.py
│   ├── khmer_hw_ocr_v1.0_gold/   (not in git) the course's line dataset: train/ val/ test/
│   └── synth20k/                 (not in git) 20k synthetic lines from make_synth.py
├── model/
│   └── PARSeq/
│       ├── PARSeq.ipynb          the full notebook: data, model, training, evaluation
│       └── runs/                 (not in git) one folder per training run: weights, train.log, test results
└── src/
    ├── train_local.py            Part 2 as a script for local GPUs: training, resume, line fine-tuning, synthetic data, beam search
    ├── predict.py                reads text from your own handwriting images with a trained model
    ├── app.py                    Gradio web demo: upload, webcam or draw, with the model's view of the image
    ├── make_synth.py             renders synthetic Khmer line images with exact labels
    ├── charset.txt               the 184 characters of the model's vocabulary
    └── demo_examples/            example images for the demo (synthetic lines only)
```

The datasets, the synthetic images and the trained weights (`*.pt`) are not stored in this repo. The public datasets are downloaded by the notebook (or `dataset/build_dataset.py`). The course's line dataset is for course use only and is never uploaded.

## References

- Bautista & Atienza, *Scene Text Recognition with Permuted Autoregressive Sequence Models* (PARSeq), ECCV 2022. [arXiv:2207.06966](https://arxiv.org/abs/2207.06966)
