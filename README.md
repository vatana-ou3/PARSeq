# Khmer Handwriting OCR (PARSeq-style)

A PARSeq-style text recognition model for **Khmer handwriting** (with some English). It is a year-4 Computer Vision course project.

It recognises one cropped word or short phrase per image. It works on cropped words and phrases, not on full pages.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1B3uoLB2bekUm5TNg90bh-NBTwLPV5ovF)

## Results

Character error rate (CER) on the held-out handwriting test sets. Lower is better.

| Test set | Images | CER |
|---|---|---|
| SoyVitou | 307 | **0.195** |
| LaySopanha (unseen pages) | 398 | **0.230** |

- Best validation CER: 0.214, at epoch 29 of 30.
- Training took about 80 minutes on a Colab GPU.
- Common errors: missing spaces, look-alike consonants (e.g. ត / គ), and a dropped `ៈ`.

## Model

| Part | Details |
|---|---|
| Encoder | ViT (timm) initialised from **PARSeq-tiny** weights: patch 4×8, dim 192, 12 layers. Positional embeddings resized from 8×16 to 16×32 for **64×256** input. |
| Decoder | 1-layer autoregressive transformer decoder with cross-attention to the image features |
| Tokenizer | character level, 188 tokens (184 characters + BOS/EOS/PAD/UNK) |
| Size | 6.14 M parameters |
| Decoding | batched greedy |

## Data

| Source | Type | Used for |
|---|---|---|
| [SoyVitou/khmer-handwritten-dataset-4.2k](https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k) | handwriting | train / val / test (its own split) |
| [LaySopanha/Khmer-Handwritten-Dataset](https://github.com/LaySopanha/Khmer-Handwritten-Dataset) | handwriting | train / val / test, **split by page** (seed 42) |
| [Kimang18/khmer-hanuman-small-images](https://huggingface.co/datasets/Kimang18/khmer-hanuman-small-images) | printed (Hanuman font) | train only |

Training set: 6,669 handwriting images and 3,374 printed images. Validation and test sets contain handwriting only.

### How the training data is mixed

Printed text is easy for the model, and too much of it would make the model ignore handwriting. A `WeightedRandomSampler` keeps printed images at a **fixed 30% of every batch** (`PRINTED_RATIO = 0.3`). Plain shuffling would set that share by dataset size instead.

### Label cleaning

- Unicode NFC.
- Subscript ដ → subscript ត, because they look identical.
- Curly quotes and dashes normalised.
- Zero-width characters removed.
- Labels longer than 80 characters dropped.

## How to run

1. Open `PARSeqEncoder.ipynb` in Google Colab and select a GPU runtime.
2. **Runtime → Run all.**
   - Part 1 trains on printed text.
   - Part 2 trains on handwriting: about 80 minutes for 30 epochs.
3. Allow Google Drive access when asked. The best checkpoint is saved to `MyDrive/khmer_ocr/best_hw_model.pt`, so it survives a runtime reset.

**Testing without retraining:** run every cell except the Part 2 training cell, then run the **Test** cell. It loads the checkpoint from Drive.

LaySopanha stores its images and labels in Git LFS. The notebook installs `git-lfs` and runs `git lfs pull` for you.

## Repository contents

| Path | What it is |
|---|---|
| `PARSeqEncoder.ipynb` | the full notebook: data, model, training, evaluation |
| `progress.md` | detailed log of every technical decision, bug fix and result |
| `dataset/build_dataset.py` | script that merges the three datasets into one zip with the notebook's splits and label cleaning |
| `dataset/dataset_readme.md` | README template that goes inside that zip |

The datasets and the trained weights (`*.pt`) are not stored in this repo. The datasets are public and are downloaded by the notebook. The weights are saved to Google Drive.

## References

- Bautista & Atienza, *Scene Text Recognition with Permuted Autoregressive Sequence Models* (PARSeq), ECCV 2022. [arXiv:2207.06966](https://arxiv.org/abs/2207.06966)
