# Khmer OCR Dataset (handwriting + printed)

Word / short-phrase crops with Khmer (and some English) text, merged from three public datasets.
It contains exactly the data, splits and label cleaning used in Part 2 of `PARSeqEncoder.ipynb`.

## Contents

```
khmer_ocr_dataset/
├── train.csv, validation.csv, test.csv   columns: file_name, text, source, raw_text
├── images/train/  images/validation/  images/test/
├── charset.txt     every character in the labels ({{VOCAB}} characters, one string)
└── README.md
```

- `file_name`: image path relative to this folder.
- `text`: **cleaned label, train on this one**.
- `source`: `soyvitou`, `laysopanha` or `printed`.
- `raw_text`: the original label, before cleaning.

CSV files are UTF-8 (with BOM, so Excel shows Khmer correctly). With pandas: `pd.read_csv('train.csv')`.

## Sizes

{{COUNTS}}

## Sources

| source | dataset | content |
|---|---|---|
| `soyvitou` | [SoyVitou/khmer-handwritten-dataset-4.2k](https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k) | handwritten words / short phrases; its own train/val/test split is kept |
| `laysopanha` | [LaySopanha/Khmer-Handwritten-Dataset](https://github.com/LaySopanha/Khmer-Handwritten-Dataset) | handwritten words / phrases from high-school homework and exams |
| `printed` | [Kimang18/khmer-hanuman-small-images](https://huggingface.co/datasets/Kimang18/khmer-hanuman-small-images) | printed text (Hanuman font), **train only** |

## How it was built

- **LaySopanha split by page.** It has no official split. The page id is the file name up to the last `_`. Pages are shuffled with seed 42 and assigned to test until it holds about 10% of the crops, then to validation for the next 10%. Pages larger than 10% of the data stay in train. The same page never appears in two splits, so the test set has unseen handwriting.
- **Label cleaning** (`text` column):
  - Unicode NFC.
  - Subscript ដ (`្ដ`) → subscript ត (`្ត`): they look identical, and the sources use both for the same words.
  - Curly quotes / guillemets → `"` `'`; en/em dashes → `-`; `…` → `...`.
  - Zero-width characters removed; repeated whitespace collapsed.
- Labels that are empty or longer than 80 characters after cleaning are dropped.
- Images are the original files, not re-encoded or resized. Some are RGBA or grayscale, so call `.convert('RGB')` when loading.

## Training tips (what the notebook does)

- Validate and test on **handwriting only**: the validation and test splits contain no printed images.
- Printed text is easy and helps the vocabulary. Don't just shuffle it in; keep it at a fixed share of each batch (the notebook uses 30% with a `WeightedRandomSampler`).
- Report test CER separately per `source`.
