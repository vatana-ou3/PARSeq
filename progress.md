# Khmer Handwriting OCR — Progress

Notebook: `PARSeqEncoder.ipynb` (Colab, https://colab.research.google.com/drive/1B3uoLB2bekUm5TNg90bh-NBTwLPV5ovF)
Goal: make the PARSeq-style OCR model work well on **Khmer handwriting** (it was trained on printed text only).

---

## 1. Starting point (Part 1, printed text)

- **Data:** `Kimang18/khmer-hanuman-small-images` — printed text rendered in the Hanuman font. No handwriting.
- **Model (`OCRModel`):**
  - Encoder: timm `VisionTransformer` with PARSeq-tiny weights (`parseq_tiny-e7a21b54.pt`), patch 4×8, embed dim 192, 12 layers, 3 heads, input 32×128.
  - Decoder: 1-layer autoregressive `TextDecoder` (RMSNorm, self-attention + cross-attention to the image features).
  - `CharTokenizer`: character-level, Khmer + English charsets, BOS/EOS/PAD/UNK.
- **Training:** encoder frozen, only the decoder trained.
- **Result:** test CER **0.322** on printed text (saved outputs, before the bug fixes below).

### Bugs found and fixed in Part 1
| Cell | Bug | Fix |
|---|---|---|
| 49 `valid_loss` | divided by `batch_idx` (one less than the number of batches) | divide by `len(valid_loader)` |
| 50 training loop | `val_loss = np.inf` was reset inside the epoch loop, so `best_model.pt` was overwritten every epoch | set once before `for epoch` |
| 1 installs | `timm` was used (cell 30) but never installed | `!pip install evaluate jiwer timm` |

Known quirk, left as is: `TextDecoder.forward` returns the global `_` in the no-targets branch. Works in Jupyter/Colab only.

---

## 2. Decision: CTC

- CTC is a different decoding head (alignment-free, per-frame predictions). It is **not** part of PARSeq, which uses an autoregressive / permutation-language-model decoder.
- The CTC experiments in the original notebook did worse than the attention decoder, so they were **removed** to keep the notebook focused.
- Possible later: a hybrid CTC + attention loss as an auxiliary signal for the encoder, especially for long lines.

---

## 3. Dataset analysis

| Dataset | Size | Label length (chars) | Notes |
|---|---|---|---|
| [SoyVitou/khmer-handwritten-dataset-4.2k](https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k) | 3,549 / 346 / 307 (train/val/test) | median 9, max 50 | words / short phrases |
| [LaySopanha/Khmer-Handwritten-Dataset](https://github.com/LaySopanha/Khmer-Handwritten-Dataset) | 3,915, no split | median 16, max 67 | homework/exam crops, 101 file-name prefix groups; `labels.csv` is in Git LFS |
| [Thareah/khmer-handwriting](https://huggingface.co/datasets/Thareah/khmer-handwriting) | — | median 46, max 165 | **full lines**, not used yet (needs a line-level model) |

Label problems found:
- **Subscript DA (`្ដ`, U+17D2 U+178A) vs subscript TA (`្ត`, U+17D2 U+178F)** look identical in handwriting, and the datasets use both for the same words (TA/DA counts: Thareah 1250/59, LaySopanha 502/130, SoyVitou 194/113).
- Characters missing from the Part 1 tokenizer: `ឲ` (U+17B2), `ឩ`, `៘`.
- Curly quotes, `«»`, en/em dashes, `…`, zero-width characters (U+200B/C/D, U+FEFF).
- Part 1 assumed labels of at most 17 characters; handwriting labels go up to 67.

---

## 4. Part 2 pipeline (word / phrase-level handwriting)

### 4.1 Data loading (cells 57–58)
- **SoyVitou:** loaded with explicit `data_files={'train': 'trainset.parquet', 'validation': 'valset.parquet', 'test': 'testset.parquet'}`. Without it, HF merges every parquet file into one `train` split and the **test set leaks into training**.
- **LaySopanha:** `git clone` into `/content/lay_ds`, then **`git lfs pull`** — `labels.csv` is stored in Git LFS; if the repo is cloned before git-lfs is installed, `labels.csv` is only a 3-line pointer file (`version https://git-lfs...`) and loading fails with `KeyError: ['text']`. Built as an HF `Dataset` from image paths.
  - **Group split by page:** file names are `<page>_<crop>.jpg` (`img10_<uuid>.jpg`, `2025_10_14 10_28 PM Office Lens (10)_0000.jpg`, `IMG_...`), so the group = everything before the **last** `_` → 259 pages. (The first version split on the first `_`, which lumped all 1,347 Office Lens crops into one "2025" group.) Pages are shuffled with seed 42 and assigned until ~10% test and ~10% validation; pages larger than 10% of the data stay in train. This keeps the same page/handwriting out of more than one split.
  - Result: LaySopanha train 3,120 / validation 397 / test 398 (52 of 259 pages held out).
- All sources are cast to the same `Features({'image': Image(), 'text': string})` so they can be concatenated.
- `hw_train` = SoyVitou train + LaySopanha train; `hw_valid` = both validation splits; `hw_tests` = `{'SoyVitou', 'LaySopanha'}`, each scored separately.
- Sizes before label filtering: handwriting train **6,669**, printed **3,374**, validation **743**, test SoyVitou **307** / LaySopanha **398**.

### 4.2 Label cleaning + tokenizer (cells 60–61)
- `clean_text`: Unicode **NFC** → translate table (remove zero-width chars, curly quotes/guillemets → `"`/`'`, dashes → `-`, `…` → `...`) → **subscript DA → subscript TA** → collapse whitespace.
- Constants are built with `chr()` (Colab's cell editor turned `​` escapes into invisible characters).
- `MAX_LEN = 80`; labels that are empty or longer after cleaning are dropped (`keep_label`).
- Tokenizer rebuilt as `en_charset + kh_charset + extra_chars`, where `extra_chars` = every character in the cleaned train/printed/valid/test labels that's missing from the charsets. Local check: vocabulary 188, **0 unknown tokens**.

### 4.3 Image size + augmentation (cells 63–64)
- **64×256 input** (Part 1: 32×128) so stacked vowels, subscripts and diacritics keep enough pixels.
- Training augmentation (torchvision `transforms.v2`), all with white fill:
  - `RandomAffine` (p=0.8): rotation ±3°, translate (3%, 8%), scale 0.85–1.05, shear x ±15° / y ±3° — slant and baseline wobble.
  - `ElasticTransform` (p=0.3, alpha 25, sigma 5) — pen wobble.
  - `RandomPerspective` (p=0.3, 0.15).
  - `StrokeWidth` (p=0.3): PIL `MinFilter(3)` (thicker dark strokes) or `MaxFilter(3)` (thinner) — different pens.
  - `ColorJitter` (p=0.5), `GaussianBlur` (p=0.3), `RandomGrayscale` (p=0.2).
  - ImageNet mean/std normalization.
- Validation/test: resize + normalize only.
- `HWDataset(KmDataset)`: `.convert('RGB')` (some images are grayscale/RGBA) and applies `clean_text` before encoding.

### 4.4 Model (cell 66)
- Same `OCRModel`, `img_size=(64, 256)`, `block_size = MAX_LEN + 2` (BOS/EOS).
- PARSeq-tiny encoder weights loaded; **position embeddings resampled from the 8×16 patch grid to 16×32** with `timm.layers.resample_abs_pos_embed(..., num_prefix_tokens=0)`. All encoder keys match.
- **Encoder not frozen** — handwriting differs too much from PARSeq's pretraining data to keep it fixed.

### 4.5 Mixing printed + handwritten data: `PRINTED_RATIO` + `WeightedRandomSampler` (cells 58, 61, 67)
Problem with the first version: printed data was simply concatenated into `hw_train` and shuffled. The printed share of each batch then depended on the dataset sizes; if the printed set is larger, most batches are print and training optimises for the easy domain.

Current approach:
- `printed` is kept as a **separate** dataset (filtered with `keep_label`, and its characters are included in the tokenizer).
- `PRINTED_RATIO = 0.3` (cell 58): the share of training draws that are printed. `0` = handwriting only.
- Cell 67 builds `ConcatDataset([hw_train_ds, printed_ds])` and a **`WeightedRandomSampler`**:
  - weight per handwriting sample = `(1 - r) / n_hw`, per printed sample = `r / n_printed` → printed is `r` of the draws **whatever the dataset sizes are**.
  - `num_samples = n_hw / (1 - r)` → one "epoch" sees each handwriting image about once.
  - `replacement=True` (required for weighted sampling). The loader uses `sampler=` instead of `shuffle=True`.
- Both datasets get the handwriting augmentation (makes print look somewhat hand-drawn).
- With these sizes: ~9.5k draws per epoch, ~2.9k of them printed (each printed image seen ~0.85× per epoch).
- Checked locally: simulated printed share 0.303 / 0.302 / 0.498 for (6.6k hw, 20k printed, 0.3), (6.6k, 2k, 0.3), (6.6k, 20k, 0.5); handwriting seen ≈1.00× per epoch.
- Caveat: the **train loss includes the easier printed batches**, so judge progress by validation CER (handwriting only).
- Planned ablation: train with `PRINTED_RATIO = 0.3` and `0`, compare test CER per dataset.

### 4.6 Optimisation (cell 67)
- `batch_size = 32`, `epochs = 30`, `num_workers = 2`, `drop_last=True`.
- **AdamW** with two param groups: encoder lr **3e-4**, decoder lr **1e-3** (pretrained encoder moves more slowly than the new decoder); betas (0.9, 0.95), weight decay 0.05.
- **OneCycleLR**: `max_lr=[3e-4, 1e-3]`, 10% warm-up, cosine annealing, `final_div_factor=20`.
- Mixed precision via `ctx` + `GradScaler` (enabled for float16), **gradient clipping at 1.0**.

### 4.7 Evaluation (cells 68, 70, 72)
- `greedy_decode`: **batched** greedy decoding (argmax), stops when every sequence has produced EOS; finished sequences are padded. Checked locally: batched output == one-image-at-a-time output.
- CER via HF `evaluate.load('cer')`.
- Best checkpoint selected by **validation CER** (not loss) → `best_hw_model.pt`.
- Test: CER reported separately for SoyVitou and LaySopanha, with 10 sample predictions each.

### 4.8 Run log (2026-12-07)
- First real run on Colab GPU (bfloat16 autocast, so no GradScaler needed).
- Vocabulary after rebuild: **188** (added `ឩ`, `ឲ`, `៘`); no labels dropped by `MAX_LEN` (handwriting train 6,669, printed 3,374, valid 743).
- Encoder: `<All keys matched successfully>` after pos-embed resampling; **6.14M** trainable parameters.
- Loader: 30% printed, **297 steps/epoch** (batch 32) → 8,910 steps over 30 epochs.
- Fixes found while running:
  - LaySopanha `labels.csv` was an LFS pointer → added `git lfs pull` (cell 57).
  - Page grouping changed from first `_` to last `_` (see 4.1).
  - The augmentation preview cell used `plt`, which was only imported in a Part 1 display cell → added `import matplotlib.pyplot as plt` so Part 2 works when Part 1's display cells are skipped.
- Colab tooling note: running several cells at once through the Colab MCP left cells stuck (they returned old saved outputs without executing). Workaround: one temporary cell that reads the notebook via `google.colab._message.blocking_request('get_ipynb')` and runs the needed cells in order with `get_ipython().run_cell(...)`.

### 4.9 Verification
- Local CPU smoke test of every Part 2 cell (real SoyVitou images, real LaySopanha labels, stubbed `evaluate`): clean_text, tokenizer coverage, transforms output shape (3, 64, 256), model loading, a few training steps, batched decode — all passed.
- Not tested locally: the Colab-only cells (git clone, HF downloads).
- Whole notebook checked for top-to-bottom order: every name is defined before use.

---

## 5. Merged dataset for the team: `khmer_ocr_dataset.zip`

Saved next to this file (161 MB). It contains exactly the Part 2 data, splits and label cleaning, so teammates can train without the notebook's loading code.

- Layout: `train.csv` / `validation.csv` / `test.csv` (columns `file_name, text, source, raw_text`), `images/<split>/<source>_<n>.<ext>`, `charset.txt` (184 characters; plus 4 special tokens = the notebook's vocabulary of 188), `README.md`.
- `text` = cleaned label (NFC, subscript DA→TA, quotes/dashes→ASCII, zero-width removed); `raw_text` = original.
- Original image files, not re-encoded (some RGBA/grayscale → `.convert('RGB')`). CSVs are UTF-8 with BOM.

| split | laysopanha | printed | soyvitou | total |
|---|---|---|---|---|
| train | 3,120 | 3,374 | 3,549 | 10,043 |
| validation | 397 | 0 | 346 | 743 |
| test | 398 | 0 | 307 | 705 |

Counts match the Colab run exactly. Thareah (line-level) is not included.

## 6. Results

| Run | Data | SoyVitou test CER | LaySopanha test CER |
|---|---|---|---|
| Part 1 (printed only, old code) | printed | — | — (printed test CER 0.322) |
| Part 2, `PRINTED_RATIO = 0.3` (2026-12-07) | hw + 30% printed | **0.195** (307) | **0.230** (398) |
| Part 2, `PRINTED_RATIO = 0` | hw only | _pending_ | _pending_ |

---

Part 2 run details (`PRINTED_RATIO = 0.3`, 30 epochs, ~2.7 min/epoch on Colab GPU):
- Val CER: 0.86 (ep 1) → 0.43 (ep 7) → 0.34 (ep 10) → 0.24 (ep 20) → best **0.214 at epoch 29**. Epoch 2 spiked to 1.58 (peak learning rate of OneCycle) and recovered by epoch 4.
- Train loss 3.93 → 0.16. Val CER flattens after ~epoch 24, so more epochs alone will not help much.
- Typical errors: merged/missing spaces (`ទឹកដី ខ្មែរ` → `ទឹកដីខ្មែរ`), similar consonants (`ត`/`គ`, `ភ`/`គ`), dropped final `ៈ`, and single isolated characters (`អ៊` → `55`, `អំ`). English words are read correctly.

### Notebook fixes after the run
- The runtime was reset after training, which deleted `/content/best_hw_model.pt` and all variables (`NameError: model is not defined` in the Test cell). The training cell now saves the checkpoint to Google Drive (`MyDrive/khmer_ocr/best_hw_model.pt`), and the Test cell loads it from there with `map_location=device`. You can test without retraining by running every cell except the training cell.
- Cell 58 had been changed to read `labels.csv` from `raw.githubusercontent.com`. That URL only serves the Git LFS pointer, so it failed with `KeyError: ['text']` and overwrote the local file. Reverted to the local file.
- LaySopanha's **images are also in Git LFS**, not just `labels.csv`. Cell 57 now runs `apt-get install git-lfs`, `git lfs install`, clone, `git checkout -- .` (restores overwritten files), then `git lfs pull`. Verified on a fresh runtime.

## 7. Next steps
1. Run Part 2 on a T4 GPU, fill in the results table, run the `PRINTED_RATIO = 0` ablation.
2. Look at the error types (subscripts, vowels, word length) in the sample predictions.
3. If needed: two-stage training (printed first, then mostly handwriting), tune the ratio (e.g. 0.1–0.5).
4. Line-level handwriting with Thareah (longer labels, wider images, maybe a hybrid CTC + attention loss).
