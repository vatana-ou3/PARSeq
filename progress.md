# Khmer Handwriting OCR — Progress

Notebook: `PARSeqEncoder.ipynb`, now `model/PARSeq/PARSeq.ipynb` (Colab, https://colab.research.google.com/drive/1B3uoLB2bekUm5TNg90bh-NBTwLPV5ovF)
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
| Run 2: + norm 0.5, ResizePad, 60 ep, EMA, LS 0.1, no-decay groups (see 6b), 2026-12-08 | hw + 30% printed | **0.155** (cluster 0.184, exact 41.0%) | **0.130** (cluster 0.180, exact 48.5%) |

---

Part 2 run details (`PRINTED_RATIO = 0.3`, 30 epochs, ~2.7 min/epoch on Colab GPU):
- Val CER: 0.86 (ep 1) → 0.43 (ep 7) → 0.34 (ep 10) → 0.24 (ep 20) → best **0.214 at epoch 29**. Epoch 2 spiked to 1.58 (peak learning rate of OneCycle) and recovered by epoch 4.
- Train loss 3.93 → 0.16. Val CER flattens after ~epoch 24, so more epochs alone will not help much.
- Typical errors: merged/missing spaces (`ទឹកដី ខ្មែរ` → `ទឹកដីខ្មែរ`), similar consonants (`ត`/`គ`, `ភ`/`គ`), dropped final `ៈ`, and single isolated characters (`អ៊` → `55`, `អំ`). English words are read correctly.

### Notebook fixes after the run
- The runtime was reset after training, which deleted `/content/best_hw_model.pt` and all variables (`NameError: model is not defined` in the Test cell). The training cell now saves the checkpoint to Google Drive (`MyDrive/khmer_ocr/best_hw_model.pt`), and the Test cell loads it from there with `map_location=device`. You can test without retraining by running every cell except the training cell.
- Cell 58 had been changed to read `labels.csv` from `raw.githubusercontent.com`. That URL only serves the Git LFS pointer, so it failed with `KeyError: ['text']` and overwrote the local file. Reverted to the local file.
- LaySopanha's **images are also in Git LFS**, not just `labels.csv`. Cell 57 now runs `apt-get install git-lfs`, `git lfs install`, clone, `git checkout -- .` (restores overwritten files), then `git lfs pull`. Verified on a fresh runtime.

## 6b. Architecture review and run 2 ("cheap fixes"), 2026-12-08

### Comparison with published Khmer handwriting results
The 0.195 / 0.230 figures are fractions, so they equal **19.5% / 23.0% CER**.

| System | Test set | CER |
|---|---|---|
| Ours (run 1) | SoyVitou, 307 | 19.5% (code-point) |
| CRNN-CTC, [vattanac/khmer-ocr-crnn-ctc](https://huggingface.co/vattanac/khmer-ocr-crnn-ctc) | **same** SoyVitou 307 | 14.4% (cluster-aware, stricter) |
| TrOCR (Soy et al. 2024) | SoyVitou | 17% |
| KTRWS / UKTR ([arXiv 2608.30213](https://arxiv.org/html/2608.30213)) | SoyVitou (different 211-image split), KHT | ~6–9% |

- The stronger systems all pretrain on millions of synthetic lines: CRNN used 4M lines in 822 fonts, and KTRWS used ~2.8M. So the gap comes mostly from data, not from the architecture.
- Rating of the current architecture: **6/10**. The setup is solid: pretrained ViT encoder, separate learning rates, fixed printed share, augmentation, page-level split. Its weak points:
  - It is not real PARSeq: there is no permutation LM and no refinement pass.
  - Normalisation did not match PARSeq's pretraining.
  - Images were stretched to 4:1.
  - There is no synthetic data.
  - Decoding is greedy only.

### Image aspect ratios (measured locally)
| Set | Median w/h | Share wider than 4:1 |
|---|---|---|
| SoyVitou train | 2.44 | 13% |
| SoyVitou test | 3.65 | 42% |
| LaySopanha | 3.95 | 49% |
| printed | 2.31 | 0% |

A fixed 64×256 resize therefore stretched most images sideways, up to 4× for square crops.

### Changes in run 2
| # | Change | Where |
|---|---|---|
| 1 | `Normalize(0.5, 0.5)`: the encoder now sees inputs in [-1, 1], as in PARSeq pretraining (was ImageNet mean/std). | cell 63; preview cell un-normalises with 0.5 |
| 2 | `epochs = 60` (was 30); still OneCycle. | cell 67 |
| 5 | `ResizePad`: scales to 64 px high keeping the aspect ratio, then pads the right side with white to 256. Only images wider than 4:1 are squeezed. Used for train and val/test. | cell 63 |
| 7a | **EMA** of the weights (`AveragedModel` + `get_ema_multi_avg_fn(0.999)`, ~1000-step window), updated after every step. Validation and the saved checkpoint use the EMA weights; the keys match `model`, so the Test cell is unchanged. | cells 67, 70 |
| 7b | Label smoothing 0.1 (`ModelConfig.label_smoothing`, default 0, so Part 1 is unchanged). | cells 31, 66 |
| 7c | No weight decay on norms, biases, `pos_embed` and `tok_embed`. AdamW now has 4 param groups (encoder/decoder × decay/no-decay); OneCycle `max_lr` is read from the groups. | cell 67 |

### New metrics (Test cell)
- **CER**: code-point, as before.
- **Cluster CER**: each Khmer cluster counts as one unit, e.g. `ស្ត្រី`, or `ម្ពុ` in `កម្ពុជា`. A cluster is a base character plus COENG + subscript consonant, plus vowel and diacritic signs (U+17B6–U+17D3, U+17DD). This is comparable to the cluster-aware CER in recent Khmer papers.
- **Exact match**: the share of images whose whole label is correct.
- WER was **not** added. Khmer does not put spaces between words; the spaces in these labels separate phrases. A space-split WER would therefore measure phrase accuracy and would not be comparable to English WER. Exact match covers the same idea more clearly for word-level crops.

### Verification
- Local CPU smoke test (`test_v2.py`, real SoyVitou images), all checks passed:
  - `ResizePad` output size and padding.
  - Inputs in [-1, 1].
  - Every parameter in exactly one optimizer group; no-decay groups have weight decay 0.
  - Cluster split: `កម្ពុជា` → `ក | ម្ពុ | ជា`.
  - Metric values on a hand-checked example.
  - A few training steps, with the EMA weights moving.
  - The Test cell loading the EMA checkpoint.
- Expected training time: ~2 h 40 min on a T4.

### Local GPU training (`train_local.py`)
- Colab ran out of GPU quota, so run 2 trains on the laptop GPU: RTX 3050 Laptop, 4 GB, bf16 autocast.
- `train_local.py` is Part 2 as a plain script, with the run-2 settings. It reads `khmer_ocr_dataset/` (CSV + PNG).
  - A script and not a notebook because Windows DataLoader worker processes cannot import classes defined in a notebook.
  - Resumes from `<out>/last.pt`.
  - Saves the EMA weights to `<out>/best_hw_model.pt`, with the same keys as the notebook model.
- Python environment: a venv at `C:\Users\USer\.venvs\khmer-ocr` with torch 2.14.1+cu126 and timm 1.0.31.
- 20-step smoke test: the whole pipeline runs; peak GPU memory is 1.55 GB at batch 32.
- **Bug found:** one SoyVitou training label is literally `NA` (`soyvitou_00575.png`).
  - pandas reads it as a missing value.
  - In pandas 3, `astype(str)` keeps it as NaN, so the tokenizer crashed in epoch 1.
  - Fix: `read_csv(..., keep_default_na=False, dtype=str)`.
  - The Colab notebook loads from Hugging Face datasets, so it is not affected.

### Run 2 results (local RTX 3050, 2026-12-08)
- Time: ~52 s/epoch, so 60 epochs took ~53 min. That is faster than the Colab T4 (~2.7 min/epoch in run 1).
- Val CER (EMA weights): 3.15 (ep 1) → 0.95 (ep 3) → 1.06 (ep 7) → 0.39 (ep 13) → 0.20 (ep 19) → 0.14 (ep 30) → best **0.120 at epoch 58**. Exact match on validation was 52%.
- **EMA lag early on.** Val CER rose during epochs 6–8, around the peak learning rate (OneCycle `pct_start=0.1` puts the peak at epoch 6 of 60).
  - Checked on 160 val images at epoch 7: raw weights CER 0.595 / exact 16.9%; EMA weights CER 1.039 / exact 4.4%, with runaway outputs.
  - Cause: the EMA averages ~1000 steps (~3.4 epochs) while the weights are still moving fast.
  - It recovered once the learning rate dropped. At epoch 50, raw was 0.110 / 47.5% and EMA 0.105 / 48.8%, so EMA ended better.
  - Possible fix for a later run: EMA warm-up, or validate both and keep the better one.
- **Test results (best EMA checkpoint):**

| Test set | Run 1 CER | Run 2 CER | Run 2 cluster CER | Run 2 exact match |
|---|---|---|---|---|
| SoyVitou (307) | 0.195 | **0.155** (−20% relative) | 0.184 | 41.0% |
| LaySopanha (398) | 0.230 | **0.130** (−43% relative) | 0.180 | 48.5% |

- LaySopanha gained most. Its images are the widest (49% are wider than 4:1), so not stretching them (ResizePad) probably matters most there. This is a guess: the changes were tested together, not one at a time.
- Against the CRNN-CTC baseline on the same SoyVitou test set: its cluster CER is 14.4% and ours is 18.4%. The gap shrank, but it is still there, and the CRNN pretrained on 4M synthetic lines. Next step: synthetic pretraining (section 7).

## 6c. Course line dataset `khmer_hw_ocr_v1.0_gold`, 2026-12-08

### The dataset
- Line-level handwriting from CADT students' notebooks. Only lines where two independent transcriptions matched exactly are kept.
- Splits are by writer:
  - train: 1606 lines, 36 writers
  - val: 194 lines, 6 writers
  - test: 217 lines, 6 writers
- Rules (from its README): course use only, never upload it (it is not on GitHub), do not try to identify writers, and **choose the model on val, then score test once**.
- Measured locally:

| | train | val | test |
|---|---|---|---|
| median width : height | 6.5 | 7.8 | 7.4 |
| p90 width : height | 10.2 | 10.5 | 10.3 |
| median label length (code points / clusters) | 34 / 19 | 35 / 20 | 37 / 21 |
| lines longer than MAX_LEN = 80 | 2 | 0 | 0 |
| characters missing from our 184-char charset | 43 (`•` 19, curly quotes 13, `«»` 6, `°`, `→`, `÷`, `៎`) | 2 (`•`) | 0 |
| legibility "partly unclear" | 232 | 22 | 31 |

- These are full lines, about 2× wider than our 64×256 (4:1) input, while our old data are words and phrases (median 2.4–3.9).

### Zero-shot baseline
The run-2 model with no gold training scores **gold val CER 0.525**, cluster CER 0.633, exact match 5.7%. It reads the start of a line reasonably well and falls apart as the squeezed characters merge.

### Fine-tuning setup (`train_local.py --gold ...`)
- **Start:** the run-2 checkpoint (`--init`), not raw PARSeq. Run 2 already reads Khmer handwriting.
- **Learning rate:** 0.3× (`--lr-scale 0.3`: encoder 9e-5, decoder 3e-4), OneCycle with 10% warm-up, 40 epochs.
- **Training mix:** 50% gold lines + 35% old handwriting + 15% printed (`--gold-ratio 0.5`).
  - The gold set is small (1,571 usable lines), so the old data guards against overfitting to 36 writers.
  - One epoch sees each gold line about once (98 steps at batch 32).
- **Dropped 35 gold training lines** (2%): they contain characters outside the vocabulary or exceed 80 characters. The vocabulary was **not** extended, because new tokens would mean new untrained output rows and the test set contains none of those characters. Val keeps its 2 `•` lines, which simply count as errors.
- **Validation and model choice:** gold val only. With `--gold` the script stops before test; test is scored once at the end with `--test-only` and also broken down by legibility.
- **Experiment:** input width 256 (as now) vs 512 (`--img-width`).
  - At 512, a typical 7:1 line is barely squeezed and there are 1,024 patch tokens instead of 512.
  - The encoder's position embeddings are resampled from 16×32 to 16×64.
  - Peak GPU memory is 3.0 GB at batch 32, so it fits in 4 GB.
- **Code change:** the transforms are now built with `make_transforms(size)`. On Windows the DataLoader workers re-import the script, so a changed global image size would not reach them.

### Width experiment (val only)

| Gold val (194 lines) | CER | Cluster CER | Exact match | Time |
|---|---|---|---|---|
| Run 2, no gold training | 0.525 | 0.633 | 5.7% | – |
| A: 40 ep, width 256 (`runs/gold256`, best at ep 35) | 0.341 | 0.417 | 11.3% | 18 s/epoch |
| **B: 40 ep, width 512** (`runs/gold512`, best at ep 40) | **0.241** | **0.293** | **16.5%** | 47 s/epoch, 3.0 GB |

- **Width 512 wins clearly** (−29% relative to A). Squeezing full lines into 4:1 was the main loss.
- B started worse: epoch 1 CER 0.67, while the resampled position embeddings adapted and the EMA lagged. It passed A by epoch 10.
- B was still improving at epoch 40. Decision (with the user): before scoring test, run B's setup for **80 epochs** (`runs/gold512_e80`), then keep whichever of B / B-80 has the better val CER and score test once.
- B-80 progress: val CER 0.267 (ep 20) → 0.243 (ep 30) → 0.230 (ep 40) → 0.217 (ep 50) → best **0.203 at epoch 57**.
  - **Paused after epoch 59/80** because the laptop was overheating. It was stopped right after `last.pt` was written.
  - The checkpoint was verified to load: epoch 59, scheduler step 5782 = 59 × 98, best val CER 0.2029.

### Pausing and resuming (`train_local.py`)
- `last.pt` holds model, EMA, optimizer, scheduler, epoch and best CER. It is saved after every epoch, and rerunning the same command resumes from it.
- New: **Ctrl+C once**, or creating `<out>/STOP` for a background run, finishes the current step, then saves the state *including the step within the epoch* and exits.
  - Rerunning continues from that exact step.
  - A second Ctrl+C quits at once.
  - Ctrl+C on Windows also kills the DataLoader workers, so a worker error after a pause request is treated as part of the pause.
- Checkpoints are now written to `*.tmp` and then renamed, so an interruption mid-save cannot corrupt `last.pt` or `best_hw_model.pt`.
- Old checkpoints without a `step` field resume at the start of the next epoch.
- Resumed with the same command: the log shows "resumed after epoch 59, best val CER 0.2029". Epochs 60–80 ran normally; the first epoch after the restart was slower (80 s) because the workers started up again.

### Final model and the one test score
- B-80, epochs 60–80: val CER stayed between 0.203 and 0.214. The best remains **epoch 57, val CER 0.2029**. Epoch 70 tied it but was not saved, because the save needs a strictly lower CER.
- **Chosen model:** `runs/gold512_e80/best_hw_model.pt` (val 0.203, better than B's 0.241). The input width is 512, so it must be loaded with `--img-width 512`.
- **Gold test, scored once** (`--test-only`, 2026-12-08):

| Gold test | Lines | CER | Cluster CER | Exact match |
|---|---|---|---|---|
| **All** | 217 | **0.243** | **0.309** | **14.7%** |
| clear | 186 | 0.242 | 0.307 | 16.7% |
| partly unclear | 31 | 0.247 | 0.317 | 3.2% |

- Test CER (0.243) is higher than val CER (0.203). The two splits have different writers, and val was used to choose the model, so it is slightly optimistic.
- Typical errors on test:
  - **Numbers inside brackets are badly misread**: year ranges such as "(N - M million years)" come out as garbled digits and letters. The old training data has few digit strings and ranges.
  - Similar-looking consonants: រ read as ក, and ធ read as ឆ.
  - Missing or merged spaces, and dropped `។`.
  - Words dropped near the end of long lines.
### Beam search (added after the test score, chosen on gold val only)
- `beam_decode` in `train_local.py`, batched:
  - It keeps the `beam` most likely partial texts per image.
  - Finished texts are ranked by log-probability / length^`len_alpha`.
  - Check: `beam=1` reproduces greedy decoding exactly on all 194 val lines.
- Model `runs/gold512_e80/best_hw_model.pt`, gold val (194 lines):

| Decoding | CER | Cluster CER | Exact match | Mean length (ref 32.9) |
|---|---|---|---|---|
| greedy | 0.2029 | 0.2543 | 16.0% | – |
| beam 3, alpha 0 | 0.1810 | 0.2245 | 19.1% | 32.0 |
| beam 5, alpha 0 | 0.1802 | 0.2256 | 18.6% | 31.7 |
| beam 10, alpha 0 | 0.1949 | 0.2396 | 18.6% | 31.0 |
| beam 3, alpha 1.0 | 0.1733 | 0.2164 | 20.6% | 32.6 |
| beam 5, alpha 1.0 | 0.1705 | 0.2131 | 20.6% | 32.5 |
| **beam 10, alpha 1.0** | **0.1683** | **0.2131** | **20.6%** | 32.5 |
| beam 5, alpha 1.5 | 0.1733 | 0.2142 | 20.1% | 33.1 |
| beam 5, alpha 2.0 | 0.1772 | 0.2192 | 20.6% | 33.5 |

- **Beam search with alpha 1.0 cuts val CER by 17% relative** (0.203 → 0.168), without retraining.
- Without length normalisation (alpha 0), wider beams prefer shorter outputs: beam 10 drops to a mean length of 31.0 and gets *worse*. alpha 1.0 matches the reference length best. Larger alpha makes outputs too long.
- Beam 5 vs 10 differ by 0.002, which is within noise for 194 lines. Beam 10 is chosen because it is cheap: 15 s for 194 lines.
- **Speed fix:** decoding 32 images × 10 beams at once over-filled the 4 GB GPU (out-of-memory retries made beam 10 take 124 s). `predict` now decodes in chunks of 64 / beam images: same results, 15 s.
- Usage: `--test-only --beam 10` (`--len-alpha` defaults to 1.0). Validation during training stays greedy.
- **Gold test re-scored once with beam 10, alpha 1.0** (user's decision, 2026-12-08).
  - This is a second test evaluation, so report it openly as "settings chosen on val only".
  - Same model; only the decoding changed.

| Gold test | Greedy CER | **Beam 10 CER** | Beam 10 cluster CER | Exact (greedy / beam) |
|---|---|---|---|---|
| All (217) | 0.243 | **0.195** (−20% relative) | 0.255 | 14.7% / 14.7% |
| clear (186) | 0.242 | **0.194** | 0.255 | 16.7% / 16.7% |
| partly unclear (31) | 0.247 | **0.196** | 0.256 | 3.2% / 3.2% |

- Results files: `runs/gold512_e80/test_results_greedy.json` and `test_results_beam10.json`.
- The val gain (−17%) carried over to test (−20%).
- Exact match did not change: beam search fixes characters inside lines that still contain other errors.

### Final model on the word/phrase test sets (2026-12-09)
- The final line model (`runs/gold512_e80/best_hw_model.pt`, 64×512) was scored on the public SoyVitou and LaySopanha test sets. Run 2 (64×256) was scored the same way for comparison.
- These sets are not under the gold dataset's test-once rule. Script: `scratchpad/scripts/word_tests.py`; no result files were written.

| Model | Decoding | SoyVitou CER | SoyVitou cluster | SoyVitou exact | LaySopanha CER | LaySopanha cluster | LaySopanha exact |
|---|---|---|---|---|---|---|---|
| Run 2 | greedy | 0.155 | 0.184 | 41.0% | 0.130 | 0.180 | 48.5% |
| Run 2 | beam 10 | 0.133 | 0.158 | 45.3% | 0.105 | 0.147 | 50.8% |
| Final | greedy | 0.119 | 0.152 | 42.3% | 0.091 | 0.130 | 51.0% |
| **Final** | **beam 10** | **0.101** | **0.129** | **46.9%** | **0.079** | **0.113** | **52.8%** |

- **The line fine-tuning did not hurt word reading; it improved it**: SoyVitou 0.155 → 0.119 and LaySopanha 0.130 → 0.091 (greedy). Likely reasons, untested one by one:
  - Width 512 squeezes wide word images less (42–49% of word test images are wider than 4:1).
  - 80 more epochs, half of them on the word data.
  - More varied handwriting from 36 more writers.
- Beam search helps on every set (−13% to −19% relative CER).
- **Cluster CER on SoyVitou is now 12.9% with beam search, below the 14.4% reported for the CRNN-CTC model on the same 307 images.** With greedy decoding it is 15.2%. Before claiming this in the report, check whether the CRNN's 14.4% used a language model.
- **One model, final numbers (beam 10):** gold lines 0.195, SoyVitou 0.101, LaySopanha 0.079.
- **Beam 10 is now the default decoding for testing** (`--beam` defaults to 10, `--len-alpha` to 1.0), so a plain `--test-only` reproduces the reported numbers. `--beam 1` gives greedy. Validation during training stays greedy for speed.

- Ideas for later. These cannot be checked on test again under the dataset rules, only on val:
  - Synthetic lines with numbers.
  - Beam search.
  - Extending the vocabulary with `•` and quotes.
  - Training on the silver tier if it is released.

## 6d. Synthetic Khmer lines (`make_synth.py`), 2026-12-09

### Why
- The decoder learns Khmer from scratch, but it has only ~10k word images and 1,571 real lines to learn from.
- The worst remaining errors are in things rare in that data: numbers, ranges in brackets, punctuation, long lines.
- Published Khmer systems pretrain on millions of rendered lines.
- Rendered text teaches what print and handwriting share: characters, spelling, cluster structure, line layout. The real handwriting data then only has to teach the style.
- **Size: 20k lines as a first test.** Training cost depends on images seen, not dataset size (~75 images/s at 64×512 on the RTX 3050). If 20k helps on gold val, it can be scaled up.

### How the lines are made
- **Text:**
  - Khmer Wikipedia (`wikimedia/wikipedia` 20231101.km: 12k articles, 37M characters), cut into line-sized pieces (Gaussian, mean 36 characters) at spaces or cluster boundaries.
  - Same `clean_text` as the notebook labels. Only lines whose characters are all in our charset and that are at least 70% Khmer are kept.
- **Number lines (30%):** templates with ranges in brackets, list numbering (`1.3.`), dates, years, percentages, decimals, units. 40% of them use Khmer digits.
  - Honest note: the idea came from the gold *test* error analysis (number ranges in brackets).
  - No test text was used: units and words come from Wikipedia and a generic unit list, and val/test text is filtered out (below).
- **Leakage guard:** any line sharing a 20-character piece of text with a gold val or test line is dropped.
- **Shaping:** Pillow on Windows has **no Khmer shaping** (`features.check('raqm') == False`), so its Khmer output would be wrong (no subscript stacking). Text is therefore shaped with **HarfBuzz** (`uharfbuzz` 0.57) and drawn with **FreeType** (`freetype-py`).
- **Image:**
  - Font size 36–60 px.
  - Off-white paper with noise; 35% get notebook ruling.
  - Black, blue or grey ink.
  - Random padding.
  - The usual training augmentation (affine, elastic, stroke width…) is applied on top during training.

### Font quality control (940 font files in `C:\Windows\Fonts`)
1. **Real Khmer support:** the font must cover Khmer, digits and brackets, and HarfBuzz must turn COENG + consonant into a subscript glyph. This rejects legacy (non-Unicode) Khmer fonts. 279 fonts passed.
2. **Digits and spaces:** Khmer digit glyphs must differ from the Latin digit glyphs, and "ក ក" must leave a visible gap. Some fonts draw underscores for spaces via shaping.
3. **Model audit:**
   - The final gold model reads 16 sample lines plus Khmer-digit probes in each font.
   - It drops fonts with CER > 0.40 (about the 90th percentile; mostly heavy display fonts like Moul and Banteay Srey).
   - It also drops fonts whose Khmer digits are read as Latin digits.
   - Median CER for good fonts is ~0.20: a handwriting model reading print.
4. **Visual review:** contact sheets of all 279 fonts, one probe line each. 21 fonts blocklisted: wrong glyph shapes, Latin digits in Khmer digit slots (missed by check 2 when the digits are italic), underscores, dotted-circle placeholders, or unreadably decorative.
- Tried and **rejected**: a "consensus glyph" check (is each font's glyph closest to the average shape of the same character over all fonts?). Khmer consonants are too similar at 32×32, so even standard fonts scored 10–68% "errors" and the bad fonts did not stand out.

### Bug found in the first 20k set (discarded)
- **Problem:** a visual check of random samples showed lines starting with a combining vowel sign (`ីងាយ…`, `… ំ១៨៥០`).
  - A combining sign has no base consonant there, so fonts draw a **dotted-circle placeholder ◌**, which is not in the label.
  - **3,182 of 19,994 lines (16%)** were affected.
- **Cause:** when no space was near, the cut could still slice through a cluster. The next piece then started inside that cluster.
- **Fix:**
  - Text is now split into Khmer clusters first, and pieces are joined from whole clusters only.
  - `well_formed()` rejects any word that starts with a combining sign or ends with a dangling COENG, in both Wikipedia lines and template words.
  - Checked: 0 malformed lines out of 3,000.
- Paper colour was a random value per RGB channel, giving pastel cyan and pink. It is now one brightness plus a slight warm tint (white, grey or cream).
- The set was regenerated from scratch.
- First set's numbers, for reference: 272 fonts passed the shaping/digit/space checks, and 235 also passed the model audit (230 of them were used). 6 lines were dropped for sharing text with gold val/test. 40% of lines contain digits.

### Training with it
- `train_local.py --gold ... --synth <dir> --synth-ratio 0.25`.
- Each batch: 50% gold, 25% synthetic, and the remaining 25% split 70/30 between old handwriting and printed.
- Run `runs/gold512_synth`: same as `gold512_e80` (init from run 2, 64×512, 80 epochs, lr ×0.3), plus `--synth synth20k`.
  - Batch mix: gold 50%, synthetic 25%, old handwriting 18%, printed 8%. The old word data's share was halved, so the comparison changes two things at once.
- **Interruption:** Claude Code stopped the run at epoch 35 because the system was low on RAM (not GPU memory).
  - It resumed from `last.pt` with `--workers 2` instead of 4; each DataLoader worker is a separate process holding the datasets.
  - Speed was unchanged at ~48 s/epoch.

### Results (gold val, then word test sets)
- **Val CER by epoch (greedy):**

| Epoch | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 |
|---|---|---|---|---|---|---|---|---|
| without synthetic (`gold512_e80`) | 0.433 | 0.267 | 0.243 | 0.230 | 0.217 | 0.210 | 0.203 | 0.209 |
| **with synthetic** | **0.414** | **0.264** | **0.227** | **0.212** | **0.192** | **0.190** | **0.186** | **0.181** |

- Best checkpoint: epoch 80, the last epoch, so the run was still improving.
- **Gold val, best checkpoint of each run:**

| Gold val (194 lines) | without synthetic | **with synthetic** | Change |
|---|---|---|---|
| greedy CER | 0.203 | **0.181** | −11% |
| beam 10 CER | 0.168 | **0.153** | −9% |
| beam 10 cluster CER | 0.213 | **0.194** | −9% |
| beam 10 exact match | 20.6% | 18.6% | −2 points (4 lines; noise at n=194) |

- **Word test sets (public; not under the gold test-once rule), beam 10:**

| Test set | without synthetic | **with synthetic** |
|---|---|---|
| SoyVitou CER / cluster CER | 0.101 / 0.129 | **0.095 / 0.122** |
| LaySopanha CER / cluster CER | 0.079 / 0.113 | **0.071 / 0.104** |

- With greedy decoding: SoyVitou 0.113 and LaySopanha 0.085 (was 0.119 / 0.091).
- **Conclusion:** 20k synthetic lines improve every metric except exact match on gold val, and they also help word reading, even though the word data's share was halved.
- **Gold test, scored once for this final model** (user's decision, 2026-12-09; beam 10 as chosen on val). This is the third gold test evaluation overall; the first two were for `gold512_e80`.

| Gold test (217) | `gold512_e80` beam 10 | **`gold512_synth` beam 10** |
|---|---|---|
| CER | 0.195 | **0.168** (−14% relative) |
| cluster CER | 0.255 | **0.224** |
| exact match | 14.7% | **18.4%** |
| clear (186): CER / exact | 0.194 / 16.7% | **0.166 / 20.4%** |
| partly unclear (31): CER / exact | 0.196 / 3.2% | **0.178 / 6.5%** |

- The results file is `runs/gold512_synth/test_results_beam10.json`. Nothing was changed after seeing this score.
- The run was still improving at epoch 80, so more epochs or more synthetic lines may help further.
- Gold test: scored once afterwards; see below.

## 6e. Using the final model: `predict.py` and a Gradio demo (`app.py`), 2026-12-09

- **Final model:** `runs/gold512_synth/best_hw_model.pt`, input 64×512, beam 10 (length normalisation 1.0). `charset.txt` sits next to the scripts.
- **`predict.py`:**
  - Reads one image, a list, or a folder; prints `file<TAB>text`; `--out` saves a CSV (UTF-8 with BOM, so Excel shows Khmer).
  - Each image must hold one cropped line or word.
  - Checked on 5 gold *val* lines: the output was close to the labels.
- **`app.py`** (Gradio 6.33):
  - Tabs: *Upload or camera* (file, clipboard or webcam) and *Draw* (1024×256 sketchpad).
  - A beam-width slider (1–10).
  - Shows the recognised text with a copy button, **the image as the model sees it** (64×512 after aspect-ratio padding), and the decoding time.
  - Transparent drawings are put on white paper; "crop to the writing" removes empty margins, since the model expects a tight line crop.
  - About 0.1 s per image on the RTX 3050.
- **Example images** (`demo_examples/`): 2 SoyVitou and 2 LaySopanha *test* images (public), plus 2 synthetic number lines. **No course-dataset images**, because `--share` makes the app reachable by anyone with the link.
- **Checks:**
  - the functions run on all 6 examples, on a transparent drawing and on empty input;
  - the running server answers HTTP 200;
  - a call through `gradio_client` (`/read_text`) returns the correct text.

## 6f. Decoder text pretraining (`train_lm.py`), 2026-12-09

### Why
- The from-scratch decoder looks like the bottleneck:
  - beam search alone gave −17–20%;
  - 20k synthetic lines (≈0.6M characters of text) gave −9%;
  - the remaining errors are often context errors: look-alike consonants, spaces, words dropped near line ends.
- Khmer spelling is the same in handwriting and print. Text-only training uses **no images**, so it teaches language, not a printed look.
- Expected gain (estimate before running): ~3–5% relative on gold val (range 0–8%). Gains under ~0.005 CER are noise at 194 lines.
- Laptop check before starting:
  - 15.3 GB RAM with 4.5 GB free; GPU idle at 44 °C.
  - Stopped the Gradio demo (1.6 GB RAM) and closed other heavy apps.
  - Stage 2 is the same workload as `gold512_synth` (3.0 GB GPU peak, `--workers 2`).

### Plan
1. **Stage 1, text only:**
   - Starts from the **run-2 decoder**, not random, so it adds to what already reads Khmer from images.
   - Data:
     - Khmer Wikipedia (37M characters), cut between whole clusters into lines of up to 80 characters;
     - `clean_text` and charset filter;
     - no line sharing 20 characters of text with gold val/test;
     - 1% held out.
   - The image input is the encoder's output for a **blank white image**, so cross-attention sees a realistic "nothing here" input.
   - **Cross-attention is frozen**, to keep run 2's image link. Embeddings, self-attention, feed-forward and output head are trained.
   - No label smoothing. Output: `runs/lm/lm_init.pt`, a full model (run-2 encoder + updated decoder).
   - Checks: (a) next-character accuracy on held-out text rises; (b) the model still reads gold val with images.
2. **Stage 2:** exactly the `gold512_synth` recipe with `--init runs/lm/lm_init.pt` → `runs/gold512_synth_lm`. It isolates one change.
3. **Decision:**
   - Gold val beam 10 ≤ 0.148 (vs 0.153) with no regression above ~0.005 on SoyVitou/LaySopanha → the new model becomes final.
   - Otherwise, report "no measurable gain" and keep `gold512_synth`.
   - The gold test is scored only once, at the end.

### Stage 1 run (`runs/lm`)
- Text: 1,052,229 Wikipedia lines (30.2M characters). 287 lines were dropped for sharing text with gold val/test. 1,041,423 train / 10,519 held out.
- 0.53M trainable parameters (embeddings, self-attention, feed-forward, output head); encoder and cross-attention frozen.
- 2 passes = 8,138 steps at batch 256, ~0.05 s/step. Paused once at step 1,740 with the STOP file and resumed correctly.
- **Check (a), language: passed.** Held-out next-character accuracy rose from 29.2% (run-2 decoder) to 44.5% (step 1,740), 47.1% (pass 1) and **47.3%** (pass 2). It levels off in pass 2, likely the capacity of a 1-layer decoder.
- **Check (b), image link: failed, more than expected.**
  - Gold val CER with images (64×256, greedy): run 2 **0.525** → after stage 1 **0.888** (cluster CER 0.633 → 0.941).
  - Likely cause: during stage 1, cross-attention only ever produced the blank-page output. The layers after it (feed-forward, output head) adapted to that constant, so real image information now arrives in a form they no longer use.
  - Freezing cross-attention alone does not protect the image link.
- Options at this point:
  - (A) run stage 2 and compare early epochs with `gold512_synth` (greedy val 0.414 at epoch 10, 0.264 at epoch 20); stop if it is clearly worse;
  - (B) redo stage 1 with real image batches mixed in;
  - (C) stop and keep `gold512_synth`.
- Chosen (with the user): **A**.

### Stage 2 run (`runs/gold512_synth_lm`), stopped by the early-check rule
- Same recipe as `gold512_synth`; only `--init runs/lm/lm_init.pt` differs.
- Val CER, greedy:

| Epoch | 1 | 5 | 10 | 15 | 16 | 17 | 18 | 19 | 20 |
|---|---|---|---|---|---|---|---|---|---|
| text-pretrained | 0.837 | 0.729 | 0.505 | 0.370 | 0.344 | 0.324 | 0.316 | 0.293 | 0.293 |
| `gold512_synth` | 0.666 | 0.559 | 0.414 | 0.324 | 0.324 | 0.300 | 0.293 | 0.275 | 0.264 |
| gap | 0.171 | 0.170 | 0.091 | 0.046 | 0.020 | 0.024 | 0.023 | 0.018 | **0.029** |

- The gap closed fast until epoch 15, then **stalled at ~0.02–0.03 for five epochs**. Rule (set before the run): stop if worse by more than ~0.02 at epoch 20.
- Training loss was slightly *lower* than the baseline at most epochs (e.g. 1.276 vs 1.302 at epoch 20), but validation was worse. The extra language knowledge fits the training data without reading unseen handwriting better.
- **Paused at epoch 20** with the STOP file (state in `last.pt`), so it can be resumed to 80 epochs if wanted.
- **Conclusion:** text-only pretraining with a blank image gave **no gain**. It damaged the decoder's use of the image (stage-1 check 0.525 → 0.888), and 20 epochs of fine-tuning did not fully repair that.
  - A better design would keep the image link alive in stage 1 by mixing real image batches with text batches, and/or use a larger decoder that can hold more language knowledge.
- `gold512_synth` remains the final model.

### Bug found: the mid-epoch pause handler never worked
- **Symptom:** stopping this run with STOP gave a traceback (`raise KeyboardInterrupt`), no "paused" log line and no mid-epoch save. Exit code 58.
- **Cause:**
  - The handler caught `except Exception`, but `KeyboardInterrupt` derives from `BaseException`, not `Exception`. It was never caught, so **Ctrl+C pausing was broken too**.
  - It had only been compile-checked when added (section 6c). The earlier pause of `gold512_e80` killed the process right after an end-of-epoch save, so it never used this path.
- **Nothing was lost:** STOP was seen on the first step of epoch 21, after the normal end-of-epoch-20 save.
- **Fix:** `except (Exception, KeyboardInterrupt)`.
- **Verified with a real pause:**
  - A 2×60-step run, STOP created after ~12 s: "paused in epoch 1 after 23/60 steps", no errors.
  - Rerun: "resumed after epoch 0 + 23 steps", both epochs finished, scheduler at exactly 120/120 steps.

## 6g. WER added as a metric (2026-12-18)
- **Why:** many OCR papers report WER next to CER.
- **How:** Khmer has no spaces between words (spaces mark phrases; gold lines average ~2.5 space-separated chunks, ~30% have none). So `text_metrics` in `train_local.py` now segments reference and prediction into words with **khmer-nltk** (`word_tokenize`, whitespace tokens dropped) and computes WER on those (`wer`). Space-split WER is also logged (`space_wer`), for reference only.
  - Caveat: the segmenter can split a misspelled word into several pieces, so one wrong letter may count as 2 word errors.
- `--test-only` now also saves the predictions (`<results>.csv`), and `--results` names the output file, so the gold and public test results no longer overwrite each other.
- **No retraining.** The final model was decoded again with the same settings (beam 10, alpha 1.0) only to add WER; CERs were identical, so the predictions were the same.

| Set | CER | Cluster CER | WER | Space WER | Exact |
|---|---|---|---|---|---|
| Gold test (217) | 0.168 | 0.224 | **0.413** | 0.721 | 18.4% |
| ... clear (186) | 0.166 | 0.222 | 0.408 | 0.709 | 20.4% |
| ... partly unclear (31) | 0.178 | 0.238 | 0.447 | 0.807 | 6.5% |
| Gold val (194), beam 10 | 0.153 | 0.194 | 0.359 | 0.655 | 18.6% |
| Gold val, greedy | 0.181 | 0.232 | 0.421 | 0.697 | 17.0% |
| SoyVitou test (307) | 0.095 | 0.122 | 0.283 | 0.442 | 48.9% |
| LaySopanha test (398) | 0.071 | 0.104 | 0.230 | 0.515 | 53.5% |

- Files: `runs/gold512_synth/test_results_beam10.json/.csv` (gold), `test_results_public_beam10.json/.csv` (SoyVitou, LaySopanha).

## 6h. Folder restructure (2026-12-18)
The project folder and the GitHub repo now share one layout (the user's requested structure). Paths in earlier sections are the old ones.

| Old | New |
|---|---|
| `PARSeqEncoder.ipynb` | `model/PARSeq/PARSeq.ipynb` |
| `train_local.py`, `train_lm.py`, `make_synth.py`, `predict.py`, `app.py`, `charset.txt`, `demo_examples/` | `src/` |
| `runs/` | `model/PARSeq/runs/` |
| `khmer_hw_ocr_v1.0_gold/khmer_hw_ocr_v1.0_gold/` (nested twice) | `dataset/khmer_hw_ocr_v1.0_gold/` |
| `C:/Users/USer/khmer_ocr_data/khmer_ocr_dataset`, `.../kmwiki` | `dataset/khmer_ocr_dataset/`, `dataset/kmwiki/` |
| `synth20k/`, `synth20k.zip` | `dataset/synth20k/`, `dataset/synth20k.zip` |

- New files: `requirements.txt`; `.gitignore` now ignores everything in `dataset/` except `build_dataset.py` and `dataset_readme.md`.
- Code changes: `predict.py` finds the final model at `<root>/model/PARSeq/runs/gold512_synth/` (`FINAL_MODEL`, also used by `app.py`); usage lines in every script now assume commands are run from the root (`python src/...`).
- `run.bat` (local only) starts `src/app.py`.
- The old copy `C:/Users/USer/khmer_ocr_data/synth20k` was byte-identical to `dataset/synth20k` (checked with `diff -rq`; only the friend README differed) and was deleted, along with the then-empty `khmer_ocr_data` folder. All data now lives in `dataset/`.
- **Removed (user's decision):** `src/train_lm.py` (the failed text-pretraining experiment of 6f; recoverable from git commit `217a6e8`) and `dataset/kmwiki/` (34 MB Khmer Wikipedia parquet, only needed to regenerate synthetic data; re-download `wikimedia/wikipedia` 20231101.km for that). Neither is used by the final model. Its runs (`runs/lm`, `runs/gold512_synth_lm`) are still on disk.

## 6i. ACET conference paper (2026-12-19)
- The lecturer asked for the report in ACET conference format (ASEAN Conference on Emerging Technologies, hosted by CADT), graded on: abstract 10%, introduction 10%, literature review 10%, dataset 10%, methodology 15%, experiments and results 15%, discussion and conclusion 10%, bibliography 5%, code preparation 15%.
- The official ACET template page was offline (acet22.cadt.edu.kh: 404). The layout copies a published ACET 2024 paper (Keo et al., CADT/L3i): A4, two columns, Times 11 pt, bold numbered headings ("1 Introduction", "4.1 ..."), centred "Abstract", "Keywords:", "Table N." captions above tables, "Figure N:" captions below figures, numbered references.
- Output: `paper/ACET_Khmer_Handwriting_OCR_Paper.docx` (9 pages), with a PDF preview. `paper/build.js` (docx npm) and `paper/figs.py` (matplotlib, reads `runs/*/train.log`) regenerate it. The paper has a Code Availability section to cover the code-preparation criterion.
- Placeholders to fill in: author names, affiliation and emails, the acknowledgment, and the authors of arXiv:2608.30213.
- LaTeX version for Overleaf (user's preference): `paper/overleaf/` (main.tex, refs.bib with ieeetr style, figures/, and fonts/ with the OFL-licensed Noto Sans Khmer) and the upload file `paper/ACET_paper_overleaf.zip`. It must be compiled with **XeLaTeX** for Khmer; main.tex stops with a clear error under pdfLaTeX. It has not been compiled locally (no TeX install here).
- No gold-dataset text or images are in the paper.
- **Synthetic data removed from the paper (user's decision, 2026-12-19): it falls outside the project criteria.** The paper now reports `gold512_e80` (public datasets + gold lines, no synthetic data) as the final model: gold test CER 0.195 / cCER 0.255 / exact 14.7% (beam 10, the saved result, not re-scored); gold val 0.168; SoyVitou 0.101 (cCER 12.9%); LaySopanha 0.079.
  - New numbers, all from gold val and the public test sets, never gold test: WER gold val 0.389, SoyVitou 0.293, LaySopanha 0.246; exact SoyVitou 46.9%, LaySopanha 52.8%. The saved CERs reproduced exactly. Gold test WER is left as "–" so the test set is not scored again.
  - The figures were redone: stage bars stop at line fine-tuning + beam search, and the training curves compare gold256 / gold512 / gold512_e80. The synthetic sample images, the synthetic literature subsection and its three references were removed. The example-prediction table now uses gold512_e80 predictions.
  - Only `paper/overleaf/` and the zip were updated. The Word version (`paper/ACET_Khmer_Handwriting_OCR_Paper.docx`) still describes the synthetic model and is out of date.
- **Bug fixed in `src/predict.py`:** with beam search, it joined the beam chunks of a batch with `torch.cat`, which crashed when the chunks decoded to different lengths (any folder with more than 6 images). The chunks are now kept as separate rows. Tested on 20 public test images.
- **The project's final model is now `gold512_e80` (user's decision, 2026-12-19: "I don't need synth anymore").**
  - `predict.py` `FINAL_MODEL` → `runs/gold512_e80/best_hw_model.pt`, which `app.py` also uses. The demo header now shows CER 0.195 / 0.101 / 0.079. Tested: the default loads e80 and reads a public test image correctly.
  - README.md and report.md now present gold512_e80 as final and drop the synthetic sections, the text-pretraining experiment and the synthetic training commands. report.md says the synthetic experiment is outside the criteria and points here. README lists `make_synth.py` as "an experiment; not used by the final model".
- **Synthetic data deleted (user's decision, 2026-12-19).**
  - Removed from disk: `runs/gold512_synth`, `runs/lm`, `runs/gold512_synth_lm` (weights and logs), `dataset/synth20k/` and `synth20k.zip` (~3.2 GB in total), `src/make_synth.py`, the two synthetic demo images, the Word paper and its `build.js`.
  - The numbers of those experiments (gold512_synth: gold test CER 0.168) survive only in sections 6d–6g of this log.
  - Code: `train_local.py` no longer has `--synth` / `--synth-ratio`. A smoke test (`--max-steps 2`) shows the same mix as gold512_e80 (gold 50%, handwriting 35%, printed 15%).
  - `requirements.txt` drops uharfbuzz and freetype-py; pyarrow stays for `dataset/build_dataset.py`.
  - `src/demo_examples/` is now git-ignored. Its four public-dataset crops are local only.
  - `paper/figs.py` uses relative paths and writes to `paper/overleaf/figures/`.
- Example predictions in the paper come from the public LaySopanha/SoyVitou test sets.

## 7. Next steps
1. Run Part 2 on a T4 GPU, fill in the results table, run the `PRINTED_RATIO = 0` ablation.
2. Look at the error types (subscripts, vowels, word length) in the sample predictions.
3. If needed: two-stage training (printed first, then mostly handwriting), tune the ratio (e.g. 0.1–0.5).
4. Line-level handwriting with Thareah (longer labels, wider images, maybe a hybrid CTC + attention loss).
