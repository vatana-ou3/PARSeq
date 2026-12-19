# Khmer Handwriting OCR: Project Report

Year-4 Computer Vision course project. Code: https://github.com/vatana-ou3/PARSeq. The detailed decision log is in `progress.md`.

---

## 0. Summary

We built a text recognition model that reads **Khmer handwriting** (with some English) from a cropped image of one word, phrase or line.

- **Architecture:** PARSeq-style, with a pretrained Vision Transformer encoder and a small autoregressive text decoder trained from scratch.
- **Training data (real images only):** public handwriting datasets, a printed-text dataset, and the course's handwritten line dataset.

**The final model:** `runs/gold512_e80/best_hw_model.pt`

| Property | Value |
|---|---|
| Size | 6.24M parameters (encoder 5.55M, decoder 0.68M), 25 MB |
| Input | RGB image, scaled to 64 px high keeping its aspect ratio, padded to 64×512 |
| Output | Khmer/English text, character by character (188-token vocabulary) |
| Decoding | beam search, width 10, length normalisation 1.0 |
| Speed | ~0.1 s per image on a laptop RTX 3050 (4 GB) |

**Final results on real handwriting (beam 10):**

| Test set | Content | CER | Cluster CER | WER | Exact match |
|---|---|---|---|---|---|
| **Course gold test lines (217, 6 unseen writers)** | full handwritten lines | **0.195** | 0.255 | – | 14.7% |
| Course gold val lines (194, 6 other unseen writers) | full handwritten lines | 0.168 | 0.213 | 0.389 | 20.6% |
| SoyVitou test (307) | handwritten words / phrases | **0.101** | 0.129 | 0.293 | 46.9% |
| LaySopanha test (398) | handwritten words / phrases | **0.079** | 0.113 | 0.246 | 52.8% |

WER is on words found by the khmer-nltk segmenter (see 6.1). It was added after the gold test had been scored, so it is not reported on gold test (see 6.3).

**Starting point:**
- The first handwriting model scored CER 0.195 (SoyVitou) and 0.230 (LaySopanha); the final model's errors are 48% and 66% lower.
- On the course's unseen-writer test lines, beam search brought CER from 0.243 (greedy) to **0.195**.

---

## 1. Problem and goal

- **Task:** optical character recognition (OCR) of **handwritten Khmer**. The input is a cropped image of one word or line; the output is its text.
- **Why it is hard:**
  - Khmer is an abugida. A written "cluster" stacks a base consonant with **subscript consonants** (written with the invisible COENG sign U+17D2) and **vowel signs above, below, before or after** it, e.g. `ស្ត្រី` is 6 Unicode code points but one visual unit.
  - Words are not separated by spaces; spaces separate phrases.
  - Several consonants look alike (`រ`/`ក`, `ធ`/`ឆ`, `ត`/`គ`), and subscript `ដ` and subscript `ត` look identical.
  - Labelled Khmer handwriting is scarce: about 10k word images and 2k line images were available to us.
- **Starting point:** the course notebook (`PARSeqEncoder.ipynb`, now `model/PARSeq/PARSeq.ipynb`) trained a PARSeq-style model on **printed** Khmer only (Part 1: test CER 0.322 on printed text, encoder frozen).
- **Goal:** make it read **handwriting** well, especially from writers it has never seen.

---

## 2. Datasets

### 2.1 Overview

| Dataset | Type | Size used | Why we use it | How we use it |
|---|---|---|---|---|
| [SoyVitou/khmer-handwritten-dataset-4.2k](https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k) | handwritten words / short phrases (median 9 characters) | train 3,549 / val 346 / test 307 | real handwriting from many writers | train + val + test (its own split) |
| [LaySopanha/Khmer-Handwritten-Dataset](https://github.com/LaySopanha/Khmer-Handwritten-Dataset) | handwritten crops from homework/exams (median 16 characters) | train 3,120 / val 397 / test 398 | a second handwriting source with different writers and styles | train + val + test (**our split by page**) |
| [Kimang18/khmer-hanuman-small-images](https://huggingface.co/datasets/Kimang18/khmer-hanuman-small-images) | printed text, Hanuman font | train 3,374 | clean examples of every character; helps the model learn the script | train only, capped at a fixed share of each batch |
| **Course line dataset** `khmer_hw_ocr_v1.0_gold` (not public) | **full handwritten lines** from CADT students' notebooks (median ~35 characters); only lines where two independent transcriptions agreed | train 1,606 (1,571 used) / val 194 / test 217 | real **line-level** handwriting, **split by writer** (36 / 6 / 6 writers): the best test of generalisation to new people | line fine-tuning; val for every model choice; test scored sparingly |

**Not used:** Thareah/khmer-handwriting (full lines, found early), because the model was word-level at that point. Also not used: any silver-tier course data (lines with small transcription disagreements), which we do not have. Synthetic (rendered) text lines were tried in an experiment but are outside the project criteria, so they are not part of the final model or this report (the experiment is logged in `progress.md`).

### 2.2 How the data was split, and why

- **SoyVitou:** its own train/val/test split, loaded with explicit file names per split. Loading the folder with default settings merges every parquet file into one "train" split, which would **leak the test set into training**.
- **LaySopanha:** has no split, so we made one **by page**.
  - Crops from the same page share a file-name prefix (everything before the last `_`), giving 259 pages.
  - Pages were shuffled (seed 42) and assigned to test and validation until each held ~10% of the images.
  - This keeps one person's handwriting from one page out of more than one split; a random image split would let the model see the same page in train and test.
  - Result: 3,120 / 397 / 398 images (52 of 259 pages held out).
- **Course line dataset:** already **split by writer**, so no writer appears in more than one split. We kept that split.
- **The course dataset's rules:** course use only, never redistributed (it is not on GitHub), no attempt to identify writers, and "choose the model on val, report test once".
  - Every choice (model, epoch, beam settings) was made on **val only**. See 6.3 for exactly how often the test set was scored.

### 2.3 Label cleaning (identical for all sources)

The same `clean_text` function is applied to every label:
- Unicode **NFC** normalisation.
- Zero-width characters removed (U+200B/C/D, U+FEFF).
- Curly quotes, `«»` → `"`/`'`; en/em dashes → `-`; `…` → `...`.
- **Subscript ដ → subscript ត.** They look identical in handwriting, and the datasets used both for the same words, which would have made the labels inconsistent.
- Extra whitespace collapsed; labels longer than 80 characters dropped.
- 35 gold training lines were dropped because they contained characters outside the vocabulary (`•`, curly quotes, `«»`, `°`…) or were longer than 80 characters.
- One SoyVitou label is literally `NA`. pandas reads it as a missing value by default, so CSVs are read with `keep_default_na=False, dtype=str`.

### 2.4 How the datasets are mixed during training, and why

Plain shuffling would set each source's share of a batch by dataset size, letting the larger or easier source dominate. Instead, a **`WeightedRandomSampler`** gives each source a **fixed share of every batch**, whatever its size. One "epoch" draws enough samples that each image of the main source is seen about once.

| Training stage | Gold lines | Handwritten words (SoyVitou + LaySopanha) | Printed |
|---|---|---|---|
| Run 1 / Run 2 (word model) | – | 70% | 30% |
| **Final model: line fine-tuning** (`gold512_e80`) | **50%** | **35%** | **15%** |

- **Printed text is capped (30% or less):** it is easy, and too much of it would make the model optimise for print instead of handwriting.
- **Gold lines get 50%:** they are the target task, but with only 1,571 lines from 36 writers, the word data must stay in the mix to prevent overfitting.

---

## 3. Architecture

```
image (3×64×512)
   │  scale to 64 px high (keep aspect ratio), pad white to 512 wide, normalise to [-1, 1]
   ▼
PATCH EMBEDDING   conv 4×8 patches → 16×64 = 1,024 patch tokens × 192 dims  (+ learned position embedding)
   ▼
ENCODER           12 × Transformer block (pre-LayerNorm, self-attention 3 heads, MLP 192→768→192, GELU)
   ▼                                → 1,024 image feature vectors (192 dims)
DECODER (1 layer, autoregressive)
   token embedding (188 → 192) + learned position embedding (82 positions)
   ├─ RMSNorm → masked (causal) self-attention, 6 heads       "what have I written so far?"
   ├─ RMSNorm → cross-attention to the 1,024 image features    "where in the image am I reading?"
   ├─ RMSNorm → feed-forward 192→768→192, GELU
   └─ linear head 192 → 188 → probability of the next character
   ▼
beam search (width 10) → text
```

### 3.1 Image encoder (pretrained, fine-tuned): 5,553,984 parameters

| Layer | Details | Parameters |
|---|---|---|
| Patch embedding | convolution with 4×8 kernel and stride (one patch = 4 px high, 8 px wide) → 192 dims | 18,624 |
| Position embedding | learned, one per patch. PARSeq-tiny was trained at 32×128 (8×16 patches), so we **resampled** it to 16×32 (64×256 input) and then 16×64 (64×512 input) with `timm.resample_abs_pos_embed` | 196,608 (1,024 × 192) |
| 12 Transformer blocks | each: LayerNorm → multi-head self-attention (3 heads × 64 dims, QKV bias) → residual; LayerNorm → MLP (192→768, GELU, 768→192) → residual | 12 × 444,864 = 5,338,368 |
| Final LayerNorm | | 384 |

- **Source:** the encoder of **PARSeq-tiny** (Bautista & Atienza, ECCV 2022), pretrained on English/Latin scene text. No class token and no classifier head; all 1,024 patch outputs go to the decoder.
- **Why pretrained:** stroke, edge and text-shape detectors transfer to Khmer even though it never saw Khmer.
- **Why not frozen:** handwriting differs too much from its pretraining data. It is fine-tuned with a **lower learning rate** than the decoder.
- **Fine-tuning method:** full fine-tuning; all encoder weights are updated (no LoRA/QLoRA, since the model is tiny).

### 3.2 Text decoder (trained from scratch): 681,020 parameters

| Layer | Details | Parameters |
|---|---|---|
| Token embedding | 188 tokens → 192 dims | 36,096 |
| Position embedding | learned, 82 positions (80 characters + start + end) | 15,744 |
| Self-attention block | RMSNorm → multi-head attention (6 heads × 32 dims) with a **causal mask**, so each position only sees earlier characters → residual | 148,416 |
| Cross-attention block | RMSNorm → multi-head attention, queries from the text and keys/values from the **1,024 image features** → residual | 148,416 |
| Feed-forward block | RMSNorm → linear 192→768 → GELU → linear 768→192 → dropout → residual | 296,064 |
| Output head | linear 192 → 188 (next-character scores) | 36,284 |

- Dropout 0.1 on embeddings, attention and feed-forward. RMSNorm is computed in float32 for numerical stability under bf16.
- **Why from scratch:** PARSeq's own decoder outputs ~94 Latin characters with a different design (permutation language model), so it cannot be reused for a 188-token Khmer vocabulary.
- **Why only 1 layer:** this matches PARSeq-tiny's decoder depth. The image encoder does most of the visual work, and the decoder turns it into text.

### 3.3 Tokenizer
- **Character-level** (one token per Unicode code point): 184 characters (89 Khmer, 52 Latin letters, 10 digits, 33 punctuation/symbols/space) + 4 special tokens (`<s>` start, `</s>` end, `<pad>`, `<unk>`) = **188**.
- 0 unknown tokens on all cleaned labels.
- A Khmer cluster is several tokens, e.g. `ស្ត្រី` = `ស ្ ត ្ រ ី`.

---

## 4. Techniques used in the text decoder

| Technique | What it does | Why |
|---|---|---|
| **Autoregressive decoding** | Predicts one character at a time, each conditioned on the image and on all previous characters | Lets the decoder use spelling context (which characters can follow which) |
| **Teacher forcing** (training) | The decoder gets the *true* previous characters and learns to predict the next one at every position in parallel (input `<s> t1 t2 …`, target `t1 t2 … </s>`) | Fast, stable training of a sequence model |
| **Causal mask** | Each position may attend only to earlier positions in self-attention | Training must match reading left to right at inference time |
| **Cross-attention** | Each text position looks at the relevant part of the image (1,024 patch features) | Connects "which character next" to "where in the image" |
| **Pre-norm with RMSNorm** | Normalises before each sub-block, with residual connections | Stable training of a transformer |
| **Learned position embeddings** | Tell the decoder each character's position (up to 82) | Attention itself has no notion of order |
| **Label smoothing 0.1** | The target puts 90% probability on the true character and spreads 10% over the rest | Prevents over-confident predictions; better generalisation on small data |
| **Padding ignored in the loss** | Padding positions are skipped in cross-entropy | Batches mix short and long labels |
| **Greedy decoding** (used during training) | Pick the most likely character at each step, stop at `</s>` | Fast; used for per-epoch validation |
| **Beam search with length normalisation** (final decoding) | Keep the 10 most likely partial texts; rank finished texts by log-probability / length^1.0 | Recovers from early mistakes greedy cannot undo. Length normalisation stops it from preferring short outputs, which would drop characters. **−17% to −20% CER** with no retraining |
| **EMA of weights** (training) | A slowly moving average of the weights (decay 0.999) is validated and saved | Smoother, slightly better final weights (checked: EMA 0.105 vs raw 0.110 val CER in run 2) |
| Maximum length 81 | Decoding stops after 81 tokens even without `</s>` | Prevents runaway outputs |

---

## 5. Training approach

### 5.1 The stages, in order

| Stage | What changed | Why |
|---|---|---|
| Part 1 (given) | printed text only, encoder frozen, 32×128 input | Course starting point |
| **Run 1** (Colab T4, 30 epochs) | handwriting + 30% printed; 64×256 input; encoder unfrozen; handwriting augmentation; label cleaning; per-source learning rates | First handwriting model |
| **Run 2** (laptop RTX 3050, 60 epochs) | PARSeq's input normalisation (mean/std 0.5 instead of ImageNet's); **aspect-ratio padding** instead of stretching; 60 epochs; EMA; label smoothing 0.1; no weight decay on norms/biases/embeddings | "Cheap fixes" found by reviewing the architecture against PARSeq |
| **Final: line fine-tuning** (`gold512_e80`) | start from run 2; add course gold lines (50%); **input widened to 64×512**; 80 epochs at 0.3× learning rate | Lines are about 7:1 (width:height), so 64×256 squeezed them 2× |

### 5.2 Settings of the final training run

| Setting | Value |
|---|---|
| Initialisation | whole run-2 model (encoder + decoder); encoder position embedding resampled 16×32 → 16×64 |
| Optimiser | AdamW, betas (0.9, 0.95); weight decay 0.05 on weight matrices only (none on norms, biases, embeddings) |
| Learning rates | encoder 9e-5, decoder 3e-4 (run 2 used 3e-4 / 1e-3; ×0.3 for fine-tuning) |
| Schedule | OneCycle: 10% warm-up, cosine decay, final LR = max/20; 80 epochs × 98 steps |
| Batch | 32 images |
| Loss | cross-entropy with label smoothing 0.1 |
| Stability | gradient clipping at 1.0; bf16 mixed precision |
| Model selection | EMA weights scored on gold val (greedy CER) after every epoch; best kept (epoch 57, val CER 0.203) |
| Hardware / time | RTX 3050 Laptop (4 GB): ~47 s/epoch, about 1 hour total, 3.0 GB GPU peak; paused once after epoch 59 for overheating and resumed |

### 5.3 Image preprocessing and augmentation
- **All images:** convert to RGB, then scale to 64 px high **keeping the aspect ratio**, padding white on the right to the input width. Only images wider than 8:1 get squeezed. Then normalise to [-1, 1], as in PARSeq's pretraining.
- **Training only:**
  - random affine (p=0.8: ±3° rotation, shift, 0.85–1.05 scale, slant shear ±15°);
  - elastic distortion (p=0.3, pen wobble);
  - perspective (p=0.3);
  - stroke width (p=0.3, thicker or thinner pen);
  - colour jitter (p=0.5);
  - Gaussian blur (p=0.3);
  - greyscale (p=0.2).
- Nothing removes strokes: no binarisation, denoising or thinning.

---

## 6. Evaluation method

### 6.1 Metrics
- **CER** (character error rate) = (substitutions + deletions + insertions) / reference length, per Unicode code point.
- **Cluster CER:** the same, but a whole Khmer cluster is one unit. It is stricter, and recent Khmer OCR papers report it.
- **Exact match:** the share of images whose whole prediction is exactly right.
- **WER** (word error rate): the same formula with a whole word as the unit.
  - Khmer writes **no spaces between words**; spaces only mark phrase or clause breaks (a gold line has ~2.5 space-separated chunks on average, and ~30% of lines have no space at all).
  - So reference and prediction are first split into words with the **khmer-nltk** word segmenter (`pip install khmer-nltk`, a CRF model), as Khmer OCR/ASR papers do.
  - Caveat: the segmenter makes its own mistakes, especially on misspelled predictions. One wrong letter can make it cut a word into two pieces, which then counts as two word errors. WER therefore depends on the segmenter and is only comparable to results that used the same one.
  - A space-split WER is also logged (`space_wer`) for reference. It really counts *phrases*, so one wrong letter makes a whole phrase wrong; it is not comparable to WER in other languages.
- WER is always much higher than CER: one wrong character in a 4-character word already makes the whole word wrong.

### 6.2 Model selection
- Always on validation data.
- Word runs used the word val split (743).
- Line runs used **gold val** (194 lines, writers unseen in training).
- Beam settings (width, length normalisation) were chosen on gold val.

### 6.3 Use of the gold test set (honest account)
- The dataset asks for test to be scored once, after choosing on val.
- The final model was scored on test **twice**:
  1. with greedy decoding (the first evaluation);
  2. with beam search, after the beam settings had been chosen on val. Only the decoding changed.
- WER was added to the code later. It is not reported on gold test, because getting it would mean scoring test again.
- No model, epoch or setting was ever chosen using test results.

---

## 7. Results

### 7.1 Progress on the public word test sets

| Model | Decoding | SoyVitou CER | LaySopanha CER |
|---|---|---|---|
| Run 1 (30 ep, 64×256, stretched images) | greedy | 0.195 | 0.230 |
| Run 2 (+ normalisation, aspect-ratio padding, 60 ep, EMA, label smoothing) | greedy | 0.155 | 0.130 |
| Run 2 | beam 10 | 0.133 | 0.105 |
| Final model `gold512_e80` | greedy | 0.119 | 0.091 |
| **Final model `gold512_e80`** | **beam 10** | **0.101** | **0.079** |

Fine-tuning on lines (64×512) also improved word reading; it did not make the model forget words. Likely reasons: less squeezing at 64×512 (42–49% of word test images are wider than 4:1), 80 more epochs with half of each batch on word data, and handwriting from 36 more writers.

### 7.2 Progress on the course line data (gold val, 194 lines, unseen writers)

| Model | Greedy CER | Beam 10 CER |
|---|---|---|
| Run 2, no line training (zero-shot, 64×256) | 0.525 | – |
| Line fine-tuning at **64×256**, 40 epochs | 0.341 | – |
| Line fine-tuning at **64×512**, 40 epochs | 0.241 | – |
| **Line fine-tuning at 64×512, 80 epochs (final, `gold512_e80`)** | **0.203** | **0.168** |

- Gold val, final model, beam 10: cluster CER 0.213, WER 0.389, exact match 20.6%.

**Gold test** (217 lines, 6 writers seen neither in training nor in val):

| Final model | CER | Cluster CER | Exact match |
|---|---|---|---|
| greedy | 0.243 | 0.309 | 14.7% |
| **beam 10** | **0.195** | **0.255** | **14.7%** |

- By legibility (beam 10): **clear** handwriting (186 lines) CER 0.194, exact 16.7%; **partly unclear** (31 lines) CER 0.196, exact 3.2%.
- The beam search gain on val (−17%) carried over to test (−20%). Exact match did not change: beam search fixes characters inside lines that still contain other errors.
- The test score is higher than val (0.195 vs 0.168): different writers, and val was used for selection.

### 7.3 Effect of beam search (gold val, final model)

| Decoding | CER | Mean output length (reference 32.9) |
|---|---|---|
| greedy | 0.203 | – |
| beam 5, no length normalisation | 0.180 | 31.7 |
| beam 10, no length normalisation | 0.195 | 31.0 (too short) |
| beam 5, length norm 1.0 | 0.171 | 32.5 |
| **beam 10, length norm 1.0** | **0.168** | 32.5 |
| beam 5, length norm 2.0 | 0.177 | 33.5 (too long) |

### 7.4 Comparison with published Khmer handwriting results

| System | Test set | Result |
|---|---|---|
| CRNN-CTC (vattanac/khmer-ocr-crnn-ctc), 4M synthetic lines | SoyVitou test (same 307) | cluster CER 14.4% |
| **Ours, final model, beam 10 (real data only)** | SoyVitou test (same 307) | **cluster CER 12.9%** (greedy: 15.2%) |
| TrOCR (Soy et al. 2024) | SoyVitou | CER ~17% |
| KTRWS / UKTR (arXiv 2608.30213), ~2.8M synthetic lines | a different SoyVitou split + KHT | CER ~6–9% (not directly comparable) |

We did not check whether the CRNN's 14.4% used a language model, so the comparison is indicative only.

---

## 8. What did not work, and the model's weaknesses

### 8.1 Experiments that did not help
| Experiment | Result | Why |
|---|---|---|
| 64×256 input for full lines | val CER 0.341 vs 0.241 at 64×512 | Lines are ~7:1, so they were squeezed 2× horizontally. |
| Beam search without length normalisation | beam 10 worse than beam 5 (0.195 vs 0.180) | Wider beams prefer shorter outputs, dropping characters. |

### 8.2 Bugs found and fixed along the way (each could have silently corrupted results)
- **Test leakage risk:** loading SoyVitou without explicit file names merges the test set into training.
- **LaySopanha page grouping:** splitting the file name on the first `_` lumped 1,347 crops into one "page".
- **`NA` label:** pandas read it as a missing value and crashed training.
- **Pause handler:** it never caught `KeyboardInterrupt` (not an `Exception` subclass), so pausing never saved a mid-epoch state. Fixed and tested.
- **`predict.py` on folders:** with beam search it crashed on folders of more than 6 images (beam chunks of different lengths were joined into one tensor). Fixed and tested.

### 8.3 Where the model still fails
- **Full lines from new writers:** about 1 character in 5 is wrong (gold test CER 0.195), and about 1 line in 7 is perfect (14.7%).
- **Numbers and ranges**, especially inside brackets, e.g. `(N - M million years)`. They are rare in the training data.
- **Look-alike consonants:** `រ`/`ក`, `ធ`/`ឆ`, `ត`/`គ`.
- **Spaces:** extra or missing spaces between phrases, and a dropped `។` at line ends.
- **Ends of long lines:** words dropped near the right edge.
- **Very unclear handwriting:** exact match on "partly unclear" test lines was only 3.2% (clear lines: 16.7%).
- **Scope limits:**
  - It reads **one cropped line at a time**; there is no page layout analysis or line segmentation.
  - Lines longer than 80 characters cannot be output.
  - Characters outside the 184-character set (e.g. `•`, curly quotes) cannot be produced.
- **The decoder is the weakest part:**
  - Beam search alone gave −17–20%, so its step-by-step choices are often unsure.
  - It has one layer and has seen only ~12k labelled images of Khmer text.
  - It has no separate language model.
- **Evaluation limits:** gold val and test have only 194 and 217 lines (6 writers each), so differences under ~0.005 CER are within noise, and the true error on other writers could be a few points either way.
- **Hardware limits:** 4 GB GPU, 15 GB RAM and heat on a laptop. The final run was paused once for overheating (and resumed). They ruled out larger models and wider inputs.

---

## 9. Future work

In rough order of expected value for the effort:

1. **More real handwritten lines:** the course dataset's silver tier (if released), or our own labelled samples. This is the most reliable gain.
2. **Pseudo-labelling:** run the model on unlabelled handwriting scans, keep confident lines, retrain on them.
3. **A stronger decoder:**
   - 2–3 layers;
   - PARSeq's **refinement pass** (re-read each character with the whole predicted line as context);
   - **permutation language modelling** (PARSeq's training method, which learns from context on both sides).
4. **A Khmer language model** to rescore beam-search hypotheses.
5. **Line segmentation** in front of the model, so it can read whole pages.
6. **Extend the vocabulary** (`•`, curly quotes, `«»`) and recover the 35 dropped gold lines.
7. **Bring the Colab notebook up to date** (64×512 input, line fine-tuning, beam search). It currently reflects run 2.

---

## 10. How to reproduce and use

All paths are relative to the project root; commands are run from there. See the README for the full folder layout.

| File | Purpose |
|---|---|
| `src/train_local.py` | training and testing (all runs after run 1), pause/resume, line fine-tuning, beam search |
| `src/predict.py` | read text from your own images: `python src/predict.py image.jpg` or `python src/predict.py folder/ --out results.csv` |
| `src/app.py` | Gradio web demo: upload, webcam or draw (`python src/app.py`, add `--share` for a public link) |
| `src/charset.txt` | the model's 184-character vocabulary |
| `model/PARSeq/PARSeq.ipynb` | the course notebook (Parts 1 and 2) |
| `progress.md` | the full decision log with every number |
| `dataset/` | the datasets (not on GitHub): `khmer_ocr_dataset/`, `khmer_hw_ocr_v1.0_gold/` |
| `model/PARSeq/runs/gold512_e80/best_hw_model.pt` | **the final model** (not on GitHub, 25 MB) |
| `requirements.txt` | Python packages (install PyTorch with CUDA first) |

Final training command:
```
python src/train_local.py --data dataset/khmer_ocr_dataset --gold dataset/khmer_hw_ocr_v1.0_gold --init model/PARSeq/runs/run2/best_hw_model.pt --img-width 512 --lr-scale 0.3 --epochs 80 --out model/PARSeq/runs/gold512_e80
```

**Reference:** D. Bautista and R. Atienza, *Scene Text Recognition with Permuted Autoregressive Sequence Models* (PARSeq), ECCV 2022, arXiv:2207.06966.
