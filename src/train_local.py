"""Part 2 of model/PARSeq/PARSeq.ipynb (Khmer handwriting) as a script, for training on a local GPU.

Same tokenizer, model, augmentation, sampler and training loop as the notebook (run 2 settings:
PARSeq normalisation, aspect-ratio padding, 60 epochs, EMA, label smoothing, no weight decay on
norms/biases/embeddings). Data comes from khmer_ocr_dataset.zip, which has the notebook's splits and
cleaned labels, so the checkpoint is interchangeable with the notebook's.

usage (from the repo root; runs are kept in model/PARSeq/runs):
  python src/train_local.py --data dataset/khmer_ocr_dataset --out model/PARSeq/runs/run2
  python src/train_local.py ... --max-steps 20 --epochs 1      # quick smoke test
  python src/train_local.py ... --test-only                    # score the saved checkpoint (beam 10; --beam 1 = greedy)
  python src/train_local.py ... --gold dataset/khmer_hw_ocr_v1.0_gold --init model/PARSeq/runs/run2/best_hw_model.pt \
      --img-width 512 --out model/PARSeq/runs/gold512 --epochs 40 --lr-scale 0.3   # fine-tune on the course's line dataset
Rerunning the same command resumes from <out>/last.pt. To pause, press Ctrl+C once (or create the file
<out>/STOP for a run in the background): the current step finishes, the full state is saved to last.pt,
and rerunning the same command continues from that exact step. With --gold, training stops before test
(the dataset's rules: choose on val, score test once); run the same command with --test-only for that.
"""
import argparse, json, math, os, random, signal, sys, time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Sequence

import jiwer
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from timm.layers import resample_abs_pos_embed
from timm.models.vision_transformer import PatchEmbed, VisionTransformer
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.optim.lr_scheduler import OneCycleLR
from torchvision.transforms import v2 as transforms

IMG_SIZE = (64, 256)
MAX_LEN = 80
PRINTED_RATIO = 0.3
PARSEQ_URL = 'https://github.com/baudm/parseq/releases/download/v1.0.0/parseq_tiny-e7a21b54.pt'


# ---------------------------------------------------------------- tokenizer (notebook cell 8)
class CharTokenizer:
    def __init__(self, chars, special_tokens=('<s>', '</s>', '<pad>', '<unk>')):
        self.special_tokens = list(special_tokens)
        self.vocab = tuple(special_tokens[:1]) + tuple(chars) + tuple(special_tokens[1:])
        self.str_to_int = {s: i for i, s in enumerate(self.vocab)}
        self.int_to_str = {i: s for i, s in enumerate(self.vocab)}
        self.bos_id, self.eos_id = self.str_to_int['<s>'], self.str_to_int['</s>']
        self.pad_id, self.unk_id = self.str_to_int['<pad>'], self.str_to_int['<unk>']

    def __len__(self):
        return len(self.vocab)

    def encode(self, text, add_special_tokens=False):
        ids = [self.str_to_int.get(ch, self.unk_id) for ch in text]
        return [self.bos_id] + ids + [self.eos_id] if add_special_tokens else ids

    def decode(self, ids, ignore_special_tokens=False):
        if ignore_special_tokens:
            return ''.join(self.int_to_str[i] for i in ids if self.int_to_str[i] not in self.special_tokens)
        return ''.join(self.int_to_str.get(i, '<unk>') for i in ids)


# --------------------------------------------------------------------- model (cells 30-32)
class ImageEncoder(VisionTransformer):
    def __init__(self, config):
        super().__init__(
            img_size=config.img_size, patch_size=config.patch_size, in_chans=config.n_channel,
            embed_dim=config.n_embed, depth=config.n_layer, num_heads=config.n_head, mlp_ratio=4,
            qkv_bias=True, drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.0, embed_layer=PatchEmbed,
            num_classes=0, global_pool='', class_token=False,  # no classifier head
        )

    def forward(self, x):
        return self.forward_features(x)


class RMSNorm(nn.RMSNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)


class Linear(nn.Linear):
    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


@dataclass
class ModelConfig:
    img_size: Sequence[int]
    patch_size: Sequence[int]
    n_channel: int
    vocab_size: int
    block_size: int
    n_layer: int
    n_head: int
    n_embed: int
    pad_id: int
    dropout: float = 0.0
    bias: bool = True
    label_smoothing: float = 0.0


class TextDecoder(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.n_head = 2 * config.n_head
        self.tok_embed = nn.Embedding(config.vocab_size, config.n_embed)
        self.pos_embed = nn.Parameter(torch.Tensor(1, config.block_size, config.n_embed))
        self.dropout = nn.Dropout(config.dropout)
        self.sa_ln = RMSNorm(config.n_embed)
        self.sa_attn = nn.MultiheadAttention(config.n_embed, self.n_head, dropout=config.dropout, batch_first=True)
        self.cross_ln = RMSNorm(config.n_embed)
        self.cross_attn = nn.MultiheadAttention(config.n_embed, self.n_head, dropout=config.dropout, batch_first=True)
        self.ffn_ln = RMSNorm(config.n_embed)
        self.ffn = nn.Sequential(
            Linear(config.n_embed, 4 * config.n_embed, bias=config.bias), nn.GELU(),
            Linear(4 * config.n_embed, config.n_embed, bias=config.bias), nn.Dropout(config.dropout),
        )
        self.lm_head = Linear(config.n_embed, config.vocab_size)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: Tensor, xi: Tensor, targets: Tensor = None):
        b, t = x.size()
        res = self.dropout(self.tok_embed(x) + self.pos_embed[:, :t])
        mask = torch.triu(torch.ones((t, t), dtype=torch.bool, device=x.device), 1)
        query = self.sa_ln(res)
        res = res + self.sa_attn(query, query, query, attn_mask=mask)[0]
        res = res + self.cross_attn(self.cross_ln(res), xi, xi)[0]
        res = res + self.ffn(self.ffn_ln(res))
        if targets is None:
            return self.lm_head(res[:, [-1], :]).float(), None
        logits = self.lm_head(res).float()
        loss = F.cross_entropy(logits.flatten(end_dim=1), targets.flatten(), ignore_index=self.config.pad_id,
                               label_smoothing=self.config.label_smoothing)
        return logits, loss


class OCRModel(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.encoder = ImageEncoder(config)
        self.decoder = TextDecoder(config)

    def forward(self, img_tensor, input_tokens, targets_tokens=None):
        return self.decoder(input_tokens, self.encoder(img_tensor), targets_tokens)


# ---------------------------------------------------------------- data (cells 21, 63, 67)
class ResizePad(nn.Module):
    """Scales the image to the target height keeping its aspect ratio, then pads the right side with white.
    Only images wider than the target get squeezed horizontally."""
    def __init__(self, size=IMG_SIZE):
        super().__init__()
        self.size = tuple(size)

    def forward(self, img):
        h, w = self.size
        new_w = min(w, max(1, round(img.width * h / img.height)))
        canvas = Image.new('RGB', (w, h), (255, 255, 255))
        canvas.paste(img.resize((new_w, h), Image.BICUBIC), (0, 0))
        return canvas


class StrokeWidth(nn.Module):
    """Makes dark strokes on a light background thicker (MinFilter) or thinner (MaxFilter)."""
    def forward(self, img):
        return img.filter(random.choice([ImageFilter.MinFilter(3), ImageFilter.MaxFilter(3)]))


# PARSeq was pretrained with Normalize(0.5, 0.5), so the encoder expects inputs in [-1, 1]
normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])


def make_transforms(size=IMG_SIZE):
    """Train (augmented) and eval transforms for one input size. The size is passed in, not read from a global,
    because DataLoader workers on Windows re-import this module and would not see a changed global."""
    train = transforms.Compose([
        ResizePad(size),
        transforms.RandomApply([transforms.RandomAffine(degrees=3, translate=(0.03, 0.08), scale=(0.85, 1.05), shear=(-15, 15, -3, 3), fill=255)], p=0.8),
        transforms.RandomApply([transforms.ElasticTransform(alpha=25.0, sigma=5.0, fill=255)], p=0.3),
        transforms.RandomPerspective(distortion_scale=0.15, p=0.3, fill=255),
        transforms.RandomApply([StrokeWidth()], p=0.3),
        transforms.RandomApply([transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.03)], p=0.5),
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.3),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True), normalize,
    ])
    evaluate = transforms.Compose([
        ResizePad(size), transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True), normalize,
    ])
    return train, evaluate


train_transform, eval_transform = make_transforms()


class CsvDataset(torch.utils.data.Dataset):
    """Rows of khmer_ocr_dataset/<split>.csv; labels there are already cleaned like the notebook's clean_text."""
    def __init__(self, root, df, tokenizer, transform):
        self.paths = [os.path.join(root, f) for f in df['file_name']]
        self.texts = df['text'].astype(str).tolist()
        self.tokenizer, self.transform = tokenizer, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            img = self.transform(img.convert('RGB'))
        return {'img_tensor': img, 'token_ids': self.tokenizer.encode(self.texts[i], add_special_tokens=True)}


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, features):
        ids = [torch.as_tensor(f['token_ids']) for f in features]
        return {
            'img_tensor': torch.stack([f['img_tensor'] for f in features]),
            'input_ids': pad_sequence([t[:-1] for t in ids], batch_first=True, padding_value=self.pad_id),
            'target_ids': pad_sequence([t[1:] for t in ids], batch_first=True, padding_value=self.pad_id),
        }


# ------------------------------------------------------------------- evaluation (cell 68)
@torch.inference_mode()
def greedy_decode(model, imgs, tok, max_len=MAX_LEN + 1):
    """Decodes a whole batch at once, always taking the most likely next character."""
    xi = model.encoder(imgs)
    idx = torch.full((imgs.size(0), 1), tok.bos_id, dtype=torch.long, device=imgs.device)
    done = torch.zeros(imgs.size(0), dtype=torch.bool, device=imgs.device)
    for _ in range(max_len):
        next_id = model.decoder(idx, xi)[0][:, -1].argmax(dim=-1)
        next_id[done] = tok.pad_id
        idx = torch.cat([idx, next_id[:, None]], dim=1)
        done |= next_id == tok.eos_id
        if done.all():
            break
    return idx


@torch.inference_mode()
def beam_decode(model, imgs, tok, beam=5, len_alpha=0.0, max_len=MAX_LEN + 1):
    """Keeps the `beam` most likely partial texts per image instead of only the best next character.
    Finished texts are ranked by log-probability / length**len_alpha (0 = no length normalisation;
    higher values stop the search from preferring short outputs). beam=1 gives the same result as greedy_decode."""
    b, k = imgs.size(0), beam
    xi = model.encoder(imgs).repeat_interleave(k, dim=0)  # (b*k, patches, dim)
    seqs = torch.full((b * k, 1), tok.bos_id, dtype=torch.long, device=imgs.device)
    scores = torch.full((b, k), float('-inf'), device=imgs.device)
    scores[:, 0] = 0.0  # every beam starts identical, so only one may expand at the first step
    lengths = torch.zeros(b * k, device=imgs.device)  # tokens up to and including </s>
    done = torch.zeros(b * k, dtype=torch.bool, device=imgs.device)
    offset = (torch.arange(b, device=imgs.device) * k)[:, None]
    for _ in range(max_len):
        logp = model.decoder(seqs, xi)[0][:, -1].float().log_softmax(dim=-1)  # (b*k, vocab)
        logp[done] = float('-inf')
        logp[done, tok.pad_id] = 0.0  # a finished text can only be extended with free padding
        vocab = logp.size(-1)
        top, idx = (scores.view(-1, 1) + logp).view(b, k * vocab).topk(k, dim=1)
        src = (offset + idx // vocab).view(-1)
        next_id = (idx % vocab).view(-1)
        seqs = torch.cat([seqs[src], next_id[:, None]], dim=1)
        lengths = lengths[src] + (~done[src]).float()
        done = done[src] | (next_id == tok.eos_id)
        scores = top
        if done.all():
            break
    ranked = scores / lengths.view(b, k).clamp(min=1) ** len_alpha
    best = (offset[:, 0] + ranked.argmax(dim=1))
    return seqs[best]


def ids_to_text(ids, tok):
    if tok.eos_id in ids:
        ids = ids[:ids.index(tok.eos_id)]
    return tok.decode(ids, ignore_special_tokens=True)


COENG = chr(0x17D2)  # joins the next consonant as a subscript
KHMER_SIGNS = {chr(c) for c in range(0x17B6, 0x17D4)} | {chr(0x17DD)}  # dependent vowels and diacritics


def khmer_clusters(text):
    """Splits text into Khmer clusters: a base character with its COENG + subscript consonants and vowel/diacritic signs."""
    clusters, i = [], 0
    while i < len(text):
        j = i + 1
        while j < len(text) and (text[j - 1] == COENG or text[j] in KHMER_SIGNS):
            j += 1
        clusters.append(text[i:j])
        i = j
    return clusters


def khmer_words(text):
    """Splits text into words with khmer-nltk's segmenter (Khmer writes no spaces between words)."""
    import logging
    from khmernltk import word_tokenize  # imported here so training does not need it until a metric is computed
    logging.getLogger('khmer-nltk').setLevel(logging.WARNING)
    return [w for w in word_tokenize(text) if w.strip()]


def text_metrics(refs, preds):
    """CER per code point, CER per Khmer cluster, WER on segmented words, WER on spaces and exact-match accuracy."""
    table = {}  # every cluster or word -> one private-use character, so CER counts clusters (or words)
    as_units = lambda texts, split: [''.join(table.setdefault(c, chr(0xE000 + len(table))) for c in split(t)) for t in texts]
    return {
        'cer': jiwer.cer(refs, preds),
        'cluster_cer': jiwer.cer(as_units(refs, khmer_clusters), as_units(preds, khmer_clusters)),
        'wer': jiwer.cer(as_units(refs, khmer_words), as_units(preds, khmer_words)),
        # Khmer spaces mark phrase breaks, so this counts phrases rather than words; reported for reference only
        'space_wer': jiwer.cer(as_units(refs, str.split), as_units(preds, str.split)),
        'exact': sum(r == p for r, p in zip(refs, preds)) / len(refs),
    }


def predict(model, loader, tok, device, ctx, beam=1, len_alpha=0.0):
    model.eval()
    refs, preds = [], []
    for batch in loader:
        imgs = batch['img_tensor'].to(device, non_blocking=True)
        if beam == 1:
            with ctx:
                out = greedy_decode(model, imgs, tok)
            preds += [ids_to_text(p[1:].tolist(), tok) for p in out]
        else:
            # beams multiply the decoder's memory by `beam`; small chunks are much faster on a 4 GB GPU
            for chunk in imgs.split(max(1, 64 // beam)):
                with ctx:
                    out = beam_decode(model, chunk, tok, beam, len_alpha)
                preds += [ids_to_text(p[1:].tolist(), tok) for p in out]
        refs += [ids_to_text(t.tolist(), tok) for t in batch['target_ids']]
    model.train()
    return refs, preds


def save_atomic(obj, path):
    """Writes to a temporary file first, so an interruption mid-save never leaves a broken checkpoint."""
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


def param_groups(module, lr):
    """Weight decay only on weight matrices; norms, biases and embeddings are not decayed."""
    decay, no_decay = [], []
    for name, p in module.named_parameters():
        (no_decay if p.ndim < 2 or 'pos_embed' in name or 'tok_embed' in name else decay).append(p)
    return [{'params': decay, 'lr': lr, 'weight_decay': 0.05}, {'params': no_decay, 'lr': lr, 'weight_decay': 0.0}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--max-steps', type=int, default=0, help='stop each epoch after this many steps (smoke test)')
    ap.add_argument('--test-only', action='store_true')
    ap.add_argument('--gold', help='khmer_hw_ocr_v1.0_gold dir: train on its lines (mixed with --data and --synth), validate on its val')
    ap.add_argument('--gold-ratio', type=float, default=0.5, help='share of gold lines in each training batch')
    ap.add_argument('--synth', help='with --gold: synthetic lines from make_synth.py (images/ + labels.csv), mixed into training')
    ap.add_argument('--synth-ratio', type=float, default=0.25, help='share of synthetic lines in each training batch')
    ap.add_argument('--init', help='start from this checkpoint (e.g. model/PARSeq/runs/run2/best_hw_model.pt) instead of PARSeq')
    ap.add_argument('--img-width', type=int, default=IMG_SIZE[1])
    ap.add_argument('--lr-scale', type=float, default=1.0, help='multiplies the encoder/decoder learning rates')
    ap.add_argument('--beam', type=int, default=10,
                    help='beam width for the test; 10 was best on gold val, 1 = greedy. Validation during training stays greedy')
    ap.add_argument('--results', default='test_results.json', help='test: file name for the scores (predictions go next to it as .csv)')
    ap.add_argument('--len-alpha', type=float, default=1.0, help='beam search length normalisation (chosen on gold val: 1.0)')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log_file = open(os.path.join(args.out, 'train.log'), 'a', encoding='utf-8')

    def log(*parts):
        line = ' '.join(str(p) for p in parts)
        print(line, flush=True)
        log_file.write(line + '\n')
        log_file.flush()

    torch.manual_seed(168)
    random.seed(168)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.bfloat16 if device == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
    ctx = torch.amp.autocast(device_type='cuda', dtype=dtype) if device == 'cuda' else nullcontext()
    scaler = torch.amp.GradScaler('cuda', enabled=(device == 'cuda' and dtype == torch.float16))

    charset = open(os.path.join(args.data, 'charset.txt'), encoding='utf-8').read()
    tok = CharTokenizer(charset)
    read = lambda split: pd.read_csv(os.path.join(args.data, f'{split}.csv'), encoding='utf-8-sig',
                                     keep_default_na=False, dtype=str)  # a label can literally be "NA"
    train_df, valid_df, test_df = read('train'), read('validation'), read('test')
    hw_df, printed_df = train_df[train_df['source'] != 'printed'].copy(), train_df[train_df['source'] == 'printed'].copy()
    log(f'device {device} ({torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}), autocast {dtype}, '
        f'vocab {len(tok)}, handwriting train {len(hw_df)}, printed {len(printed_df)}, valid {len(valid_df)}, test {len(test_df)}')

    img_size = (IMG_SIZE[0], args.img_width)
    train_tf, eval_tf = make_transforms(img_size)
    data_root = args.data
    parts = [(hw_df, 1 - PRINTED_RATIO, 'handwriting'), (printed_df, PRINTED_RATIO, 'printed')]  # (rows, share of the draws, name)
    if args.gold:
        def read_gold(split):
            df = pd.read_csv(os.path.join(args.gold, split, 'metadata.csv'), encoding='utf-8-sig', keep_default_na=False, dtype=str)
            df['file_name'] = [os.path.join(args.gold, split, f) for f in df['file_name']]  # absolute, so one root fits both sets
            df['source'] = 'gold'
            return df
        gold_train, valid_df, test_df = read_gold('train'), read_gold('val'), read_gold('test')
        # training lines the model cannot learn: characters outside the vocabulary, or longer than the decoder's MAX_LEN
        ok = gold_train['text'].map(lambda t: len(t) <= MAX_LEN and all(c in tok.str_to_int for c in t))
        log(f'gold train {len(gold_train)} lines, dropped {(~ok).sum()} (unknown characters or > {MAX_LEN}), '
            f'val {len(valid_df)}, test {len(test_df)}')
        gold_train = gold_train[ok]
        data_root = ''
        for df, _, _ in parts:
            df['file_name'] = [os.path.join(args.data, f) for f in df['file_name']]
        # the old word/phrase data keeps its own hw:printed split and fills the rest of each batch
        synth_ratio = args.synth_ratio if args.synth else 0.0
        rest = 1 - args.gold_ratio - synth_ratio
        parts = [(gold_train, args.gold_ratio, 'gold')] + [(df, share * rest, name) for df, share, name in parts]
        if args.synth:
            synth = pd.read_csv(os.path.join(args.synth, 'labels.csv'), encoding='utf-8-sig', keep_default_na=False, dtype=str)
            synth['file_name'] = [os.path.join(args.synth, f) for f in synth['file_name']]
            ok = synth['text'].map(lambda t: 0 < len(t) <= MAX_LEN and all(c in tok.str_to_int for c in t))
            log(f'synthetic lines {ok.sum()} (dropped {(~ok).sum()})')
            parts.append((synth[ok], synth_ratio, 'synthetic'))
    log(f'input size {img_size}, training mix: ' + ', '.join(f'{name} {share:.0%}' for _, share, name in parts))

    collate = Collator(tok.pad_id)
    loader_kw = dict(num_workers=args.workers, collate_fn=collate, pin_memory=device == 'cuda',
                     persistent_workers=args.workers > 0)
    train_sets = [CsvDataset(data_root, df, tok, train_tf) for df, _, _ in parts]
    # Weight every sample so each part gets its share of the draws; one epoch sees each sample of the first part about once.
    weights = torch.cat([torch.full((len(ds),), share / len(ds)) for ds, (_, share, _) in zip(train_sets, parts)])
    sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=round(len(train_sets[0]) / parts[0][1]), replacement=True)
    train_loader = torch.utils.data.DataLoader(torch.utils.data.ConcatDataset(train_sets), batch_size=args.batch_size,
                                               sampler=sampler, drop_last=True, **loader_kw)
    valid_loader = torch.utils.data.DataLoader(CsvDataset(data_root, valid_df, tok, eval_tf), batch_size=64, **loader_kw)

    config = ModelConfig(img_size=img_size, patch_size=(4, 8), n_channel=3, vocab_size=len(tok), block_size=MAX_LEN + 2,
                         n_layer=12, n_head=3, n_embed=192, pad_id=tok.pad_id, dropout=0.1, bias=True, label_smoothing=0.1)
    model = OCRModel(config)
    ckpt = torch.hub.load_state_dict_from_url(PARSEQ_URL, map_location='cpu')
    enc = {k.split('encoder.', 1)[1]: v for k, v in ckpt.items() if k.startswith('encoder.')}
    grid = [s // p for s, p in zip(img_size, config.patch_size)]
    enc['pos_embed'] = resample_abs_pos_embed(enc['pos_embed'], new_size=grid, old_size=[8, 16], num_prefix_tokens=0)
    log('PARSeq encoder:', model.encoder.load_state_dict(enc))
    if args.init:
        # a whole trained model (encoder + decoder); its position grid is resampled if the input width changed
        sd = torch.load(args.init, map_location='cpu')
        old_grid = [s // p for s, p in zip(IMG_SIZE, config.patch_size)]
        sd['encoder.pos_embed'] = resample_abs_pos_embed(sd['encoder.pos_embed'], new_size=grid, old_size=old_grid, num_prefix_tokens=0)
        log(f'init from {args.init}:', model.load_state_dict(sd))
    model = model.to(device)
    log(f'parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')

    best_path, last_path = os.path.join(args.out, 'best_hw_model.pt'), os.path.join(args.out, 'last.pt')
    if not args.test_only:
        encoder_lr, decoder_lr = 3e-4 * args.lr_scale, 1e-3 * args.lr_scale
        optimizer = torch.optim.AdamW(param_groups(model.encoder, encoder_lr) + param_groups(model.decoder, decoder_lr), betas=(0.9, 0.95))
        steps_per_epoch = min(len(train_loader), args.max_steps or len(train_loader))
        scheduler = OneCycleLR(optimizer, max_lr=[g['lr'] for g in optimizer.param_groups], total_steps=args.epochs * steps_per_epoch,
                               pct_start=0.1, anneal_strategy='cos', final_div_factor=20)
        # EMA: a slowly moving average of the weights (about the last 1000 steps); it is what we validate and save
        ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
        start_epoch, start_step, start_loss, best_cer = 0, 0, 0.0, float('inf')
        if os.path.exists(last_path):
            state = torch.load(last_path, map_location=device)
            model.load_state_dict(state['model']); ema.load_state_dict(state['ema'])
            optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
            start_epoch, best_cer = state['epoch'], state['best_cer']
            start_step, start_loss = state.get('step', 0), state.get('total_loss', 0.0)  # older checkpoints: epoch ends only
            log(f'resumed after epoch {start_epoch}' + (f' + {start_step} steps' if start_step else '') + f', best val CER {best_cer:.4f}')
        log(f'steps per epoch {steps_per_epoch}, epochs {args.epochs}, batch {args.batch_size}')

        def save_state(epoch, done, total_loss):
            """Everything needed to continue: `epoch` full epochs plus `done` steps of the next one."""
            save_atomic({'model': model.state_dict(), 'ema': ema.state_dict(), 'optimizer': optimizer.state_dict(),
                         'scheduler': scheduler.state_dict(), 'epoch': epoch, 'step': done, 'total_loss': total_loss,
                         'best_cer': best_cer}, last_path)

        # Pausing: Ctrl+C, or create the file <out>/STOP (for runs in the background). The current step finishes,
        # the state is saved to last.pt, and rerunning the same command continues from that step.
        stop_file = os.path.join(args.out, 'STOP')
        if os.path.exists(stop_file):
            os.remove(stop_file)
        stop = {'requested': False}

        def on_sigint(signum, frame):
            stop['requested'] = True
            signal.signal(signal.SIGINT, signal.default_int_handler)  # a second Ctrl+C quits at once
            print('\nCtrl+C: saving after the current step (press again to quit without saving)', flush=True)
        signal.signal(signal.SIGINT, on_sigint)

        def pause_requested():
            stop['requested'] = stop['requested'] or os.path.exists(stop_file)
            return stop['requested']

        for epoch in range(start_epoch, args.epochs):
            resuming = epoch == start_epoch
            t0, done, total_loss = time.time(), start_step if resuming else 0, start_loss if resuming else 0.0
            model.train()
            try:
                for batch in (train_loader if done < steps_per_epoch else []):
                    imgs = batch['img_tensor'].to(device, non_blocking=True)
                    with ctx:
                        _, loss = model(imgs, batch['input_ids'].long().to(device), batch['target_ids'].long().to(device))
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    ema.update_parameters(model)
                    total_loss += loss.item()
                    done += 1
                    if done >= steps_per_epoch or pause_requested():
                        break
                if pause_requested():
                    raise KeyboardInterrupt
                refs, preds = predict(ema.module, valid_loader, tok, device, ctx)
            except (Exception, KeyboardInterrupt) as e:  # KeyboardInterrupt is not an Exception subclass
                # Ctrl+C also stops the DataLoader workers, so the main process may see a worker error instead
                if not pause_requested() and not isinstance(e, KeyboardInterrupt):
                    raise
                save_state(epoch, done, total_loss)
                log(f'paused in epoch {epoch + 1} after {done}/{steps_per_epoch} steps; saved to {last_path}. '
                    f'Run the same command to continue.')
                os._exit(0)  # skip waiting on the (already stopped) DataLoader workers
            val = text_metrics(refs, preds)
            msg = (f'epoch {epoch + 1:2d}/{args.epochs}: train loss {total_loss / steps_per_epoch:.4f}, val CER {val["cer"]:.4f}, '
                   f'cluster CER {val["cluster_cer"]:.4f}, WER {val["wer"]:.4f}, exact {val["exact"]:.1%}, {time.time() - t0:.0f}s')
            if val['cer'] < best_cer:
                best_cer = val['cer']
                save_atomic(ema.module.state_dict(), best_path)  # same keys as the notebook's model
                msg += '  <- saved'
            log(msg)
            save_state(epoch + 1, 0, 0.0)
            if device == 'cuda' and epoch == start_epoch:
                log(f'peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB')

    if args.gold and not args.test_only:
        log('gold: test skipped. Pick the model on val, then score test once with --test-only.')
        return

    # ---- test: each source scored separately (gold: also split by legibility)
    model.load_state_dict(torch.load(best_path, map_location=device))
    results, rows = {}, []
    groups = list(test_df.groupby('source'))
    if args.gold:
        groups += [(f'gold, {name}', df) for name, df in test_df.groupby('legibility')]
    for source, df in groups:
        loader = torch.utils.data.DataLoader(CsvDataset(data_root, df, tok, eval_tf), batch_size=64, **loader_kw)
        refs, preds = predict(model, loader, tok, device, ctx, args.beam, args.len_alpha)
        m = results[source] = {**text_metrics(refs, preds), 'n': len(refs)}
        log(f'\nTEST {source} ({len(refs)}): CER {m["cer"]:.4f}, cluster CER {m["cluster_cer"]:.4f}, WER {m["wer"]:.4f} '
            f'(on spaces {m["space_wer"]:.4f}), exact {m["exact"]:.1%}')
        if not source.startswith('gold, '):  # the legibility groups repeat the gold rows
            rows += [{'source': source, 'file_name': f, 'ref': r, 'pred': p} for f, r, p in zip(df['file_name'], refs, preds)]
        for r, p in list(zip(refs, preds))[:10]:
            log('  pred:', p, '\n  ref: ', r)
    json.dump(results, open(os.path.join(args.out, args.results), 'w'), indent=2)
    # kept so a new metric can be computed later without decoding test again
    pd.DataFrame(rows).to_csv(os.path.join(args.out, os.path.splitext(args.results)[0] + '.csv'), index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
