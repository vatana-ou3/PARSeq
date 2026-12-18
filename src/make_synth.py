"""Renders synthetic Khmer text-line images for training: real Khmer text (Wikipedia) in many Khmer fonts,
with extra lines full of numbers, brackets and punctuation, on paper-like backgrounds.

Text is shaped with HarfBuzz (correct subscript stacking and vowel placement; Pillow on Windows has no Khmer
shaping) and drawn with FreeType. Labels get the same cleaning as the notebook's clean_text. Lines that share
any 20-character piece of text with the gold val/test sets are dropped, so nothing leaks into evaluation.

usage (from the repo root):
  python src/make_synth.py --wiki dataset/kmwiki/km_wiki.parquet --charset src/charset.txt \
      --gold dataset/khmer_hw_ocr_v1.0_gold --out dataset/synth20k --n 20000
  python src/make_synth.py ... --list-fonts      # only check which fonts shape Khmer correctly
  add --audit-model model/PARSeq/runs/gold512_e80/best_hw_model.pt to drop fonts the trained model cannot read at all
  (wrong glyph mappings, unreadable decorative shapes)
Output: <out>/images/*.png and <out>/labels.csv (file_name, text, source, font).
"""
import argparse, glob, os, random, re, sys, unicodedata

import numpy as np
import pandas as pd
import freetype
import uharfbuzz as hb
from PIL import Image

from train_local import MAX_LEN, khmer_clusters

# ---- the notebook's clean_text (cell MRnB766FyTKr), so synthetic labels match the real ones
ZERO_WIDTH = [chr(0x200B), chr(0x200C), chr(0x200D), chr(0xFEFF)]
SUBSCRIPT_DA = chr(0x17D2) + chr(0x178A)  # ្ដ
SUBSCRIPT_TA = chr(0x17D2) + chr(0x178F)  # ្ត
_CLEAN_MAP = str.maketrans({
    **dict.fromkeys(ZERO_WIDTH),
    '“': '"', '”': '"', '«': '"', '»': '"', '‘': "'", '’': "'",
    '–': '-', '—': '-', '−': '-', '…': '...',
})


def clean_text(text):
    text = unicodedata.normalize('NFC', text).translate(_CLEAN_MAP)
    text = text.replace(SUBSCRIPT_DA, SUBSCRIPT_TA)
    return ' '.join(text.split())


KHMER_DIGITS = str.maketrans('0123456789', '០១២៣៤៥៦៧៨៩')
COENG = chr(0x17D2)


def is_khmer(c):
    return '\u1780' <= c <= '\u17ff'


def is_combining(c):
    """Khmer dependent vowels, signs and COENG: they need a base character before them."""
    return '\u17b4' <= c <= '\u17d3' or c == '\u17dd'


def well_formed(text):
    """No word starts with a combining sign (fonts draw a dotted circle there, which is not in the label)
    and no word ends with a COENG that has no consonant after it."""
    for word in re.split(r'[ ()\[\]]+', text):
        if word and (is_combining(word[0]) or word[-1] == COENG):
            return False
    return True


# ------------------------------------------------------------------------------- fonts
class Font:
    """One font file: HarfBuzz for shaping, FreeType for drawing the shaped glyphs."""
    def __init__(self, path):
        self.path = path
        face = hb.Face(hb.Blob.from_file_path(path))
        self.upem = face.upem
        self.hb_font = hb.Font(face)
        self.ft = freetype.Face(path)

    def covers(self, text):
        return all(self.ft.get_char_index(ord(c)) for c in set(text) if c != ' ')

    def shape(self, text):
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self.hb_font, buf, {})
        return buf.glyph_infos, buf.glyph_positions

    def shapes_khmer(self):
        """True if the font has real Khmer OpenType support: COENG + consonant must become a subscript glyph,
        not a visible COENG sign followed by a full consonant."""
        probe = '\u1780\u17d2\u1780\u179f\u17d2\u178f\u17d2\u179a\u17b8'  # ក្ក ស្ត្រី
        if not self.covers(probe + '0123456789()'):
            return False
        infos, _ = self.shape(probe)
        coeng_gid = self.ft.get_char_index(ord(COENG))
        ka_gid = self.ft.get_char_index(0x1780)
        gids = [i.codepoint for i in infos]
        return coeng_gid not in gids and gids[:2] != [ka_gid, ka_gid] and len(gids) < len(probe)

    def digits_and_spaces_ok(self):
        """Rejects fonts whose Khmer digits are really Latin digits (label ១៩ but image 19) and fonts that
        draw a visible mark for a space (some show spaces as underscores)."""
        for d in range(10):
            khmer = self.render(chr(0x17E0 + d), 48)
            latin = self.render(chr(0x30 + d), 48)
            if khmer is None or (latin is not None and khmer.shape == latin.shape and np.abs(khmer - latin).max() < 0.1):
                return False
        # a space must leave a visible gap between two words (some fonts draw underscores there via shaping)
        ink = self.render('ក ក', 48)
        empty = (ink.max(axis=0) < 0.05).astype(np.int8)
        longest_gap = max((len(run) for run in ''.join(map(str, empty)).split('0')), default=0)
        return longest_gap >= 3

    def render(self, text, size):
        """Grey-scale ink coverage (0..1) of the shaped text, cropped to the ink."""
        self.ft.set_pixel_sizes(0, size)
        scale = size / self.upem
        infos, positions = self.shape(text)
        width = int(sum(p.x_advance for p in positions) * scale) + 3 * size
        canvas = np.zeros((4 * size, width), dtype=np.float32)
        baseline, x = 2 * size, size
        for info, pos in zip(infos, positions):
            self.ft.load_glyph(info.codepoint, freetype.FT_LOAD_RENDER)
            g = self.ft.glyph
            bm = g.bitmap
            if bm.width and bm.rows:
                a = np.array(bm.buffer, dtype=np.uint8).reshape(bm.rows, bm.pitch)[:, :bm.width] / 255.0
                left = int(round(x + pos.x_offset * scale + g.bitmap_left))
                top = int(round(baseline - pos.y_offset * scale - g.bitmap_top))
                y0, x0 = max(top, 0), max(left, 0)
                y1, x1 = min(top + bm.rows, canvas.shape[0]), min(left + bm.width, canvas.shape[1])
                if y1 > y0 and x1 > x0:
                    region = canvas[y0:y1, x0:x1]
                    np.maximum(region, a[y0 - top:y1 - top, x0 - left:x1 - left], out=region)
            x += pos.x_advance * scale
        ys, xs = np.nonzero(canvas > 0.05)
        if len(ys) == 0:
            return None
        return canvas[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


# Found by eye on contact sheets of every font (one probe line each). Wrong glyph shapes, Latin digits in the Khmer
# digit slots, underscores or dotted circles instead of spaces/glyphs, or unreadably decorative. The automatic checks
# catch some of these too; listing them keeps the result independent of those checks' thresholds.
BLOCKLIST = {
    'AngTasom.ttf', 'KhmerEng.ttf', 'iKampuchea002 KhmerFeeling.ttf', 'AKBALTHOM Korea.TTF', 'AKbalthom Seoul.ttf',
    'AKBALTHOM TNRB.TTF', 'KhmerDLStation TNRB.ttf', 'kh itsupport4kh.ttf', 'Kh CN Star.ttf', 'Kh SN Beysach.ttf',
    'Mo5V56di.ttf', 'Mo5V56xs.ttf', 'Mo5V56do.ttf', 'kmSBBICsf.ttf', 'Khmer-Pen Teu.ttf',
    'Khmer Rotanak Angkor Demo 02.ttf', 'Khmer SN Kampongcham.ttf', 'Kh SomborPreyKok - Bunly (beta).ttf',
    'Kh SN Preytakoy.ttf', 'KhmerMusic.ttf', 'kMons40spcV2E3s.ttf',
}


def load_fonts(font_dir):
    fonts = []
    for path in sorted(set(glob.glob(os.path.join(font_dir, '*.ttf')) + glob.glob(os.path.join(font_dir, '*.otf')))):
        try:
            f = Font(path)
            if f.shapes_khmer() and f.digits_and_spaces_ok():
                fonts.append(f)
        except Exception:
            pass  # unreadable or exotic font files
    return fonts


# -------------------------------------------------------------------------------- text
def wiki_lines(wiki_path, charset, rng, n_needed):
    """Random line-sized pieces of Wikipedia text, cut at spaces (or between clusters), only known characters."""
    texts = pd.read_parquet(wiki_path, columns=['text'])['text'].tolist()
    rng.shuffle(texts)
    out = []
    for article in texts:
        for para in article.split('\n'):
            para = clean_text(para)
            if len(para) < 15:
                continue
            clusters = khmer_clusters(para)  # cut only between clusters, so no piece starts with an orphan sign
            i = 0
            while i < len(clusters) and len(out) < n_needed:
                target = int(np.clip(rng.gauss(36, 12), 8, MAX_LEN - 10))
                j, length = i, 0
                while j < len(clusters) and length + len(clusters[j]) <= target:
                    length += len(clusters[j])
                    j += 1
                j = max(j, i + 1)
                spaces = [k for k in range(i + 1, j) if clusters[k] == ' ']
                if j < len(clusters) and spaces and spaces[-1] - i > (j - i) // 2:
                    j = spaces[-1]  # prefer ending at a space when one is near the end
                piece = ''.join(clusters[i:j]).strip()
                i = j
                if (len(piece) >= 6 and well_formed(piece) and all(c in charset for c in piece)
                        and sum(map(is_khmer, piece)) >= 0.7 * len(piece.replace(' ', ''))):
                    out.append(piece)
            if len(out) >= n_needed:
                return out
    return out


UNITS = ['ឆ្នាំ', 'ខែ', 'ថ្ងៃ', 'នាក់', 'គីឡូម៉ែត្រ', 'ម៉ែត្រ', 'ដុល្លារ', 'រៀល', 'ម៉ោង', 'ភាគរយ', 'លាន', 'ពាន់', 'គ្រាប់', 'ដង', 'គីឡូក្រាម']


def number_line(rng, words):
    """A line built around numbers: ranges in brackets, list numbering, dates, percentages, decimals."""
    n = lambda lo=0, hi=999: str(rng.randint(lo, hi))
    w = lambda: rng.choice(words)
    unit = rng.choice(UNITS)
    a = rng.randint(1, 900)
    patterns = [
        lambda: f'{w()} ({a} - {a + rng.randint(1, 500)} {unit})',
        lambda: f'+ {w()} ({n()} - {n(100, 2000)} {unit})',
        lambda: f'{n(1, 9)}.{n(1, 9)}. {w()}',
        lambda: f'{n(1, 20)}. {w()} {w()}',
        lambda: f'{w()} {n(1, 31)}/{n(1, 12)}/{n(1950, 2030)}',
        lambda: f'{w()} ឆ្នាំ {n(1900, 2030)} {w()}',
        lambda: f'{w()} {n(1, 99)}% {w()}',
        lambda: f'{w()} {n()}.{n(0, 99)} {unit}',
        lambda: f'{w()} {n(1000, 99999)} {unit} ។',
        lambda: f'({n(1, 9)}) {w()} {n()} {unit}',
        lambda: f'ទី {n(1, 50)} {w()} ({n(1, 9)}.{n(1, 9)})',
        lambda: f'{w()} = {n()} + {n()}',
    ]
    line = clean_text(rng.choice(patterns)())
    if rng.random() < 0.4:
        line = line.translate(KHMER_DIGITS)
    return line[:MAX_LEN].strip()


def leak_windows(gold_dir, k=20):
    """Every k-character piece of the gold val and test labels."""
    windows = set()
    for split in ('val', 'test'):
        df = pd.read_csv(os.path.join(gold_dir, split, 'metadata.csv'), encoding='utf-8-sig', keep_default_na=False, dtype=str)
        for t in df['text']:
            t = clean_text(t)
            windows.update(t[i:i + k] for i in range(max(1, len(t) - k + 1)))
    return windows


def leaks(text, windows, k=20):
    return any(text[i:i + k] in windows for i in range(max(1, len(text) - k + 1)))


# -------------------------------------------------------------------------------- image
def compose(ink, rng):
    """Puts the ink mask on a paper-like background: off-white with noise, sometimes ruled lines, dark ink."""
    h, w = ink.shape
    pad_y, pad_x = rng.randint(4, max(5, h // 3)), rng.randint(6, max(7, h // 2))
    H, W = h + 2 * pad_y, w + 2 * pad_x
    # white, grey or cream paper: one brightness plus a slight warm tint, not a random colour per channel
    level, warmth = rng.uniform(215, 255), rng.uniform(0, 12)
    paper = np.clip(np.array([level, level - warmth / 3, level - warmth], dtype=np.float32), 0, 255)
    bg = np.ones((H, W, 3), dtype=np.float32) * paper
    bg += np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(0, 6), (H, W, 1))
    if rng.random() < 0.35:  # notebook ruling under the text
        line_rgb = np.array([rng.uniform(120, 200), rng.uniform(150, 210), rng.uniform(190, 240)], dtype=np.float32)
        for y in {pad_y + h - rng.randint(0, max(1, h // 4)), pad_y + h + rng.randint(2, max(3, pad_y))}:
            if 0 <= y < H:
                bg[y, :] = line_rgb
    alpha = np.zeros((H, W, 1), dtype=np.float32)
    alpha[pad_y:pad_y + h, pad_x:pad_x + w, 0] = ink
    ink_rgb = rng.choice([np.array([20, 20, 20]), np.array([25, 35, 110]), np.array([40, 40, 60]),
                          np.array([rng.uniform(0, 70)] * 3)]).astype(np.float32)
    img = bg * (1 - alpha) + ink_rgb * alpha
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def audit_fonts(fonts, samples, ckpt, img_width, charset_path, rng):
    """Reads a few rendered sample lines per font with a trained model and returns {font path: CER}.
    Fonts with wrong glyph mappings or unreadable decorative shapes get a very high CER."""
    import torch
    import train_local as T
    tok = T.CharTokenizer(open(charset_path, encoding='utf-8').read())
    size = (T.IMG_SIZE[0], img_width)
    config = T.ModelConfig(img_size=size, patch_size=(4, 8), n_channel=3, vocab_size=len(tok), block_size=MAX_LEN + 2,
                           n_layer=12, n_head=3, n_embed=192, pad_id=tok.pad_id, dropout=0.1, bias=True, label_smoothing=0.1)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = T.OCRModel(config).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device))
    eval_tf = T.make_transforms(size)[1]
    ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else torch.autocast('cpu', enabled=False)
    digit_probes = ['០១២៣៤៥៦៧៨៩', '១៩៧៥ ២០២៦ ៣៤៥', '(១២ - ៣៤៥)']  # Khmer digits only
    cers, latin_digits = {}, {}
    for font in fonts:
        texts = [t for t in samples if font.covers(t)][:16]
        if not texts:
            cers[font.path], latin_digits[font.path] = 1.0, 1.0
            continue
        texts += digit_probes
        imgs = [compose(font.render(t, 48), rng) for t in texts]
        batch = torch.stack([eval_tf(im.convert('RGB')) for im in imgs]).to(device)
        with ctx:
            out = T.greedy_decode(model, batch, tok)
        preds = [T.ids_to_text(p[1:].tolist(), tok) for p in out]
        n = len(digit_probes)
        cers[font.path] = T.text_metrics(texts[:-n], preds[:-n])['cer']
        # a font that draws Latin shapes in the Khmer digit slots is read as Latin digits
        read = ''.join(preds[-n:])
        latin_digits[font.path] = sum(c.isascii() and c.isdigit() for c in read) / max(1, sum(c.isdigit() for c in read))
    return cers, latin_digits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wiki', required=True)
    ap.add_argument('--charset', required=True)
    ap.add_argument('--gold', required=True, help='gold dataset dir: its val/test text is kept out of the synthetic lines')
    ap.add_argument('--out')
    ap.add_argument('--n', type=int, default=20000)
    ap.add_argument('--number-share', type=float, default=0.3)
    ap.add_argument('--font-dir', default=r'C:\Windows\Fonts')
    ap.add_argument('--seed', type=int, default=168)
    ap.add_argument('--list-fonts', action='store_true')
    ap.add_argument('--audit-model', help='trained checkpoint that reads sample lines per font; unreadable fonts are dropped')
    ap.add_argument('--audit-width', type=int, default=512, help="the audit model's input width")
    ap.add_argument('--audit-max-cer', type=float, default=0.4,
                    help='about the 90th percentile; above it are mostly heavy display fonts that look nothing like handwriting')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    fonts = load_fonts(args.font_dir)
    print(f'{len(fonts)} fonts shape Khmer correctly, with real Khmer digits and blank spaces')

    charset = set(open(args.charset, encoding='utf-8').read()) | {' '}
    windows = leak_windows(args.gold)
    n_numbers = int(args.n * args.number_share)
    plain = wiki_lines(args.wiki, charset, rng, args.n * 2)  # extra, for words and for lines dropped later
    words = [w for line in plain for w in line.split(' ') if 2 <= len(w) <= 15 and well_formed(w)]
    print(f'{len(plain)} Wikipedia lines, {len(words)} words for number templates')

    if args.audit_model:
        samples = plain[-8:] + [number_line(rng, words) for _ in range(8)]
        cers, latin = audit_fonts(fonts, samples, args.audit_model, args.audit_width, args.charset, rng)
        audit = pd.DataFrame({'font': list(cers), 'cer': list(cers.values()), 'latin_digits': [latin[p] for p in cers]})
        audit = audit.sort_values('cer')
        print(f'font audit CER: median {audit.cer.median():.3f}, p90 {audit.cer.quantile(0.9):.3f}, max {audit.cer.max():.3f}')
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            audit.to_csv(os.path.join(args.out, 'font_audit.csv'), index=False)
        bad = set(audit.font[(audit.cer > args.audit_max_cer) | (audit.latin_digits > 0.5)])
        fonts = [f for f in fonts if f.path not in bad]
        print(f'{len(fonts)} fonts kept (audit CER <= {args.audit_max_cer}, Khmer digits not read as Latin)')
    fonts = [f for f in fonts if os.path.basename(f.path) not in BLOCKLIST]
    if args.list_fonts:
        print('\n'.join(os.path.basename(f.path) for f in fonts))
        return
    rng.shuffle(plain)
    texts = plain[:args.n - n_numbers] + [number_line(rng, words) for _ in range(n_numbers)]
    texts = [t for t in texts if t and well_formed(t) and all(c in charset for c in t)]
    dropped = sum(leaks(t, windows) for t in texts)
    texts = [t for t in texts if not leaks(t, windows)]
    print(f'dropped {dropped} lines sharing text with gold val/test; rendering {len(texts)}')

    os.makedirs(os.path.join(args.out, 'images'), exist_ok=True)
    rows = []
    for i, text in enumerate(texts):
        for _ in range(8):  # a font may lack a glyph (e.g. Khmer digits); try another
            font = rng.choice(fonts)
            if font.covers(text):
                break
        else:
            continue
        ink = font.render(text, rng.randint(36, 60))
        if ink is None:
            continue
        name = f'images/synth_{i:06d}.png'
        compose(ink, rng).save(os.path.join(args.out, name))
        rows.append({'file_name': name, 'text': text, 'source': 'synth', 'font': os.path.basename(font.path)})
        if (i + 1) % 2000 == 0:
            print(f'  {i + 1}/{len(texts)}', flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.out, 'labels.csv'), index=False, encoding='utf-8-sig')
    print(f'wrote {len(rows)} images to {args.out}')


if __name__ == '__main__':
    main()
