"""Reads Khmer handwriting from your own images with the final model.

Each image should contain ONE cropped line, phrase or word of text (not a whole page), roughly horizontal.

usage (from the repo root):
  python src/predict.py my_line.png                      # one image
  python src/predict.py photos/                          # every image in a folder
  python src/predict.py photos/ --out results.csv        # also save the results
  python src/predict.py img.jpg --beam 1                 # greedy decoding (faster, slightly less accurate)
"""
import argparse, csv, glob, os, sys

import torch
from PIL import Image

import train_local as T

HERE = os.path.dirname(os.path.abspath(__file__))  # src/
ROOT = os.path.dirname(HERE)
FINAL_MODEL = os.path.join(ROOT, 'model', 'PARSeq', 'runs', 'gold512_e80', 'best_hw_model.pt')
IMAGE_TYPES = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp')


def load_model(model_path, charset_path, img_width, device):
    tok = T.CharTokenizer(open(charset_path, encoding='utf-8').read())
    size = (T.IMG_SIZE[0], img_width)
    config = T.ModelConfig(img_size=size, patch_size=(4, 8), n_channel=3, vocab_size=len(tok), block_size=T.MAX_LEN + 2,
                           n_layer=12, n_head=3, n_embed=192, pad_id=tok.pad_id, dropout=0.1, bias=True, label_smoothing=0.1)
    model = T.OCRModel(config).to(device).eval()
    model.load_state_dict(torch.load(model_path, map_location=device))
    return model, tok, T.make_transforms(size)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inputs', nargs='+', help='image files and/or folders of images')
    ap.add_argument('--model', default=FINAL_MODEL)
    ap.add_argument('--charset', default=os.path.join(HERE, 'charset.txt'))
    ap.add_argument('--img-width', type=int, default=512, help="the model's input width (512 for the final model)")
    ap.add_argument('--beam', type=int, default=10, help='beam width; 1 = greedy')
    ap.add_argument('--out', help='optional CSV file for the results')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')

    paths = []
    for p in args.inputs:
        if os.path.isdir(p):
            paths += sorted(f for f in glob.glob(os.path.join(p, '*')) if f.lower().endswith(IMAGE_TYPES))
        else:
            paths.append(p)
    if not paths:
        sys.exit('no images found')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, tok, eval_tf = load_model(args.model, args.charset, args.img_width, device)
    ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else torch.autocast('cpu', enabled=False)

    results = []
    for start in range(0, len(paths), 16):
        batch_paths = paths[start:start + 16]
        imgs = []
        for p in batch_paths:
            with Image.open(p) as im:
                imgs.append(eval_tf(im.convert('RGB')))
        batch = torch.stack(imgs).to(device)
        with torch.inference_mode(), ctx:
            if args.beam == 1:
                out = list(T.greedy_decode(model, batch, tok))
            else:
                # chunks can decode to different lengths, so they are kept as separate rows instead of one tensor
                out = [ids for chunk in batch.split(max(1, 64 // args.beam)) for ids in T.beam_decode(model, chunk, tok, args.beam, 1.0)]
        for p, ids in zip(batch_paths, out):
            text = T.ids_to_text(ids[1:].tolist(), tok)
            results.append((p, text))
            print(f'{os.path.basename(p)}\t{text}', flush=True)

    if args.out:
        with open(args.out, 'w', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerows([('file', 'text')] + results)
        print(f'saved {len(results)} results to {args.out}')


if __name__ == '__main__':
    main()
