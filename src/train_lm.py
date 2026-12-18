"""Stage 1 of decoder text pretraining: teaches the decoder Khmer spelling from text alone (Khmer Wikipedia).

Starts from a trained model (run 2), keeps its encoder and the decoder's cross-attention frozen, and trains the
rest of the decoder to predict the next character. The image input is the encoder's output for a blank white
image, so the decoder sees a realistic "nothing here" picture. The result is a full model file with the same keys
as every other checkpoint, for stage 2:  train_local.py ... --init model/PARSeq/runs/lm/lm_init.pt

usage (from the repo root):
  python src/train_lm.py --wiki dataset/kmwiki/km_wiki.parquet --charset src/charset.txt \
      --gold dataset/khmer_hw_ocr_v1.0_gold --init model/PARSeq/runs/run2/best_hw_model.pt --out model/PARSeq/runs/lm
Creating <out>/STOP pauses after the current step (state saved); rerunning the same command continues.
"""
import argparse, math, os, random, sys, time

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import train_local as T
from make_synth import leak_windows, leaks, wiki_lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wiki', required=True)
    ap.add_argument('--charset', required=True)
    ap.add_argument('--gold', required=True, help='gold dataset dir: val/test text is kept out, val images check stage 1')
    ap.add_argument('--init', required=True, help='trained 64x256 model to start from (run 2)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--max-steps', type=int, default=0, help='stop after this many steps (smoke test)')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    os.makedirs(args.out, exist_ok=True)
    log_file = open(os.path.join(args.out, 'train.log'), 'a', encoding='utf-8')

    def log(*parts):
        line = ' '.join(str(p) for p in parts)
        print(line, flush=True)
        log_file.write(line + '\n')
        log_file.flush()

    torch.manual_seed(168)
    rng = random.Random(168)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else torch.autocast('cpu', enabled=False)
    tok = T.CharTokenizer(open(args.charset, encoding='utf-8').read())

    # ---- text: all of Khmer Wikipedia as cleaned line-sized pieces, minus anything overlapping gold val/test
    t0 = time.time()
    charset = set(open(args.charset, encoding='utf-8').read()) | {' '}
    lines = wiki_lines(args.wiki, charset, rng, 10 ** 7)
    windows = leak_windows(args.gold)
    n_all = len(lines)
    lines = [t for t in lines if not leaks(t, windows)]
    rng.shuffle(lines)
    n_hold = max(1000, len(lines) // 100)
    # compact storage: one int16 array per line
    encode = lambda t: np.asarray(tok.encode(t, add_special_tokens=True), dtype=np.int16)
    held = [encode(t) for t in lines[:n_hold]]
    train = [encode(t) for t in lines[n_hold:]]
    n_chars = sum(len(t) for t in lines)
    log(f'text: {n_all} lines, dropped {n_all - len(lines)} overlapping gold val/test, {n_chars / 1e6:.1f}M characters; '
        f'train {len(train)}, held out {len(held)} ({time.time() - t0:.0f}s)')
    del lines

    # ---- model: run 2 at 64x256; encoder and cross-attention frozen
    config = T.ModelConfig(img_size=T.IMG_SIZE, patch_size=(4, 8), n_channel=3, vocab_size=len(tok), block_size=T.MAX_LEN + 2,
                           n_layer=12, n_head=3, n_embed=192, pad_id=tok.pad_id, dropout=0.1, bias=True, label_smoothing=0.0)
    model = T.OCRModel(config).to(device)
    log('init from', args.init, model.load_state_dict(torch.load(args.init, map_location=device)))
    frozen = ['encoder.', 'decoder.cross_attn.', 'decoder.cross_ln.']
    for name, p in model.named_parameters():
        p.requires_grad = not any(name.startswith(f) for f in frozen)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    log(f'trainable: {sum(p.numel() for _, p in trainable) / 1e6:.2f}M parameters '
        f'({", ".join(sorted({n.split(".")[1] for n, _ in trainable}))})')

    # the encoder's view of a blank white page, computed once
    blank = T.eval_transform(T.Image.new('RGB', (T.IMG_SIZE[1], T.IMG_SIZE[0]), (255, 255, 255))).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad(), ctx:
        blank_xi = model.encoder(blank).float()  # (1, patches, dim)

    def batches(data, shuffle):
        order = list(range(len(data)))
        if shuffle:
            rng.shuffle(order)
        for i in range(0, len(order), args.batch_size):
            ids = [torch.from_numpy(data[j].astype(np.int64)) for j in order[i:i + args.batch_size]]
            yield (pad_sequence([t[:-1] for t in ids], batch_first=True, padding_value=tok.pad_id).to(device),
                   pad_sequence([t[1:] for t in ids], batch_first=True, padding_value=tok.pad_id).to(device))

    @torch.no_grad()
    def held_out():
        """Loss and next-character accuracy on held-out text (blank image)."""
        model.eval()
        loss_sum, correct, count = 0.0, 0, 0
        for x, y in batches(held, shuffle=False):
            with ctx:
                logits, loss = model.decoder(x, blank_xi.expand(x.size(0), -1, -1), y)
            mask = y != tok.pad_id
            loss_sum += loss.item() * mask.sum().item()
            correct += ((logits.argmax(-1) == y) & mask).sum().item()
            count += mask.sum().item()
        model.train()
        return loss_sum / count, correct / count

    # ---- optimisation
    decay = [p for n, p in trainable if p.ndim >= 2 and 'embed' not in n]
    no_decay = [p for n, p in trainable if not (p.ndim >= 2 and 'embed' not in n)]
    optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.05}, {'params': no_decay, 'weight_decay': 0.0}],
                                  lr=args.lr, betas=(0.9, 0.95))
    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    total = args.max_steps or args.epochs * steps_per_epoch
    warmup = min(200, total // 10)
    lr_at = lambda s: args.lr * min(1.0, (s + 1) / max(1, warmup)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    state_path, stop_file = os.path.join(args.out, 'state.pt'), os.path.join(args.out, 'STOP')
    step, start_epoch = 0, 0
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location=device)
        model.load_state_dict(st['model']); optimizer.load_state_dict(st['optimizer'])
        step, start_epoch = st['step'], st['epoch']
        log(f'resumed at epoch {start_epoch}, step {step}')
    if os.path.exists(stop_file):
        os.remove(stop_file)

    loss0, acc0 = held_out()
    log(f'held-out text before: loss {loss0:.3f}, next-char accuracy {acc0:.1%}')
    log(f'{steps_per_epoch} steps per epoch, {total} steps, batch {args.batch_size}')
    model.train()
    model.encoder.eval()  # frozen; no dropout there
    for epoch in range(start_epoch, args.epochs):
        t0, run_loss, n = time.time(), 0.0, 0
        for x, y in batches(train, shuffle=True):
            for g in optimizer.param_groups:
                g['lr'] = lr_at(step)
            with ctx:
                _, loss = model.decoder(x, blank_xi.expand(x.size(0), -1, -1), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            run_loss, n = run_loss + loss.item(), n + 1
            if step % 500 == 0:
                log(f'  step {step}/{total}: train loss {run_loss / n:.3f}, {time.time() - t0:.0f}s')
            if os.path.exists(stop_file) or step >= total:
                break
        loss1, acc1 = held_out()
        log(f'epoch {epoch + 1}: held-out loss {loss1:.3f}, next-char accuracy {acc1:.1%} (before: {acc0:.1%}), {time.time() - t0:.0f}s')
        finished = not os.path.exists(stop_file)  # a pause mid-epoch repeats that epoch's remaining data on resume
        T.save_atomic({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step,
                       'epoch': epoch + 1 if finished else epoch}, state_path)
        if os.path.exists(stop_file):
            log('paused; rerun the same command to continue')
            return
        if step >= total:
            break

    T.save_atomic(model.state_dict(), os.path.join(args.out, 'lm_init.pt'))
    log('saved', os.path.join(args.out, 'lm_init.pt'))

    # ---- check (b): does it still read handwriting from images? gold val, greedy, 64x256 (run 2's own setting)
    import pandas as pd
    df = pd.read_csv(os.path.join(args.gold, 'val', 'metadata.csv'), encoding='utf-8-sig', keep_default_na=False, dtype=str)
    df['file_name'] = [os.path.join(args.gold, 'val', f) for f in df['file_name']]
    loader = torch.utils.data.DataLoader(T.CsvDataset('', df, tok, T.eval_transform), batch_size=32, collate_fn=T.Collator(tok.pad_id))
    # load both from files: model.state_dict() returns the live tensors, which loading run 2 would overwrite
    for name, path in [('run 2 (start)', args.init), ('after stage 1', os.path.join(args.out, 'lm_init.pt'))]:
        model.load_state_dict(torch.load(path, map_location=device))
        refs, preds = T.predict(model, loader, tok, device, ctx)
        m = T.text_metrics(refs, preds)
        log(f'gold val with images, {name}: CER {m["cer"]:.4f}, cluster CER {m["cluster_cer"]:.4f}')


if __name__ == '__main__':
    main()
