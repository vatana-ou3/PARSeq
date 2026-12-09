"""Gradio demo: read Khmer handwriting from an uploaded photo, the webcam, or a drawing.

usage:
  python app.py                 # opens http://127.0.0.1:7860 in the browser
  python app.py --share         # also prints a temporary public link (72 h) for showing it on another device
Each image should hold ONE line, phrase or word of text; whole pages are not supported.
"""
import argparse, glob, os, time

import gradio as gr
import numpy as np
import torch
from PIL import Image

import train_local as T
from predict import HERE, load_model

MODEL = os.path.join(HERE, 'runs', 'gold512_synth', 'best_hw_model.pt')
IMG_WIDTH = 512
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model, tok, eval_tf = load_model(MODEL, os.path.join(HERE, 'charset.txt'), IMG_WIDTH, device)
ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else torch.autocast('cpu', enabled=False)
model_view = T.ResizePad((T.IMG_SIZE[0], IMG_WIDTH))


def to_rgb(img):
    """Gradio images and sketchpad layers can be RGBA with a transparent background: put them on white paper."""
    if img.mode in ('RGBA', 'LA', 'P'):
        img = img.convert('RGBA')
        paper = Image.new('RGBA', img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(paper, img)
    return img.convert('RGB')


def crop_to_ink(img, margin=0.15):
    """Cuts away empty paper around the writing, keeping a small margin; the model expects a tight line crop."""
    grey = np.asarray(img.convert('L'), dtype=np.float32)
    ink = grey < min(200, grey.mean() - 30)
    ys, xs = np.nonzero(ink)
    if len(ys) < 10:
        return img
    h = ys.max() - ys.min() + 1
    pad = int(margin * h) + 4
    box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad + 1, img.width), min(ys.max() + pad + 1, img.height))
    return img.crop(box)


def read_text(img, beam, crop):
    if img is None:
        return '', None, ''
    img = to_rgb(img)
    if crop:
        img = crop_to_ink(img)
    t0 = time.time()
    batch = eval_tf(img).unsqueeze(0).to(device)
    with torch.inference_mode(), ctx:
        out = T.greedy_decode(model, batch, tok) if beam == 1 else T.beam_decode(model, batch, tok, int(beam), 1.0)
    text = T.ids_to_text(out[0, 1:].tolist(), tok)
    info = f'{len(text)} characters · {"greedy" if beam == 1 else f"beam {int(beam)}"} · {1000 * (time.time() - t0):.0f} ms on {device.upper()}'
    return text, model_view(img), info


def read_drawing(sketch, beam):
    if sketch is None:
        return '', None, ''
    img = sketch.get('composite') if isinstance(sketch, dict) else sketch
    if img is None:
        return '', None, ''
    if not isinstance(img, Image.Image):
        img = Image.fromarray(np.asarray(img))
    return read_text(img, beam, crop=True)


examples = sorted(glob.glob(os.path.join(HERE, 'demo_examples', '*.png')) + glob.glob(os.path.join(HERE, 'demo_examples', '*.jpg')))

with gr.Blocks(title='Khmer Handwriting OCR') as demo:
    gr.Markdown(
        '# Khmer Handwriting OCR\n'
        'A PARSeq-style model (6.2M parameters) that reads **one line or word** of Khmer handwriting per image. '
        'Gold val CER 0.153 on unseen writers, 0.095 / 0.071 on the SoyVitou / LaySopanha handwriting test sets.')
    with gr.Row():
        beam = gr.Slider(1, 10, value=10, step=1, label='Beam width', info='1 = greedy (fastest); 10 = most accurate')
    with gr.Tabs():
        with gr.Tab('Upload or camera'):
            with gr.Row():
                with gr.Column():
                    image = gr.Image(type='pil', sources=['upload', 'clipboard', 'webcam'], label='Image of one text line', height=260)
                    crop = gr.Checkbox(value=True, label='Crop to the writing (removes empty margins)')
                    read_btn = gr.Button('Read', variant='primary')
                with gr.Column():
                    text_out = gr.Textbox(label='Recognised text', lines=2, buttons=['copy'])
                    view_out = gr.Image(label='What the model sees (64×512)', interactive=False, height=90)
                    info_out = gr.Markdown()
            if examples:
                gr.Examples(examples=examples, inputs=image, label='Examples')
            read_btn.click(read_text, [image, beam, crop], [text_out, view_out, info_out])
            image.upload(read_text, [image, beam, crop], [text_out, view_out, info_out])
        with gr.Tab('Draw'):
            gr.Markdown('Write one line of Khmer with the mouse or a pen, then press **Read**.')
            with gr.Row():
                with gr.Column():
                    sketch = gr.Sketchpad(type='pil', canvas_size=(1024, 256), label='Canvas',
                                          brush=gr.Brush(default_size=6, colors=['#000000', '#1a237e'], color_mode='fixed'))
                    draw_btn = gr.Button('Read', variant='primary')
                with gr.Column():
                    draw_text = gr.Textbox(label='Recognised text', lines=2, buttons=['copy'])
                    draw_view = gr.Image(label='What the model sees (64×512)', interactive=False, height=90)
                    draw_info = gr.Markdown()
            draw_btn.click(read_drawing, [sketch, beam], [draw_text, draw_view, draw_info])
    gr.Markdown('Tips: crop each written line separately · keep the line roughly horizontal · dark ink on light paper works best.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--share', action='store_true', help='create a temporary public link')
    ap.add_argument('--port', type=int, default=7860)
    args = ap.parse_args()
    demo.launch(share=args.share, server_port=args.port, inbrowser=True)
