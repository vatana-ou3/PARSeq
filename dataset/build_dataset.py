"""Merge SoyVitou + LaySopanha (+ printed Hanuman) into one OCR dataset, using the notebook's splits and label cleaning.

usage: python -I build_dataset.py <khdata dir> <dl dir> <out dir>
"""
import io, os, random, sys, unicodedata, zipfile
import pandas as pd
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")
khdata, dl, out = sys.argv[1:4]

# --- label cleaning: identical to the notebook (cell "clean_text")
ZERO_WIDTH = [chr(0x200B), chr(0x200C), chr(0x200D), chr(0xFEFF)]
SUBSCRIPT_DA = chr(0x17D2) + chr(0x178A)
SUBSCRIPT_TA = chr(0x17D2) + chr(0x178F)
_CLEAN_MAP = str.maketrans({
    **dict.fromkeys(ZERO_WIDTH),
    "“": '"', "”": '"', "«": '"', "»": '"', "‘": "'", "’": "'",
    "–": "-", "—": "-", "−": "-", "…": "...",
})
MAX_LEN = 80

def clean_text(text):
    text = unicodedata.normalize("NFC", text).translate(_CLEAN_MAP)
    text = text.replace(SUBSCRIPT_DA, SUBSCRIPT_TA)
    return " ".join(text.split())

rows = []  # (split, source, image bytes, ext, raw text)

def ext_of(data):
    fmt = Image.open(io.BytesIO(data)).format
    return {"JPEG": "jpg", "PNG": "png"}.get(fmt, fmt.lower())

# --- SoyVitou: its own train/val/test files
for split, fname in [("train", "trainset"), ("validation", "valset"), ("test", "testset")]:
    df = pd.read_parquet(f"{khdata}/soy_{fname}.parquet")
    for img, text in zip(df["image"], df["text"]):
        rows.append((split, "soyvitou", img["bytes"], ext_of(img["bytes"]), str(text)))

# --- LaySopanha: page-level split, same algorithm and seed as the notebook
lay_root = f"{dl}/lay_ds"
lay_df = pd.read_csv(f"{lay_root}/labels.csv").dropna(subset=["text"])
lay_df["path"] = lay_root + "/crops/" + lay_df["file_name"]
lay_df = lay_df[lay_df["path"].map(os.path.exists)]
lay_df["group"] = lay_df["file_name"].str.rsplit("_", n=1).str[0]
group_sizes = lay_df["group"].value_counts()
small_groups = [g for g in group_sizes.index if group_sizes[g] < 0.1 * len(lay_df)]
random.Random(42).shuffle(small_groups)
lay_split, n_test, n_val = {}, 0, 0
for g in small_groups:
    if n_test < 0.1 * len(lay_df):
        lay_split[g] = "test"
        n_test += group_sizes[g]
    elif n_val < 0.1 * len(lay_df):
        lay_split[g] = "validation"
        n_val += group_sizes[g]
lay_df["split"] = lay_df["group"].map(lay_split).fillna("train")
print("LaySopanha split:", lay_df["split"].value_counts().to_dict())
for split, path, text in zip(lay_df["split"], lay_df["path"], lay_df["text"]):
    data = open(path, "rb").read()
    rows.append((split, "laysopanha", data, ext_of(data), str(text)))

# --- printed Hanuman text: training only
df = pd.read_parquet(f"{dl}/printed.parquet")
for img, text in zip(df["image"], df["text"]):
    rows.append(("train", "printed", img["bytes"], ext_of(img["bytes"]), str(text)))

# --- write: images/<split>/<source>_<n>.<ext> + one CSV per split, zipped directly
os.makedirs(out, exist_ok=True)
zip_path = f"{out}/khmer_ocr_dataset.zip"
root = "khmer_ocr_dataset"
tables, counters, dropped = {}, {}, 0
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:  # images are already compressed
    for split, source, data, ext, raw in rows:
        text = clean_text(raw)
        if not 0 < len(text) <= MAX_LEN:
            dropped += 1
            continue
        n = counters[(split, source)] = counters.get((split, source), -1) + 1
        name = f"images/{split}/{source}_{n:05d}.{ext}"
        zf.writestr(f"{root}/{name}", data)
        tables.setdefault(split, []).append({"file_name": name, "text": text, "source": source, "raw_text": raw})

    for split, recs in tables.items():
        zf.writestr(f"{root}/{split}.csv", pd.DataFrame(recs).to_csv(index=False).encode("utf-8-sig"))

    kh = "០១២៣៤៥៦៧៨៩កខគឃងចឆជឈញដឋឌឍណតថទធនបផពភមយរលវសហឡអឥឧឳឪឱឫឬឭឮឦឰឯាិីឹឺុូួើឿៀេែៃោៅំះៈ់៉៊៍័៏៌្ ។៕៖ៗ"
    en = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
    all_chars = set("".join(r["text"] for recs in tables.values() for r in recs))
    charset = en + kh + "".join(sorted(all_chars - set(en + kh)))
    zf.writestr(f"{root}/charset.txt", charset.encode("utf-8"))

    counts = pd.DataFrame([(s, r["source"]) for s, recs in tables.items() for r in recs], columns=["split", "source"])
    table = counts.value_counts().unstack(fill_value=0).reindex(["train", "validation", "test"])
    table["total"] = table.sum(axis=1)
    readme = open(os.path.join(os.path.dirname(__file__), "dataset_readme.md"), encoding="utf-8").read()
    readme = readme.replace("{{COUNTS}}", table.to_markdown()).replace("{{VOCAB}}", str(len(charset)))
    zf.writestr(f"{root}/README.md", readme.encode("utf-8"))

print(table.to_string())
print("dropped (empty or >", MAX_LEN, "chars):", dropped, " charset:", len(charset))
print("zip:", zip_path, round(os.path.getsize(zip_path) / 1e6, 1), "MB")
