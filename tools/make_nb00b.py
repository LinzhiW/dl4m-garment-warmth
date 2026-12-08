"""Builds notebooks/00b_check_pog_mismatch.ipynb. Run: python tools/make_nb00b.py"""
import nbformat as nbf
from pathlib import Path

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# 00b · How often does a POG image not match its title?

POG labels come from Taobao titles. If a title says trousers but the photo shows a jacket, the label is wrong. Here we estimate how often that happens.

1. **CLIP checks every image.** For each of the 39,000 POG images, CLIP picks which of our 13 garment types the photo looks most like. We only count a *clear* disagreement: the photo and the title are in different garment groups (outerwear, top, bottom, dress). Coat vs jacket does not count.
2. **A person checks a sample.** CLIP also makes mistakes, so below are 24 images CLIP flagged and 24 it did not, numbered. Look at each and note the numbers where the photo really does not match the title.
3. **Estimate:** mismatch rate ≈ flagged share × (share of flagged that are real) + unflagged share × (share of unflagged that are real).

Runtime: **T4 GPU** (Runtime → Change runtime type). About 5 minutes. Needs `00_get_data` to have run first."""))

cells.append(code("""import io, shutil, zipfile, random
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from google.colab import drive
drive.mount('/content/drive')
DATA = Path('/content/drive/MyDrive/DL4M/data')
shutil.copy(DATA / 'pog_garments_384.zip', '/content/pog.zip')   # local copy reads much faster than Drive
meta = pd.read_csv(DATA / 'pog_garments.csv', dtype={'item_id': str})
meta = meta[meta['status'] == 'ok'].reset_index(drop=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print(len(meta), 'images |', dev)"""))

cells.append(code("""from transformers import CLIPModel, CLIPProcessor
model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(dev).eval()
proc = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
# same in every transformers version (v5 changed what get_*_features returns)
text_emb = lambda t: model.text_projection(model.text_model(input_ids=t['input_ids'], attention_mask=t['attention_mask']).pooler_output)
image_emb = lambda x: model.visual_projection(model.vision_model(pixel_values=x['pixel_values']).pooler_output)
TYPES = {  # rough type from the title -> what we ask CLIP
    'puffer': 'a down jacket or padded winter jacket', 'coat': 'a long coat or trench coat',
    'jacket': 'a casual jacket', 'blazer': 'a blazer or suit jacket',
    'sweatshirt': 'a sweatshirt or hoodie', 'sweater': 'a knitted sweater or cardigan',
    'shirt': 'a button-up shirt or blouse', 'tshirt': 'a t-shirt',
    'jeans': 'a pair of jeans', 'trousers': 'a pair of trousers', 'shorts': 'a pair of shorts',
    'skirt': 'a skirt', 'dress': 'a dress',
}
GROUP = {'puffer': 'outer', 'coat': 'outer', 'jacket': 'outer', 'blazer': 'outer',
         'sweatshirt': 'top', 'sweater': 'top', 'shirt': 'top', 'tshirt': 'top',
         'jeans': 'bottom', 'trousers': 'bottom', 'shorts': 'bottom', 'skirt': 'bottom', 'dress': 'dress'}
names = list(TYPES)
with torch.no_grad():
    t = proc(text=[f'a product photo of {TYPES[n]}' for n in names], return_tensors='pt', padding=True).to(dev)
    tf = text_emb(t); tf = tf / tf.norm(dim=-1, keepdim=True)

probs = []
with zipfile.ZipFile('/content/pog.zip') as z:
    for s in range(0, len(meta), 256):
        ids = meta['item_id'][s:s + 256]
        imgs = [Image.open(io.BytesIO(z.read(f'{i}.jpg'))).convert('RGB') for i in ids]
        with torch.no_grad():
            x = proc(images=imgs, return_tensors='pt').to(dev)
            f = image_emb(x); f = f / f.norm(dim=-1, keepdim=True)
            probs.append((100 * f @ tf.T).softmax(-1).cpu().numpy())
        if s % 10240 == 0: print(s, '/', len(meta))
P = np.concatenate(probs)
meta['clip_type'] = [names[k] for k in P.argmax(1)]
meta['p_title_type'] = P[np.arange(len(meta)), [names.index(r) for r in meta['rough_type']]]
meta['flag'] = meta['rough_type'].map(GROUP) != meta['clip_type'].map(GROUP)
meta.to_csv(DATA / 'pog_clip_check.csv', index=False)
print(f"same type: {(meta['clip_type'] == meta['rough_type']).mean():.1%} | flagged (different group): {meta['flag'].mean():.1%}")
print(meta.groupby('rough_type')['flag'].mean().sort_values(ascending=False).map('{:.1%}'.format).to_string())"""))

cells.append(md("""## Check by eye

Two grids of 24, numbered. For each grid, write down the numbers where **the photo does not show the garment the title names** (wrong item, or the title's garment is not visible at all). A photo with a model wearing the right garment counts as a match."""))

cells.append(code("""import matplotlib.pyplot as plt
!wget -q -nc -O /content/NotoSansSC.otf https://github.com/notofonts/noto-cjk/raw/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf
from matplotlib import font_manager as fm
fm.fontManager.addfont('/content/NotoSansSC.otf'); plt.rcParams['font.family'] = fm.FontProperties(fname='/content/NotoSansSC.otf').get_name()
def grid(rows, title):
    fig, axs = plt.subplots(4, 6, figsize=(18, 15))
    with zipfile.ZipFile('/content/pog.zip') as z:
        for k, (ax, (_, r)) in enumerate(zip(axs.flat, rows.iterrows()), 1):
            ax.imshow(Image.open(io.BytesIO(z.read(f"{r['item_id']}.jpg")))); ax.axis('off')
            ax.set_title(f"#{k}  {r['title'][:12]}\\n{r['title'][12:24]}\\ntitle: {r['rough_type']} | CLIP: {r['clip_type']}", fontsize=9)
    fig.suptitle(title, fontsize=14); plt.tight_layout(); plt.show()
flagged = meta[meta['flag']].sample(24, random_state=1)
unflagged = meta[~meta['flag']].sample(24, random_state=1)
grid(flagged, 'A: CLIP says the photo is a different kind of garment')"""))
cells.append(code("""grid(unflagged, 'B: CLIP agrees with the title (same group)')"""))

cells.append(md("""## Result

Fill in the numbers you marked, then run."""))
cells.append(code("""wrong_in_A = []   # e.g. [2, 5, 17]
wrong_in_B = []
f = meta['flag'].mean()
rate = f * len(wrong_in_A) / 24 + (1 - f) * len(wrong_in_B) / 24
print(f'flagged by CLIP: {f:.1%} | real in A: {len(wrong_in_A)}/24 | real in B: {len(wrong_in_B)}/24')
print(f'estimated image-title mismatch rate: {rate:.1%}')"""))

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata = {'colab': {'provenance': [], 'gpuType': 'T4'}, 'accelerator': 'GPU',
               'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}
out = Path(__file__).resolve().parent.parent / 'notebooks' / '00b_check_pog_mismatch.ipynb'
nbf.write(nb, out); print('wrote', out)
