"""Builds notebooks/02c_label_pack.ipynb. Run: python tools/make_nb02c.py

Packs the hand-labelling sample (same draw as 02b: 150 test images per shop, spread over the
rule fabric levels, random_state=0) into one small zip, so the labelling can be done in a local
web page (DL4M/label/index.html) instead of Colab widgets.
"""
import nbformat as nbf
from pathlib import Path

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# 02c · Pack the images for the labelling web page

Draws the hand-labelling sample (the same rule as notebook 02b, saved once in `hand/sample_shop.csv`) and writes `hand/label_pack.zip`:
- `images/<dataset>_<id>.jpg`: the 300 images
- `items.js`: dataset, id and product text for each image (no rule labels, no model answers)

Unzip it into `DL4M/label/` on the laptop and open `index.html`. Needs the image zips (00 or 00c) and `labels.csv`. CPU is enough, about 2 minutes."""))

cells.append(code("""import json, os, shutil, zipfile
from pathlib import Path
import pandas as pd
from google.colab import drive
drive.mount('/content/drive')
DATA = Path('/content/drive/MyDrive/DL4M/data')
HAND = DATA / 'hand'; HAND.mkdir(exist_ok=True)
SAMPLE = HAND / 'sample_shop.csv'
PER_SHOP = 150

if not SAMPLE.exists():   # same draw as 02b, saved once so the list never changes
    lab = pd.read_csv(DATA / 'labels.csv', dtype={'id': str, 'group': str})
    assert 'fabric' in lab.columns, 'labels.csv is the old version: run 02_labels v2 first'
    test = lab[lab['split'] == 'test']
    picks = []
    for d, sub in test.groupby('dataset'):
        per = PER_SHOP // 4
        chosen = pd.concat([g.sample(min(per, len(g)), random_state=0) for _, g in sub.groupby('fabric')])
        rest = sub.drop(chosen.index)
        chosen = pd.concat([chosen, rest.sample(PER_SHOP - len(chosen), random_state=0)])
        picks.append(chosen[['dataset', 'id', 'text']])
    pd.concat(picks).sample(frac=1, random_state=0).to_csv(SAMPLE, index=False)
items = pd.read_csv(SAMPLE, dtype={'id': str})
print(len(items), 'items |', items['dataset'].value_counts().to_dict())

zips = {}
for d in items['dataset'].unique():
    local = f'/content/{d}.zip'
    if not os.path.exists(local): shutil.copy(DATA / f'{d}_garments_384.zip', local)
    zips[d] = zipfile.ZipFile(local)

out, missing, rows = Path('/content/label_pack.zip'), [], []
with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:
    for r in items.itertuples():
        try: data = zips[r.dataset].read(f'{r.id}.jpg')
        except KeyError: missing.append((r.dataset, r.id)); continue
        z.writestr(f'images/{r.dataset}_{r.id}.jpg', data)
        rows.append(dict(dataset=r.dataset, id=r.id, text='' if pd.isna(r.text) else str(r.text)))
    z.writestr('items.js', 'window.ITEMS = ' + json.dumps(rows, ensure_ascii=False) + ';\\n')
shutil.copy(out, HAND / 'label_pack.zip')
print(len(rows), 'images packed |', len(missing), 'missing', missing[:5])
print(round((HAND / 'label_pack.zip').stat().st_size / 1e6, 1), 'MB ->', HAND / 'label_pack.zip')"""))

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata = {'colab': {'provenance': []}, 'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}
out = Path(__file__).resolve().parent.parent / 'notebooks' / '02c_label_pack.ipynb'
nbf.write(nb, out); print('wrote', out)
