"""Builds notebooks/02d_llm_extra_pack.ipynb. Run: python tools/make_nb02d.py

Draws 300 more test images (150 per shop, plain random, none of the 300 hand-labelled ones, only images
the local models have answers for) and packs them into hand/llm_extra.zip, for the photo-only test of a
large vision model. Their answers come from the text rules (labels.csv), the same key as the main test.
"""
import nbformat as nbf
from pathlib import Path

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = [md("""# 02d · 300 more test images for the large-model test

150 random test images per shop that were not hand-labelled. Writes `hand/llm_extra.zip` with `images/<dataset>_<id>.jpg` and `extra.csv` (dataset, id, type, fabric from the text rules). CPU, about 2 minutes."""),
code("""import os, shutil, zipfile
from pathlib import Path
import pandas as pd
from google.colab import drive
drive.mount('/content/drive')
DATA = Path('/content/drive/MyDrive/DL4M/data'); HAND = DATA / 'hand'
lab = pd.read_csv(DATA / 'labels.csv', dtype={'id': str, 'group': str}).drop_duplicates(['dataset', 'id'])
hand = pd.read_csv(HAND / 'sample_shop.csv', dtype={'id': str})
pred = pd.read_csv(DATA / 'results' / 'test_predictions_seed0.csv', dtype={'id': str})[['dataset', 'id']].drop_duplicates()
test = lab[lab['split'] == 'test'].merge(pred, on=['dataset', 'id'])
test = test[~test.set_index(['dataset', 'id']).index.isin(hand.set_index(['dataset', 'id']).index)]
extra = pd.concat([g.sample(150, random_state=1) for _, g in test.groupby('dataset')])
print(len(extra), 'images |', extra['dataset'].value_counts().to_dict(), '|', extra['fabric'].value_counts().to_dict())

zips = {}
for d in extra['dataset'].unique():
    local = f'/content/{d}.zip'
    if not os.path.exists(local): shutil.copy(DATA / f'{d}_garments_384.zip', local)
    zips[d] = zipfile.ZipFile(local)
out, missing = Path('/content/llm_extra.zip'), []
with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:
    for r in extra.itertuples():
        try: z.writestr(f'images/{r.dataset}_{r.id}.jpg', zips[r.dataset].read(f'{r.id}.jpg'))
        except KeyError: missing.append((r.dataset, r.id))
    z.writestr('extra.csv', extra[['dataset', 'id', 'type', 'fabric']].to_csv(index=False))
shutil.copy(out, HAND / 'llm_extra.zip')
print(len(extra) - len(missing), 'packed |', len(missing), 'missing |', round((HAND / 'llm_extra.zip').stat().st_size / 1e6, 1), 'MB')""")]

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata = {'colab': {'provenance': []}, 'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}
out = Path(__file__).resolve().parent.parent / 'notebooks' / '02d_llm_extra_pack.ipynb'
nbf.write(nb, out); print('wrote', out)
