"""Builds notebooks/00c_rebuild_zips.ipynb. Run: python tools/make_nb00c.py

The image zips from notebook 00 disappeared from Drive (found missing 2026-12-05).
This notebook rebuilds them with exactly the same images, using the lists that
notebook 00 saved (hm_garments.csv, pog_garments.csv). The csv files are not changed.
"""
import nbformat as nbf
from pathlib import Path

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# 00c · Rebuild the image zips (same images as notebook 00)

`hm_garments_384.zip` and `pog_garments_384.zip` are missing from `MyDrive/DL4M/data/`. Labels, embeddings and results are still there. This notebook rebuilds the two zips **from the saved lists**, so the ids match `labels.csv` and the embeddings. The csv files are only read.

- **H&M**: downloads the Kaggle competition again (34.6 GB, needs the Kaggle secrets from notebook 00) and keeps the articles with `has_image == True`.
- **POG**: fetches again the images that had status `ok`. Some links may have died since November; those are listed at the end and simply left out.

Runtime: CPU is enough. About 30–60 minutes. Re-run from the top after a disconnect: a finished zip is skipped."""))

cells.append(code("""import io, os, shutil, zipfile, subprocess
from pathlib import Path
import pandas as pd
from PIL import Image
from google.colab import drive, userdata
drive.mount('/content/drive')
OUT = Path('/content/drive/MyDrive/DL4M/data')
WORK = Path('/content/work'); WORK.mkdir(exist_ok=True)
MAX_SIDE = 384
HM_ZIP_OUT, POG_ZIP_OUT = OUT / 'hm_garments_384.zip', OUT / 'pog_garments_384.zip'
print('disk free:', round(shutil.disk_usage('/content').free / 1e9), 'GB')
print('H&M zip exists:', HM_ZIP_OUT.exists(), '| POG zip exists:', POG_ZIP_OUT.exists())

def shrink(img):
    if img.mode in ('RGBA', 'LA', 'P'):
        img = img.convert('RGBA'); bg = Image.new('RGB', img.size, 'white'); bg.paste(img, mask=img.split()[-1]); img = bg
    else:
        img = img.convert('RGB')
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img
def to_jpeg(img):
    b = io.BytesIO(); img.save(b, 'JPEG', quality=88); return b.getvalue()"""))

cells.append(md("## 1. H&M"))
cells.append(code("""HM = 'h-and-m-personalized-fashion-recommendations'
if HM_ZIP_OUT.exists():
    print('already done')
else:
    def secret(name):
        try: return userdata.get(name)
        except Exception: return None
    tok, user, key = secret('KAGGLE_API_TOKEN'), secret('KAGGLE_USERNAME'), secret('KAGGLE_KEY')
    if tok: os.environ['KAGGLE_API_TOKEN'] = tok
    if user and key: os.environ['KAGGLE_USERNAME'], os.environ['KAGGLE_KEY'] = user, key
    assert tok or (user and key), 'No Kaggle token in Colab Secrets (turn on Notebook access).'
    subprocess.run(['pip', 'install', '-q', '-U', 'kaggle'], check=True)
    want = pd.read_csv(OUT / 'hm_garments.csv', dtype={'article_id': str})
    want = want[want['has_image'] == True]['article_id'].str.zfill(10).tolist()
    print(len(want), 'H&M images to rebuild')
    big = WORK / f'{HM}.zip'
    if not big.exists():
        assert shutil.disk_usage('/content').free > 45e9, 'Not enough Colab disk for the 34.6 GB download.'
        r = subprocess.run(['kaggle', 'competitions', 'download', '-c', HM, '-p', str(WORK)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    local = WORK / 'hm_garments_384.zip'; n = 0
    with zipfile.ZipFile(big) as src, zipfile.ZipFile(local, 'w', zipfile.ZIP_STORED) as dst:
        for i, a in enumerate(want):
            img = shrink(Image.open(io.BytesIO(src.read(f'images/{a[:3]}/{a}.jpg'))))
            dst.writestr(f'{a}.jpg', to_jpeg(img)); n += 1
            if i % 5000 == 0: print(i, '/', len(want))
    shutil.copy(local, HM_ZIP_OUT); big.unlink(); local.unlink()
    print(n, 'images |', round(HM_ZIP_OUT.stat().st_size / 1e9, 2), 'GB on Drive')"""))

cells.append(md("## 2. POG (Taobao)"))
cells.append(code("""if POG_ZIP_OUT.exists():
    print('already done')
else:
    import requests
    from concurrent.futures import ThreadPoolExecutor
    meta = pd.read_csv(OUT / 'pog_garments.csv', dtype={'item_id': str})
    want = meta[meta['status'] == 'ok']
    print(len(want), 'POG images to rebuild')
    s = requests.Session()
    def fetch(row):
        try:
            r = s.get(row.pic_url.replace('http://', 'https://'), timeout=20); r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)); img.load()
            return row.item_id, to_jpeg(shrink(img)), 'ok'
        except Exception as e:
            return row.item_id, None, type(e).__name__
    local = WORK / 'pog_garments_384.zip'; status = {}
    with zipfile.ZipFile(local, 'w', zipfile.ZIP_STORED) as dst, ThreadPoolExecutor(32) as ex:
        for i, (iid, data, st) in enumerate(ex.map(fetch, want.itertuples())):
            status[iid] = st
            if data: dst.writestr(f'{iid}.jpg', data)
            if i % 5000 == 0: print(i, '/', len(want))
    shutil.copy(local, POG_ZIP_OUT); local.unlink()
    st = pd.Series(status)
    print(st.value_counts().to_string())
    lost = st[st != 'ok']
    lost.rename('status').to_csv(OUT / 'pog_rebuild_missing.csv', header=True)
    print(len(lost), 'images could not be fetched again (list in pog_rebuild_missing.csv)')
    print(round(POG_ZIP_OUT.stat().st_size / 1e9, 2), 'GB on Drive')"""))

cells.append(md("""## 2b. Retry the Taobao images that failed

The first pass used 32 parallel downloads and most requests came back with HTTP errors, most likely rate limiting by Taobao's image server rather than dead links. This cell fetches only the missing ones, slowly (4 at a time, with pauses and retries), and adds them to the same zip. Run it again if it stops; finished images are kept."""))
cells.append(code("""import time, random, requests
from concurrent.futures import ThreadPoolExecutor
meta = pd.read_csv(OUT / 'pog_garments.csv', dtype={'item_id': str})
want = meta[meta['status'] == 'ok']
local = WORK / 'pog_garments_384.zip'
if not local.exists(): shutil.copy(POG_ZIP_OUT, local)
with zipfile.ZipFile(local) as z: have = {n[:-4] for n in z.namelist()}
todo = want[~want['item_id'].isin(have)]
print(len(have), 'already in the zip |', len(todo), 'to retry')
s = requests.Session(); s.headers['User-Agent'] = 'Mozilla/5.0'
codes = {}
def fetch(row):
    url = row.pic_url.replace('http://', 'https://')
    for attempt in range(4):
        try:
            r = s.get(url, timeout=20)
            if r.status_code in (403, 420, 429, 503):
                codes[r.status_code] = codes.get(r.status_code, 0) + 1
                time.sleep(2 ** attempt + random.random()); continue
            if r.status_code == 404: return row.item_id, None, '404'
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)); img.load()
            return row.item_id, to_jpeg(shrink(img)), 'ok'
        except Exception as e:
            err = type(e).__name__; time.sleep(1)
    return row.item_id, None, 'gave_up'
status = {}
with zipfile.ZipFile(local, 'a', zipfile.ZIP_STORED) as dst, ThreadPoolExecutor(4) as ex:
    for i, (iid, data, st) in enumerate(ex.map(fetch, todo.itertuples())):
        status[iid] = st
        if data: dst.writestr(f'{iid}.jpg', data)
        if i % 2000 == 0:
            print(i, '/', len(todo), pd.Series(status).value_counts().to_dict(), 'throttled:', codes)
            shutil.copy(local, POG_ZIP_OUT)   # save progress to Drive
shutil.copy(local, POG_ZIP_OUT)
st = pd.Series(status)
print(st.value_counts().to_string(), '| throttled responses:', codes)
with zipfile.ZipFile(POG_ZIP_OUT) as z: n = len(z.namelist())
print(n, 'of', len(want), 'Taobao images now in the zip')
lost = want[~want['item_id'].isin(st[st == 'ok'].index) & ~want['item_id'].isin(have)]['item_id']
lost.to_csv(OUT / 'pog_rebuild_missing.csv', index=False)"""))

cells.append(code("""for p in [HM_ZIP_OUT, POG_ZIP_OUT]:
    with zipfile.ZipFile(p) as z: print(p.name, len(z.namelist()), 'images')"""))

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata = {'colab': {'provenance': []}, 'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}
out = Path(__file__).resolve().parent.parent / 'notebooks' / '00c_rebuild_zips.ipynb'
nbf.write(nb, out); print('wrote', out)
