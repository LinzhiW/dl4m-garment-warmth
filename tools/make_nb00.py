"""Builds notebooks/00_get_data.ipynb. Run: python tools/make_nb00.py"""
import nbformat as nbf
from pathlib import Path

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# 00 · Get the data (runs on Colab, nothing on the laptop)

Downloads both datasets inside Colab, keeps only adult garments, shrinks every image to at most 384 px on the long side, and saves one zip per dataset to Google Drive (`MyDrive/DL4M/data/`). About 3 GB on Drive in total.

1. **H&M** (Kaggle competition, 34.6 GB download, mostly images). Needs a Kaggle API token in Colab Secrets (step 0).
2. **POG** (Alibaba iFashion, Taobao). Item list from the authors' Google Drive; images fetched from Taobao's image server.

Runtime: CPU is enough (no GPU). Expect about 30 to 60 minutes. If Colab disconnects, re-run from the top: finished parts are skipped.

**Step 0, once:** accept the competition rules: on the competition's Rules page click *Late Submission*, then *I Understand and Accept* (otherwise downloads fail with 403 Forbidden). Then on kaggle.com → your profile → Settings → API → *Create New Token*. In Colab, click the key icon (Secrets) on the left and add it:
- new-style token: one secret named `KAGGLE_API_TOKEN`, or
- `kaggle.json` file: two secrets, `KAGGLE_USERNAME` and `KAGGLE_KEY`, with the values from the file.

Turn on *Notebook access* for the secrets. The token stays in your Colab account; the notebook never prints it."""))

cells.append(code("""import os, io, re, sys, json, random, shutil, zipfile, subprocess
from pathlib import Path
from google.colab import drive, userdata
drive.mount('/content/drive')
OUT = Path('/content/drive/MyDrive/DL4M/data'); OUT.mkdir(parents=True, exist_ok=True)
WORK = Path('/content/work'); WORK.mkdir(exist_ok=True)
MAX_SIDE = 384
random.seed(0)
free = shutil.disk_usage('/content').free / 1e9
print(f'Colab disk free: {free:.0f} GB | output: {OUT}')"""))

cells.append(code("""def secret(name):
    try: return userdata.get(name)
    except Exception: return None
tok, user, key = secret('KAGGLE_API_TOKEN'), secret('KAGGLE_USERNAME'), secret('KAGGLE_KEY')
if tok: os.environ['KAGGLE_API_TOKEN'] = tok
if user and key: os.environ['KAGGLE_USERNAME'], os.environ['KAGGLE_KEY'] = user, key
assert tok or (user and key), 'No Kaggle token found in Colab Secrets (see step 0).'
print('Kaggle token found:', 'KAGGLE_API_TOKEN' if tok else 'KAGGLE_USERNAME + KAGGLE_KEY')
def sh(*args):
    # run a command; on failure show its own error message
    r = subprocess.run(list(args), capture_output=True, text=True)
    if r.returncode: raise RuntimeError(f'{args[0]} failed: ' + r.stdout[-2000:] + ' ' + r.stderr[-2000:])
    return r.stdout
%pip install -q -U kaggle gdown"""))

cells.append(code("""from PIL import Image
def shrink(img):
    \"\"\"RGB, transparent background turned white, long side at most MAX_SIDE.\"\"\"
    if img.mode in ('RGBA', 'LA', 'P'):
        img = img.convert('RGBA'); bg = Image.new('RGB', img.size, 'white'); bg.paste(img, mask=img.split()[-1]); img = bg
    else:
        img = img.convert('RGB')
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img
def to_jpeg(img):
    b = io.BytesIO(); img.save(b, 'JPEG', quality=88); return b.getvalue()"""))

# ---------------- H&M
cells.append(md("""## 1. H&M

Keeps articles whose `product_group_name` is a garment (upper body, lower body, full body) and drops the children's range. Colour variants of the same product share a `product_code`; later splits must group by it."""))

cells.append(code("""HM = 'h-and-m-personalized-fashion-recommendations'
HM_ZIP_OUT = OUT / 'hm_garments_384.zip'
if HM_ZIP_OUT.exists():
    print('already done:', HM_ZIP_OUT)
else:
    sh('kaggle', 'competitions', 'download', '-c', HM, '-f', 'articles.csv', '-p', str(WORK))
    p = WORK / 'articles.csv'
    if not p.exists():  # some kaggle versions zip single files
        with zipfile.ZipFile(WORK / 'articles.csv.zip') as z: z.extractall(WORK)
    import pandas as pd
    art = pd.read_csv(p, dtype={'article_id': str})
    art['article_id'] = art['article_id'].str.zfill(10)
    keep = art[art['product_group_name'].isin(['Garment Upper body', 'Garment Lower body', 'Garment Full body'])
               & (art['index_group_name'] != 'Baby/Children')].copy()
    print(len(art), 'articles |', len(keep), 'adult garments |', keep['product_code'].nunique(), 'products')
    print(keep['product_type_name'].value_counts().head(25).to_string())"""))

cells.append(code("""if not HM_ZIP_OUT.exists():
    big = WORK / f'{HM}.zip'
    if not big.exists():
        assert shutil.disk_usage('/content').free > 45e9, 'Not enough Colab disk for the 34.6 GB download.'
        sh('kaggle', 'competitions', 'download', '-c', HM, '-p', str(WORK))
    local = WORK / 'hm_garments_384.zip'
    ok = []
    with zipfile.ZipFile(big) as src, zipfile.ZipFile(local, 'w', zipfile.ZIP_STORED) as dst:
        names = set(src.namelist())
        for i, a in enumerate(keep['article_id']):
            n = f'images/{a[:3]}/{a}.jpg'
            if n not in names: continue
            img = shrink(Image.open(io.BytesIO(src.read(n))))
            dst.writestr(f'{a}.jpg', to_jpeg(img)); ok.append(a)
            if i % 5000 == 0: print(i, '/', len(keep))
    keep['has_image'] = keep['article_id'].isin(set(ok))
    keep.to_csv(OUT / 'hm_garments.csv', index=False)
    shutil.copy(local, HM_ZIP_OUT)
    big.unlink(); local.unlink()
    print(len(ok), 'images saved |', round(HM_ZIP_OUT.stat().st_size / 1e9, 2), 'GB on Drive')"""))

# ---------------- POG
cells.append(md("""## 2. POG (Taobao)

`item_data.txt` has 5.12 M Taobao items: `item_id, cate_id, pic_url, title`. A rough type from the title is used **only to balance the sample** (up to 3,000 per type); the real type and warmth rules come in the next notebook.

Dropped: children's clothes, underwear, sleepwear, swimwear, sets (套装), and banner images wider than 1.6× their height (usually an ad with a model). Transparent backgrounds become white."""))

cells.append(code("""POG_TYPES = [  # first match wins
    ('puffer', r'羽绒|棉服|棉衣|棉袄|派克'), ('coat', r'大衣|风衣(?!服)|呢子'),
    ('dress', r'连衣裙|衬衫裙|吊带裙'), ('jeans', r'牛仔裤'), ('shorts', r'短裤'),
    ('skirt', r'半身裙|短裙|长裙|百褶裙|a字裙|A字裙|包臀裙'),
    ('sweatshirt', r'卫衣'), ('sweater', r'毛衣|针织衫|开衫|线衣'),
    ('shirt', r'衬衫|衬衣'), ('tshirt', r'[Tt]恤|体恤|短袖'),
    ('blazer', r'西装(?!裤|领)|西服(?!领)'), ('jacket', r'夹克|外套'), ('trousers', r'裤'),
]
POG_DROP = re.compile(r'童装|儿童|宝宝|婴儿|男童|女童|亲子|内衣|内裤|文胸|睡衣|睡裙|家居服|泳衣|泳装|套装|袜|项链|毛衣链|配饰|饰品|挂件|胸针|包包|挎包|手拿包|单肩包|双肩包|钱包|连体裤')
POG_TYPES = [(t, re.compile(r)) for t, r in POG_TYPES]
def pog_type(title):
    if POG_DROP.search(title): return None
    for t, r in POG_TYPES:
        if r.search(title): return t
    return None

POG_ZIP_OUT = OUT / 'pog_garments_384.zip'
PER_TYPE, CANDIDATES = 3000, 4500   # sample extra candidates; dead links and banners are skipped
if not POG_ZIP_OUT.exists():
    import gdown
    if not (WORK / 'item_data.txt').exists():
        gdown.download(id='17MAGl20_mf9V8j0-J6c7T3ayfZd-dIx8', output=str(WORK / 'item_data.txt.zip'), quiet=False)
        with zipfile.ZipFile(WORK / 'item_data.txt.zip') as z: z.extractall(WORK)
    pools, seen = {}, {}
    with open(WORK / 'item_data.txt', encoding='utf-8', errors='ignore') as f:
        for line in f:
            p = line.rstrip('\\n').split(',', 3)
            if len(p) < 4: continue
            t = pog_type(p[3])
            if not t: continue
            seen[t] = seen.get(t, 0) + 1; pool = pools.setdefault(t, [])
            if len(pool) < CANDIDATES: pool.append(p)
            else:
                j = random.randrange(seen[t])
                if j < CANDIDATES: pool[j] = p
    for t, _ in POG_TYPES: print(f'{t:11s} {seen.get(t, 0):>8,} in titles')"""))

cells.append(code("""if not POG_ZIP_OUT.exists():
    import requests, pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    s = requests.Session()
    def fetch(p):
        try:
            r = s.get(p[2].replace('http://', 'https://'), timeout=20); r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)); img.load()
            w, h = img.size
            if w > 1.6 * h: return p, None, 'banner'
            return p, to_jpeg(shrink(img)), 'ok'
        except Exception as e:
            return p, None, type(e).__name__
    local = WORK / 'pog_garments_384.zip'; rows = []
    with zipfile.ZipFile(local, 'w', zipfile.ZIP_STORED) as dst:
        for t, pool in pools.items():
            n_ok = 0
            with ThreadPoolExecutor(32) as ex:
                for p, data, status in ex.map(fetch, pool):
                    if status == 'ok' and n_ok < PER_TYPE:
                        dst.writestr(f'{p[0]}.jpg', data); n_ok += 1
                    elif status == 'ok': status = 'not_needed'
                    rows.append(dict(item_id=p[0], cate_id=p[1], pic_url=p[2], title=p[3], rough_type=t, status=status))
            print(f'{t:11s} {n_ok} saved')
    meta = pd.DataFrame(rows); meta.to_csv(OUT / 'pog_garments.csv', index=False)
    shutil.copy(local, POG_ZIP_OUT); local.unlink()
    print(meta['status'].value_counts().to_string())
    print(round(POG_ZIP_OUT.stat().st_size / 1e9, 2), 'GB on Drive')"""))

# ---------------- check
cells.append(md("## 3. Quick look\n\nTwelve random images from each zip with their label, to check nothing went wrong."))
cells.append(code("""import pandas as pd, matplotlib.pyplot as plt
!wget -q -nc -O /content/NotoSansSC.otf https://github.com/notofonts/noto-cjk/raw/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf
from matplotlib import font_manager as fm
fm.fontManager.addfont('/content/NotoSansSC.otf'); plt.rcParams['font.family'] = fm.FontProperties(fname='/content/NotoSansSC.otf').get_name()
def grid(zpath, labels, title):
    with zipfile.ZipFile(zpath) as z:
        names = random.sample(z.namelist(), 12)
        fig, axs = plt.subplots(2, 6, figsize=(15, 6))
        for ax, n in zip(axs.flat, names):
            ax.imshow(Image.open(io.BytesIO(z.read(n)))); ax.axis('off')
            ax.set_title(str(labels.get(n[:-4], ''))[:14], fontsize=9)
        fig.suptitle(title); plt.tight_layout(); plt.show()
hm = pd.read_csv(OUT / 'hm_garments.csv', dtype={'article_id': str})
grid(HM_ZIP_OUT, dict(zip(hm['article_id'], hm['product_type_name'])), 'H&M')
pog = pd.read_csv(OUT / 'pog_garments.csv', dtype={'item_id': str})
grid(POG_ZIP_OUT, dict(zip(pog['item_id'], pog['title'])), 'POG (Taobao)')"""))

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata = {'colab': {'provenance': []}, 'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}
out = Path(__file__).resolve().parent.parent / 'notebooks' / '00_get_data.ipynb'
nbf.write(nb, out); print('wrote', out)
