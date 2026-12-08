"""Builds notebooks/03_embeddings.ipynb. Run: python tools/make_nb03.py

Embeddings for every image in both zips (not only labelled ones), so changing the label rules
never means extracting again. Same preprocessing for all models: pad to a white square, resize to 224.
A quick linear check on the validation split at the end; the test split is not touched here."""
import nbformat as nbf
from pathlib import Path

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# 03 · Embeddings from three frozen models

Each image goes through three pretrained models that are **not trained further** (frozen). Each model turns the image into a list of numbers (an embedding). Later notebooks train small classifiers on these numbers.

| Model | Trained on | Embedding size |
|---|---|---|
| ResNet-50 (torchvision, ImageNet V2 weights) | labelled object photos | 2048 |
| DINOv3 ViT-B/16 (fallback DINOv2 ViT-B/14) | unlabelled images, self-supervised | 768 |
| CLIP ViT-B/32 | image–caption pairs | 512 |

All models see the same input: the garment padded to a white square, then resized to 224 × 224. Padding instead of cropping keeps sleeves and hems in the picture.

**Before running**
- Runtime → Change runtime type → **T4 GPU**.
- `02_labels` (v2) has run, so `labels.csv` exists. Only the check at the end needs it.
- DINOv3 is gated: accept Meta's licence on its Hugging Face page, then add a Hugging Face token as Colab secret `HF_TOKEN`. Without it the notebook uses DINOv2 and says so.

Runtime: about 25–40 minutes for ~89,000 images. Each model × dataset is saved as soon as it is done, so after a disconnect just run everything again and finished parts are skipped."""))

cells.append(code("""import io, os, shutil, time, zipfile
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from google.colab import drive
drive.mount('/content/drive')
DATA = Path('/content/drive/MyDrive/DL4M/data')
EMB = DATA / 'emb'; EMB.mkdir(exist_ok=True)
ZIPS = {}
for d in ['hm', 'pog']:   # local copy reads much faster than Drive
    ZIPS[d] = f'/content/{d}.zip'
    if not os.path.exists(ZIPS[d]): shutil.copy(DATA / f'{d}_garments_384.zip', ZIPS[d])
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
assert dev == 'cuda', 'switch the runtime to T4 GPU first'
print({d: len(zipfile.ZipFile(p).namelist()) for d, p in ZIPS.items()}, dev)"""))

cells.append(md("## 1. Models"))
cells.append(code("""import torchvision
from transformers import AutoModel, CLIPModel
try:
    from google.colab import userdata; HF_TOKEN = userdata.get('HF_TOKEN')
except Exception: HF_TOKEN = None

IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
CLIP_NORM = ([0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758])

def load_resnet():
    m = torchvision.models.resnet50(weights='IMAGENET1K_V2'); m.fc = torch.nn.Identity()
    return m, IMAGENET, lambda x: m(x)

def load_dino():
    global DINO_NAME
    try:
        m = AutoModel.from_pretrained('facebook/dinov3-vitb16-pretrain-lvd1689m', token=HF_TOKEN); DINO_NAME = 'DINOv3 ViT-B/16'
    except Exception as e:
        print('DINOv3 not available (', type(e).__name__, ') -> using DINOv2. Check the licence and HF_TOKEN if you want v3.')
        m = AutoModel.from_pretrained('facebook/dinov2-base'); DINO_NAME = 'DINOv2 ViT-B/14'
    return m, IMAGENET, lambda x: m(pixel_values=x).pooler_output   # class token after the final norm

def load_clip():
    m = CLIPModel.from_pretrained('openai/clip-vit-base-patch32')
    # projection layers directly: same in every transformers version (see notebook 00b)
    return m, CLIP_NORM, lambda x: m.visual_projection(m.vision_model(pixel_values=x).pooler_output)

MODELS = {'resnet50': load_resnet, 'dino': load_dino, 'clip': load_clip}"""))

cells.append(md("## 2. Read images and extract\n\nImages are read from the zip by two background workers while the GPU works."))
cells.append(code("""import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader

def to_square(img, size=224):
    img = img.convert('RGB'); w, h = img.size; s = max(w, h)
    canvas = Image.new('RGB', (s, s), (255, 255, 255)); canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas.resize((size, size), Image.BICUBIC)

class ZipImages(Dataset):
    def __init__(self, path, names, norm): self.path, self.names, self.norm, self.z = path, names, norm, None
    def __len__(self): return len(self.names)
    def __getitem__(self, i):
        if self.z is None: self.z = zipfile.ZipFile(self.path)   # one handle per worker
        img = to_square(Image.open(io.BytesIO(self.z.read(self.names[i]))))
        return TF.normalize(TF.to_tensor(img), *self.norm)

def extract(model_key, dataset):
    out = EMB / f'{model_key}_{dataset}.npy'
    if out.exists(): print('skip', out.name, '(already done)'); return
    model, norm, fwd = MODELS[model_key](); model = model.to(dev).eval().half()
    names = sorted(n for n in zipfile.ZipFile(ZIPS[dataset]).namelist() if n.endswith('.jpg'))
    # saved in parts of 5,120 images, so a lost GPU session keeps what it finished
    PART = 5120; parts_dir = EMB / 'parts'; parts_dir.mkdir(exist_ok=True)
    t0 = time.time()
    for p0 in range(0, len(names), PART):
        part = parts_dir / f'{model_key}_{dataset}_{p0 // PART:03d}.npy'
        if part.exists(): continue
        chunk = names[p0:p0 + PART]
        dl = DataLoader(ZipImages(ZIPS[dataset], chunk, norm), batch_size=256, num_workers=2)
        with torch.no_grad():
            feats = [fwd(x.to(dev).half()).float().cpu().numpy() for x in dl]
        np.save(part, np.concatenate(feats).astype(np.float16))
        print(f'  {model_key}/{dataset}: {min(p0 + PART, len(names))}/{len(names)} saved  {time.time() - t0:.0f}s')
    F = np.concatenate([np.load(parts_dir / f'{model_key}_{dataset}_{i:03d}.npy') for i in range((len(names) + PART - 1) // PART)])
    assert len(F) == len(names) and np.isfinite(F).all()
    np.save(out, F)
    (EMB / f'{model_key}_{dataset}_ids.txt').write_text('\\n'.join(n[:-4] for n in names))
    print('saved', out.name, F.shape, f'{time.time() - t0:.0f}s')
    del model; torch.cuda.empty_cache()

for m in MODELS:
    for d in ZIPS: extract(m, d)
if 'DINO_NAME' in globals(): (EMB / 'dino_name.txt').write_text(DINO_NAME)
print('dino model used:', (EMB / 'dino_name.txt').read_text() if (EMB / 'dino_name.txt').exists() else 'see the earlier run')"""))

cells.append(md("""## 3. First look: a simple linear classifier

Not the real experiment (that is notebook 04, with the Dense heads). This only checks that the embeddings are sensible and gives a first answer to the project question.

- Train a logistic regression on the **train** split, score on the **validation** split. The test split stays untouched.
- **type**: the app type. **fabric**: thin / regular / thick / heavy.
- **type-only guess**: predict the most common fabric of the true type. If a model does not beat this, it is guessing fabric from the type instead of seeing the fabric.
- **within-type**: fabric accuracy only on types that have more than one fabric level in the data."""))
cells.append(code("""from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

lab = pd.read_csv(DATA / 'labels.csv', dtype={'id': str, 'group': str})
assert 'fabric' in lab.columns, 'labels.csv is the old version: run 02_labels v2 first'

def load(model_key):
    idxs, Xs = [], []
    for d in ZIPS:
        ids = (EMB / f'{model_key}_{d}_ids.txt').read_text().split('\\n')
        F = np.load(EMB / f'{model_key}_{d}.npy')
        i = pd.DataFrame({'dataset': d, 'id': ids, 'row': range(len(ids))}).merge(lab, on=['dataset', 'id'])
        idxs.append(i); Xs.append(F[i['row'].values].astype(np.float32))
    return pd.concat(idxs, ignore_index=True), np.concatenate(Xs)

def fit_score(X, y, tr, va):
    sc = StandardScaler().fit(X[tr]); clf = LogisticRegression(max_iter=300, C=0.5)
    clf.fit(sc.transform(X[tr]), y[tr]); p = clf.predict(sc.transform(X[va]))
    return p, accuracy_score(y[va], p), f1_score(y[va], p, average='macro')

results = []
for m in MODELS:
    idx, X = load(m); tr, va = (idx['split'] == 'train').values, (idx['split'] == 'val').values
    has_t = idx['type'].notna().values
    _, acc_t, f1_t = fit_score(X[has_t], idx['type'].values[has_t], tr[has_t], va[has_t])
    y = idx['fabric'].values; p, acc_f, f1_f = fit_score(X, y, tr, va)
    # type-only guess and within-type accuracy, on rows with a type
    key = idx['type'].fillna(idx['zone']).values
    common = pd.Series(y[tr]).groupby(key[tr]).agg(lambda s: s.mode()[0])
    guess = pd.Series(key[va]).map(common).fillna('regular').values
    mixed = pd.Series(y[tr]).groupby(key[tr]).nunique().loc[lambda s: s > 1].index
    w = np.isin(key[va], mixed)
    results.append(dict(model=m, type_acc=acc_t, type_f1=f1_t, fabric_acc=acc_f, fabric_f1=f1_f,
                        type_only_guess_acc=accuracy_score(y[va], guess),
                        within_type_acc=accuracy_score(y[va][w], p[w]), within_type_guess=accuracy_score(y[va][w], guess[w])))
    print(m, 'done', X.shape)
res = pd.DataFrame(results).set_index('model').round(3)
print(res.to_string()); res.to_csv(DATA / 'nb03_linear_check.csv')"""))

cells.append(md("""**How to read it**: `type_acc` should be high (around 0.8–0.9) for all three. The interesting columns are `fabric_acc` against `type_only_guess_acc`, and `within_type_acc` against `within_type_guess`. A clear gap means the embeddings carry fabric information beyond the type."""))

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata = {'colab': {'provenance': [], 'gpuType': 'T4'}, 'accelerator': 'GPU',
               'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}
out = Path(__file__).resolve().parent.parent / 'notebooks' / '03_embeddings.ipynb'
nbf.write(nb, out); print('wrote', out)
