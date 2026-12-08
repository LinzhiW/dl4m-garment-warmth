"""Builds notebooks/04_train_heads.ipynb. Run: python tools/make_nb04.py

The main experiment: on top of each frozen embedding (notebook 03), train the same small network
(two Dense layers with dropout, one output for type, one for fabric level). Fixed settings, no tuning,
so the test split can be reported. Then shop-to-shop, and the hand-labelled set when it exists."""
import nbformat as nbf
from pathlib import Path

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# 04 · Train the classifier heads

For each frozen model (ResNet-50, DINO, CLIP) we train the **same** small network on its embeddings:

- two Dense layers (512 and 256 units, ReLU, dropout 0.3), then two outputs: **type** (the app type) and **fabric level** (thin / regular / thick / heavy);
- loss = type loss + fabric loss; rows whose type is unknown (sleeve length not stated) only count for fabric;
- classes weighted by 1/√frequency, so rare classes (heavy) are not ignored;
- AdamW, learning rate 1e-3, batch 512, up to 40 epochs, stop when the validation score has not improved for 5 epochs;
- 3 runs with different random seeds; tables show the mean and the spread.

The settings are fixed in advance and not tuned on the test split, so the test numbers can go in the report.

**Comparisons**
- **type-only guess**: always predict the most common fabric of the true type. A model that does not beat it is reading the type, not the fabric.
- **unusual fabric**: accuracy only on garments whose fabric is not the usual one for their type (fleece-lined jeans, a chiffon shirt). The type-only guess is wrong on every one of these, so whatever the model gets right here it read from the photo. `usual_acc` is the same on the rest; `unusual_share` is how many garments are unusual.
- **shop to shop**: train on one shop, test on the other.
- **hand-labelled set**: used automatically once `hand/hand_shop.csv` exists (notebook 02b).

Runtime: T4 GPU, about 10–15 minutes. Needs `02_labels` (v2) and `03_embeddings`."""))

cells.append(code("""import time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from google.colab import drive
drive.mount('/content/drive')
DATA = Path('/content/drive/MyDrive/DL4M/data'); EMB = DATA / 'emb'; RES = DATA / 'results'; RES.mkdir(exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
pd.set_option('display.width', 220)

lab = pd.read_csv(DATA / 'labels.csv', dtype={'id': str, 'group': str})
assert 'fabric' in lab.columns, 'labels.csv is the old version: run 02_labels v2 first'
FAB = ['thin', 'regular', 'thick', 'heavy']
TYPES = sorted(lab['type'].dropna().unique())
# v2_dino = the DINOv2 files kept from the first run; dino = the current DINO run (v3 if the licence worked)
MODELS = [m for m in ['resnet50', 'v2_dino', 'dino', 'clip'] if (EMB / f'{m}_pog.npy').exists() and (EMB / f'{m}_hm.npy').exists()]
def _name(key):
    f = EMB / f'{key}_name.txt'
    return f.read_text().strip() if f.exists() else key
NAMES = {m: m for m in MODELS}
if 'dino' in MODELS: NAMES['dino'] = _name('dino')
if 'v2_dino' in MODELS: NAMES['v2_dino'] = _name('v2_dino')
if NAMES.get('dino') == NAMES.get('v2_dino'): MODELS.remove('v2_dino')   # same model twice: keep one
# every model is scored on the same images: keep only ids that all models have
_common = None
for m in MODELS:
    ids = set()
    for d in ['hm', 'pog']:
        ids |= {(d, i) for i in (EMB / f'{m}_{d}_ids.txt').read_text().split('\\n')}
    _common = ids if _common is None else _common & ids
_n0 = len(lab)
lab = lab[[(d, i) in _common for d, i in zip(lab['dataset'], lab['id'])]].reset_index(drop=True)
print(len(lab), 'labelled rows with every embedding (dropped', _n0 - len(lab), ') |', len(TYPES), 'types | models:', [NAMES[m] for m in MODELS], '|', dev)

def load(model_key):
    idxs, Xs = [], []
    for d in ['hm', 'pog']:
        ids = (EMB / f'{model_key}_{d}_ids.txt').read_text().split('\\n')
        F = np.load(EMB / f'{model_key}_{d}.npy')
        i = pd.DataFrame({'dataset': d, 'id': ids, 'row': range(len(ids))}).merge(lab, on=['dataset', 'id'])
        idxs.append(i); Xs.append(F[i['row'].values].astype(np.float32))
    return pd.concat(idxs, ignore_index=True), np.concatenate(Xs)"""))

cells.append(md("## 1. The network and training loop"))
cells.append(code("""class Heads(nn.Module):
    def __init__(self, d, n_type, n_fab, p=0.3):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Dropout(p), nn.Linear(512, 256), nn.ReLU(), nn.Dropout(p))
        self.type_out, self.fab_out = nn.Linear(256, n_type), nn.Linear(256, n_fab)
    def forward(self, x):
        h = self.body(x); return self.type_out(h), self.fab_out(h)

def weights(y, n):   # 1/sqrt(frequency), mean 1
    c = np.bincount(y[y >= 0], minlength=n).astype(float); w = 1 / np.sqrt(np.maximum(c, 1)); w[c == 0] = 0
    return torch.tensor(w / w[c > 0].mean(), dtype=torch.float32, device=dev)

def encode(idx):
    yt = idx['type'].map({t: k for k, t in enumerate(TYPES)}).fillna(-1).astype(int).values
    yf = idx['fabric'].map({f: k for k, f in enumerate(FAB)}).astype(int).values
    return yt, yf

def macro(y, p, mask=None):
    m = (y >= 0) if mask is None else mask
    return f1_score(y[m], p[m], average='macro') if m.any() else np.nan

def train(X, yt, yf, tr, va, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, device=dev)
    Yt, Yf = torch.tensor(yt, device=dev), torch.tensor(yf, device=dev)
    net = Heads(X.shape[1], len(TYPES), len(FAB)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lt = nn.CrossEntropyLoss(weight=weights(yt[tr], len(TYPES)), ignore_index=-1)
    lf = nn.CrossEntropyLoss(weight=weights(yf[tr], len(FAB)))
    tr_i, va_i = np.where(tr)[0], np.where(va)[0]
    best, best_state, wait = -1, None, 0
    for epoch in range(40):
        net.train(); perm = np.random.permutation(tr_i)
        for s in range(0, len(perm), 512):
            b = torch.tensor(perm[s:s + 512], device=dev)
            ot, of = net(Xt[b]); loss = lt(ot, Yt[b]) + lf(of, Yf[b])
            opt.zero_grad(); loss.backward(); opt.step()
        pt, pf, _ = predict(net, Xt, va_i)
        score = np.nanmean([macro(yt[va_i], pt), macro(yf[va_i], pf)])
        if score > best: best, wait, best_state = score, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= 5: break
    net.load_state_dict(best_state)
    return net, Xt, epoch + 1

@torch.no_grad()
def predict(net, Xt, rows):
    net.eval(); ot, of = net(Xt[torch.tensor(rows, device=dev)])
    return ot.argmax(1).cpu().numpy(), of.argmax(1).cpu().numpy(), of.softmax(1).cpu().numpy()"""))

cells.append(md("## 2. Scores"))
cells.append(code("""def scores(idx, yt, yf, pt, pf, rows, tr):
    # type-only guess: most common fabric of each type (or zone when the type is unknown) in the training rows
    key = idx['type'].fillna('(' + idx['zone'] + ')').values
    common = pd.Series(yf[tr]).groupby(key[tr]).agg(lambda s: s.mode()[0])
    guess = pd.Series(key[rows]).map(common).fillna(1).astype(int).values
    t = yt[rows] >= 0
    y = yf[rows]
    # unusual fabric for its type (fleece-lined jeans, chiffon shirt): the type-only guess is wrong on all of these
    # by definition, so the model's accuracy here is fabric it read from the photo, not from the type
    off = y != guess
    return dict(type_acc=accuracy_score(yt[rows][t], pt[t]), type_f1=macro(yt[rows], pt),
                fabric_acc=accuracy_score(y, pf), fabric_f1=f1_score(y, pf, average='macro'),
                fabric_mae=np.abs(y - pf).mean(),
                guess_acc=accuracy_score(y, guess), guess_f1=f1_score(y, guess, average='macro'),
                unusual_acc=accuracy_score(y[off], pf[off]) if off.any() else np.nan,
                usual_acc=accuracy_score(y[~off], pf[~off]) if (~off).any() else np.nan,
                unusual_share=off.mean(), n=len(rows))

def summary(df, by):
    cols = [c for c in df.columns if c not in by + ['seed', 'n', 'epochs']]
    g = df.groupby(by)[cols]
    return (g.mean().round(3).astype(str) + ' ± ' + g.std().fillna(0).round(3).astype(str))"""))

cells.append(md("""## 3. Main experiment: both shops, test split

Trained on the train split of both shops, stopped on validation, scored on the test split (overall and per shop)."""))
cells.append(code("""SEEDS = [0, 1, 2]
rows_out, preds = [], []
for m in MODELS:
    idx, X = load(m); yt, yf = encode(idx)
    tr, va, te = [(idx['split'] == s).values for s in ('train', 'val', 'test')]
    for seed in SEEDS:
        t0 = time.time(); net, Xt, ep = train(X, yt, yf, tr, va, seed)
        for shop in ['all', 'pog', 'hm']:
            r = np.where(te & ((idx['dataset'] == shop).values if shop != 'all' else True))[0]
            pt, pf, prob = predict(net, Xt, r)
            rows_out.append(dict(model=m, seed=seed, test=shop, epochs=ep, **scores(idx, yt, yf, pt, pf, r, tr)))
            if seed == 0 and shop == 'all':
                p = idx.iloc[r][['dataset', 'id', 'type', 'zone', 'fabric']].copy()
                p['pred_type'] = [TYPES[k] for k in pt]; p['pred_fabric'] = [FAB[k] for k in pf]
                p[[f'p_{f}' for f in FAB]] = prob; p['model'] = m; preds.append(p)
        print(f'{m} seed {seed}: {ep} epochs, {time.time() - t0:.0f}s')
    torch.save(net.state_dict(), RES / f'head_{m}_seed{SEEDS[-1]}.pt')
main = pd.DataFrame(rows_out); main.to_csv(RES / 'main_test.csv', index=False)
pd.concat(preds).to_csv(RES / 'test_predictions_seed0.csv', index=False)
print(summary(main, ['test', 'model']).to_string())"""))

cells.append(md("""**How to read it**
- `type_acc` vs `fabric_acc`: question 1 (type is easier than fabric?).
- `fabric_acc` vs `guess_acc`, and `unusual_acc` (the guess scores 0 there): does the model see fabric, or only guess it from the type?
- `fabric_mae`: average distance in levels (0 = always right, 1 = one level off on average).
- Rows `pog` and `hm`: the same models scored on each shop separately."""))

cells.append(code("""import matplotlib.pyplot as plt
P = pd.concat(preds, ignore_index=True)
fig, axs = plt.subplots(1, len(MODELS), figsize=(5 * len(MODELS), 4.4))
for ax, m in zip(np.atleast_1d(axs), MODELS):
    s = P[P['model'] == m]
    cm = confusion_matrix(s['fabric'], s['pred_fabric'], labels=FAB, normalize='true')
    ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    for i in range(4):
        for j in range(4): ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', color='white' if cm[i, j] > .5 else 'black')
    ax.set_xticks(range(4), FAB); ax.set_yticks(range(4), FAB); ax.set_xlabel('predicted'); ax.set_ylabel('label (text rules)')
    ax.set_title(NAMES[m])
fig.suptitle('Fabric level, test split, seed 0 (rows sum to 1)'); plt.tight_layout()
plt.savefig(RES / 'confusion_fabric.png', dpi=150); plt.show()"""))

cells.append(code("""# fabric accuracy inside each type (test, seed 0): which garments can the models read, which not
key = P['type'].fillna('(' + P['zone'] + ')')
per_type = (P.assign(key=key, ok=P['fabric'] == P['pred_fabric'])
             .groupby(['key', 'model'])['ok'].mean().unstack().round(2))
per_type['n'] = P[P['model'] == MODELS[0]].assign(key=key).groupby('key').size()
per_type['fabric levels'] = P[P['model'] == MODELS[0]].assign(key=key).groupby('key')['fabric'].nunique()
print(per_type.sort_values('n', ascending=False).to_string())"""))

cells.append(md("""## 4. Shop to shop

Train on one shop (its train split, stopped on its validation split), test on the other shop's test split. Compare with the main experiment, where both shops are in training."""))
cells.append(code("""rows_x = []
for m in MODELS:
    idx, X = load(m); yt, yf = encode(idx)
    split, shop = idx['split'].values, idx['dataset'].values
    for src, dst in [('pog', 'hm'), ('hm', 'pog')]:
        tr, va = (split == 'train') & (shop == src), (split == 'val') & (shop == src)
        for seed in SEEDS:
            net, Xt, ep = train(X, yt, yf, tr, va, seed)
            for target in [src, dst]:
                r = np.where((split == 'test') & (shop == target))[0]
                pt, pf, _ = predict(net, Xt, r)
                rows_x.append(dict(model=m, seed=seed, train=src, test=target, epochs=ep, **scores(idx, yt, yf, pt, pf, r, tr)))
        print(m, src, '->', dst, 'done')
cross = pd.DataFrame(rows_x); cross.to_csv(RES / 'shop_to_shop.csv', index=False)
keep = ['type_acc', 'fabric_acc', 'fabric_f1', 'guess_acc', 'unusual_acc']
print(summary(cross[['model', 'train', 'test', 'seed'] + keep], ['train', 'test', 'model']).to_string())"""))

cells.append(md("""## 5. Hand-labelled set

Runs only when `hand/hand_shop.csv` exists. These images are all from the test split, so no model saw them in training. The hand labels are the ground truth; the text-rule labels are scored too, to see how far the training labels can be trusted. `photo only (person)` is your own step-1 answer, i.e. what a person sees from the photo alone."""))
cells.append(code("""HAND = DATA / 'hand' / 'hand_shop.csv'
if not HAND.exists():
    print('no hand labels yet: run 02b (shop mode) first, then this cell again')
else:
    h = pd.read_csv(HAND, dtype={'id': str})
    h = h[(h['problem'].fillna('') == '') & h['fabric'].isin(FAB)].rename(columns={'fabric': 'hand_fabric', 'type': 'hand_type'})
    out = []
    for m in MODELS:
        idx, X = load(m); yt, yf = encode(idx)
        tr, va = (idx['split'] == 'train').values, (idx['split'] == 'val').values
        net, Xt, _ = train(X, yt, yf, tr, va, 0)
        j = idx.reset_index().merge(h, on=['dataset', 'id']).drop_duplicates(['dataset', 'id'])
        pt, pf, _ = predict(net, Xt, j['index'].values)
        y = j['hand_fabric'].map(FAB.index).values
        out.append(dict(who=NAMES[m], fabric_acc=accuracy_score(y, pf), fabric_f1=f1_score(y, pf, average='macro'),
                        fabric_mae=np.abs(y - pf).mean(), n=len(j)))
    y = j['hand_fabric'].map(FAB.index).values
    rule = j['fabric'].map(FAB.index).values
    out.append(dict(who='text rules (training labels)', fabric_acc=accuracy_score(y, rule), fabric_f1=f1_score(y, rule, average='macro'), fabric_mae=np.abs(y - rule).mean(), n=len(j)))
    ph = j[j['photo_fabric'].isin(FAB)]
    yp = ph['hand_fabric'].map(FAB.index).values; pp = ph['photo_fabric'].map(FAB.index).values
    out.append(dict(who='photo only (person)', fabric_acc=accuracy_score(yp, pp), fabric_f1=f1_score(yp, pp, average='macro'), fabric_mae=np.abs(yp - pp).mean(), n=len(ph)))
    hand_res = pd.DataFrame(out).round(3); hand_res.to_csv(RES / 'hand_set.csv', index=False)
    print(hand_res.to_string(index=False))"""))

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata = {'colab': {'provenance': [], 'gpuType': 'T4'}, 'accelerator': 'GPU',
               'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}
out = Path(__file__).resolve().parent.parent / 'notebooks' / '04_train_heads.ipynb'
nbf.write(nb, out); print('wrote', out)
