"""Builds notebooks/01_data_exploration.ipynb. Run: python tools/make_nb01.py"""
import nbformat as nbf
from pathlib import Path

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# 01 · Data exploration

**Project:** Can pretrained image embeddings see how warm a garment is?

This notebook looks at two candidate datasets before we commit to one:

1. **Fashion Product Images** (Myntra catalog, `ashraq/fashion-product-images-small` on Hugging Face): ~44k product photos with `articleType` and `season` labels.
2. **DeepFashion In-shop** (`Marqo/deepfashion-inshop` on Hugging Face): ~52k photos of garments worn by models, with category and a product description that often names the fabric and lining.

Questions for this notebook:
- Which garment types does each dataset contain, and how many warm garments (coats, sweaters) are there?
- Is the `season` label a usable proxy for warmth?
- Do the DeepFashion descriptions give us fabric / lining information we can turn into warmth labels?

Runs on Colab (Runtime → Change runtime type → T4 GPU is not needed for this notebook)."""))

cells.append(code("""%pip install -q datasets
import sys, re, numpy as np, pandas as pd, matplotlib.pyplot as plt
from datasets import load_dataset
pd.set_option('display.width', 160)
print('Colab' if 'google.colab' in sys.modules else 'local', '| python', sys.version.split()[0])"""))

# ---------------- Myntra
cells.append(md("## 1. Fashion Product Images (Myntra)"))
cells.append(code("""myntra = load_dataset('ashraq/fashion-product-images-small', split='train')
meta = myntra.remove_columns('image').to_pandas()
print(len(meta), 'rows | image size:', myntra[0]['image'].size)
meta['masterCategory'].value_counts()"""))

cells.append(md("""### Map `articleType` to our garment types
Types follow the ASHRAE 55 clothing insulation table, so each type can later get an insulation (clo) value. Article types not listed here (accessories, underwear, ethnic wear such as sarees) are dropped and printed below."""))
cells.append(code("""TYPE_MAP = {
    'Tshirts': 'tshirt', 'Tops': 'top', 'Shirts': 'shirt',
    'Kurtas': 'tunic', 'Kurtis': 'tunic', 'Tunics': 'tunic',
    'Sweatshirts': 'sweatshirt', 'Sweaters': 'sweater',
    'Jackets': 'jacket', 'Rain Jacket': 'jacket', 'Blazers': 'blazer',
    'Waistcoat': 'vest', 'Nehru Jackets': 'vest',
    'Jeans': 'jeans', 'Trousers': 'trousers', 'Capris': 'trousers',
    'Track Pants': 'sweatpants', 'Shorts': 'shorts',
    'Leggings': 'leggings', 'Jeggings': 'leggings', 'Skirts': 'skirt',
    'Dresses': 'dress',
    'Casual Shoes': 'shoes', 'Sports Shoes': 'shoes', 'Formal Shoes': 'shoes',
    'Heels': 'shoes', 'Flats': 'shoes', 'Boots': 'boots',
    'Sandals': 'sandals', 'Flip Flops': 'sandals', 'Sports Sandals': 'sandals',
}
meta['type'] = meta['articleType'].map(TYPE_MAP)
wear = meta[meta['masterCategory'].isin(['Apparel', 'Footwear'])]
dropped = wear[wear['type'].isna()]['articleType'].value_counts()
print('kept', wear['type'].notna().sum(), '| dropped', len(dropped), 'apparel/footwear types,', dropped.sum(), 'images')
print(dropped.head(25).to_string())
g = meta.dropna(subset=['type']).copy()"""))

cells.append(code("""counts = g['type'].value_counts()
ax = counts.plot.barh(figsize=(7, 6), logx=True, color='#4C78A8')
ax.invert_yaxis(); ax.set_xlabel('images (log scale)'); ax.set_title('Myntra: images per garment type')
for i, v in enumerate(counts): ax.text(v, i, f' {v}', va='center', fontsize=8)
plt.tight_layout(); plt.show()"""))

cells.append(md("""### Is `season` a usable warmth label?
If `season` tracked warmth, sweaters and jackets should be mostly Fall/Winter and T-shirts and shorts mostly Summer. Each row below sums to 100%."""))
cells.append(code("""order = ['Summer', 'Spring', 'Fall', 'Winter']
ct = pd.crosstab(g['type'], g['season'], normalize='index')[order]
ct = ct.loc[counts.index]
fig, ax = plt.subplots(figsize=(6, 7))
im = ax.imshow(ct.values, cmap='Blues', vmin=0, vmax=1)
ax.set_xticks(range(4), order); ax.set_yticks(range(len(ct)), ct.index)
for i in range(ct.shape[0]):
    for j in range(4):
        v = ct.values[i, j]; ax.text(j, i, f'{v:.0%}', ha='center', va='center', fontsize=8, color='white' if v > .5 else 'black')
ax.set_title('Myntra: season label share per type'); plt.colorbar(im, fraction=.04); plt.tight_layout(); plt.show()"""))

cells.append(md("Examples where the season label disagrees with the garment: T-shirts labelled Winter, and sweaters / jackets labelled Summer."))
cells.append(code("""def grid(ds, idx, titles, n_cols=8, size=1.6):
    idx = list(idx); n_rows = max(1, (len(idx) + n_cols - 1) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * size, n_rows * size * 1.35))
    for ax in np.ravel(axes): ax.axis('off')
    for ax, i, t in zip(np.ravel(axes), idx, titles):
        ax.imshow(ds[int(i)]['image']); ax.set_title(t, fontsize=7)
    plt.tight_layout(); plt.show()

rng = np.random.default_rng(0)
for typ, season in [('tshirt', 'Winter'), ('sweater', 'Summer'), ('jacket', 'Summer')]:
    rows = g[(g['type'] == typ) & (g['season'] == season)]
    pick = rng.choice(rows.index, size=min(8, len(rows)), replace=False)
    print(f'{typ} labelled {season}: {len(rows)} images')
    grid(myntra, pick, [meta.loc[i, 'productDisplayName'][:22] for i in pick])"""))

# ---------------- DeepFashion
cells.append(md("## 2. DeepFashion In-shop"))
cells.append(code("""dfs = load_dataset('Marqo/deepfashion-inshop', split='data')
dmeta = dfs.remove_columns('image').to_pandas()
dmeta['item'] = dmeta['item_ID'].str.extract(r'(id_\\d+)', expand=False)
dmeta['view'] = dmeta['item_ID'].str.extract(r'_(front|back|side|full|additional|flat)$', expand=False)
dmeta['category'] = dmeta['category2'] + np.where(dmeta['category3'].notna(), '_' + dmeta['category3'].fillna(''), '')
print(len(dmeta), 'images |', dmeta['item'].nunique(), 'items | image size:', dfs[0]['image'].size)
print('views per item (median):', dmeta.groupby('item').size().median())
print(dmeta['view'].value_counts(dropna=False).to_string())"""))

cells.append(code("""items = dmeta.drop_duplicates('item')
tab = pd.crosstab(items['category'], items['category1']).assign(total=lambda t: t.sum(1)).sort_values('total', ascending=False)
tab"""))

cells.append(md("""### Fabric and lining from the descriptions
Descriptions usually list the fabric ("100% cotton") and construction ("Unlined, woven"). We search each item's text once for warmth-related keywords and show the share of items per category that mention each one."""))
cells.append(code("""KEYWORDS = {
    'cotton': r'cotton', 'wool': r'\\bwool', 'fleece': r'fleece', 'knit': r'\\bknit',
    'lined': r'(?<!un)lined\\b', 'unlined': r'unlined', 'quilted/padded': r'quilt|padded|puffer|\\bdown\\b',
    'sheer/lightweight': r'sheer|lightweight', 'polyester': r'polyester', 'denim': r'denim', 'leather': r'leather',
}
text = items['text'].fillna('').str.lower()
kw = pd.DataFrame({k: text.str.contains(p, regex=True) for k, p in KEYWORDS.items()})
kw['category'] = items['category'].values
share = kw.groupby('category').mean().loc[tab.index]
fig, ax = plt.subplots(figsize=(9, 6))
im = ax.imshow(share.values, cmap='Greens', vmin=0, vmax=1)
ax.set_xticks(range(share.shape[1]), share.columns, rotation=45, ha='right'); ax.set_yticks(range(len(share)), share.index)
for i in range(share.shape[0]):
    for j in range(share.shape[1]):
        v = share.values[i, j]
        if v >= .05: ax.text(j, i, f'{v:.0%}', ha='center', va='center', fontsize=7, color='white' if v > .5 else 'black')
ax.set_title('DeepFashion: share of items whose description mentions each keyword'); plt.colorbar(im, fraction=.03); plt.tight_layout(); plt.show()
print('items with at least one fabric keyword:', f"{kw.drop(columns='category').any(axis=1).mean():.0%}")"""))

cells.append(md("Examples of warm and light garments, with the first fabric line of their description."))
cells.append(code("""def fabric_line(t):
    parts = [p.strip() for p in str(t).split('||')]
    hits = [p for p in parts if re.search(r'%|wool|cotton|polyester|lined|knit|fleece', p, re.I)]
    return (hits[0] if hits else '')[:28]

front = dmeta[dmeta['view'] == 'front']
for cat in ['jackets_coats', 'sweaters', 'cardigans', 'tees_tanks']:
    rows = front[front['category'] == cat]
    if len(rows) == 0: continue
    pick = rng.choice(rows.index, size=min(8, len(rows)), replace=False)
    print(cat, f'({len(rows)} front images)')
    grid(dfs, pick, [fabric_line(dmeta.loc[i, 'text']) for i in pick], size=1.8)"""))

# ---------------- summary
cells.append(md("## 3. Summary numbers"))
cells.append(code("""warm_m = g['type'].isin(['sweater', 'sweatshirt', 'jacket', 'blazer', 'boots']).sum()
warm_d = items['category'].str.contains('sweater|cardigan|jacket|coat|sweatshirt|hoodie', regex=True).sum()
print(f"Myntra:      {len(g):>6} garment images | {warm_m:>5} warm-type images ({warm_m/len(g):.1%}) | images {myntra[0]['image'].size}")
print(f"DeepFashion: {dmeta['item'].nunique():>6} garment items  | {warm_d:>5} warm-type items  ({warm_d/len(items):.1%}) | images {dfs[0]['image'].size}")
tw = (g['type'] == 'tshirt'); sw = g['type'].isin(['sweater', 'jacket'])
print(f"Myntra T-shirts labelled Fall/Winter: {g[tw]['season'].isin(['Fall','Winter']).mean():.0%} | sweaters+jackets labelled Summer/Spring: {g[sw]['season'].isin(['Summer','Spring']).mean():.0%}")"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
    'colab': {'provenance': []}, 'accelerator': 'GPU'})
out = Path(__file__).resolve().parents[1] / 'notebooks' / '01_data_exploration.ipynb'
out.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out)
print('wrote', out)
