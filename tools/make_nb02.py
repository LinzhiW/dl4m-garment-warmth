"""Builds notebooks/02_labels.ipynb. Run: python tools/make_nb02.py
Rules: tools/labels_rules.py. Warmth table: read from the app (Web/src/closet/warmth.js) and embedded,
so the notebook and the app always use the same numbers."""
import nbformat as nbf
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import labels_rules as R

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# 02 · Labels: garment type and fabric level

Each image gets the labels the Fitcast app uses (warmth table of 2026-11-13):

- **Type**: the app's garment type, i.e. the shape and how much of the body it covers (`t_shirt`, `long_sleeve_dress`, `short_jacket`, …). For POG titles the **last** garment noun wins, because Chinese noun phrases are head-final (呢子裤 is trousers); notebook 00b showed this cuts title–image mismatch from about 3% to about 1%. Shirts and dresses need the sleeve length; when the text does not say it, the type is left empty but the zone (top / one-piece) is kept.
- **Fabric level** (the main target): thin / regular / thick / heavy, meaning thin or thick **for this garment type** (the app's clo table is type × level). Since 2026-12-06 (rules v3) each garment family has its own word list, written from 300 hand labels: a normal wool sweater is regular and only chunky or fluffy knit is thick; brushed or 加绒 sweatshirts are regular; a trench is a regular coat; lightly padded jackets are thick and only down or full padding is heavy; wool trousers and skirts are thick; tops are thin only when sheer or airy. A fur collar alone does not count. Season words (秋冬) and "lined" / 保暖 are ignored.
- **clo** and the app's warmth word (light / medium / warm / very warm) follow from the table.

Then each dataset is split into train / validation / test **by product**.

Runtime: CPU, about 2 minutes. Needs `00_get_data`."""))

src = (HERE / 'labels_rules.py').read_text(encoding='utf-8')
src = src.replace("TABLE = parse_table(_JS.read_text(encoding='utf-8')) if _JS.exists() else None   # notebook 02 embeds it instead",
                  "TABLE = " + repr(R.TABLE) + "   # copied from Web/src/closet/warmth.js when this notebook was built")
src = "\n".join(line for line in src.split("\n") if not line.startswith("_JS = "))
assert 'TABLE = {' in src and '__file__' not in src
cells.append(md("## Rules\n\nSame as `DL4M/tools/labels_rules.py` in the repo (tested there on real titles). The warmth table is copied from the app."))
cells.append(code(src))

cells.append(md("## 1. Load and label"))
cells.append(code("""import random, numpy as np, pandas as pd
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
DATA = Path('/content/drive/MyDrive/DL4M/data')
pd.set_option('display.width', 200)

hm = pd.read_csv(DATA / 'hm_garments.csv', dtype={'article_id': str})
hm = hm[hm['has_image']].copy()
hm['text'] = hm['prod_name'].fillna('') + '. ' + hm['detail_desc'].fillna('')
pog = pd.read_csv(DATA / 'pog_garments.csv', dtype={'item_id': str})
pog = pog[pog['status'] == 'ok'].copy()
print(len(hm), 'H&M images |', len(pog), 'POG images')

rows, dropped = [], []
def add(dataset, id_, group, text, lang, labelled):
    t, zone, why = labelled
    if zone is None: dropped.append(f'{dataset}: {why}'); return
    f, words = fabric_of(t, text, lang)
    c = clo_of(t, f) if t else None
    rows.append(dict(dataset=dataset, id=id_, group=group, zone=zone, type=t, fabric=f, clo=c, warmth=warmth_name(c),
                     note=why, words=' | '.join(words), text=text))
for r in hm.itertuples(): add('hm', r.article_id, str(r.product_code), r.text, 'en', hm_label(r.product_type_name, r.text))
for r in pog.itertuples(): add('pog', r.item_id, r.item_id, r.title, 'zh', pog_label(r.title))
lab = pd.DataFrame(rows)
print(len(lab), 'labelled |', len(dropped), 'dropped |', lab['type'].isna().sum(), 'with zone but no type (sleeve length not stated)')
print(pd.Series(dropped).value_counts().to_string())"""))

cells.append(md("""## 2. What the labels look like

Type × fabric for each dataset. Things to check: down jackets should be heavy, T-shirts mostly regular or thin, and many types should spread over more than one fabric level (otherwise fabric is just type in disguise and the project question cannot be tested)."""))
cells.append(code("""for d in ['pog', 'hm']:
    sub = lab[lab['dataset'] == d]
    ct = pd.crosstab(sub['type'].fillna('(' + sub['zone'] + ', no type)'), sub['fabric']).reindex(columns=FABRICS, fill_value=0)
    ct['total'] = ct.sum(1)
    print(f'\\n=== {d.upper()} ({len(sub)} images)'); print(ct.sort_values('total', ascending=False).to_string())
print('\\nfabric share:'); print(pd.crosstab(lab['dataset'], lab['fabric'], normalize='index').reindex(columns=FABRICS, fill_value=0).round(3).to_string())
print('\\napp warmth word share (rows with a type):'); print(pd.crosstab(lab['dataset'], lab['warmth'], normalize='index').reindex(columns=['light', 'medium', 'warm', 'very warm'], fill_value=0).round(3).to_string())"""))

cells.append(code("""# which words decided the fabric most often
words = lab['words'].str.split(' \\\\| ').explode().dropna()
words = words[words != '']
print(words.str.lower().value_counts().head(30).to_string())"""))

cells.append(md("""### Check the fur-trim rule

Outerwear with a fur collar or trim and no other fabric word is labelled thick (shops put fur trims on winter pieces). Check it on the items that **do** have another fabric word: if most of them are thick or heavy, the rule is reasonable."""))
cells.append(code("""import re
trim = lab['text'].str.contains(FUR_TRIM, flags=re.I, regex=True) & lab['type'].isin(OUTER)
by_rule = lab['words'].str.contains('fur trim on outerwear', regex=False)
print('outerwear with a fur trim:', int(trim.sum()), '| labelled thick by the trim rule alone:', int((trim & by_rule).sum()))
print('fabric of fur-trimmed outerwear that has another fabric word (the evidence for the rule):')
print(pd.crosstab(lab.loc[trim & ~by_rule, 'dataset'], lab.loc[trim & ~by_rule, 'fabric']).reindex(columns=FABRICS, fill_value=0).to_string())"""))

cells.append(code("""# random examples per fabric level, to read and judge
for d in ['pog', 'hm']:
    for f in FABRICS:
        s = lab[(lab['dataset'] == d) & (lab['fabric'] == f)]
        print(f'\\n--- {d} | {f} ({len(s)})')
        for r in s.sample(min(6, len(s)), random_state=0).itertuples():
            print(f'  [{r.type or r.zone}] {r.words or "-"} | {r.text[:70]}')"""))

cells.append(md("""## 3. Split by product

70% train, 15% validation, 15% test, per dataset. The unit is the product (`group`): all colours of one H&M product go to the same split. For POG each item is its own product."""))
cells.append(code("""rng = np.random.default_rng(0)
def split(groups):
    g = groups.unique(); rng.shuffle(g)
    a, b = int(.70 * len(g)), int(.85 * len(g))
    where = {**{x: 'train' for x in g[:a]}, **{x: 'val' for x in g[a:b]}, **{x: 'test' for x in g[b:]}}
    return groups.map(where)
lab['split'] = lab.groupby('dataset', group_keys=False)['group'].apply(split)
print(pd.crosstab([lab['dataset'], lab['split']], lab['fabric']).reindex(columns=FABRICS, fill_value=0).to_string())
print('products split across sets (should be 0):', lab.groupby('group')['split'].nunique().gt(1).sum())"""))

cells.append(code("""# Fabric rules v3 (2026-12-06, one word list per garment family). Keep the v1 labels once, and make sure
# the train / val / test split did not move: the hand-labelled photos must stay in the test split.
import shutil
OLD = DATA / 'labels_v1.csv'
if not OLD.exists() and (DATA / 'labels.csv').exists(): shutil.copy(DATA / 'labels.csv', OLD); print('kept the old labels as', OLD)
if OLD.exists():
    old = pd.read_csv(OLD, dtype={'id': str, 'group': str}).drop_duplicates(['dataset', 'id'])   # a few POG items are listed twice
    m = lab.drop_duplicates(['dataset', 'id']).merge(old[['dataset', 'id', 'split', 'fabric']], on=['dataset', 'id'], suffixes=('', '_v1'))
    assert len(m) == len(old) and (m['split'] == m['split_v1']).all(), 'split changed: stop'
    print('same rows and same split as v1 |', f"{(m['fabric'] != m['fabric_v1']).mean():.1%}", 'of fabric labels changed')
    print(pd.crosstab(m['fabric_v1'], m['fabric']).reindex(index=FABRICS, columns=FABRICS, fill_value=0).to_string())
lab.to_csv(DATA / 'labels.csv', index=False)
print('saved', DATA / 'labels.csv', '|', len(lab), 'rows')"""))

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata = {'colab': {'provenance': []}, 'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}
out = HERE.parent / 'notebooks' / '02_labels.ipynb'
nbf.write(nb, out); print('wrote', out, '|', len(R.TABLE), 'types embedded')
