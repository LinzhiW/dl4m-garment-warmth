"""Build the photo-only test for a large vision model: 600 test photos, outside the repo.

The 300 hand-labelled photos (label/images) and 300 random other test photos (label/extra/images, from
notebook 02d) are copied under neutral names q001..q600 in a fixed shuffled order, so the model sees no shop,
product id or title, like a Fitcast user upload. The test goes to a folder outside the repository
(default: Desktop/fabric_test), so the model cannot open the answer files. The key mapping q-numbers back to
(dataset, id, source) is label/llm_key.csv (gitignored). Score with tools/score_llm.py.

Usage: python tools/make_llm_test.py [output folder]"""
import csv, random, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABEL = ROOT / 'label'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / 'Desktop' / 'fabric_test'
README = ROOT / 'tools' / 'llm_test_README.md'

items = [dict(dataset=r['dataset'], id=r['id'], source='hand', img=LABEL / 'images' / f"{r['dataset']}_{r['id']}.jpg")
         for r in csv.DictReader(open(LABEL / 'hand_shop_v2.csv', encoding='utf-8-sig'))]
items += [dict(dataset=r['dataset'], id=r['id'], source='extra', img=LABEL / 'extra' / 'images' / f"{r['dataset']}_{r['id']}.jpg")
          for r in csv.DictReader(open(LABEL / 'extra' / 'extra.csv', encoding='utf-8-sig'))]
assert len({(i['dataset'], i['id']) for i in items}) == len(items) == 600, 'expected 600 different photos'
random.Random(7).shuffle(items)

if OUT.exists(): shutil.rmtree(OUT)
(OUT / 'images').mkdir(parents=True)
key = []
for n, it in enumerate(items, 1):
    q = f'q{n:03d}'
    shutil.copy(it['img'], OUT / 'images' / f'{q}.jpg')
    key.append({'q': q, 'dataset': it['dataset'], 'id': it['id'], 'source': it['source']})
with open(LABEL / 'llm_key.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=['q', 'dataset', 'id', 'source']); w.writeheader(); w.writerows(key)
with open(OUT / 'answers_template.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['q', 'type', 'fabric', 'confidence', 'reason'])
    for k in key: w.writerow([k['q'], '', '', '', ''])
shutil.copy(README, OUT / 'README.md')
print(len(key), 'photos ->', OUT, '| key ->', LABEL / 'llm_key.csv')
