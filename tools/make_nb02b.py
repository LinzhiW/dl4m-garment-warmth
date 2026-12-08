"""Builds notebooks/02b_hand_labels.ipynb, the hand-labelling tool. Run: python tools/make_nb02b.py

Three modes: 'shop' (~300 test-split images, photo first, then the text), 'repeat' (60 of them again,
a week later, to measure self-agreement), 'own' (own phone photos, several garments per photo allowed).
Type list = the app's types (labels_rules.TABLE, read from Web/src/closet/warmth.js)."""
import nbformat as nbf
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import labels_rules as R

ZH = {  # Chinese names shown in the tool; keys must match the app
    'sleeveless_top': '无袖上衣 / 吊带', 't_shirt': '短袖 T 恤', 'short_sleeve_shirt': '短袖衬衫 / Polo',
    'long_sleeve_top': '长袖上衣 / 衬衫 / 打底衫', 'sweatshirt': '卫衣', 'sweater': '套头毛衣', 'cardigan': '开衫',
    'knit_vest': '毛衣背心', 'shorts': '短裤', 'trousers': '长裤 / 牛仔裤 / 背带裤', 'leggings': '打底裤',
    'skirt': '半身裙', 'sleeveless_dress': '无袖连衣裙 / 连体裤', 'short_sleeve_dress': '短袖连衣裙 / 连体裤',
    'long_sleeve_dress': '长袖连衣裙 / 连体裤', 'blazer': '西装外套', 'short_jacket': '短外套 / 夹克 / 短羽绒',
    'long_coat': '长外套 / 大衣 / 风衣 / 长羽绒', 'outer_vest': '外穿马甲 / 羽绒马甲',
    'sandals': '凉鞋 / 拖鞋', 'sneakers': '运动鞋 / 帆布鞋 / 平底鞋', 'leather_shoes': '皮鞋 / 乐福 / 高跟',
    'ankle_boots': '短靴 / 马丁靴', 'tall_boots': '中筒及以上皮靴', 'snow_boots': '雪地靴 / 加绒靴',
}
missing = set(R.TABLE) ^ set(ZH)
assert not missing, f'type names out of sync with the app: {missing}'
TYPES = [(k, R.TABLE[k][0], ZH[k]) for k in R.TABLE]

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# 02b · 人工标注工具

这些标注是**标准答案**，用来给所有模型打分（包括大语言模型），也用来检查文字规则准不准。所以：

- **标注时不看任何模型的答案，也不看规则给的标签。** 工具里不会显示它们。
- **店铺图分两步。** 第一步只看图片，给出面料档和把握程度。第二步再看标题或描述，给出最终答案。第一步的结果可以说明"人只看照片能做到多准"，第二步的结果是标准答案。
- 每一步都会马上存到 Drive（`DL4M/data/hand/`），随时可以关掉，下次接着标。

## 面料档怎么判断

| 面料档 | 意思 | 例子 |
|---|---|---|
| 轻薄 thin | 透光或很薄 | 雪纺、亚麻、网纱、冰丝、很薄的针织 |
| 普通 regular | 日常厚度 | 普通棉 T 恤、牛仔、西装料、普通针织 |
| 厚 thick | 明显比普通厚，但没有填充 | 粗针毛衣、羊毛、毛呢、抓绒、加绒 |
| 填充 heavy | 有填充物，或整件是皮毛 | 羽绒、棉服（绗缝、鼓鼓的）、整件皮草或羊羔毛 |

- 只看面料本身。袖子长短、衣服长短由"类型"管，不影响面料档。
- 只有领子或袖口是毛的，不算填充。
- 衬里很薄的外套，不因为有衬里就算厚。
- 实在判断不了，第一步选"看不出"，第二步按文字判断。文字也说明不了，就按图上的样子选最可能的一档，然后在备注里写"不确定"。

## 类型怎么选

用 App 衣柜里的类型。看这件衣服的形状，主要是遮住身体的多少。
- 一张图里有一整套搭配时，按**标题卖的那一件**来标。只看图分不出卖哪件时，先标图上最显眼的那件，到第二步再改。
- 如果图里的衣服和标题根本对不上，第二步勾选"图文不符"。

## 三种模式

1. `shop`：店铺图，淘宝和 H&M 各约 150 张，都来自测试集（训练时模型没见过）。
2. `repeat`：至少一周以后，从标好的图里随机抽 60 张重标一遍。不会显示你上次的答案。用来算你自己前后一致的比例。
3. `own`：你自己拍的衣服。先把照片（JPG 或 PNG）放进 Drive 的 `DL4M/data/own_photos/`。你手里有实物，可以摸面料、看洗标，直接给最终答案。穿在身上的照片里有好几件衣服，就一件一件标：标完一件点"这张图再标一件"。

Runtime: CPU 就够了。需要先跑完 `02_labels`（新版）。"""))

cells.append(code(f"""MODE = 'shop'      # 'shop' | 'repeat' | 'own'
PER_SHOP = 150     # shop mode: images per shop
REPEAT_N = 60

import html, io, os, random, shutil, time, zipfile
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageOps
from google.colab import drive
drive.mount('/content/drive')
DATA = Path('/content/drive/MyDrive/DL4M/data')
HAND = DATA / 'hand'; HAND.mkdir(exist_ok=True)
OWN = DATA / 'own_photos'; OWN.mkdir(exist_ok=True)

TYPES = {TYPES!r}   # (app key, zone, Chinese name), copied from Web/src/closet/warmth.js when this notebook was built
ZONE_ZH = {{'top': '上衣', 'bottom': '下装', 'dress': '连身', 'outerwear': '外套', 'shoes': '鞋'}}
FABRICS = [('轻薄', 'thin'), ('普通', 'regular'), ('厚', 'thick'), ('填充', 'heavy')]"""))

cells.append(md("## 1. 准备要标的图"))
cells.append(code("""def zip_for(dataset):
    local = f'/content/{dataset}.zip'
    if not os.path.exists(local): shutil.copy(DATA / f'{dataset}_garments_384.zip', local)
    return zipfile.ZipFile(local)

OUT = {'shop': HAND / 'hand_shop.csv', 'repeat': HAND / 'hand_repeat.csv', 'own': HAND / 'hand_own.csv'}[MODE]
SAMPLE = HAND / 'sample_shop.csv'

if MODE in ('shop', 'repeat'):
    if not SAMPLE.exists():   # drawn once and saved, so the list never changes between sessions
        lab = pd.read_csv(DATA / 'labels.csv', dtype={'id': str, 'group': str})
        assert 'fabric' in lab.columns, 'labels.csv is the old version: run 02_labels v2 first'
        test = lab[lab['split'] == 'test']
        picks = []
        for d, sub in test.groupby('dataset'):
            # spread over the rule fabric levels so rare levels (heavy) are not missing;
            # only used to choose images, never shown while labelling
            per = PER_SHOP // 4
            chosen = pd.concat([g.sample(min(per, len(g)), random_state=0) for _, g in sub.groupby('fabric')])
            rest = sub.drop(chosen.index)
            chosen = pd.concat([chosen, rest.sample(PER_SHOP - len(chosen), random_state=0)])
            picks.append(chosen[['dataset', 'id', 'text']])
        pd.concat(picks).sample(frac=1, random_state=0).to_csv(SAMPLE, index=False)   # shuffle: shops mixed
    items = pd.read_csv(SAMPLE, dtype={'id': str})
    if MODE == 'repeat':
        first = pd.read_csv(OUT.with_name('hand_shop.csv'), dtype={'id': str})
        days = (datetime.now() - pd.to_datetime(first['time']).min()).days
        if days < 7: print(f'注意：第一次标注到现在只有 {days} 天，建议至少隔一周再重标。')
        ok = first[first['problem'].fillna('') == '']
        items = items.merge(ok[['dataset', 'id']], on=['dataset', 'id'])
        items = items.sample(min(REPEAT_N, len(items)), random_state=1)
    zips = {d: zip_for(d) for d in items['dataset'].unique()}
else:
    files = sorted(p.name for p in OWN.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    items = pd.DataFrame({'dataset': 'own', 'id': files, 'text': ''})
    print(len(files), 'photos in', OWN)

def done_ids():
    if not OUT.exists(): return set()
    return set(pd.read_csv(OUT, dtype={'id': str})['id'])
print(MODE, '|', len(items), 'items |', len(done_ids() & set(items['id'])), 'already labelled')"""))

cells.append(md("## 2. 标注\n\n运行下面这一格，界面会出现在格子下方。"))
cells.append(code("""import ipywidgets as W
from IPython.display import display

class Choice:
    # a row of buttons, one can be selected; works the same in every ipywidgets version
    def __init__(self, options):
        self.value, self.buttons = None, []
        for text, val in options:
            b = W.Button(description=text, layout=W.Layout(width='auto', min_width='72px'))
            b.on_click(lambda _, v=val: self.set(v)); b.val = val; self.buttons.append(b)
        self.box = W.HBox(self.buttons)
    def set(self, v):
        self.value = v
        for b in self.buttons: b.button_style = 'info' if b.val == v else ''
    def disable(self, on=True):
        for b in self.buttons: b.disabled = on

TYPE_OPTIONS = [('— 选类型 —', None)] + [(f'{ZONE_ZH[z]} · {zh}', k) for k, z, zh in TYPES] + [('不在列表里', 'other'), ('看不出', 'unknown')]

def image_bytes(row):
    if row['dataset'] == 'own':
        img = ImageOps.exif_transpose(Image.open(OWN / row['id'])).convert('RGB')   # phone photos: fix rotation
        img.thumbnail((640, 640)); b = io.BytesIO(); img.save(b, 'JPEG', quality=85); return b.getvalue()
    return zips[row['dataset']].read(f"{row['id']}.jpg")

def save(rec):
    pd.DataFrame([rec]).to_csv(OUT, mode='a', header=not OUT.exists(), index=False)

def undo_last():
    if not OUT.exists(): return None
    df = pd.read_csv(OUT, dtype={'id': str})
    if df.empty: return None
    last = df.iloc[-1]; df.iloc[:-1].to_csv(OUT, index=False); return last['id']

ui = W.Output(); display(ui)
state = {'queue': [], 'pos': 0, 'extra': 0}

def build_queue(first=None):
    done = done_ids()
    q = [r for _, r in items.iterrows() if r['id'] not in done]
    if first is not None:   # an undone item goes to the front
        q = [r for _, r in items.iterrows() if r['id'] == first][:1] + [r for r in q if r['id'] != first]
    state['queue'] = q

def show_next():
    ui.clear_output()
    if not state['queue']:
        with ui: print('全部标完了。结果在', OUT)
        return
    row = state['queue'][0]
    total, left = len(items), len(state['queue'])
    img = W.Image(value=image_bytes(row), format='jpeg', layout=W.Layout(max_width='420px', max_height='520px'))
    head = W.HTML(f'<b>第 {total - left + 1} / {total} 张</b>' + (f'（这张图第 {state["extra"] + 1} 件）' if state['extra'] else ''))
    typ = W.Dropdown(options=TYPE_OPTIONS, value=None, layout=W.Layout(width='320px'))
    fab = Choice(FABRICS + ([('看不出', 'unsure')] if MODE != 'own' else []))
    conf = Choice([('有把握', 'sure'), ('拿不准', 'unsure')])
    note = W.Text(placeholder='备注（可不填）', layout=W.Layout(width='420px'))
    msg = W.HTML('')
    undo = W.Button(description='↩ 改上一张')
    def on_undo(_):
        last = undo_last()
        if last is not None:   # own photos: garments of that photo still saved keep their numbers
            left = pd.read_csv(OUT, dtype={'id': str}) if OUT.stat().st_size else pd.DataFrame({'id': []})
            state['extra'] = int((left['id'] == last).sum()); build_queue(first=last)
        show_next()
    undo.on_click(on_undo)
    base = dict(dataset=row['dataset'], id=row['id'], round=MODE)

    if MODE == 'own':
        shot = Choice([('平铺', 'flat'), ('挂着', 'hanger'), ('穿在身上', 'worn')])
        covered = W.Checkbox(description='这件被别的衣服挡住了一部分', indent=False)
        b_save, b_more = W.Button(description='保存，下一张', button_style='success'), W.Button(description='保存，这张图再标一件')
        def finish(more):
            if typ.value is None or fab.value is None or shot.value is None:
                msg.value = '<span style="color:#c00">类型、面料档、拍法都要选</span>'; return
            save({**base, 'garment_no': state['extra'] + 1, 'type': typ.value, 'fabric': fab.value, 'shot': shot.value,
                  'covered': covered.value, 'note': note.value, 'time': datetime.now().isoformat(timespec='seconds')})
            if more: state['extra'] += 1
            else: state['extra'] = 0; state['queue'].pop(0)
            show_next()
        b_save.on_click(lambda _: finish(False)); b_more.on_click(lambda _: finish(True))
        with ui:
            display(W.VBox([head, img, W.HTML('类型'), typ, W.HTML('面料档（可以摸实物、看洗标）'), fab.box,
                            W.HTML('拍法'), shot.box, covered, note, W.HBox([b_save, b_more, undo]), msg]))
        return

    # shop / repeat: step 1 photo only, step 2 with the text
    step1 = W.Button(description='下一步：看文字 →', button_style='primary')
    area2 = W.VBox([])
    with ui:
        display(W.VBox([head, img, W.HTML('<b>第一步：只看图片</b>　类型'), typ, W.HTML('面料档'), fab.box,
                        W.HTML('把握程度'), conf.box, W.HBox([step1, undo]), msg, area2]))
    def go_step2(_):
        if typ.value is None or fab.value is None or (fab.value != 'unsure' and conf.value is None):
            msg.value = '<span style="color:#c00">先选类型、面料档和把握程度</span>'; return
        msg.value = ''
        photo = dict(photo_type=typ.value, photo_fabric=fab.value, photo_conf=conf.value if fab.value != 'unsure' else 'cannot_tell')
        typ.disabled = True; fab.disable(); conf.disable(); step1.disabled = True
        typ2 = W.Dropdown(options=TYPE_OPTIONS, value=typ.value, layout=W.Layout(width='320px'))
        fab2 = Choice(FABRICS)
        if fab.value != 'unsure': fab2.set(fab.value)
        prob = Choice([('没问题', ''), ('图文不符', 'mismatch'), ('图里多件，分不清卖哪件', 'several'), ('不是衣服 / 看不清', 'bad_image')])
        prob.set('')
        b_save = W.Button(description='保存，下一张', button_style='success')
        def finish(_):
            if typ2.value is None or fab2.value is None:
                msg.value = '<span style="color:#c00">最终的类型和面料档都要选</span>'; return
            save({**base, **photo, 'type': typ2.value, 'fabric': fab2.value, 'problem': prob.value, 'note': note.value,
                  'time': datetime.now().isoformat(timespec='seconds')})
            state['queue'].pop(0); show_next()
        b_save.on_click(finish)
        area2.children = [W.HTML('<hr><b>第二步：看文字后的最终答案</b>'),
                          W.HTML(f'<div style="max-width:640px;padding:8px;background:#f3f3f3;color:#222">{html.escape(str(row["text"]))}</div>'),
                          W.HTML('类型'), typ2, W.HTML('面料档'), fab2.box, W.HTML('图片情况'), prob.box, note, b_save]
    step1.on_click(go_step2)

build_queue(); show_next()"""))

cells.append(md("## 3. 进度和小结\n\n随时可以运行。"))
cells.append(code("""if OUT.exists():
    df = pd.read_csv(OUT, dtype={'id': str})
    print(len(df), 'rows in', OUT.name)
    print(df['fabric'].value_counts().to_string())
    if MODE == 'shop':
        ok = df[df['photo_fabric'] != 'unsure']
        print(f"\\n只看照片的面料档和最终答案一致：{(ok['photo_fabric'] == ok['fabric']).mean():.1%}（{len(ok)} 张有判断）")
        print(f"第一步选了“看不出”：{(df['photo_fabric'] == 'unsure').mean():.1%}")
        print(df['problem'].fillna('').replace('', 'ok').value_counts().to_string())
    if MODE == 'repeat':
        first = pd.read_csv(HAND / 'hand_shop.csv', dtype={'id': str})
        m = df.merge(first, on=['dataset', 'id'], suffixes=('', '_first'))
        print(f"\\n和第一次一致：面料档 {(m['fabric'] == m['fabric_first']).mean():.1%}，类型 {(m['type'] == m['type_first']).mean():.1%}（{len(m)} 张）")"""))

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata = {'colab': {'provenance': []}, 'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}
out = HERE.parent / 'notebooks' / '02b_hand_labels.ipynb'
nbf.write(nb, out); print('wrote', out, '|', len(TYPES), 'types')
