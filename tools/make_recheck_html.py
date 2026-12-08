"""Build DL4M/label/recheck.html: a page to relabel the garments whose thickness standard was unclear.

Picks groups from hand_shop.csv + items.js (knitwear with 'fine knit' + wool, cashmere marked 加厚,
fleece-lined / brushed sweatshirts, lightly padded outerwear, wool trousers and skirts, thin jersey tops,
flannel shirts). Each card: answer blind first, then the earlier answer and note are shown.
Answers stay in localStorage and export as recheck.csv."""
import csv, json, re
from pathlib import Path

LABEL = Path(__file__).resolve().parent.parent / 'label'
items = json.loads((LABEL / 'items.js').read_text(encoding='utf-8').split('=', 1)[1].strip().rstrip(';'))
text = {(i['dataset'], i['id']): i.get('text') or '' for i in items}
rows = list(csv.DictReader(open(LABEL / 'hand_shop.csv', encoding='utf-8-sig')))

KNIT = {'sweater', 'cardigan', 'knit_vest'}
OUTER = {'short_jacket', 'long_coat', 'blazer', 'outer_vest'}
BOTTOM = {'trousers', 'shorts', 'skirt', 'leggings'}
TOPS = {'sleeveless_top', 't_shirt', 'short_sleeve_shirt', 'long_sleeve_top',
        'sleeveless_dress', 'short_sleeve_dress', 'long_sleeve_dress'}

GROUPS = [
    ('knit', 'Sweaters: “soft knit containing some wool”, merino, or cashmere marked 加厚',
     lambda r, t: r['type'] in KNIT and (re.search(r'knit containing some wool|fine-knit .*merino', t, re.I)
                                           or re.search(r'羊绒', t) and re.search(r'加厚', t))),
    ('sweatshirt', 'Sweatshirts: fleece-lined (加绒) or “brushed inside”',
     lambda r, t: r['type'] == 'sweatshirt' and re.search(r'加绒|brushed inside|fleece', t, re.I)),
    ('padded', 'Jackets: lightly padded, or padded bombers',
     lambda r, t: r['type'] in OUTER and re.search(r'lightly padded|lightweight, padded|padded bomber', t, re.I)),
    ('wool_bottom', 'Trousers and skirts: wool (毛呢) or cashmere',
     lambda r, t: r['type'] in BOTTOM and re.search(r'毛呢|呢子|妮子|wool|cashmere', t, re.I)),
    ('jersey', 'Tops and dresses: jersey you marked thin',
     lambda r, t: r['type'] in TOPS and r['fabric'] == 'thin' and re.search(r'jersey', t, re.I)),
    ('flannel', 'Shirts: flannel',
     lambda r, t: re.search(r'flannel|法兰绒', t, re.I)),
]

picked, seen = [], set()
for key, title, test in GROUPS:
    for r in rows:
        k = (r['dataset'], r['id'])
        if k in seen or r['problem']:
            continue
        t = text.get(k, '')
        if test(r, t):
            seen.add(k)
            picked.append(dict(group=key, dataset=r['dataset'], id=r['id'], type=r['type'], text=t,
                               old=r['fabric'], old_photo=r['photo_fabric'], old_conf=r['photo_conf'], old_note=r['note']))
titles = {k: t for k, t, _ in GROUPS}
print(len(picked), 'garments:', {k: sum(p['group'] == k for p in picked) for k, *_ in GROUPS})

html = r"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>重看厚薄</title>
<style>
:root{--bg:#F2F4F3;--paper:#FBFCFB;--ink:#1C2524;--soft:#4B5857;--line:#C9D0CF;--deep:#3E5250;--rose:#D8B4B6}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--paper);border-bottom:1px solid var(--line);padding:12px 24px;display:flex;gap:16px;align-items:center}
header h1{font-size:18px;margin:0}header .n{color:var(--soft)}header .sp{flex:1}
button{font:inherit;cursor:pointer;border:1px solid var(--line);background:#fff;border-radius:999px;padding:5px 14px}
button[aria-pressed=true]{background:var(--ink);color:#fff;border-color:var(--ink)}
.go{background:var(--deep);color:#fff;border-color:var(--deep)}
main{padding:16px 24px 60px;max-width:1500px;margin:0 auto}
h2{font-size:17px;margin:28px 0 4px}h2 small{color:var(--soft);font-weight:400}
.std{color:var(--soft);margin:0 0 12px;font-size:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:14px}
.card{background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:12px;display:flex;flex-direction:column;gap:8px}
.card.done{border-color:var(--deep)}
.card img{width:100%;height:260px;object-fit:contain;background:#fff;border-radius:10px}
.card .t{font-size:13px;color:var(--soft);max-height:84px;overflow:auto}
.row{display:flex;flex-wrap:wrap;gap:6px}
.old{background:#EEF1F0;border-radius:10px;padding:8px 10px;font-size:13px}
.old b{font-weight:600}.same{color:var(--deep)}.diff{color:#7A3E44;font-weight:600}
input[type=text]{width:100%;font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:8px}
.hidden{display:none}
</style></head><body>
<header><h1>重看厚薄</h1><span class="n" id="count"></span><span class="sp"></span>
<label><input type="checkbox" id="showAll"> 全部显示上次答案</label>
<button class="go" id="export">导出 recheck.csv</button></header>
<main id="main"></main>
<script>
const ITEMS = __ITEMS__;
const TITLES = __TITLES__;
const STD = {
  knit:'问题：羊毛、羊绒本身算不算厚？先只看这件衣服在毛衣里算薄还是厚。',
  sweatshirt:'你说的标准：里面加绒才算厚，单层卫衣算普通。看看这些和标准对不对得上。',
  padded:'问题：薄填充算厚还是填充？同一款 java bomber 上次标了两个不同答案。',
  wool_bottom:'你说不记得有毛呢裤和裙。这些是标题里写了毛呢、呢子或 wool 的。',
  jersey:'上次标了轻薄的 jersey（针织 T 恤布）上衣和裙子。',
  flannel:'App 旧数据把法兰绒衬衫算成"长袖上衣 + 厚"。'
};
const FAB = [['thin','轻薄'],['regular','普通'],['thick','厚'],['heavy','填充']];
const ZH = Object.fromEntries(FAB);
const KEY = 'dl4m_recheck';
const load = () => JSON.parse(localStorage.getItem(KEY) || '{}');
const save = s => localStorage.setItem(KEY, JSON.stringify(s));
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const k = it => it.dataset + '/' + it.id;

function render(){
  const s = load(), all = document.getElementById('showAll').checked;
  const groups = [...new Set(ITEMS.map(i => i.group))];
  document.getElementById('main').innerHTML = groups.map(g => {
    const list = ITEMS.filter(i => i.group === g);
    return `<h2>${esc(TITLES[g])} <small>${list.length} 件</small></h2><p class="std">${esc(STD[g] || '')}</p><div class="grid">` +
      list.map(it => {
        const a = s[k(it)] || {}, done = !!a.fabric, show = done || all;
        const cmp = done ? (a.fabric === it.old ? '<span class="same">和上次一样</span>' : '<span class="diff">和上次不同</span>') : '';
        return `<div class="card ${done ? 'done' : ''}">
          <img src="images/${esc(it.dataset)}_${esc(it.id)}.jpg" alt="商品图" loading="lazy">
          <div class="t">${esc(it.text)}</div>
          <div class="row">${FAB.map(([f, zh]) => `<button data-k="${k(it)}" data-f="${f}" aria-pressed="${a.fabric === f}">${zh}</button>`).join('')}</div>
          <div class="row">${[['sure','有把握'],['unsure','拿不准']].map(([c, zh]) => `<button data-k="${k(it)}" data-c="${c}" aria-pressed="${a.conf === c}">${zh}</button>`).join('')}</div>
          <input type="text" data-k="${k(it)}" placeholder="备注（可不填）" value="${esc(a.note || '')}">
          <div class="old ${show ? '' : 'hidden'}">上次：<b>${ZH[it.old] || it.old}</b>（只看图时：${ZH[it.old_photo] || '看不出'}）${it.old_note ? '，备注："' + esc(it.old_note) + '"' : ''} ${cmp}</div>
        </div>`;
      }).join('') + '</div>';
  }).join('');
  const n = ITEMS.filter(i => (s[k(i)] || {}).fabric).length;
  document.getElementById('count').textContent = `${n} / ${ITEMS.length}`;
}
document.addEventListener('click', e => {
  const b = e.target.closest('button[data-k]'); if (!b) return;
  const s = load(), a = s[b.dataset.k] || {};
  if (b.dataset.f) a.fabric = b.dataset.f; if (b.dataset.c) a.conf = b.dataset.c;
  a.time = new Date().toISOString().slice(0, 19); s[b.dataset.k] = a; save(s);
  const y = window.scrollY; render(); window.scrollTo(0, y);
});
document.addEventListener('change', e => {
  if (e.target.matches('input[type=text][data-k]')){ const s = load(), a = s[e.target.dataset.k] || {}; a.note = e.target.value.trim(); s[e.target.dataset.k] = a; save(s); }
  if (e.target.id === 'showAll') render();
});
document.getElementById('export').onclick = () => {
  const s = load(), cols = ['group','dataset','id','type','old','new','conf','note','time'];
  const cell = v => { v = v == null ? '' : String(v); return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; };
  const lines = ITEMS.map(it => { const a = s[k(it)] || {}; return [it.group, it.dataset, it.id, it.type, it.old, a.fabric || '', a.conf || '', a.note || '', a.time || ''].map(cell).join(','); });
  const blob = new Blob(['﻿' + cols.join(',') + '\n' + lines.join('\n') + '\n'], {type:'text/csv'});
  const el = document.createElement('a'); el.href = URL.createObjectURL(blob); el.download = 'recheck.csv'; el.click();
};
render();
</script></body></html>"""
out = html.replace('__ITEMS__', json.dumps(picked, ensure_ascii=False)).replace('__TITLES__', json.dumps(titles, ensure_ascii=False))
(LABEL / 'recheck.html').write_text(out, encoding='utf-8')
print('wrote', LABEL / 'recheck.html')
