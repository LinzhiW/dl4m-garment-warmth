"""Builds DL4M/label/index.html, the hand-labelling web page. Run: python tools/make_label_html.py

Replaces the Colab widget tool (02b) for shop and repeat labelling. Same rules, same output
columns as 02b, so notebook 04 reads the export unchanged:
dataset,id,round,photo_type,photo_fabric,photo_conf,type,fabric,problem,note,time
Images and texts come from label_pack.zip (notebook 02c), unzipped into DL4M/label/.
Answers live in the browser (localStorage) and are exported as hand_shop.csv / hand_repeat.csv.
"""
import json, sys, io, contextlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
with contextlib.redirect_stdout(io.StringIO()):
    import make_nb02b as NB   # reuses its Chinese type names (and rebuilds 02b, harmless)

ZONE_ZH = {'top': '上衣', 'bottom': '下装', 'dress': '连身', 'outerwear': '外套'}
types = [dict(key=k, zone=z, zh=zh) for k, z, zh in NB.TYPES if z in ZONE_ZH]   # shops sell no shoes in this set

HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>衣服标注</title>
<style>
:root{
  --bg:#E8E9EB; --panel:#F6F6F4; --ink:#17181A; --mute:#6B6E73; --line:#CFD1D4;
  --well:#FFFFFF; --accent:#3446A8; --sel:#17181A; --warn:#A8342F;
}
*{box-sizing:border-box}
html,body{margin:0;height:100%}
body{background:var(--bg);color:var(--ink);font:15px/1.55 "PingFang SC","Microsoft YaHei","Noto Sans SC",system-ui,sans-serif}
button{font:inherit;color:inherit;cursor:pointer}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
header{display:flex;align-items:center;gap:20px;padding:12px 24px;border-bottom:1px solid var(--line);background:var(--panel)}
header h1{font-size:17px;margin:0;font-weight:600}
.progress{flex:1;display:flex;align-items:center;gap:12px;color:var(--mute);font-size:14px}
.bar{flex:1;max-width:360px;height:4px;background:var(--line);border-radius:2px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--ink);width:0}
.hbtn{border:1px solid var(--line);background:var(--well);padding:6px 12px;border-radius:6px;font-size:14px}
.hbtn.primary{background:var(--accent);border-color:var(--accent);color:#fff}
main{display:grid;grid-template-columns:minmax(0,1fr) 460px;gap:0;height:calc(100% - 57px)}
.stage{display:flex;align-items:center;justify-content:center;padding:24px;min-height:0}
.stage .well{background:var(--well);border-radius:4px;width:100%;height:100%;display:flex;align-items:center;justify-content:center;overflow:hidden}
.stage img{max-width:100%;max-height:100%;object-fit:contain}
.side{background:var(--panel);border-left:1px solid var(--line);overflow:auto;padding:20px 24px 32px}
.step{margin-bottom:22px}
.step h2{font-size:15px;margin:0 0 10px;font-weight:600}
.step.locked{opacity:.55}
.q{font-size:13px;color:var(--mute);margin:12px 0 6px}
.zones{display:grid;gap:6px}
.zone{display:flex;flex-wrap:wrap;gap:6px;align-items:baseline}
.zone b{font-size:12px;color:var(--mute);font-weight:400;width:32px;flex:none}
.chip{border:1px solid var(--line);background:var(--well);padding:4px 10px;border-radius:14px;font-size:13px}
.chip[aria-pressed=true]{background:var(--sel);border-color:var(--sel);color:#fff}
.fabrics{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.fab{border:1px solid var(--line);background:var(--well);border-radius:6px;padding:10px 6px 8px;display:flex;flex-direction:column;align-items:center;gap:8px}
.fab .swatch{width:72%;height:26px;display:flex;align-items:flex-end}
.fab .swatch span{display:block;width:100%;background:var(--ink);border-radius:1px}
.fab small{font-size:12px;color:var(--mute)}
.fab[aria-pressed=true]{background:var(--sel);border-color:var(--sel);color:#fff}
.fab[aria-pressed=true] .swatch span{background:#fff}
.fab[aria-pressed=true] small{color:#C9CBCF}
.row{display:flex;flex-wrap:wrap;gap:6px}
.text{background:var(--well);border:1px solid var(--line);border-radius:6px;padding:10px 12px;font-size:14px;max-height:180px;overflow:auto;white-space:pre-wrap}
input[type=text]{width:100%;border:1px solid var(--line);border-radius:6px;padding:7px 10px;font:inherit;font-size:14px;background:var(--well)}
.actions{display:flex;gap:8px;margin-top:14px;align-items:center}
.go{background:var(--accent);color:#fff;border:0;border-radius:6px;padding:9px 16px}
.go:disabled{opacity:.4;cursor:default}
.ghost{background:none;border:0;color:var(--mute);padding:9px 6px;text-decoration:underline}
.msg{color:var(--warn);font-size:13px;min-height:20px;margin-top:6px}
.keys{font-size:12px;color:var(--mute);margin-top:18px;line-height:1.7}
kbd{font:inherit;border:1px solid var(--line);border-radius:3px;padding:0 4px;background:var(--well)}
.empty{grid-column:1/-1;display:flex;align-items:center;justify-content:center;padding:40px}
.empty div{max-width:560px}
.empty code{background:var(--well);padding:1px 5px;border-radius:3px}
.hidden{display:none!important}
@media (max-width:900px){main{grid-template-columns:1fr;height:auto}.stage{height:60vh}.side{border-left:0;border-top:1px solid var(--line)}}
</style>
</head>
<body>
<header>
  <h1 id="title">衣服标注</h1>
  <div class="progress"><span id="count"></span><div class="bar"><i id="barfill"></i></div></div>
  <button class="hbtn" id="modeBtn"></button>
  <button class="hbtn primary" id="exportBtn">导出结果</button>
</header>
<main id="main"></main>

<script src="items.js"></script>
<script>
const TYPES = __TYPES__;
const ZONES = __ZONES__;
const FABRICS = [
  {key:'thin', zh:'轻薄', h:2, hint:'雪纺 亚麻'},
  {key:'regular', zh:'普通', h:6, hint:'棉 牛仔'},
  {key:'thick', zh:'厚', h:13, hint:'毛呢 抓绒'},
  {key:'heavy', zh:'填充', h:24, hint:'羽绒 棉服'},
];
const PROBLEMS = [['', '没问题'], ['mismatch', '图文不符'], ['several', '多件分不清'], ['bad_image', '不是衣服 / 看不清']];
const COLS = ['dataset','id','round','photo_type','photo_fabric','photo_conf','type','fabric','problem','note','time'];
const STORE = {shop:'dl4m_hand_shop', repeat:'dl4m_hand_repeat'};
const REPEAT_N = 60;

const ITEMS = window.ITEMS || [];
let mode = localStorage.getItem('dl4m_mode') || 'shop';
const load = m => JSON.parse(localStorage.getItem(STORE[m]) || '[]');
const store = (m, rows) => localStorage.setItem(STORE[m], JSON.stringify(rows));
const keyOf = r => r.dataset + '/' + r.id;
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

function seeded(n){ let s = n; return () => (s = (s * 1664525 + 1013904223) % 4294967296) / 4294967296; }
function queueFor(m){
  if (m === 'shop') return ITEMS;
  const first = load('shop').filter(r => !r.problem);
  const ids = new Set(first.map(keyOf));
  const pool = ITEMS.filter(it => ids.has(keyOf(it)));
  const rnd = seeded(1); const a = pool.slice();
  for (let i = a.length - 1; i > 0; i--){ const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a.slice(0, REPEAT_N);
}
function daysSinceFirst(){
  const rows = load('shop'); if (!rows.length) return null;
  const t = Math.min(...rows.map(r => Date.parse(r.time)));
  return Math.floor((Date.now() - t) / 864e5);
}

let state = null;   // answers for the current image
function current(){
  const done = new Set(load(mode).map(keyOf));
  const q = queueFor(mode);
  return {q, done, item: q.find(it => !done.has(keyOf(it)))};
}

function header(){
  const {q, done} = current();
  const n = q.filter(it => done.has(keyOf(it))).length;
  $('#count').textContent = `${n} / ${q.length}`;
  $('#barfill').style.width = q.length ? (100 * n / q.length) + '%' : '0';
  $('#title').textContent = mode === 'shop' ? '衣服标注' : '重标（检查前后一致）';
  $('#modeBtn').textContent = mode === 'shop' ? '切换到重标' : '回到第一轮';
}

function typeButtons(name, value){
  return '<div class="zones">' + ZONES.map(([z, zh]) =>
    `<div class="zone"><b>${zh}</b>` + TYPES.filter(t => t.zone === z).map(t =>
      `<button class="chip" data-g="${name}" data-v="${t.key}" aria-pressed="${value === t.key}">${esc(t.zh)}</button>`).join('') + '</div>'
  ).join('') + `<div class="zone"><b></b>` +
    [['other','不在列表里'],['unknown','看不出']].map(([k, zh]) =>
      `<button class="chip" data-g="${name}" data-v="${k}" aria-pressed="${value === k}">${zh}</button>`).join('') + '</div></div>';
}
function fabricButtons(name, value, allowUnsure){
  let h = '<div class="fabrics">' + FABRICS.map((f, i) =>
    `<button class="fab" data-g="${name}" data-v="${f.key}" aria-pressed="${value === f.key}" title="按 ${i+1}">
       <span class="swatch"><span style="height:${f.h}px"></span></span>${f.zh}<small>${f.hint}</small></button>`).join('') + '</div>';
  if (allowUnsure) h += `<div class="row" style="margin-top:6px"><button class="chip" data-g="${name}" data-v="unsure" aria-pressed="${value === 'unsure'}" title="按 0">看不出</button></div>`;
  return h;
}
function choiceButtons(name, opts, value){
  return '<div class="row">' + opts.map(([v, zh]) =>
    `<button class="chip" data-g="${name}" data-v="${v}" aria-pressed="${value === v}">${zh}</button>`).join('') + '</div>';
}

function render(){
  header();
  const main = $('#main');
  if (!ITEMS.length){
    main.innerHTML = `<div class="empty"><div><h2>还没有图片</h2><p>把 Drive 里 <code>DL4M/data/hand/label_pack.zip</code> 解压到这个文件夹（和 index.html 放在一起），然后刷新页面。</p></div></div>`;
    return;
  }
  if (mode === 'repeat'){
    const d = daysSinceFirst();
    if (d === null){ main.innerHTML = `<div class="empty"><div><h2>先做第一轮</h2><p>重标要从第一轮标好的图里抽。</p></div></div>`; return; }
    if (d < 7 && !state?.ignoreWait){
      main.innerHTML = `<div class="empty"><div><h2>第一轮开始到现在只有 ${d} 天</h2><p>隔一周再重标，结果才说明你前后判断稳不稳，而不是还记得上次的答案。</p><button class="go" id="anyway">现在就开始</button></div></div>`;
      $('#anyway').onclick = () => { state = {ignoreWait:true}; render(); };
      return;
    }
  }
  const {item} = current();
  if (!item){
    main.innerHTML = `<div class="empty"><div><h2>这一轮标完了</h2><p>点右上角"导出结果"，把下载的 <code>${mode === 'shop' ? 'hand_shop.csv' : 'hand_repeat.csv'}</code> 交给 Claude，或放进 Drive 的 <code>DL4M/data/hand/</code>。</p></div></div>`;
    return;
  }
  if (!state || state.key !== keyOf(item)) state = {key:keyOf(item), step:1, ignoreWait:state?.ignoreWait};
  const s = state;
  const s2 = s.step === 2;
  main.innerHTML = `
    <section class="stage"><div class="well"><img src="images/${esc(item.dataset)}_${esc(item.id)}.jpg" alt="商品图"></div></section>
    <aside class="side">
      ${s2 ? `<div class="step locked"><h2>第一步：只看图片</h2><div>${esc(nameOf(s.ptype))}，${esc(fabName(s.pfab))}${s.pfab === 'unsure' ? '' : '，' + (s.pconf === 'sure' ? '有把握' : '拿不准')}</div></div>` : ''}
      <div class="step ${s2 ? 'hidden' : ''}">
        <h2>第一步：只看图片</h2>
        <div class="q">类型</div>${typeButtons('ptype', s.ptype)}
        <div class="q">面料档</div>${fabricButtons('pfab', s.pfab, true)}
        <div class="q ${s.pfab === 'unsure' ? 'hidden' : ''}">把握程度</div>
        <div class="${s.pfab === 'unsure' ? 'hidden' : ''}">${choiceButtons('pconf', [['sure','有把握'],['unsure','拿不准']], s.pconf)}</div>
        ${s2 ? '' : `<div class="actions"><button class="go" id="next1">看文字</button><button class="ghost" id="undo">改上一张</button></div><div class="msg" id="msg"></div>`}
      </div>
      ${s2 ? `
      <div class="step">
        <h2>第二步：看文字后的最终答案</h2>
        <div class="text">${esc(item.text || '（没有文字）')}</div>
        <div class="q">类型</div>${typeButtons('type', s.type)}
        <div class="q">面料档</div>${fabricButtons('fab', s.fab, false)}
        <div class="q">图片情况</div>${choiceButtons('prob', PROBLEMS, s.prob)}
        <div class="q">备注</div><input type="text" id="note" placeholder="可不填" value="${esc(s.note || '')}">
        <div class="actions"><button class="go" id="save">保存，下一张</button><button class="ghost" id="back">回到第一步</button></div>
        <div class="msg" id="msg"></div>
      </div>` : ''}
      <div class="keys">快捷键：<kbd>1</kbd>–<kbd>4</kbd> 面料档，<kbd>0</kbd> 看不出，<kbd>S</kbd> 有把握，<kbd>D</kbd> 拿不准，<kbd>Enter</kbd> 下一步 / 保存。答案存在这个浏览器里，关掉再打开会接着标。</div>
    </aside>`;
  main.querySelectorAll('[data-g]').forEach(b => b.onclick = () => pick(b.dataset.g, b.dataset.v));
  if (!s2){ $('#next1').onclick = next1; $('#undo').onclick = undo; }
  else { $('#save').onclick = save; $('#back').onclick = () => { s.step = 1; render(); };
         $('#note').oninput = e => s.note = e.target.value; }
}

function nameOf(k){ const t = TYPES.find(t => t.key === k); return t ? t.zh : ({other:'不在列表里', unknown:'看不出'}[k] || k); }
function fabName(k){ const f = FABRICS.find(f => f.key === k); return f ? f.zh : '面料看不出'; }
const FIELD = {ptype:'ptype', pfab:'pfab', pconf:'pconf', type:'type', fab:'fab', prob:'prob'};
function pick(g, v){
  if (state.step === 2 && g.startsWith('p')) return;   // step 1 is locked once you have seen the text
  state[FIELD[g]] = v; render();
}
function next1(){
  const s = state;
  if (!s.ptype || !s.pfab || (s.pfab !== 'unsure' && !s.pconf)){ $('#msg').textContent = '先选类型、面料档和把握程度'; return; }
  s.step = 2;
  if (s.type === undefined) s.type = s.ptype;
  if (s.fab === undefined && s.pfab !== 'unsure') s.fab = s.pfab;
  if (s.prob === undefined) s.prob = '';
  render(); $('.side').scrollTop = 0;
}
function save(){
  const s = state;
  if (!s.type || !s.fab){ $('#msg').textContent = '最终的类型和面料档都要选'; return; }
  const [dataset, id] = s.key.split(/\/(.*)/s);
  const rows = load(mode);
  rows.push({dataset, id, round:mode, photo_type:s.ptype, photo_fabric:s.pfab,
             photo_conf: s.pfab === 'unsure' ? 'cannot_tell' : s.pconf,
             type:s.type, fabric:s.fab, problem:s.prob || '', note:(s.note || '').trim(),
             time:new Date().toISOString().slice(0, 19)});
  store(mode, rows); state = {ignoreWait:state.ignoreWait}; render();
}
function undo(){
  const rows = load(mode); const last = rows.pop(); if (!last) return;
  store(mode, rows);
  state = {key:keyOf(last), step:1, ptype:last.photo_type, pfab:last.photo_fabric,
           pconf:last.photo_conf === 'cannot_tell' ? undefined : last.photo_conf,
           type:last.type, fab:last.fabric, prob:last.problem, note:last.note, ignoreWait:state?.ignoreWait};
  render();
}
function exportCsv(){
  const rows = load(mode);
  if (!rows.length){ alert('这一轮还没有标好的图'); return; }
  const cell = v => { v = v == null ? '' : String(v); return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; };
  const csv = '﻿' + COLS.join(',') + '\n' + rows.map(r => COLS.map(c => cell(r[c])).join(',')).join('\n') + '\n';
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], {type:'text/csv'}));
  a.download = mode === 'shop' ? 'hand_shop.csv' : 'hand_repeat.csv'; a.click();
}
document.addEventListener('keydown', e => {
  if (!state || !state.key || e.target.tagName === 'INPUT') { if (e.key === 'Enter' && e.target.id === 'note') save(); return; }
  const g = state.step === 1 ? 'pfab' : 'fab';
  if (/^[1-4]$/.test(e.key)) pick(g, FABRICS[+e.key - 1].key);
  else if (e.key === '0' && state.step === 1) pick('pfab', 'unsure');
  else if ((e.key === 's' || e.key === 'S') && state.step === 1) pick('pconf', 'sure');
  else if ((e.key === 'd' || e.key === 'D') && state.step === 1) pick('pconf', 'unsure');
  else if (e.key === 'Enter') state.step === 1 ? next1() : save();
});
$('#modeBtn').onclick = () => { mode = mode === 'shop' ? 'repeat' : 'shop'; localStorage.setItem('dl4m_mode', mode); state = null; render(); };
$('#exportBtn').onclick = exportCsv;
render();
</script>
</body>
</html>
"""

html = (HTML.replace('__TYPES__', json.dumps(types, ensure_ascii=False))
            .replace('__ZONES__', json.dumps([[z, zh] for z, zh in ZONE_ZH.items()], ensure_ascii=False)))
out = HERE.parent / 'label' / 'index.html'
out.parent.mkdir(exist_ok=True)
out.write_text(html, encoding='utf-8')
print('wrote', out, '|', len(types), 'types')
