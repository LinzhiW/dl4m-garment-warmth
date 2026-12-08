"""Score a large vision model's photo-only answers against the same keys as the local models.

Usage: python tools/score_llm.py Codex=path/to/answers.csv [Gemini=path/to/other.csv ...]
Only photos that every large model answered are used, for all models alike.

Two tables, each with the large model next to the four local models on exactly the same photos:
  1. all 600 test photos, graded by the text-rule labels (the key of the main test)
  2. the 300 hand-labelled photos, graded by the hand labels (the second check)
Measures: fabric macro F1 (main), fabric accuracy, mean error in levels, share within one level, type accuracy,
and a 95% bootstrap interval for the F1 (2,000 resamples)."""
import csv, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LABEL = ROOT / 'label'
LLMS = dict(a.split('=', 1) for a in sys.argv[1:]) or {'large model': str(Path.home() / 'Desktop' / 'fabric_test' / 'answers.csv')}
FAB = ['thin', 'regular', 'thick', 'heavy']
LOCAL = {'resnet50': 'ResNet-50', 'clip': 'CLIP', 'v2_dino': 'DINOv3', 'dino': 'DINOv2'}

def read(p): return list(csv.DictReader(open(p, encoding='utf-8-sig')))
key = read(LABEL / 'llm_key.csv')
hand = {(r['dataset'], r['id']): r for r in read(LABEL / 'hand_shop_v2.csv')}
preds = {}   # (model, dataset, id) -> row; also carries the rule label and rule type
for r in read(LABEL / 'test_predictions_seed0.csv'):
    preds.setdefault((r['model'], r['dataset'], r['id']), r)
ANS = {n: {r['q'].strip(): r for r in read(p)} for n, p in LLMS.items()}
ok_q = lambda q: all(a.get(q, {}).get('fabric', '').strip().lower() in FAB for a in ANS.values())
skipped = [k['q'] for k in key if not ok_q(k['q'])]
if skipped: print(len(skipped), 'photos not answered by every large model are left out for everyone:', skipped[:5], '...')
key = [k for k in key if ok_q(k['q'])]

def f1(y, p):
    out = []
    for c in range(4):
        tp = ((y == c) & (p == c)).sum(); fp = ((y != c) & (p == c)).sum(); fn = ((y == c) & (p != c)).sum()
        if tp + fp + fn: out.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(out))

def idx(f): f = (f or '').strip().lower(); return FAB.index(f) if f in FAB else -1

def table(title, rows, truth, truth_type):
    """rows: key rows to use; truth(k) -> fabric label; truth_type(k) -> type label or None."""
    y = np.array([idx(truth(k)) for k in rows])
    who = {n: [(a[k['q']]['fabric'], a[k['q']].get('type', '').strip()) for k in rows] for n, a in ANS.items()}
    for m, nice in LOCAL.items():
        who[nice] = [(preds[(m, k['dataset'], k['id'])]['pred_fabric'], preds[(m, k['dataset'], k['id'])]['pred_type']) for k in rows]
    tt = [truth_type(k) for k in rows]
    rng = np.random.default_rng(0); boots = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
    print(f'\n{title} (n = {len(rows)})')
    print(f"{'':12s} {'F1':>6s} {'95% CI':>13s} {'acc':>6s} {'error':>6s} {'within 1':>9s} {'type acc':>9s}")
    for w, ap in who.items():
        p = np.array([idx(a[0]) for a in ap]); ok = p >= 0
        b = [f1(y[i], p[i]) for i in boots]
        tok = [a[1] == t for a, t in zip(ap, tt) if t]
        print(f"{w:12s} {f1(y, p):6.3f} {np.percentile(b, 2.5):6.3f}-{np.percentile(b, 97.5):.3f} {(y == p).mean():6.3f} "
              f"{np.abs(y[ok] - p[ok]).mean():6.3f} {(np.abs(y[ok] - p[ok]) <= 1).mean():9.3f} {np.mean(tok):9.3f}")

rule = lambda k: preds[('dino', k['dataset'], k['id'])]['fabric']
rule_type = lambda k: preds[('dino', k['dataset'], k['id'])]['type'] or None
table('1. Test photos, graded by the text-rule labels', key, rule, rule_type)
hk = [k for k in key if k['source'] == 'hand']
table('2. Hand-labelled photos, graded by my hand labels', hk,
      lambda k: hand[(k['dataset'], k['id'])]['fabric'],
      lambda k: hand[(k['dataset'], k['id'])]['type'] if hand[(k['dataset'], k['id'])]['type'] not in ('unknown', 'other') else None)
