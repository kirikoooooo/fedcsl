#!/usr/bin/env python3
"""Scan all result/*/status.jsonl for FT1==FT5 collapsed rows (identical seeds).

Collapse signature: status ok, ft1p_mean == ft5p_mean and ft1p_seeds == ft5p_seeds.
Old FT sampling: per-class floor makes 1% and 5% the same subset on small
per-class datasets (e.g., UWave 223/8 -> both 1 sample per class).
"""
from __future__ import annotations

import json
import glob

found = []
for f in sorted(glob.glob('result/**/status.jsonl', recursive=True)):
    for line in open(f, encoding='utf-8'):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        s1, s5 = r.get('ft1p_seeds'), r.get('ft5p_seeds')
        if r.get('status') == 'ok' and s1 is not None and s1 == s5 and r.get('ft1p_mean') == r.get('ft5p_mean'):
            m = r.get('method') or r.get('arm') or r.get('method_id')
            found.append({
                'file': f.replace('\\', '/'),
                'dataset': r.get('dataset'),
                'method': m,
                'ft1p_mean': r.get('ft1p_mean'),
                'log': r.get('log'),
                'k': r.get('k'),
            })

print('=== collapsed rows (FT1==FT5, same seeds) ===')
for x in found:
    print('  {ds:24s} {m:22s} ft1=ft5={v}  k={k} | {f}'.format(
        ds=str(x['dataset']), m=str(x['method']), v=x['ft1p_mean'],
        k=x['k'], f=x['file']))
print('total:', len(found))
