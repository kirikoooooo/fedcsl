#!/usr/bin/env python3
"""Backfill FT 1% collapses with the new quota sampling (isolated output only).

旧 FT 采样在小数据集上让 1% 与 5% 塌缩成同一子集（FT1==FT5，种子相同）。
本脚本对扫描出的塌缩记录，用同一个 checkpoint 以新代码（quota 模式）重跑
FT 1%/5%/100% 探针，结果只写入 result/ft_collapse_backfill/ ——
**不修改任何 status.jsonl / data md / csv 论文表**。

用法:
  python scripts/tools/backfill_ft_collapse.py [--dry-run] [--limit N]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = os.environ.get("PY_BIN") or str(Path(r"E:\code_tools\miniconda3\envs\CSL\python.exe"))
OUT = ROOT / "result" / "ft_collapse_backfill"
STATUS = OUT / "status.jsonl"
LOG_DIR = OUT / "logs"
SUMMARY = OUT / "summary.md"

FT_RE = re.compile(
    r"(?P<pct>[0-9.]+)%\s*\|\s*(?P<seeds>[0-9.eE+\-\.\s,]+)\|\s*"
    r"(?P<mean>[0-9.eE+-]+)\s*±\s*(?P<std>[0-9.eE+-]+)"
)
CKPT_RE = re.compile(r"checkpoint[\\/][^\"' ]+\.pt")


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def scan_collapsed() -> list[dict]:
    """扫描 result/**/status.jsonl 中的塌缩行，附带其日志里的 ckpt 候选。

    另含 status 缺 seeds 但日志 FT 块同样塌缩的手工补充项（如 UWave fedavg）。
    """
    out: list[dict] = []
    seen: set[tuple] = set()
    # 手工补充：status 记录缺 seeds 的已知塌缩行
    EXTRA = [
        {
            'dataset': 'UWaveGestureLibrary',
            'method': 'fedavg',
            'source': 'result/setting_table_fill/status.jsonl (extra, no seeds)',
            'old_ft1': 0.6010,
            'k': 10,
            'log': 'result/setting_table_fill/logs/fill_ft5gap_UWaveGestureLibrary_fedavg.log',
            'ckpts': ['checkpoint/UWaveGestureLibrary/2026-12-15-13fill_ft5gap_UWaveGestureLibrary_fedavg_UWaveGestureLibrary_model_final_round.pt'],
        },
    ]
    for f in sorted(glob.glob(str(ROOT / 'result') + '/**/status.jsonl', recursive=True)):
        if 'ft_collapse_backfill' in f:
            continue
        for line in open(f, encoding='utf-8'):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            s1, s5 = r.get('ft1p_seeds'), r.get('ft5p_seeds')
            if r.get('status') != 'ok' or s1 is None or s1 != s5:
                continue
            if r.get('ft1p_mean') != r.get('ft5p_mean'):
                continue
            log_rel = r.get('log') or ''
            log_path = ROOT / log_rel if log_rel else None
            ckpts: list[str] = []
            if log_path and log_path.is_file():
                text = log_path.read_text(encoding='utf-8', errors='replace')
                ckpts = [m for m in CKPT_RE.findall(text)]
                # 优先 final-round（原 FT 口径），其次 best model，去重保序
                ckpts = sorted(set(ckpts), key=lambda p: (0 if 'final_round' in p else 1))
            key = (r.get('dataset'), str(r.get('method') or r.get('arm') or r.get('method_id')), r.get('log'))
            if key in seen:
                continue
            seen.add(key)
            out.append({
                'dataset': r.get('dataset'),
                'method': r.get('method') or r.get('arm') or r.get('method_id'),
                'source': f.replace('\\', '/'),
                'old_ft1': r.get('ft1p_mean'),
                'old_ft5': r.get('ft5p_mean'),
                'k': r.get('k') or 10,
                'log': log_rel,
                'ckpts': ckpts,
            })
    out.extend(EXTRA)
    return out


def done_keys() -> set[tuple]:
    if not STATUS.is_file():
        return set()
    out = set()
    for line in STATUS.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get('status') == 'ok':
            out.add((r.get('dataset'), str(r.get('method')), r.get('log')))
    return out


def parse_ft(text: str) -> dict:
    out = {}
    for m in FT_RE.finditer(text):
        ratio = round(float(m.group('pct')) / 100.0, 4)
        seeds = [float(x.strip()) for x in m.group('seeds').split(',') if x.strip()]
        out[ratio] = (float(m.group('mean')), float(m.group('std')), seeds)
    return out


def run_probe(rec: dict, ckpt: str) -> dict:
    ds = rec['dataset']
    k = int(rec.get('k') or 10)
    tag = 'ftfix_' + str(rec['method']).replace(' ', '_').replace('/', '_')
    desc = f"ftfix_{ds}_{tag}_{int(time.time()) % 100000}"
    log_path = LOG_DIR / f"{desc}.log"
    cfg = ROOT / 'config' / 'uea30_fedcsl_tuned' / f"{ds}.yml"
    cfg = str(cfg) if cfg.is_file() else 'config/configACF.yml'
    ckpt_norm = str(ckpt).replace('\\', '/')
    cmd = [
        PY, '-u', 'FedCSL_All.py',
        '-dataset', ds,
        '--config', cfg,
        '--algo', 'fedcsl',
        '--num-client', str(k),
        '--num-rounds', '0',
        '--dirichlet-alpha', '0.1',
        '--seed', '42',
        '--batch-size', '32',
        '--server-gpu', '0',
        '--client-gpus', '0',
        '--client-workers', '2',
        '--load-state', ckpt_norm,
        '--ft-ratios', '0.01,0.05,1.0',
        '--ft-seeds', '3',
        '--ft-val-split', '0.2',
        '--ft-min-samples', '50',
        '--eval-every-n-rounds', '10000',
        '--eval-last-n-rounds', '0',
        '--description', desc,
        '--scale-memory-cache',
    ]
    print('=====', ' '.join(cmd), flush=True)
    t0 = time.perf_counter()
    with log_path.open('w', encoding='utf-8', errors='replace') as fh:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT,
            env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1',
                 'CUDA_VISIBLE_DEVICES': '0',
                 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'},
        )
    wall = time.perf_counter() - t0
    ft = parse_ft(log_path.read_text(encoding='utf-8', errors='replace'))
    f1 = ft.get(0.01)
    f5 = ft.get(0.05)
    f100 = ft.get(1.0)
    return {
        'ts': _now(),
        'dataset': ds,
        'method': rec['method'],
        'source': rec['source'],
        'log': str(log_path.relative_to(ROOT)).replace('\\', '/'),
        'ckpt': ckpt_norm,
        'status': 'ok' if proc.returncode == 0 and f1 is not None and f5 is not None else 'fail',
        'returncode': proc.returncode,
        'wall_sec': round(wall, 1),
        'old_ft1_ft5': rec['old_ft1'],
        'ft1p_mean': None if f1 is None else f1[0],
        'ft1p_std': None if f1 is None else f1[1],
        'ft1p_seeds': None if f1 is None else f1[2],
        'ft5p_mean': None if f5 is None else f5[0],
        'ft5p_std': None if f5 is None else f5[1],
        'ft5p_seeds': None if f5 is None else f5[2],
        'ft100p_mean': None if f100 is None else f100[0],
        'ft100p_std': None if f100 is None else f100[1],
        'ft100p_seeds': None if f100 is None else f100[2],
        'error': None if proc.returncode == 0 else 'nonzero returncode',
    }


def write_summary() -> None:
    if not STATUS.is_file():
        return
    rows = []
    for line in STATUS.read_text(encoding='utf-8').splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except Exception:
                continue

    def fmt(x):
        return '—' if x is None else f'{float(x):.4f}'

    lines = [
        '# FT collapse backfill (new quota sampling, isolated — not merged into paper tables)',
        '',
        f'Updated: {_now()}',
        '旧采样: 1% 与 5% 每类取数塌缩 -> FT1==FT5（同种子）。',
        '新采样: 塌缩检测 + 总量配额（quota 模式）。本目录仅存修正值，未写入任何表格。',
        '',
        '| Dataset | Method | old FT1=FT5 | new FT 1% | new FT 5% | Acc100% | wall_s | status | ckpt |',
        '|---|---|---:|---:|---:|---:|---:|---|---|',
    ]
    for r in sorted(rows, key=lambda x: (str(x.get('source')), str(x.get('method')))):
        lines.append(
            f"| {r.get('dataset')} | {r.get('method')} | {fmt(r.get('old_ft1_ft5'))} | "
            f"{fmt(r.get('ft1p_mean'))} | {fmt(r.get('ft5p_mean'))} | {fmt(r.get('ft100p_mean'))} | "
            f"{r.get('wall_sec', '—')} | {r.get('status')} | {r.get('ckpt')} |"
        )
    text = '\n'.join(lines) + '\n'
    OUT.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(text, encoding='utf-8')
    print('wrote', SUMMARY, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    recs = scan_collapsed()
    done = done_keys()
    pending = []
    missing_ckpt = []
    for r in recs:
        if (r['dataset'], str(r['method']), r['log']) in done:
            continue
        ckpt_rel = r['ckpts'][0] if r['ckpts'] else None
        if ckpt_rel is None or not (ROOT / ckpt_rel.replace('\\', '/')).is_file():
            missing_ckpt.append((r['dataset'], r['method'], r['log']))
            continue
        pending.append((r, ckpt_rel))
    if args.limit:
        pending = pending[: args.limit]
    print(f'===== collapsed={len(recs)} pending={len(pending)} missing_ckpt={len(missing_ckpt)} =====')
    for r, ck in pending:
        print(f"  {r['dataset']}/{r['method']} old={r['old_ft1']} ckpt={ck}")
    for ds, m, lg in missing_ckpt:
        print(f'  MISSING-CKPT {ds}/{m} log={lg}')
    if args.dry_run or not pending:
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    write_summary()
    for r, ck in pending:
        rec = run_probe(r, ck)
        with STATUS.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        write_summary()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
