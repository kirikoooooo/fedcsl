# -*- coding: utf-8 -*-
"""验证 capacity 活跃槽前缀计算：数值等价 + 微基准 + 短训精度/时间。

对比：
  FEDCSL_CAPACITY_SLOT_COMPUTE=mask   （旧：全算再掩码）
  FEDCSL_CAPACITY_SLOT_COMPUTE=active （新：只算前缀槽再零填充）

用法:
  python scripts/tools/verify_capacity_active_slots.py
  python scripts/tools/verify_capacity_active_slots.py --train-rounds 3
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PY = str(Path(r"E:\code_tools\miniconda3\envs\CSL\python.exe"))
PLAN = ROOT / "result" / "discovery_plans" / "HAR_K10_alpha0.1" / "sax"
OUT_DIR = ROOT / "task_logs" / "capacity_active_verify"
DATA_MD = ROOT / "data" / "capacity_active_slot_verify.md"
DATA_JSON = ROOT / "data" / "capacity_active_slot_verify.json"

TIMING_RE = re.compile(
    r"\[round\s+(?P<round>\d+)\]\s+timing\s+train=(?P<train>[-+0-9.eE]+)s"
)
LOSS_RE = re.compile(r"avg_loss:(?P<loss>[-+0-9.eE]+|nan)")
ACC_RE = re.compile(
    r"Classification:\s+train=(?P<tr>[-+0-9.eE]+)\s+test=(?P<te>[-+0-9.eE]+)\s+round=(?P<round>\d+)"
)
BEST_RE = re.compile(r"best round is (?P<round>\d+), acc is (?P<acc>[-+0-9.eE]+)")


def load_slot_masks(csv_path: Path, client_id: int = 0):
    from blocks import mix_slot_widths

    rows = list(csv.reader(csv_path.open(encoding="utf-8")))
    hdr, data = rows[0], rows[1:]
    row = next(r for r in data if int(r[0]) == client_id)
    masks = {}
    for i, col in enumerate(hdr[1:]):
        m = int(float(row[i + 1]))
        if m <= 0:
            continue
        # 假设每尺度 40 槽（HAR mix）；caps 由模型 dims 决定，encode 内再 clamp
        masks[i] = mix_slot_widths(m, 40)
    selected = sorted(masks.keys())
    return selected, masks


def numeric_equiv(device: torch.device) -> dict:
    os.environ["FEDCSL_CAPACITY_SLOT_COMPUTE"] = "active"
    # fresh import after env (module already may be loaded; encode reads env dynamically)
    from blocks import LearningShapeletsModelMixDistances

    torch.manual_seed(0)
    lengths = {12: 40, 24: 40, 37: 40, 50: 40, 63: 40, 76: 40, 89: 40, 102: 40}
    model = LearningShapeletsModelMixDistances(
        shapelets_size_and_len=lengths, in_channels=9, dist_measure="mix",
        to_cuda=(device.type == "cuda"), device=device,
    )
    model.eval()
    x = torch.randn(8, 9, 128, device=device)
    selected, masks = load_slot_masks(PLAN / "spread_r50.csv", client_id=0)
    # drop zero scales already handled

    os.environ["FEDCSL_CAPACITY_SLOT_COMPUTE"] = "mask"
    with torch.no_grad():
        st_mask, per_mask = model.encode_mix_forward_selected_scales(
            x, selected, masking=False, slot_masks=masks
        )
    os.environ["FEDCSL_CAPACITY_SLOT_COMPUTE"] = "active"
    with torch.no_grad():
        st_act, per_act = model.encode_mix_forward_selected_scales(
            x, selected, masking=False, slot_masks=masks
        )

    abs_diff = (st_mask - st_act).abs()
    # also check grads on a simple loss
    model.train()
    x2 = torch.randn(4, 9, 128, device=device, requires_grad=False)
    os.environ["FEDCSL_CAPACITY_SLOT_COMPUTE"] = "mask"
    st1, _ = model.encode_mix_forward_selected_scales(x2, selected, slot_masks=masks)
    loss1 = st1.pow(2).mean()
    model.zero_grad(set_to_none=True)
    loss1.backward()
    grads_mask = {
        n: p.grad.detach().clone()
        for n, p in model.named_parameters() if p.grad is not None
    }

    model.zero_grad(set_to_none=True)
    os.environ["FEDCSL_CAPACITY_SLOT_COMPUTE"] = "active"
    st2, _ = model.encode_mix_forward_selected_scales(x2, selected, slot_masks=masks)
    loss2 = st2.pow(2).mean()
    loss2.backward()
    grads_act = {
        n: p.grad.detach().clone()
        for n, p in model.named_parameters() if p.grad is not None
    }

    grad_diffs = []
    for n in grads_mask:
        if n not in grads_act:
            continue
        g1, g2 = grads_mask[n], grads_act[n]
        denom = g1.abs().mean().clamp_min(1e-12)
        grad_diffs.append(float((g1 - g2).abs().mean() / denom))

    return {
        "selected_scales": selected,
        "slot_masks": {str(k): list(v) for k, v in masks.items()},
        "fwd_abs_max": float(abs_diff.max().item()),
        "fwd_abs_mean": float(abs_diff.mean().item()),
        "fwd_rel_max": float((abs_diff / (st_mask.abs() + 1e-12)).max().item()),
        "loss_mask": float(loss1.item()),
        "loss_active": float(loss2.item()),
        "loss_abs_diff": float(abs(loss1.item() - loss2.item())),
        "grad_rel_mean_avg": statistics.mean(grad_diffs) if grad_diffs else None,
        "grad_rel_mean_max": max(grad_diffs) if grad_diffs else None,
        "n_grad_tensors": len(grad_diffs),
    }


def microbench(device: torch.device, iters: int = 40) -> dict:
    from blocks import LearningShapeletsModelMixDistances

    torch.manual_seed(1)
    lengths = {12: 40, 24: 40, 37: 40, 50: 40, 63: 40, 76: 40, 89: 40, 102: 40}
    model = LearningShapeletsModelMixDistances(
        shapelets_size_and_len=lengths, in_channels=9, dist_measure="mix",
        to_cuda=(device.type == "cuda"), device=device,
    )
    model.train()
    x = torch.randn(32, 9, 128, device=device)
    selected, masks = load_slot_masks(PLAN / "spread_r50.csv", client_id=7)

    def run(mode: str):
        os.environ["FEDCSL_CAPACITY_SLOT_COMPUTE"] = mode
        # warmup
        for _ in range(8):
            st, _ = model.encode_mix_forward_selected_scales(x, selected, slot_masks=masks)
            st.pow(2).mean().backward()
            model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            st, _ = model.encode_mix_forward_selected_scales(x, selected, slot_masks=masks)
            st.pow(2).mean().backward()
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            model.zero_grad(set_to_none=True)
        return statistics.mean(times) * 1000, (statistics.stdev(times) * 1000 if len(times) > 1 else 0.0)

    mask_ms, mask_std = run("mask")
    act_ms, act_std = run("active")
    return {
        "mask_ms_mean": mask_ms,
        "mask_ms_std": mask_std,
        "active_ms_mean": act_ms,
        "active_ms_std": act_std,
        "speedup": mask_ms / max(act_ms, 1e-12),
        "client_id": 7,
        "selected": selected,
    }


def parse_train_log(path: Path) -> dict:
    trains, losses = [], []
    test_accs = []
    best_acc = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = TIMING_RE.search(line)
        if m and int(m.group("round")) >= 1:
            trains.append(float(m.group("train")))
        m = LOSS_RE.search(line)
        if m and m.group("loss") != "nan":
            if "round:" in line:
                rm = re.search(r"round:(\d+)", line)
                if rm and int(rm.group(1)) >= 1:
                    losses.append(float(m.group("loss")))
        m = ACC_RE.search(line)
        if m:
            test_accs.append(float(m.group("te")))
        m = BEST_RE.search(line)
        if m:
            best_acc = float(m.group("acc"))
    return {
        "train_mean": statistics.mean(trains) if trains else None,
        "train_std": statistics.stdev(trains) if len(trains) > 1 else 0.0,
        "loss_mean": statistics.mean(losses) if losses else None,
        "test_acc_last": test_accs[-1] if test_accs else None,
        "best_acc": best_acc if best_acc is not None else (test_accs[-1] if test_accs else None),
        "n_train": len(trains),
        "n_loss": len(losses),
    }


def multi_step_parity(device: torch.device, steps: int = 20) -> dict:
    """同初值、同数据、同 SGD：多步后特征/活跃参数应对齐。"""
    from blocks import LearningShapeletsModelMixDistances
    from copy import deepcopy

    torch.manual_seed(123)
    lengths = {12: 40, 24: 40, 37: 40, 50: 40, 63: 40, 76: 40, 89: 40, 102: 40}
    base = LearningShapeletsModelMixDistances(
        shapelets_size_and_len=lengths, in_channels=9, dist_measure="mix",
        to_cuda=(device.type == "cuda"), device=device,
    )
    selected, masks = load_slot_masks(PLAN / "spread_r50.csv", client_id=0)
    xs = [torch.randn(16, 9, 128, device=device) for _ in range(steps)]

    def run(mode: str):
        os.environ["FEDCSL_CAPACITY_SLOT_COMPUTE"] = mode
        model = deepcopy(base)
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=1e-2)
        last = None
        for x in xs:
            opt.zero_grad(set_to_none=True)
            st, _ = model.encode_mix_forward_selected_scales(x, selected, slot_masks=masks)
            loss = st.pow(2).mean()
            loss.backward()
            opt.step()
            last = float(loss.detach().item())
        with torch.no_grad():
            os.environ["FEDCSL_CAPACITY_SLOT_COMPUTE"] = "mask"  # 评估统一用 mask 路径读特征
            st_chk, _ = model.encode_mix_forward_selected_scales(
                xs[-1], selected, slot_masks=masks
            )
        # 恢复该 mode 下参数快照
        state = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
        return last, st_chk.detach().cpu(), state

    loss_m, feat_m, st_m = run("mask")
    loss_a, feat_a, st_a = run("active")
    feat_diff = (feat_m - feat_a).abs()
    param_diffs = []
    for n in st_m:
        d = (st_m[n] - st_a[n]).abs()
        param_diffs.append(float(d.max().item()))
    return {
        "steps": steps,
        "loss_mask_last": loss_m,
        "loss_active_last": loss_a,
        "loss_abs_diff": abs(loss_m - loss_a),
        "feat_abs_max": float(feat_diff.max().item()),
        "feat_abs_mean": float(feat_diff.mean().item()),
        "param_abs_max": max(param_diffs) if param_diffs else None,
        "n_params": len(param_diffs),
    }


def run_train(mode: str, decode: str, rounds: int, seed: int) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = PLAN / f"{decode}.csv"
    log = OUT_DIR / f"train_{decode}_{mode}_r{rounds}.log"
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "FEDCSL_CAPACITY_SLOT_COMPUTE": mode,
    }
    cmd = [
        PY, "-u", "FedCSL_All.py",
        "-dataset", "HAR",
        "--config", "config/configHARScaleBest.yml",
        "--num-client", "10",
        "--num-rounds", str(rounds),
        "--dirichlet-alpha", "0.1",
        "--seed", str(seed),
        "--batch-size", "32",
        "--client-workers", "1",
        "--server-gpu", "0",
        "--eval-every-n-rounds", "10000",
        "--eval-skip-round0",
        "--description", f"cap_active_{decode}_{mode}",
        "--algo", "spilter",
        "--capacity-csv", str(csv_path),
        "--capacity-eval", "union",
        "--spilter-top-m", "4",
    ]
    print(f"===== train {decode} mode={mode} =====", flush=True)
    t0 = time.perf_counter()
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        fh.write(f"# mode={mode} decode={decode}\n")
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"train failed mode={mode} decode={decode} rc={proc.returncode} log={log}")
    stats = parse_train_log(log)
    stats.update({"mode": mode, "decode": decode, "wall_sec": wall, "log": str(log)})
    return stats


def load_trains_from_logs(decodes: list[str], rounds: int) -> list[dict]:
    trains = []
    for decode in decodes:
        for mode in ("mask", "active"):
            log = OUT_DIR / f"train_{decode}_{mode}_r{rounds}.log"
            if not log.exists():
                raise FileNotFoundError(log)
            stats = parse_train_log(log)
            # wall 用日志 mtime 差估不稳；复用已有 json 若有
            stats.update({"mode": mode, "decode": decode, "wall_sec": None, "log": str(log)})
            trains.append(stats)
    return trains


def write_report(equiv: dict, micro: dict, trains: list[dict], multi: dict | None) -> None:
    lines = [
        "# Capacity 活跃槽前缀计算验证",
        "",
        "## 数值等价（encode_mix_forward_selected_scales, r50/c0）",
        "",
        f"- fwd abs max/mean: `{equiv['fwd_abs_max']:.3e}` / `{equiv['fwd_abs_mean']:.3e}`",
        f"- fwd rel max: `{equiv['fwd_rel_max']:.3e}`",
        f"- loss |mask-active|: `{equiv['loss_abs_diff']:.3e}`",
        f"- grad rel mean avg/max: `{equiv['grad_rel_mean_avg']}` / `{equiv['grad_rel_mean_max']}`",
        "",
    ]
    if multi is not None:
        lines += [
            "## 多步 SGD 对齐（同初值/同 batch，r50/c0，20 step）",
            "",
            f"- last loss |mask-active|: `{multi['loss_abs_diff']:.3e}`",
            f"- feat abs max/mean: `{multi['feat_abs_max']:.3e}` / `{multi['feat_abs_mean']:.3e}`",
            f"- param abs max: `{multi['param_abs_max']:.3e}`",
            "",
        ]
    lines += [
        "## 微基准（r50/c7, fwd+bwd）",
        "",
        f"- mask: {micro['mask_ms_mean']:.2f}±{micro['mask_ms_std']:.2f} ms",
        f"- active: {micro['active_ms_mean']:.2f}±{micro['active_ms_std']:.2f} ms",
        f"- **speedup: {micro['speedup']:.2f}×**",
        "",
        "## 短训对照（HAR, workers=1, 末轮 SVM）",
        "",
        "| decode | mode | train_mean (s) | test_acc | best_acc | wall (s) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    by = {}
    for t in trains:
        by.setdefault(t["decode"], {})[t["mode"]] = t
        acc = "-" if t.get("test_acc_last") is None else f"{t['test_acc_last']:.6f}"
        best = "-" if t.get("best_acc") is None else f"{t['best_acc']:.6f}"
        wall = "-" if t.get("wall_sec") is None else f"{t['wall_sec']:.1f}"
        lines.append(
            f"| {t['decode']} | {t['mode']} | {t['train_mean']:.3f} | "
            f"{acc} | {best} | {wall} |"
        )
    lines.append("")
    for decode, modes in by.items():
        if "mask" in modes and "active" in modes:
            tm, ta = modes["mask"]["train_mean"], modes["active"]["train_mean"]
            am, aa = modes["mask"].get("best_acc"), modes["active"].get("best_acc")
            dacc = abs(am - aa) if am is not None and aa is not None else float("nan")
            lines.append(
                f"- `{decode}`: time speedup `{tm / ta:.3f}×`; "
                f"best_acc Δ `{dacc:.6f}`"
            )
    lines += [
        "",
        "默认开启：`FEDCSL_CAPACITY_SLOT_COMPUTE=active`（`blocks.py`）。回退旧路径设 `mask`。",
        "",
    ]
    DATA_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)
    print(f"wrote {DATA_MD}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--train-rounds", type=int, default=3)
    ap.add_argument("--decodes", default="spread_r50,spread_r75")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--from-logs", action="store_true", help="复用已有短训日志，不重跑训练")
    ap.add_argument("--skip-micro", action="store_true")
    ap.add_argument("--multi-steps", type=int, default=20)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    equiv = numeric_equiv(device)
    print("equiv:", json.dumps(equiv, indent=2), flush=True)
    multi = multi_step_parity(device, steps=args.multi_steps)
    print("multi:", json.dumps(multi, indent=2), flush=True)

    if args.skip_micro and DATA_JSON.exists():
        prev = json.loads(DATA_JSON.read_text(encoding="utf-8"))
        micro = prev["micro"]
    else:
        micro = microbench(device, iters=args.iters)
    print("micro:", json.dumps(micro, indent=2), flush=True)

    decodes = [d.strip() for d in args.decodes.split(",") if d.strip()]
    if args.from_logs:
        trains = load_trains_from_logs(decodes, args.train_rounds)
        if DATA_JSON.exists():
            prev = json.loads(DATA_JSON.read_text(encoding="utf-8"))
            wall_map = {
                (t["decode"], t["mode"]): t.get("wall_sec") for t in prev.get("trains", [])
            }
            for t in trains:
                if t["wall_sec"] is None:
                    t["wall_sec"] = wall_map.get((t["decode"], t["mode"]))
    else:
        trains = []
        for decode in decodes:
            for mode in ("mask", "active"):
                trains.append(run_train(mode, decode, args.train_rounds, args.seed))

    payload = {"equiv": equiv, "multi": multi, "micro": micro, "trains": trains}
    DATA_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(equiv, micro, trains, multi)


if __name__ == "__main__":
    main()
