"""FedCSL 主入口：负责数据加载、客户端/服务器初始化、客户端选择与聚合、下游 SVC 评估。

SCAFFOLD / FedProto 等 FL-bench 原生算法会在识别到 ``algo`` 字段后路由到
``algo/baseline_runner.run_baseline``，跳过多尺度对比流程。
"""

import argparse
import copy
import os
import random
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import torch
import torch.distributed as dist
import yaml
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from torch import nn, optim

from algo.client_selection import make_selector, available_methods
from algo.contrastive import get_scale_transfer_config, is_scale_transfer_enabled
from algo.contrastive.proto_relation import aggregate_global_prototypes
from algo.covariate_shift import apply_covariate_shift_from_env
from algo.scale_allocation import knapsack_lagrangian_assign
from algo.shapelet_knapsack import (
    extract_encoder_state,
    load_plan as load_shapelet_knapsack_plan,
    unwrap_state_dict,
    validate_plan_layout,
)
from algo.shapelet_scalar_mask import (
    apply_scalar_masks_to_model,
    apply_scalar_masks_to_state_dict,
    load_scalar_mask,
)
from algo.shapelet_diversity import (
    append_round_diversity_record,
    build_round_diversity_record,
)
from blocks import mix_slot_widths, strict_capacity_plan_from_csv
from dataset_utils import *   # noqa: F401,F403  (LoadDataset_* 全家桶)
from fedavg import fedavg
from fedutil import cal_score, normalize_to_near_one
from train import LearningShapeletsCL
from utils import period_score

# ---------------------------------------------------------------------------
# 诊断日志开关：export SPILTER_DEBUG=1 启用，默认关闭
# ---------------------------------------------------------------------------


def _append_text_to_log(log_path, text):
    if not log_path:
        return
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    # Windows MAX_PATH(260)：长描述文件名会超限，加 \\?\ 前缀走长路径 API
    if os.name == "nt" and not str(log_path).startswith("\\\\?\\"):
        log_path = "\\\\?\\" + os.path.abspath(str(log_path))
    with open(log_path, mode="a+", encoding="utf-8") as f:
        f.write(text)


def _emit_obs_progress(payload):
    """Write a progress snapshot for the Prometheus exporter when enabled.

    Enabled only when FEDCSL_RUN_DIR is set (local observability runner or an
    Argo step). Observability failures must never break training.
    """
    run_dir = os.environ.get("FEDCSL_RUN_DIR")
    if not run_dir:
        return
    try:
        from observability.progress import write_progress
        data = dict(payload)
        data.setdefault("phase", os.environ.get("FEDCSL_PHASE", "pretrain"))
        data.setdefault("pid", os.getpid())
        write_progress(run_dir, data)
    except Exception as exc:  # pragma: no cover - best-effort telemetry
        print(f"[observability] progress write failed: {exc}", flush=True)


def _normalize_loss_breakdown(loss_entry):
    if isinstance(loss_entry, dict):
        normalized = {key: float(loss_entry.get(key, 0.0) or 0.0) for key in _LOSS_KEYS}
        normalized["primary_scale"] = int(loss_entry.get("primary_scale", -1))
        return normalized

    if isinstance(loss_entry, (list, tuple)):
        normalized = {key: 0.0 for key in _LOSS_KEYS}
        normalized["total"] = float(loss_entry[0]) if len(loss_entry) > 0 else 0.0
        normalized["cca"] = float(loss_entry[2]) if len(loss_entry) > 2 else 0.0
        normalized["sdl"] = float(loss_entry[3]) if len(loss_entry) > 3 else 0.0
        normalized["primary_scale"] = int(loss_entry[4]) if len(loss_entry) > 4 else -1
        return normalized

    normalized = {key: 0.0 for key in _LOSS_KEYS}
    normalized["total"] = float(loss_entry or 0.0)
    normalized["primary_scale"] = -1
    return normalized


def _mean_loss_breakdown(losses):
    if not losses:
        return {**{key: 0.0 for key in _LOSS_KEYS}, "primary_scale": -1}

    breakdowns = [_normalize_loss_breakdown(loss) for loss in losses]
    means = {}
    for key in _LOSS_KEYS:
        value = float(np.mean([loss[key] for loss in breakdowns]))
        means[key] = value if np.isfinite(value) else 0.0
    primary_scales = [loss["primary_scale"] for loss in breakdowns if loss.get("primary_scale", -1) >= 0]
    means["primary_scale"] = int(primary_scales[0]) if primary_scales else -1
    return means


def _format_exception_block(exc_type, exc_value, exc_traceback):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tb = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
    return (
        "\n"
        "[ERROR] Unhandled exception -----------------------\n"
        f"time: {ts}\n"
        f"type: {getattr(exc_type, '__name__', str(exc_type))}\n"
        f"message: {exc_value}\n"
        f"{tb}"
        "-------------------------------------------\n"
    )


_ACTIVE_RESULT_LOG = None


def _resolve_config_path(path):
    """支持三种写法：
    1. 绝对路径或存在的相对路径 → 直接使用；
    2. 纯文件名或 'config.yml' 等不存在时，自动在 ``config/`` 目录下查找；
    3. 老写法 './configXXX.yml' / 'configXXX.yml' 亦会被重定向到 ``config/configXXX.yml``。
    """
    if os.path.isfile(path):
        return path
    candidate = os.path.join('config', os.path.basename(path))
    if os.path.isfile(candidate):
        print(f"[config] '{path}' 未找到，重定向到 '{candidate}'")
        return candidate
    return path  # 让后续 open 抛出明确错误


parser = argparse.ArgumentParser()
parser.add_argument('-dataset', help='UEA dataset name')
parser.add_argument('-s', '--seed', default=42, type=int, help='random seed')
parser.add_argument('-T', '--temperature', default=0.1, type=float, help='temperature')
parser.add_argument('-l', '--lmd', default=1e-2, type=float, help='multi-scale alignment weight')
parser.add_argument('-ls', '--lmd_s', default=1.0, type=float, help='SDL weight')
parser.add_argument('-a', '--alpha', default=0.5, type=float, help='covariance matrix decay')
parser.add_argument('-b', '--batch-size', type=int, default=None,
                    help='Batch size (None=use config file value)')
parser.add_argument('--gamma', type=float, default=None,
                    help='Override model.params.gamma (local loss weight; zeta=1-gamma)')
parser.add_argument('--beta', type=float, default=None,
                    help='Override model.params.beta (ACF period-score fusion coefficient)')
parser.add_argument('--loss-base-weight', type=float, default=None,
                    help='Multiplier for the local InfoNCE base loss (default: config/1.0)')
parser.add_argument('--loss-joint-weight', type=float, default=None,
                    help='Multiplier for the JointCL/JointKD group (default: config/1.0)')
parser.add_argument('--loss-scale-local-weight', type=float, default=None,
                    help='Multiplier for the per-scale local contrastive group (default: config/1.0)')
parser.add_argument('--loss-scale-global-weight', type=float, default=None,
                    help='Multiplier for the per-scale global CL/KD group (default: config/1.0)')
parser.add_argument('--enable-scale-cl-transfer', action='store_true', default=False,
                    help='Enable the generic per-scale InfoNCE transfer (contrastive only, no KD); '
                         'replaces joint/scale-CL/KD switches by default, or coexists when '
                         '--scale-transfer-coexist is set')
parser.add_argument('--scale-transfer-weight', '--loss-scale-transfer-weight',
                    dest='scale_transfer_weight', type=float, default=None,
                    help='Weight for the generic per-scale InfoNCE transfer (default: 0.2 when enabled)')
parser.add_argument('--scale-transfer-reduction', type=str, default=None,
                    choices=['mean', 'sum'],
                    help='Per-scale reduction for the generic scale transfer loss (default: mean)')
parser.add_argument('--scale-transfer-temperature', type=float, default=None,
                    help='InfoNCE temperature for the generic scale transfer loss (default: model T)')
parser.add_argument('--scale-transfer-symmetric', dest='scale_transfer_symmetric',
                    action='store_true', default=None,
                    help='Average teacher->student and student->teacher per-scale InfoNCE')
parser.add_argument('--no-scale-transfer-symmetric', dest='scale_transfer_symmetric',
                    action='store_false',
                    help='Use teacher->student per-scale InfoNCE only')
parser.add_argument('--scale-transfer-scale-weights', type=str, default=None,
                    help='Comma-separated non-negative weights per scale; use none for uniform')
parser.add_argument('--no-scale-transfer-normalize-full', dest='scale_transfer_normalize_full',
                    action='store_false', default=None,
                    help='Disable whole-feature L2 normalization before per-scale slicing')
parser.add_argument('--scale-transfer-coexist', dest='scale_transfer_coexist',
                    action='store_true', default=None,
                    help='Keep ablation joint/scale CL+KD losses and add scale transfer on top')
parser.add_argument('--scale-transfer-replace', dest='scale_transfer_coexist',
                    action='store_false',
                    help='Replace joint/global-scale CL+KD losses with scale transfer (default)')
parser.add_argument('--algo', type=str, default=None,
                    help='Override config.algo, e.g. fedcsl or fedavg')
parser.add_argument('--disable-joint-cl', action='store_true', default=False,
                    help='Force ablation.UseJointCL=false for this run')
parser.add_argument('--disable-joint-kd', action='store_true', default=False,
                    help='Force ablation.UseJointKD=false for this run')
parser.add_argument('--disable-scale-cl', action='store_true', default=False,
                    help='Force ablation.UseScaleCL=false for this run')
parser.add_argument('--disable-scale-kd', action='store_true', default=False,
                    help='Force ablation.UseScaleKD=false for this run')
parser.add_argument('--disable-acf', action='store_true', default=False,
                    help='Force ablation.UseACF=false for this run')
parser.add_argument('--enable-joint-cl', action='store_true', default=False,
                    help='Force ablation.UseJointCL=true (pluggable JointCL on baselines)')
parser.add_argument('--enable-scale-cl', action='store_true', default=False,
                    help='Force ablation.UseScaleCL=true (pluggable ScaleCL on baselines)')
parser.add_argument('--enable-joint-kd', action='store_true', default=False,
                    help='Force ablation.UseJointKD=true')
parser.add_argument('--enable-scale-kd', action='store_true', default=False,
                    help='Force ablation.UseScaleKD=true')
parser.add_argument('--enable-cross-scale-negatives', action='store_true', default=False,
                    help='Use other length-scale features as additional SCALA negatives')
parser.add_argument('--enable-cross-scale-positives', action='store_true', default=False,
                    help='Treat all scales of the same sample as SCALA positives')
parser.add_argument('--enable-scale-reg', action='store_true', default=False,
                    help='Enable global scale-direction diversity regularizer')
parser.add_argument('--loss-scale-reg-weight', type=float, default=None,
                    help='Multiplier for the global scale-direction diversity regularizer')
parser.add_argument('--enable-scale-dep', action='store_true', default=False,
                    help='Enable cross-scale dependency matrix diversity regularizer')
parser.add_argument('--loss-scale-dep-weight', type=float, default=None,
                    help='Multiplier for the cross-scale dependency matrix regularizer')
parser.add_argument('--scale-dep-mode', type=str, default=None,
                    help='Cross-scale dependency regularizer mode: kernel|moment|cos2')
parser.add_argument('--scale-dep-temperature', type=float, default=None,
                    help='Gaussian-kernel temperature for scale_dep kernel mode')
parser.add_argument('-g', '--to-cuda', default=True, type=bool)
parser.add_argument('-e', '--eval-per-x-epochs', default=10, type=int)
parser.add_argument('-d', '--dist-measure', default='mix', type=str)
#parser.add_argument('-r', '--rank', default=-1, type=int)
parser.add_argument('-w', '--world-size', default=-1, type=int)
parser.add_argument('-p', '--port', default=15535, type=int)
parser.add_argument('-r', '--resize', default=0, type=int)
parser.add_argument('-c', '--checkpoint', default=False, type=bool)
parser.add_argument('--task', default='classification', type=str)
parser.add_argument('--config', default='./config.yml', type=str, help='Path to the config file')
# 客户端选择超参数（命令行参数，会覆盖配置文件中的值）
parser.add_argument('--use-client-selection', action='store_true', help='Enable client selection')
parser.add_argument('--client-selection-ratio', type=float, default=None, help='Client selection ratio (0.0-1.0)')
parser.add_argument('--client-selection-method', type=str, default=None, choices=['uniform', 'omp', 'oort', 'fedcs'], help='Client selection: uniform, omp, oort, or fedcs (adaptive client sampling)')
parser.add_argument('--min-selection-prob', type=float, default=None, help='Minimum selection probability')
parser.add_argument('--ema-alpha', type=float, default=None, help='EMA smoothing coefficient (0.0-1.0)')
parser.add_argument('--select-before-local-training', action='store_true', default=False,
                    help='Sample participants before local training (true partial participation; uniform sampler only)')
parser.add_argument('--sync-global-each-round', action='store_true', default=False,
                    help='Synchronize FedAvg clients to the global model before each local round')
parser.add_argument('--description', type=str, default=None, help='Experiment description (overrides config file)')
parser.add_argument('--dirichlet-alpha', type=float, default=None, help='Dirichlet alpha for data heterogeneity (overrides config file)')
parser.add_argument('--num-client', type=int, default=None, help='Number of federated clients (overrides config file)')
parser.add_argument('--num-rounds', type=int, default=None, help='Number of federated rounds (overrides config file)')
parser.add_argument('--num-epoch', type=int, default=None, help='Local training epochs per round (overrides config file)')
parser.add_argument('--sleepedf-train-fraction', type=float, default=1.0,
                    help='Class-stratified fraction of SleepEDF training data (default: 1.0, full data)')
parser.add_argument('--sleepedf-test-fraction', type=float, default=1.0,
                    help='Class-stratified fraction of SleepEDF test data (default: 1.0, full data)')
parser.add_argument('--sleepedf-subset-seed', type=int, default=42,
                    help='Deterministic seed for SleepEDF stratified subset selection (default: 42)')
parser.add_argument('--server-gpu', type=int, default=None, help='GPU id used by the server/model evaluation thread')
parser.add_argument('--client-gpus', type=str, default=None,
                    help='Comma-separated GPU ids for client worker threads, e.g. "0,1,2"')
parser.add_argument('--client-workers', type=int, default=None,
                    help='Number of client training worker threads; default comes from config or 3')
parser.add_argument('--eval-protocol', type=str, default=None, choices=['svm', 'linear_probe'],
                    help='Override downstream evaluation protocol: svm or linear_probe')
parser.add_argument('--eval-every-n-rounds', type=int, default=None,
                    help='Run downstream SVM/linear-probe eval every N federated rounds (default: evaluation.round_eval_interval or 1)')
parser.add_argument('--eval-last-n-rounds', type=int, default=0,
                    help='Always evaluate the final N training rounds (0 disables; paper uses 10)')
parser.add_argument('--eval-skip-round0', action='store_true', default=False,
                    help='Skip the round-0 evaluation when only final/last-N metrics are needed')
parser.add_argument('--shapelet-scales', type=int, default=8,
                    help='Number of shapelet length scales (diagnostic capacity control; default: 8)')
parser.add_argument('--shapelets-per-scale', type=int, default=40,
                    help='Number of shapelets per length scale (diagnostic capacity control; default: 40)')
parser.add_argument('--shapelet-diversity-log', type=str, default=None,
                    help='Optional JSONL path for per-round client Shapelet singular-value entropy D_k.')
parser.add_argument('--shapelet-diversity-every', type=int, default=1,
                    help='Record Shapelet diversity every N federated rounds (default: 1).')
# 下游微调消融（协议 A：冻结 encoder + 线性分类头，见 docs/downstream_finetuning_ablation.md）
parser.add_argument('--ft-ratios', type=str, default=None,
                    help='Comma-separated label ratios for the downstream fine-tuning ablation, '
                         'e.g. "0.01,0.05,0.1,0.2,0.5,1.0". Disabled by default.')
parser.add_argument('--ft-seeds', type=int, default=3,
                    help='Number of stratified sampling seeds per ratio (default 3, report mean±std)')
parser.add_argument('--ft-val-split', type=float, default=0.2,
                    help='Validation split fraction within the labeled subset (fixed rule, default 0.2; '
                         'only applied when the subset has >= --ft-min-samples samples)')
parser.add_argument('--ft-min-samples', type=int, default=50,
                    help='Minimum labeled subset size for enabling the val split (default 50)')
parser.add_argument('--scale-memory-cache', action='store_true', default=False,
                    help='Use persisted scale memory from data/scale_memory/<dataset>_scale_memory.json (skip GPU collection, safe for parallel runs)')
# 可观测性 / Argo 分阶段执行支持
parser.add_argument('--save-final-checkpoint', action='store_true', default=False,
                    help='Save the final-round global model even when fine-tuning is disabled')
parser.add_argument('--final-checkpoint-path', type=str, default=None,
                    help='Explicit path for the final-round checkpoint (used to hand off between Argo steps)')
parser.add_argument('--save-rounds', type=str, default=None,
                    help='Comma-separated 1-based rounds at which to save bare global checkpoints, e.g. 20,50,100,200')
parser.add_argument('--round-checkpoint-dir', type=str, default=None,
                    help='Directory for --save-rounds checkpoints (default: under result/<dataset>)')
parser.add_argument('--load-state', type=str, default=None,
                    help='Load a bare state_dict before training/eval; use with --num-rounds 0 for fine-tune-only runs')
parser.add_argument('--shapelet-knapsack-plan', type=str, default=None,
                    help='JSON plan from scripts/tools/prune_shapelet_checkpoint.py. Rebuilds the shared '
                         'encoder with exact per-scale/per-branch retained Shapelet counts before loading state.')
parser.add_argument('--shapelet-scalar-mask', type=str, default=None,
                    help='Scalar-parameter mask (.pt) from algo.shapelet_scalar_mask. Zeroes and gradient-masks '
                         'individual Shapelet template entries without changing tensor shapes or slot counts.')
parser.add_argument('--capacity-csv', type=str, default=None,
                    help='Per-client capacity CSV (client,s<L>,...; from scripts/tools/discover_capacity.py). '
                         'For fedcsl: capacity_csv allocation + slot masks. '
                         'For SSL baselines (byol/fedu2/orchestra): pluggable prune — shrink shared '
                         'shapelets_size_and_len (uniform width over kept scales).')
parser.add_argument('--capacity-arch-plug', action='store_true',
                    help='With --capacity-csv: shrink shared encoder architecture (for SSL plug / FT of '
                         'pruned SSL ckpt) to the exact CSV slot budget. Skips fedcsl slot-mask capacity_csv mode.')
parser.add_argument('--capacity-eval', type=str, default='union', choices=['union', 'full'],
                    help='Capacity-mode server eval features: union = only slots trained by some client (default); '
                         'full = literal full 8-scale transform')

parser.add_argument('--proto-num', type=int, default=None,
                    help='每尺度聚类原型数 M（csl_official 模式；default: config/8）')
parser.add_argument('--proto-temperature', type=float, default=None,
                    help='原型软分配温度 tau_p（csl_official 模式；default: config/model T）')
parser.add_argument('--agg-weights', type=str, default='fedavg',
                    choices=['fedavg', 'balance_relative', 'fedu2_eua'],
                    help='聚合权重: fedavg=按样本数加权; balance_relative=按各客户端'
                         '更新范数均衡(w_k ∝ 1/‖Δ_k‖), 使相对变化率均衡; '
                         'fedu2_eua=FedU2 的 EUA 聚合(sharpen+MinNorm+服务器梯度步)')
args = parser.parse_args()

scalar_mask = None
if args.shapelet_scalar_mask:
    if not os.path.isfile(args.shapelet_scalar_mask):
        raise SystemExit(f"[shapelet-scalar-mask] 文件不存在: {args.shapelet_scalar_mask}")
    scalar_mask = load_scalar_mask(args.shapelet_scalar_mask)

if not 0.0 < float(args.sleepedf_train_fraction) <= 1.0:
    raise SystemExit("--sleepedf-train-fraction must be in (0, 1]")
if not 0.0 < float(args.sleepedf_test_fraction) <= 1.0:
    raise SystemExit("--sleepedf-test-fraction must be in (0, 1]")

_DEFAULT_EXCEPTHOOK = sys.excepthook
_LOSS_KEYS = (
    "total",
    "base",
    "structure",
    "joint",
    "scale",
    "scale_local",
    "scale_global",
    "scale_reg",
    "scale_dep",
    "cca",
    "sdl",
    "proximal",
    "moon",
)


def _append_text_to_log(log_path, text):
    if not log_path:
        return
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    # Windows MAX_PATH(260)：长描述文件名会超限，加 \\?\ 前缀走长路径 API
    if os.name == "nt" and not str(log_path).startswith("\\\\?\\"):
        log_path = "\\\\?\\" + os.path.abspath(str(log_path))
    with open(log_path, mode="a+", encoding="utf-8") as f:
        f.write(text)


def _emit_obs_progress(payload):
    """Write a progress snapshot for the Prometheus exporter when enabled.

    Enabled only when FEDCSL_RUN_DIR is set (local observability runner or an
    Argo step). Observability failures must never break training.
    """
    run_dir = os.environ.get("FEDCSL_RUN_DIR")
    if not run_dir:
        return
    try:
        from observability.progress import write_progress
        data = dict(payload)
        data.setdefault("phase", os.environ.get("FEDCSL_PHASE", "pretrain"))
        data.setdefault("pid", os.getpid())
        write_progress(run_dir, data)
    except Exception as exc:  # pragma: no cover - best-effort telemetry
        print(f"[observability] progress write failed: {exc}", flush=True)


def _normalize_loss_breakdown(loss_entry):
    if isinstance(loss_entry, dict):
        normalized = {key: float(loss_entry.get(key, 0.0) or 0.0) for key in _LOSS_KEYS}
        normalized["primary_scale"] = int(loss_entry.get("primary_scale", -1))
        return normalized

    if isinstance(loss_entry, (list, tuple)):
        normalized = {key: 0.0 for key in _LOSS_KEYS}
        normalized["total"] = float(loss_entry[0]) if len(loss_entry) > 0 else 0.0
        normalized["cca"] = float(loss_entry[2]) if len(loss_entry) > 2 else 0.0
        normalized["sdl"] = float(loss_entry[3]) if len(loss_entry) > 3 else 0.0
        normalized["primary_scale"] = int(loss_entry[4]) if len(loss_entry) > 4 else -1
        return normalized

    normalized = {key: 0.0 for key in _LOSS_KEYS}
    normalized["total"] = float(loss_entry or 0.0)
    normalized["primary_scale"] = -1
    return normalized


def _mean_loss_breakdown(losses):
    if not losses:
        return {**{key: 0.0 for key in _LOSS_KEYS}, "primary_scale": -1}

    breakdowns = [_normalize_loss_breakdown(loss) for loss in losses]
    means = {}
    for key in _LOSS_KEYS:
        value = float(np.mean([loss[key] for loss in breakdowns]))
        means[key] = value if np.isfinite(value) else 0.0
    primary_scales = [loss["primary_scale"] for loss in breakdowns if loss.get("primary_scale", -1) >= 0]
    means["primary_scale"] = int(primary_scales[0]) if primary_scales else -1
    return means


def _format_exception_block(exc_type, exc_value, exc_traceback):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tb = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
    return (
        "\n"
        "[ERROR] Unhandled exception -----------------------\n"
        f"time: {ts}\n"
        f"type: {getattr(exc_type, '__name__', str(exc_type))}\n"
        f"message: {exc_value}\n"
        f"{tb}"
        "-------------------------------------------\n"
    )


def _fmt_knap_budget(ki):
    """Format knapsack budget info for log messages.

    Handles both uniform (scalar) and per-client (list) budgets.
    """
    budget_val = ki.get('_budget_mb')
    if budget_val is None:
        return 'unconstrained'
    bmin = ki.get('_budget_mb_min')
    bmax = ki.get('_budget_mb_max')
    if bmin is not None and bmax is not None and bmin != bmax:
        return f"{budget_val:.1f}MB [{bmin:.0f}..{bmax:.0f}]"
    return f"{budget_val:.1f}MB"


def _result_log_excepthook(exc_type, exc_value, exc_traceback):
    try:
        if _ACTIVE_RESULT_LOG and exc_type is not None and not issubclass(exc_type, KeyboardInterrupt):
            try:
                _append_text_to_log(
                    _ACTIVE_RESULT_LOG,
                    _format_exception_block(exc_type, exc_value, exc_traceback),
                )
            except Exception:
                pass
    except Exception:
        pass
    _DEFAULT_EXCEPTHOOK(exc_type, exc_value, exc_traceback)


sys.excepthook = _result_log_excepthook


def _resolve_config_path(path):
    """支持三种写法：
    1. 绝对路径或存在的相对路径 → 直接使用；
    2. 纯文件名或 'config.yml' 等不存在时，自动在 ``config/`` 目录下查找；
    3. 老写法 './configXXX.yml' / 'configXXX.yml' 亦会被重定向到 ``config/configXXX.yml``。
    """
    if os.path.isfile(path):
        return path
    candidate = os.path.join('config', os.path.basename(path))
    if os.path.isfile(candidate):
        print(f"[config] '{path}' 未找到，重定向到 '{candidate}'")
        return candidate
    return path  # 让后续 open 抛出明确错误


_config_path = _resolve_config_path(args.config)
with open(_config_path, 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)  # yaml 已返回全新对象，无需再 deepcopy


def _apply_loss_weight_overrides(cfg, cli_args):
    """Apply explicit CLI overrides while preserving legacy defaults."""
    params = cfg.setdefault('model', {}).setdefault('params', {})
    mapping = {
        'gamma': 'gamma',
        'beta': 'beta',
        'loss_base_weight': 'loss_base_weight',
        'loss_joint_weight': 'loss_joint_weight',
        'loss_scale_local_weight': 'loss_scale_local_weight',
        'loss_scale_global_weight': 'loss_scale_global_weight',
        'proto_weight': 'proto_weight',
        'relation_weight': 'relation_weight',
    }
    applied = {}
    for arg_name, config_key in mapping.items():
        value = getattr(cli_args, arg_name, None)
        if value is None:
            continue
        value = float(value)
        if value < 0.0:
            raise SystemExit(f"--{arg_name.replace('_', '-')} must be >= 0, got {value}")
        params[config_key] = value
        applied[config_key] = value
    if getattr(cli_args, 'proto_temperature', None) is not None:
        params['proto_temperature'] = float(cli_args.proto_temperature)
        applied['proto_temperature'] = params['proto_temperature']
    if getattr(cli_args, 'proto_num', None) is not None:
        params['proto_num'] = int(cli_args.proto_num)
        applied['proto_num'] = params['proto_num']
    if getattr(cli_args, 'clientwise', None):
        cfg.setdefault('evaluation', {}).setdefault('clientwise', {})['enabled'] = True
        applied['clientwise'] = True
    return applied


_applied_loss_overrides = _apply_loss_weight_overrides(config, args)
if _applied_loss_overrides:
    print(f"[loss] effective overrides: {_applied_loss_overrides}", flush=True)


def _apply_ablation_overrides(cfg, cli_args):
    """Apply explicit algorithm/ablation overrides without mutating defaults."""
    applied = {}
    algo_override = getattr(cli_args, 'algo', None)
    if algo_override is not None:
        cfg['algo'] = str(algo_override).strip().lower()
        applied['algo'] = cfg['algo']

    ablation = cfg.setdefault('ablation', {})
    disable_mapping = {
        'disable_joint_cl': 'UseJointCL',
        'disable_joint_kd': 'UseJointKD',
        'disable_scale_cl': 'UseScaleCL',
        'disable_scale_kd': 'UseScaleKD',
        'disable_acf': 'UseACF',
    }
    enable_mapping = {
        'enable_joint_cl': 'UseJointCL',
        'enable_joint_kd': 'UseJointKD',
        'enable_scale_cl': 'UseScaleCL',
        'enable_scale_kd': 'UseScaleKD',
    }
    for arg_name, config_key in disable_mapping.items():
        if getattr(cli_args, arg_name, False):
            ablation[config_key] = False
            applied[config_key] = False
    for arg_name, config_key in enable_mapping.items():
        if getattr(cli_args, arg_name, False):
            ablation[config_key] = True
            applied[config_key] = True
    return applied


_applied_ablation_overrides = _apply_ablation_overrides(config, args)
if _applied_ablation_overrides:
    print(f"[ablation] effective overrides: {_applied_ablation_overrides}", flush=True)


def _apply_scale_idea_overrides(cfg, cli_args):
    """Apply opt-in cross-scale contrastive and scale-regularizer overrides."""
    ablation = cfg.setdefault("ablation", {})
    scale_cl = cfg.get("scale_cl")
    scale_cl = dict(scale_cl) if isinstance(scale_cl, dict) else {}
    scale_reg = cfg.get("scale_reg")
    scale_reg = dict(scale_reg) if isinstance(scale_reg, dict) else {}
    scale_dep = cfg.get("scale_dep")
    scale_dep = dict(scale_dep) if isinstance(scale_dep, dict) else {}
    applied = {}

    enable_neg = bool(getattr(cli_args, "enable_cross_scale_negatives", False))
    enable_pos = bool(getattr(cli_args, "enable_cross_scale_positives", False))
    if enable_neg and enable_pos:
        raise SystemExit(
            "--enable-cross-scale-negatives and --enable-cross-scale-positives are mutually exclusive"
        )
    if enable_neg:
        scale_cl["cross_scale_mode"] = "negative"
        ablation["UseScaleCL"] = True
        applied["cross_scale_mode"] = "negative"
    elif enable_pos:
        scale_cl["cross_scale_mode"] = "positive"
        ablation["UseScaleCL"] = True
        applied["cross_scale_mode"] = "positive"

    if getattr(cli_args, "enable_scale_reg", False):
        scale_reg["global_direction_diversity"] = True
        ablation["UseGlobalDirectionDiversity"] = True
        applied["global_direction_diversity"] = True

    weight = getattr(cli_args, "loss_scale_reg_weight", None)
    if weight is not None:
        weight = float(weight)
        if weight < 0.0:
            raise SystemExit(f"--loss-scale-reg-weight must be >= 0, got {weight}")
        scale_reg["weight"] = weight
        applied["scale_reg_weight"] = weight

    if getattr(cli_args, "enable_scale_dep", False):
        scale_dep["enabled"] = True
        ablation["UseScaleDep"] = True
        applied["scale_dep"] = True

    dep_weight = getattr(cli_args, "loss_scale_dep_weight", None)
    if dep_weight is not None:
        dep_weight = float(dep_weight)
        if dep_weight < 0.0:
            raise SystemExit(f"--loss-scale-dep-weight must be >= 0, got {dep_weight}")
        scale_dep["weight"] = dep_weight
        applied["scale_dep_weight"] = dep_weight

    dep_mode = getattr(cli_args, "scale_dep_mode", None)
    if dep_mode is not None:
        dep_mode = str(dep_mode).strip().lower()
        if dep_mode not in {"kernel", "moment", "cos2"}:
            raise SystemExit(
                f"--scale-dep-mode must be one of kernel|moment|cos2, got {dep_mode!r}"
            )
        scale_dep["mode"] = dep_mode
        applied["scale_dep_mode"] = dep_mode

    dep_temp = getattr(cli_args, "scale_dep_temperature", None)
    if dep_temp is not None:
        dep_temp = float(dep_temp)
        if dep_temp <= 0.0:
            raise SystemExit(
                f"--scale-dep-temperature must be > 0, got {dep_temp}"
            )
        scale_dep["temperature"] = dep_temp
        applied["scale_dep_temperature"] = dep_temp

    if scale_cl:
        cfg["scale_cl"] = scale_cl
    if scale_reg:
        cfg["scale_reg"] = scale_reg
    if scale_dep:
        cfg["scale_dep"] = scale_dep
    return applied


_applied_scale_idea_overrides = _apply_scale_idea_overrides(config, args)
if _applied_scale_idea_overrides:
    print(f"[scale-idea] effective overrides: {_applied_scale_idea_overrides}", flush=True)


def _apply_scale_transfer_overrides(cfg, cli_args):
    """Apply generic per-scale InfoNCE transfer overrides (disabled by default)."""
    raw = cfg.get("scale_transfer")
    raw = dict(raw) if isinstance(raw, dict) else {}
    changed = False
    if getattr(cli_args, "enable_scale_cl_transfer", False):
        raw["enabled"] = True
        changed = True
    if getattr(cli_args, "scale_transfer_weight", None) is not None:
        raw["weight"] = float(cli_args.scale_transfer_weight)
        changed = True
    if getattr(cli_args, "scale_transfer_reduction", None) is not None:
        raw["reduction"] = str(cli_args.scale_transfer_reduction).strip().lower()
        changed = True
    if getattr(cli_args, "scale_transfer_temperature", None) is not None:
        raw["temperature"] = float(cli_args.scale_transfer_temperature)
        changed = True
    symmetric = getattr(cli_args, "scale_transfer_symmetric", None)
    if symmetric is not None:
        raw["symmetric"] = bool(symmetric)
        changed = True
    normalize_full = getattr(cli_args, "scale_transfer_normalize_full", None)
    if normalize_full is not None:
        raw["normalize_full"] = bool(normalize_full)
        changed = True
    coexist = getattr(cli_args, "scale_transfer_coexist", None)
    if coexist is not None:
        raw["replace_existing"] = not bool(coexist)
        changed = True
    raw_scale_weights = getattr(cli_args, "scale_transfer_scale_weights", None)
    if raw_scale_weights is not None:
        text = str(raw_scale_weights).strip()
        if text.lower() in {"", "none", "null"}:
            raw["scale_weights"] = None
        else:
            raw["scale_weights"] = [
                float(item.strip()) for item in text.split(",") if item.strip()
            ]
        changed = True
    if changed:
        cfg["scale_transfer"] = raw
    try:
        effective = get_scale_transfer_config(cfg)
    except ValueError as exc:
        raise SystemExit(f"[scale-transfer] 配置错误: {exc}")
    if effective["enabled"] and effective["replace_existing"]:
        ablation = cfg.setdefault("ablation", {})
        for key in ("UseJointCL", "UseJointKD", "UseScaleCL", "UseScaleKD"):
            ablation[key] = False
    return effective


_effective_scale_transfer = _apply_scale_transfer_overrides(config, args)
if _effective_scale_transfer["enabled"]:
    print(f"[scale-transfer] enabled: {_effective_scale_transfer}", flush=True)


def _sanitize_filename(s):
    """按当前操作系统替换非法文件名字符，保证 Win/Linux 兼容。"""
    if s is None:
        return ""
    s = str(s)
    if os.name == "nt":
        # Windows 非法: \ / : * ? " < > |
        invalid_chars = r'\/:*?"<>|'
    else:
        # Linux/macOS: 仅路径分隔符 / 和空字符非法
        invalid_chars = "/\x00"
    for c in invalid_chars:
        s = s.replace(c, "_")
    return s.strip() or "run"


def _parse_round_list(raw):
    if raw is None:
        return set()
    rounds = set()
    for token in str(raw).split(","):
        token = token.strip()
        if not token:
            continue
        try:
            value = int(token)
        except ValueError as exc:
            raise SystemExit(f"invalid --save-rounds value: {token!r}") from exc
        if value < 1:
            raise SystemExit(f"--save-rounds values must be >= 1, got {value}")
        rounds.add(value)
    return rounds


def _save_round_checkpoint(state_dict, round_dir, desc_safe, round_number):
    os.makedirs(round_dir, exist_ok=True)
    path = os.path.join(
        round_dir,
        f"{desc_safe}_round{int(round_number)}.pt",
    )
    tmp_path = path + ".tmp"
    torch.save(state_dict, tmp_path)
    os.replace(tmp_path, path)
    return path


def _result_root():
    return os.environ.get("FEDCSL_RESULT_ROOT", "").strip() or "./result"


def _checkpoint_root():
    return os.environ.get("FEDCSL_CHECKPOINT_ROOT", "").strip() or "./checkpoint"


def _resume_dir():
    override = os.environ.get("FEDCSL_RESUME_DIR", "").strip()
    return override or os.path.join(_checkpoint_root(), "resume")


def _uses_fedcsl_scale_scores(algo_name):
    algo = str(algo_name).lower()
    return algo in (
        "fedcsl",
    )


def _parse_gpu_list(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value]
    value = str(value).strip()
    if not value:
        return []
    gpu_ids = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s), int(end_s)
            step = 1 if end >= start else -1
            gpu_ids.extend(range(start, end + step, step))
        else:
            gpu_ids.append(int(part))
    return gpu_ids


def _make_device(gpu_id, to_cuda=True):
    if to_cuda and torch.cuda.is_available():
        return torch.device(f"cuda:{int(gpu_id)}")
    return torch.device("cpu")


def _state_dict_to_cpu(state_dict, clone=True):
    out = {}
    for key, value in state_dict.items():
        if hasattr(value, "detach"):
            tensor = value.detach().cpu()
            out[key] = tensor.clone() if clone else tensor
        else:
            out[key] = copy.deepcopy(value) if clone else value
    return out


def _load_state_to_model(model, state_dict, strict=False):
    if hasattr(model, "shapelets_euclidean"):
        state_dict = unwrap_state_dict(state_dict)
        state_dict, _ = extract_encoder_state(state_dict)
    model_device = next(model.parameters()).device
    device_state = {
        key: value.to(model_device) if hasattr(value, "to") else value
        for key, value in state_dict.items()
    }
    model.load_state_dict(device_state, strict=bool(strict))


def _plan_capacity_csv_client_scales(csv_path, model, y_fed):
    """从容量 CSV（scripts/tools/discover_capacity.py 输出）读取每客户端计划。

    返回 (plans, scale_hist, slot_masks)：
      plans[cid]     = 活跃尺度全局索引列表（m>0）
      scale_hist[s]  = 启用尺度 s 的客户端数
      slot_masks[cid] = {全局尺度索引: (eu_w, co_w, cc_w) 三分支活跃槽宽}
    """
    import csv as _csv
    lengths = [int(k) for k in model.shapelets_size_and_len.keys()]
    num_clients, num_scales = len(y_fed), len(lengths)
    if not os.path.isfile(csv_path):
        raise SystemExit(f"[capacity] CSV not found: {csv_path}")
    rows = list(_csv.reader(open(csv_path, newline="", encoding="utf-8")))
    if not rows:
        raise SystemExit("[capacity] empty CSV")
    header = [h.strip() for h in rows[0]]
    if header[0].lower() != "client":
        raise SystemExit(f"[capacity] bad CSV header: {header}")
    col = {}
    for j, name in enumerate(header[1:], 1):
        L = int(name.lstrip("s"))
        if L not in lengths:
            raise SystemExit(f"[capacity] CSV scale s{L} not in model pool {lengths}")
        col[L] = j
    if sorted(col) != sorted(lengths):
        raise SystemExit(f"[capacity] CSV columns {sorted(col)} != model scales {sorted(lengths)}")
    plans = [None] * num_clients
    masks = [None] * num_clients
    hist = np.zeros(num_scales, dtype=np.int64)
    for row in rows[1:]:
        if not row or not row[0].strip():
            continue
        cid = int(row[0].strip())
        if not (0 <= cid < num_clients) or plans[cid] is not None:
            raise SystemExit(f"[capacity] bad/duplicate client id {cid}")
        selected, slot_masks = [], {}
        for si, L in enumerate(lengths):
            m, cap = int(row[col[L]].strip()), int(model.shapelets_size_and_len[L])
            if not (0 <= m <= cap):
                raise SystemExit(f"[capacity] client {cid} scale s{L}: m={m} outside [0,{cap}]")
            if m > 0:
                selected.append(si)
                slot_masks[si] = mix_slot_widths(m, cap)
                hist[si] += 1
        if not selected:
            raise SystemExit(f"[capacity] client {cid} has no active scale")
        plans[cid], masks[cid] = selected, slot_masks
    missing = [c for c in range(num_clients) if plans[c] is None]
    if missing:
        raise SystemExit(f"[capacity] CSV missing clients: {missing}")
    return plans, hist, masks


def _prune_shapelets_size_and_len_from_capacity_csv(csv_path, shapelets_size_and_len):
    """Plug an exact-budget per-scale capacity plan into the shared encoder."""
    return strict_capacity_plan_from_csv(csv_path, shapelets_size_and_len)


def _is_ssl_baseline_algo(algo_name):
    # Paper FedSSL / FURL only — see docs/fedssl_methods_sources.md
    return str(algo_name).lower() in (
        "byol",
        "fedbyol",
        "orchestra",
        "fedu2",
        "fedu2-byol",
        "patchtst",
        "fedpatchtst",
        "fedsimclr",
        "simclr",
        "fedmoco",
        "fedmocov2",
        "moco",
        "mocov2",
        "fedsimsiam",
        "simsiam",
        "fedu",
        "fedema",
        "fedx",
        "specloss",
        "orchestra_specloss",
        "fedca",
        "ldawa",
        "fedprotocl",
    )


def _capacity_union_slot_masks(client_slot_masks, num_scales):
    """所有客户端槽掩码的并集（每分支取最大活跃宽），用于服务器容量模式评估。"""
    union = {si: (0, 0, 0) for si in range(num_scales)}
    for masks in client_slot_masks:
        for si, tri in masks.items():
            union[si] = tuple(max(a, b) for a, b in zip(union[si], tri))
    return union


_BRANCH_IDX = {"eu": 0, "co": 1, "cc": 2}


def _capacity_slot_spec(key):
    """容量模式的逐槽聚合键分类: (branch, slot_axis) 或 None（非槽张量，走原整尺度平均）。"""
    if ".prodictor" in key:
        return None
    if "shapelets_euclidean" in key:
        return "eu", 1
    if "shapelets_cosine" in key:
        return "co", 1
    if "shapelets_cross_correlation" in key:
        return "cc", 0
    return None


def _aggregate_scale_updates(server_state, client_scale_states, y_fed, capacity_slot_masks=None,
                             agg_weights="fedavg"):
    """仅聚合每个尺度被上传的参数，其它参数保持 server 原值。

    capacity_slot_masks（可选，容量模式）：per-client {尺度索引: (eu,co,cc) 活跃槽宽}。
    提供时对槽位张量做逐槽掩码加权平均——槽 j 只对被 m 覆盖到 j 的客户端按样本量加权，
    无贡献槽保留服务器原值；非槽张量（prodictor 等）仍走整尺度平均。None 时行为与原实现一致。

    agg_weights（可选）:
      * "fedavg"             —— 按样本数加权（默认，原行为）
      * "balance_relative"   —— 权重 ∝ 1/‖Δ_k‖，使各客户端加权更新的相对变化率
                                （范数）均衡，而不是按样本数量加权平均。
      * "fedu2_eua"          —— 直接用 FedU2 的 EUA 聚合（divergence-aware）：
                                sharpen(样本权重) + MinNorm 求分歧方向最优组合，
                                服务器沿该方向做一步梯度式更新（server_lr=0.1）。
                                容量模式下仍按样本量加权。
    """
    out = {k: v.detach().cpu().clone() for k, v in server_state.items()}
    scale_to_clients = {}
    for cid, payload in enumerate(client_scale_states):
        if not payload:
            continue
        states = payload.get("states", None)
        if not states:
            continue
        for scale_idx, state in states.items():
            if state:
                scale_to_clients.setdefault(int(scale_idx), []).append((cid, state))

    for scale_idx, client_items in scale_to_clients.items():
        keys = list(client_items[0][1].keys())
        if capacity_slot_masks is None and agg_weights == "fedu2_eua":
            # ---- FedU2 EUA：sharpen(样本权重) + MinNorm 方向求解 + 服务器梯度步 ----
            from algo.fedu2_utils import MinNormSolver, sharpen_weights
            sw = torch.tensor(
                [float(len(y_fed[cid])) for cid, _ in client_items],
                dtype=torch.float32,
            )
            sw = sharpen_weights(sw, 0.1)
            vecs = []
            for cid, state in client_items:
                diff = torch.cat(
                    [
                        (server_state[k].detach().cpu().float()
                         - state[k].detach().cpu().float()).reshape(-1)
                        for k in keys
                    ],
                    dim=0,
                )
                norm = diff.norm().clamp(min=1e-12)
                vecs.append((2.0 * diff / norm).cpu().numpy())
            try:
                alpha, _ = MinNormSolver.find_min_norm_element(
                    vecs, sample_weights=sw.cpu().numpy()
                )
                alpha_t = torch.as_tensor(alpha, dtype=torch.float32)
                if not torch.isfinite(alpha_t).all():
                    raise RuntimeError("non-finite alpha")
                alpha_t = alpha_t / alpha_t.sum().clamp(min=1e-12)
            except Exception:
                # MinNorm 失败时回退为按样本数加权平均
                total = sum(len(y_fed[cid]) for cid, _ in client_items)
                if total <= 0:
                    continue
                weights = [len(y_fed[cid]) / total for cid, _ in client_items]
                for key in keys:
                    agg = None
                    for (cid, state), weight in zip(client_items, weights):
                        value = state[key].detach().cpu()
                        agg = value * weight if agg is None else agg + value * weight
                    out[key] = agg
                continue
            combined = None
            for idx, vec in enumerate(vecs):
                piece = torch.from_numpy(vec).float() * float(alpha_t[idx])
                combined = piece if combined is None else combined + piece
            offset = 0
            for key in keys:
                ref = server_state[key].detach().cpu()
                numel = ref.numel()
                grad = combined[offset:offset + numel].view_as(ref.float())
                out[key] = (ref.float() - 0.1 * grad).to(ref.dtype)
                offset += numel
            continue
        # ---- 客户端权重：fedavg 按样本数；balance_relative 按更新范数均衡 ----
        if agg_weights == "balance_relative" and capacity_slot_masks is None:
            deltas = []
            for cid, state in client_items:
                d2 = 0.0
                for key, val in state.items():
                    sv = server_state.get(key)
                    if sv is None:
                        continue
                    d = val.detach().cpu().float() - sv.detach().cpu().float()
                    d2 += float((d * d).sum().item())
                deltas.append(float(np.sqrt(d2)))
            inv = [1.0 / max(d, 1e-12) for d in deltas]
            s = sum(inv)
            weights = [w / s if s > 0 else 1.0 / len(inv) for w in inv]
        else:
            total = sum(len(y_fed[cid]) for cid, _ in client_items)
            if total <= 0:
                continue
            weights = [len(y_fed[cid]) / total for cid, _ in client_items]
        if capacity_slot_masks is None:
            for key in keys:
                agg = None
                for (cid, state), weight in zip(client_items, weights):
                    value = state[key].detach().cpu()
                    agg = value * weight if agg is None else agg + value * weight
                out[key] = agg
            continue
        # ---- 容量模式：逐槽掩码加权平均 ----
        scale_idx = int(scale_idx)
        for key in keys:
            spec = _capacity_slot_spec(key)
            if spec is None:
                agg = None
                for cid, state in client_items:
                    weight = len(y_fed[cid]) / total
                    value = state[key].detach().cpu()
                    agg = value * weight if agg is None else agg + value * weight
                out[key] = agg
                continue
            branch, axis = spec
            base = out[key].float()
            n_slots = base.shape[axis]
            acc = torch.zeros_like(base)
            denom = torch.zeros(n_slots, dtype=torch.float64)
            for cid, state in client_items:
                counts = (
                    capacity_slot_masks[cid].get(scale_idx)
                    if cid < len(capacity_slot_masks) else None
                )
                if counts is None:
                    continue
                w_active = min(int(counts[_BRANCH_IDX[branch]]), n_slots)
                if w_active <= 0:
                    continue
                sl = [slice(None)] * base.dim()
                sl[axis] = slice(0, w_active)
                sl = tuple(sl)
                w = float(len(y_fed[cid]))
                acc[sl] += state[key].detach().cpu().float()[sl] * w
                denom[:w_active] += w
            agg = base.clone()
            for j in range(n_slots):
                if denom[j] <= 0:
                    continue  # 无贡献槽：保留服务器原值
                sl = [slice(None)] * base.dim()
                sl[axis] = j
                sl = tuple(sl)
                agg[sl] = (acc[sl] / denom[j]).to(agg.dtype)
            out[key] = agg
    return out


def _train_client_worker(
    worker_id,
    client_indices,
    device,
    clientList,
    X_fed,
    y_fed,
    total_samples,
    round_idx,
    numEpoch,
    batch_size,
    lr,
    wd,
    momentum,
    use_scale_split_comm,
    server_state_cpu,
    previous_client_states,
    beta,
    shared_kwargs,
    client_scale_plans,
    client_scale_scores,
    capacity_slot_masks=None,
    sync_global_each_round=False,
    global_prototypes=None,
    global_relation=None,
    scalar_mask=None,
):
    if device.type == "cuda":
        torch.cuda.set_device(device)

    # 方案二验证：全局原型/关系矩阵搬到本 worker 的设备（CPU 张量入参）
    gp_dev = None
    gr_dev = None
    if round_idx != 0 and global_prototypes is not None:
        gp_dev = {
            "scales": {
                int(r): t.to(device) for r, t in (global_prototypes.get("scales") or {}).items()
            },
            "joint": global_prototypes.get("joint"),
        }
        if gp_dev["joint"] is not None:
            gp_dev["joint"] = gp_dev["joint"].to(device)
    if round_idx != 0 and global_relation is not None:
        gr_dev = tuple(t.to(device) for t in global_relation)

    teacher = None
    algo_name = str(shared_kwargs.get("config", {}).get("algo", "fedcsl")).lower()
    config_for_teacher = shared_kwargs.get("config", {}) or {}
    ab = config_for_teacher.get("ablation", {}) or {}
    demo_loss = os.environ.get("FEDCSL_DEMO_MS_SCL_LOSS", "").strip().lower()
    demo_needs_teacher = demo_loss in ("fpdc", "fcsc")
    need_teacher = (
        algo_name in ("fedcsl", "fedprox", "moon")
        or is_scale_transfer_enabled(config_for_teacher)
        or demo_needs_teacher
        or bool((config_for_teacher.get("scale_reg") or {}).get("global_direction_diversity", False))
        or any(
            bool(ab.get(k, False))
            for k in (
                "UseJointCL",
                "UseJointKD",
                "UseScaleCL",
                "UseScaleKD",
                "UseGlobalDirectionDiversity",
            )
        )
    )
    if need_teacher and round_idx != 0:
        if demo_needs_teacher:
            # Demo FPDC/FCSC only need the global teacher features.  Construct
            # the teacher without advancing the shared training RNG stream so
            # all five-loss arms keep the same data-order randomness.
            rng_devices = []
            if device.type == "cuda":
                rng_devices = [
                    torch.cuda.current_device() if device.index is None else int(device.index)
                ]
            with torch.random.fork_rng(devices=rng_devices):
                torch.manual_seed(0)
                teacher = LearningShapeletsCL(**{**shared_kwargs, "device": device})
        else:
            teacher = LearningShapeletsCL(**{**shared_kwargs, "device": device})
        _load_state_to_model(teacher.model, server_state_cpu)
        if scalar_mask is not None:
            apply_scalar_masks_to_model(teacher.model, scalar_mask)
        teacher.model.eval()
        for p in teacher.model.parameters():
            p.requires_grad_(False)

    results = []
    for idx in client_indices:
        c = clientList[idx]
        c.set_device(device)
        if algo_name == "moon":
            _load_state_to_model(c.model, server_state_cpu)
        _csl_official_sync = bool(
            (config_for_teacher.get("model", {}).get("params", {}) or {}).get("csl_official", False)
        )
        if sync_global_each_round and (algo_name == "fedavg" or _csl_official_sync):
            # Standard FedAvg synchronizes every participant to the current
            # global model before local work.  The aggregate server model is
            # not merely an evaluation artifact.  Reset momentum as well so a
            # round cannot inherit stale local optimizer state.
            _load_state_to_model(c.model, server_state_cpu)
            c.optimizer = None
        if c.optimizer is None:
            c.set_optimizer(optim.SGD(c.model.parameters(), lr=lr, weight_decay=wd, momentum=momentum))
        else:
            for group in c.optimizer.param_groups:
                group["params"] = list(c.model.parameters())
        if scalar_mask is not None:
            apply_scalar_masks_to_model(c.model, scalar_mask)

        c.Q = len(y_fed[idx]) / total_samples if total_samples > 0 else 0.0
        c.Global_Model = teacher.model if round_idx != 0 and teacher is not None else None
        c.Global_Prototypes = gp_dev
        c.Global_Relation = gr_dev
        previous_model = None
        if algo_name == "moon" and round_idx != 0 and previous_client_states is not None:
            previous_state = previous_client_states[idx] if idx < len(previous_client_states) else None
            if previous_state is not None:
                previous_model = LearningShapeletsCL(**{**shared_kwargs, "device": device})
                _load_state_to_model(previous_model.model, previous_state)
                if scalar_mask is not None:
                    apply_scalar_masks_to_model(previous_model.model, scalar_mask)
                previous_model.model.eval()
                for p in previous_model.model.parameters():
                    p.requires_grad_(False)
        c.Previous_Model = previous_model.model if previous_model is not None else None
        selected_scales = []
        if client_scale_plans is not None and idx < len(client_scale_plans):
            selected_scales = [int(scale_idx) for scale_idx in client_scale_plans[idx]]
        c.Selected_Scales = selected_scales if selected_scales else None
        if client_scale_scores is not None and idx < len(client_scale_scores):
            c.Cached_Scale_Scores = np.asarray(client_scale_scores[idx], dtype=np.float32).copy()
        else:
            c.Cached_Scale_Scores = None
        if capacity_slot_masks is not None and idx < len(capacity_slot_masks):
            c.Capacity_Slot_Masks = capacity_slot_masks[idx]
        else:
            c.Capacity_Slot_Masks = None

        result = {
            "idx": idx,
            "loss": 0.0,
            "loss_breakdown": {key: 0.0 for key in _LOSS_KEYS},
            "state": None,
            "scale_indices": list(selected_scales),
            "scale_states": None,
            "memory_summary": None,
            "worker_id": worker_id,
            "device": str(device),
            "skipped": False,
            "proto_upload": None,
        }

        if len(X_fed[idx]) == 0 or len(y_fed[idx]) == 0:
            print(f"[warn] client {idx} 数据为空，跳过训练")
            result["state"] = _state_dict_to_cpu(c.model.state_dict())
            result["skipped"] = True
            c.Global_Model = None
            c.Previous_Model = None
            c.Selected_Scales = None
            c.Cached_Scale_Scores = None
            c.Capacity_Slot_Masks = None
            results.append(result)
            continue

        if use_scale_split_comm:
            # 容量模式：按计划的全尺度集上传（槽位掩码在 train.py 内生效）
            result["scale_indices"] = [int(s) for s in selected_scales] if selected_scales else list(range(len(c.model.shapelets_size_and_len)))

        # ---- actual GPU peak memory during training ----
        if device is not None and device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        _train_t0 = time.perf_counter()
        losses = c.train(X_fed[idx], epochs=numEpoch, batch_size=batch_size,
                         epoch_idx=-1, lr=lr)
        result["train_sec"] = time.perf_counter() - _train_t0
        result["proto_upload"] = c._proto_upload
        c.Global_Prototypes = None
        c.Global_Relation = None
        actual_peak_mem_mb = None
        if device is not None and device.type == "cuda":
            torch.cuda.synchronize(device)
            actual_peak_mem_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if not losses:
            loss_all = 0.0
            loss_breakdown = {key: 0.0 for key in _LOSS_KEYS}
        else:
            loss_breakdown = _mean_loss_breakdown(losses)
            loss_all = loss_breakdown["total"]
            if not np.isfinite(loss_all):
                print(f"[warn] client {idx} loss NaN/Inf，置 0")
                loss_all = 0.0
                loss_breakdown["total"] = 0.0

        # 显存采集改为服务端集中式（_collect_scale_memory_table），客户端不再采集。
        memory_summary = None

        result["loss"] = loss_all
        result["loss_breakdown"] = loss_breakdown
        if scalar_mask is not None:
            apply_scalar_masks_to_model(c.model, scalar_mask)
        client_state = _state_dict_to_cpu(c.model.state_dict())
        if scalar_mask is not None:
            client_state = apply_scalar_masks_to_state_dict(client_state, scalar_mask)
        result["state"] = client_state
        result["memory_summary"] = memory_summary
        result["actual_peak_mem_mb"] = actual_peak_mem_mb
        if use_scale_split_comm and result["scale_indices"]:
            result["scale_states"] = {
                int(scale_idx): c.model.scale_state_dict(scale_idx, clone=True, cpu=True)
                for scale_idx in result["scale_indices"]
            }
        c.Global_Model = None
        c.Previous_Model = None
        c.Selected_Scales = None
        c.Cached_Scale_Scores = None
        c.Capacity_Slot_Masks = None
        results.append(result)

    return results


# ---------------------------------------------------------------------------
# 下游评估：SVM / Linear Probe（二选一，可由 config.evaluation.protocol 控制）
# ---------------------------------------------------------------------------
_SVC_C_GRID = [10 ** i for i in range(-4, 5)]


def _to_numpy_labels(y):
    if hasattr(y, "cpu"):
        y = y.cpu().numpy()
    return np.asarray(y)


def _round_eval_interval(config, args=None):
    """联邦通信轮下游评估间隔（默认每轮评估一次）。"""
    if args is not None and getattr(args, "eval_every_n_rounds", None) is not None:
        return max(1, int(args.eval_every_n_rounds))
    env_val = os.environ.get("EVAL_EVERY_N_ROUNDS")
    if env_val is not None and str(env_val).strip():
        return max(1, int(env_val))
    cfg = (config or {}).get("evaluation", {}) or {}
    for key in ("round_eval_interval", "eval_every_n_rounds"):
        if key in cfg and cfg[key] is not None:
            return max(1, int(cfg[key]))
    return 1


def _should_eval_at_round(round_idx, num_rounds, interval, last_n=0, skip_round0=False):
    interval = max(1, int(interval))
    last_n = max(0, int(last_n or 0))
    if round_idx == 0 and not skip_round0:
        return True
    if round_idx + 1 >= int(num_rounds):
        return True
    if last_n > 0 and round_idx >= int(num_rounds) - last_n:
        return True
    return (round_idx + 1) % interval == 0


def _evaluation_config(config, protocol_override=None):
    cfg = (config or {}).get("evaluation", {}) or {}
    protocol = protocol_override or os.environ.get("EVAL_PROTOCOL") or cfg.get("protocol", cfg.get("method", "svm"))
    protocol = str(protocol).strip().lower()
    aliases = {
        "svc": "svm",
        "linear": "linear_probe",
        "linear-probe": "linear_probe",
        "probe": "linear_probe",
        "lp": "linear_probe",
    }
    protocol = aliases.get(protocol, protocol)
    if protocol not in {"svm", "linear_probe"}:
        protocol = "svm"

    c_grid = cfg.get("svm_c_grid", _SVC_C_GRID)
    if not isinstance(c_grid, (list, tuple)) or not c_grid:
        c_grid = _SVC_C_GRID
    c_grid = [float(v) for v in c_grid]

    lp = cfg.get("linear_probe", {}) or {}
    return {
        "protocol": protocol,
        "svm_c_grid": c_grid,
        "linear_probe": {
            "lr": float(lp.get("lr", 1e-3)),
            "wd": float(lp.get("wd", 1e-4)),
            "batch_size": int(lp.get("batch_size", 256)),
            "max_epoch": int(lp.get("max_epoch", 200)),
            "eval_interval": int(lp.get("eval_interval", 1)),
            "seed": int(lp.get("seed", 42)),
        },
    }


def _svm_grid_score(task):
    c, transformation, y, eval_transformation, eval_y = task
    clf = SVC(C=float(c), random_state=42)
    clf.fit(transformation, y)
    return float(c), float(accuracy_score(clf.predict(eval_transformation), eval_y))


def _parallel_svm_grid(transformation, y, eval_transformation, eval_y, grid):
    workers = max(1, int(os.environ.get("FEDCSL_SVM_WORKERS", min(len(grid), os.cpu_count() or 1))))
    tasks = [(c, transformation, y, eval_transformation, eval_y) for c in grid]
    if workers == 1:
        return [_svm_grid_score(task) for task in tasks]
    try:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            return list(executor.map(_svm_grid_score, tasks))
    except Exception as exc:
        print(f"[svm] parallel grid failed ({exc}); falling back to serial", flush=True)
        return [_svm_grid_score(task) for task in tasks]


def _eval_svm_train_test(transformation, transformation_test, y_train, y_test, *, c_grid=None):
    y_train = _to_numpy_labels(y_train)
    y_test = _to_numpy_labels(y_test)
    grid = c_grid or _SVC_C_GRID
    scores = _parallel_svm_grid(transformation, y_train, transformation, y_train, grid)
    c_best, best_acc = max(scores, key=lambda item: item[1])
    clf = SVC(C=c_best, random_state=42)
    clf.fit(transformation, y_train)
    train_acc = accuracy_score(clf.predict(transformation), y_train)
    test_acc = accuracy_score(clf.predict(transformation_test), y_test)
    return train_acc, test_acc


def _eval_svm_with_val(transformation_train, transformation_test, transformation_val, y_train, y_test, y_val, *, c_grid=None):
    y_train = _to_numpy_labels(y_train)
    y_test = _to_numpy_labels(y_test)
    y_val = _to_numpy_labels(y_val)
    grid = c_grid or _SVC_C_GRID
    scores = _parallel_svm_grid(
        transformation_train, y_train, transformation_val, y_val, grid
    )
    c_best, best_val_acc = max(scores, key=lambda item: item[1])
    clf = SVC(C=c_best, random_state=42)
    clf.fit(transformation_train, y_train)
    train_acc = accuracy_score(clf.predict(transformation_train), y_train)
    test_acc = accuracy_score(clf.predict(transformation_test), y_test)
    return train_acc, test_acc


def _train_linear_head(
    x_train,
    y_train_enc,
    x_test,
    y_test_enc,
    *,
    x_val=None,
    y_val_enc=None,
    num_classes=None,
    params=None,
    return_model=False,
):
    """训练单层线性分类头（冻结表征之上），返回 (train_acc, test_acc)。

    与下游微调消融协议 A 共用同一训练循环，保证口径一致。
    早停口径：有验证集时在验证集上取 best；否则在训练集上取 best。
    return_model=True 时额外返回训练好的 probe（已移至 CPU）。
    """
    params = params or {}
    lr = float(params.get("lr", 1e-3))
    wd = float(params.get("wd", 1e-4))
    batch_size = max(4, int(params.get("batch_size", 256)))
    max_epoch = max(1, int(params.get("max_epoch", 200)))
    eval_interval = max(1, int(params.get("eval_interval", 1)))
    seed = int(params.get("seed", 42))

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    x_train = torch.as_tensor(np.asarray(x_train), dtype=torch.float32)
    x_test = torch.as_tensor(np.asarray(x_test), dtype=torch.float32)
    y_train_enc = torch.as_tensor(np.asarray(y_train_enc), dtype=torch.long)
    y_test_enc = torch.as_tensor(np.asarray(y_test_enc), dtype=torch.long)

    has_val = x_val is not None and y_val_enc is not None
    if has_val:
        x_val = torch.as_tensor(np.asarray(x_val), dtype=torch.float32)
        y_val_enc = torch.as_tensor(np.asarray(y_val_enc), dtype=torch.long)

    if num_classes is None:
        num_classes = int(y_train_enc.max().item()) + 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probe = nn.Linear(x_train.shape[1], num_classes).to(device)
    optimizer = optim.Adam(probe.parameters(), lr=lr, weight_decay=wd)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=max(10, max_epoch // 10), min_lr=1e-4
    )

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train, y_train_enc),
        batch_size=max(4, min(batch_size, int(x_train.shape[0]))),
        shuffle=True,
        drop_last=False,
    )

    best_metric = -1.0
    best_state = copy.deepcopy(probe.state_dict())

    def _accuracy(x_tensor, y_tensor):
        probe.eval()
        preds = []
        labels = []
        eval_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(x_tensor, y_tensor),
            batch_size=max(4, min(batch_size, int(x_tensor.shape[0]))),
            shuffle=False,
            drop_last=False,
        )
        with torch.no_grad():
            for xb, yb in eval_loader:
                xb = xb.to(device)
                logits = probe(xb)
                preds.append(torch.argmax(logits, dim=1).cpu())
                labels.append(yb.cpu())
        pred = torch.cat(preds).numpy()
        label = torch.cat(labels).numpy()
        return accuracy_score(label, pred)

    for epoch in range(max_epoch):
        probe.train()
        epoch_losses = []
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = probe(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        scheduler.step(float(np.mean(epoch_losses)) if epoch_losses else 0.0)

        if (epoch + 1) % eval_interval != 0 and epoch + 1 != max_epoch:
            continue
        metric = _accuracy(x_val, y_val_enc) if has_val else _accuracy(x_train, y_train_enc)
        if metric >= best_metric:
            best_metric = float(metric)
            best_state = copy.deepcopy(probe.state_dict())

    probe.load_state_dict(best_state)
    train_acc = _accuracy(x_train, y_train_enc)
    test_acc = _accuracy(x_test, y_test_enc)
    if return_model:
        return train_acc, test_acc, probe.cpu()
    return train_acc, test_acc


def _linear_probe_eval(
    transformation_train,
    transformation_test,
    y_train,
    y_test,
    *,
    transformation_val=None,
    y_val=None,
    params=None,
):
    params = params or {}
    seed = int(params.get("seed", 42))

    x_train = np.asarray(transformation_train)
    x_test = np.asarray(transformation_test)
    y_train_np = _to_numpy_labels(y_train)
    y_test_np = _to_numpy_labels(y_test)

    classes = np.unique(y_train_np)
    class_to_idx = {c: i for i, c in enumerate(classes.tolist())}
    y_train_enc = np.asarray([class_to_idx[c] for c in y_train_np.tolist()], dtype=np.int64)
    y_test_enc = np.asarray([class_to_idx[c] for c in y_test_np.tolist()], dtype=np.int64)

    has_val = transformation_val is not None and y_val is not None
    if has_val:
        x_val = np.asarray(transformation_val)
        y_val_np = _to_numpy_labels(y_val)
        y_val_enc = np.asarray([class_to_idx[c] for c in y_val_np.tolist()], dtype=np.int64)
    else:
        x_val = None
        y_val_enc = None

    return _train_linear_head(
        x_train, y_train_enc, x_test, y_test_enc,
        x_val=x_val, y_val_enc=y_val_enc,
        num_classes=len(classes),
        params=params,
    )


def _stratified_subset_indices(y_np, ratio, rng, min_per_class=1):
    """按类别分层抽取 ratio 比例的样本索引；每类至少 min_per_class 个（不足则全取）。"""
    idx_parts = []
    for c in np.unique(y_np):
        c_idx = np.flatnonzero(y_np == c)
        k = max(min_per_class, int(round(len(c_idx) * ratio)))
        k = min(k, len(c_idx))
        idx_parts.append(rng.choice(c_idx, size=k, replace=False))
    idx = np.sort(np.concatenate(idx_parts))
    if len(idx) == 0:
        # 空标注集兜底：至少取 1 个样本
        idx = np.asarray([rng.choice(len(y_np))], dtype=np.int64)
    return idx


def _stratified_quota_indices(y_np, ratio, rng):
    """按总配额 round(N * ratio) 分层抽取，避免小数据集被每类下限抬高比例。"""
    y_np = np.asarray(y_np)
    n_total = int(len(y_np))
    if n_total == 0:
        return np.asarray([], dtype=np.int64)
    classes, counts = np.unique(y_np, return_counts=True)
    ratio = float(ratio)
    if ratio >= 1.0:
        target = n_total
    else:
        target = max(1, min(n_total, int(round(n_total * ratio))))
    quotas = counts.astype(np.float64) * (target / float(n_total))
    alloc = np.floor(quotas).astype(np.int64)
    remaining = int(target - alloc.sum())
    if remaining > 0:
        fractions = quotas - alloc
        tie_break = rng.random(len(classes))
        order = np.lexsort((tie_break, -fractions))
        for idx in order:
            if remaining <= 0:
                break
            if alloc[idx] < counts[idx]:
                alloc[idx] += 1
                remaining -= 1
    if remaining > 0:
        for idx in rng.permutation(len(classes)):
            room = int(counts[idx] - alloc[idx])
            if room <= 0:
                continue
            add = min(room, remaining)
            alloc[idx] += add
            remaining -= add
            if remaining <= 0:
                break
    idx_parts = []
    for c, k in zip(classes, alloc):
        if k <= 0:
            continue
        c_idx = np.flatnonzero(y_np == c)
        idx_parts.append(rng.choice(c_idx, size=int(k), replace=False))
    if not idx_parts:
        return np.asarray([rng.integers(0, n_total)], dtype=np.int64)
    return np.sort(np.concatenate(idx_parts))


def _ft_sampling_plan(y_np, ratios, min_per_class=1):
    """为多比例微调选择抽样模式；每类下限导致比例塌缩时改用总配额抽样。"""
    y_np = np.asarray(y_np)
    n_total = int(len(y_np))
    classes, counts = np.unique(y_np, return_counts=True)
    sorted_ratios = sorted(float(r) for r in ratios)
    legacy_counts = {}
    legacy_sizes = {}
    for ratio in sorted_ratios:
        per_class = tuple(
            int(min(int(c), max(int(min_per_class), int(round(int(c) * ratio)))))
            for c in counts
        )
        legacy_counts[ratio] = per_class
        legacy_sizes[ratio] = int(sum(per_class))
    # 还原为原始分层采样（2026-12-20 用户决策）：不做塌缩检测、不做 quota 回退，
    # 1% 与 5% 在小数据集上可能塌缩成同一子集（与论文表口径一致）。
    collisions = []
    for i, r1 in enumerate(sorted_ratios):
        for r2 in sorted_ratios[i + 1:]:
            if legacy_counts[r1] == legacy_counts[r2]:
                collisions.append((r1, r2))
    mode = "legacy_min1"
    subset_sizes = legacy_sizes
    return {
        "mode": mode,
        "collisions": collisions,
        "n_train": n_total,
        "n_classes": int(len(classes)),
        "legacy_per_class": {ratio: list(values) for ratio, values in legacy_counts.items()},
        "subset_sizes": subset_sizes,
    }


def _finetune_subset_eval(
    transformation,
    transformation_test,
    y_train,
    y_test,
    *,
    ratios,
    seeds=3,
    val_split=0.2,
    min_val_samples=50,
    params=None,
):
    """下游微调消融（协议 A：冻结表征 + 线性分类头）。

    对每个标注比例 ratio：按 seeds 个采样种子分层抽取标注子集，
    训练单层线性头并在完整测试集上评估。

    固定规则（docs/downstream_finetuning_ablation.md §5）：
      * 子集 >= min_val_samples 时，子集内再按 8:2 分层划验证集用于早停；
        否则退化为训练集上取 best（结果表需脚注说明）。
      * 类别编码按完整训练集（不随子集变化），保证 num_classes 稳定。

    Returns: {ratio: {seed: test_acc}}
    """
    params = params or {}
    y_train_np = _to_numpy_labels(y_train)
    y_test_np = _to_numpy_labels(y_test)
    classes = np.unique(y_train_np)
    class_to_idx = {c: i for i, c in enumerate(classes.tolist())}
    y_train_enc_full = np.asarray([class_to_idx[c] for c in y_train_np.tolist()], dtype=np.int64)
    y_test_enc = np.asarray([class_to_idx[c] for c in y_test_np.tolist()], dtype=np.int64)
    x_all = np.asarray(transformation)
    x_test = np.asarray(transformation_test)
    sampling_plan = _ft_sampling_plan(y_train_np, ratios)

    results = {}
    for ratio in ratios:
        per_seed = {}
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            if sampling_plan["mode"] == "quota":
                idx = _stratified_quota_indices(y_train_np, ratio, rng)
            else:
                idx = _stratified_subset_indices(y_train_np, ratio, rng)

            x_sub = x_all[idx]
            y_sub = y_train_enc_full[idx]
            x_val = None
            y_val_enc = None
            if len(idx) >= min_val_samples and 0.0 < val_split < 1.0:
                if sampling_plan["mode"] == "quota":
                    val_idx = _stratified_quota_indices(y_train_np[idx], val_split, rng)
                else:
                    val_idx = _stratified_subset_indices(y_train_np[idx], val_split, rng)
                rest_idx = np.setdiff1d(np.arange(len(idx)), val_idx, assume_unique=True)
                x_val = x_sub[val_idx]
                y_val_enc = y_sub[val_idx]
                x_sub = x_sub[rest_idx]
                y_sub = y_sub[rest_idx]

            _, test_acc = _train_linear_head(
                x_sub, y_sub, x_test, y_test_enc,
                x_val=x_val, y_val_enc=y_val_enc,
                num_classes=len(classes),
                params=params,
            )
            per_seed[seed] = float(test_acc)
        results[ratio] = per_seed
    return results, sampling_plan


def _make_downstream_eval_fns(config, protocol_override=None):
    eval_cfg = _evaluation_config(config, protocol_override=protocol_override)
    protocol = eval_cfg["protocol"]

    if protocol == "linear_probe":
        lp_params = eval_cfg["linear_probe"]

        def eval_train_test_fn(transformation, transformation_test, y_train, y_test):
            return _linear_probe_eval(
                transformation,
                transformation_test,
                y_train,
                y_test,
                params=lp_params,
            )

        def eval_tstcc_fn(transformation_train, transformation_test, transformation_val, y_train, y_test, y_val):
            return _linear_probe_eval(
                transformation_train,
                transformation_test,
                y_train,
                y_test,
                transformation_val=transformation_val,
                y_val=y_val,
                params=lp_params,
            )

        desc = (
            f"linear_probe(lr={lp_params['lr']}, wd={lp_params['wd']}, "
            f"batch={lp_params['batch_size']}, epoch={lp_params['max_epoch']})"
        )
        return eval_train_test_fn, eval_tstcc_fn, desc

    svm_grid = eval_cfg["svm_c_grid"]

    def eval_train_test_fn(transformation, transformation_test, y_train, y_test):
        return _eval_svm_train_test(
            transformation,
            transformation_test,
            y_train,
            y_test,
            c_grid=svm_grid,
        )

    def eval_tstcc_fn(transformation_train, transformation_test, transformation_val, y_train, y_test, y_val):
        return _eval_svm_with_val(
            transformation_train,
            transformation_test,
            transformation_val,
            y_train,
            y_test,
            y_val,
            c_grid=svm_grid,
        )

    return eval_train_test_fn, eval_tstcc_fn, f"svm(C_grid={svm_grid})"


def eval(transformation, transformation_test, y_train, y_test, evaluation_cfg=None):
    cfg = evaluation_cfg or {"protocol": "svm", "svm_c_grid": _SVC_C_GRID, "linear_probe": {}}
    if cfg.get("protocol") == "linear_probe":
        return _linear_probe_eval(transformation, transformation_test, y_train, y_test, params=cfg.get("linear_probe"))
    return _eval_svm_train_test(transformation, transformation_test, y_train, y_test, c_grid=cfg.get("svm_c_grid"))


def eval_TSTCC(transformation_train, transformation_test, transformation_val,
               y_train, y_test, y_val, evaluation_cfg=None):
    cfg = evaluation_cfg or {"protocol": "svm", "svm_c_grid": _SVC_C_GRID, "linear_probe": {}}
    if cfg.get("protocol") == "linear_probe":
        return _linear_probe_eval(
            transformation_train,
            transformation_test,
            y_train,
            y_test,
            transformation_val=transformation_val,
            y_val=y_val,
            params=cfg.get("linear_probe"),
        )
    return _eval_svm_with_val(
        transformation_train,
        transformation_test,
        transformation_val,
        y_train,
        y_test,
        y_val,
        c_grid=cfg.get("svm_c_grid"),
    )


def train(dataset="", seed=42, T=0.1, l=1e-2, ls=1.0, alpha=0.5, batch_size=8, to_cuda=True,
           eval_per_x_epochs=10, dist_measure='mix', rank=-1, world_size=-1, resize=0,
           checkpoint=False, task='classification'):
    global _ACTIVE_RESULT_LOG
    # ----- DDP 初始化（可选；rank / world_size 默认 -1 表示单机）-----------------
    is_ddp = rank != -1 and world_size != -1
    if is_ddp:
        dist.init_process_group('nccl', rank=rank, world_size=world_size)
        torch.cuda.set_device(rank)

    # ----- seed：派生三个独立 seed 给 numpy / torch / cuda，避免相关性 -------------
    original_seed = seed
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed + 1)
        torch.manual_seed(seed + 2)
        torch.cuda.manual_seed(seed + 3)
        torch.backends.cudnn.deterministic = True

    # ----- 从 config + argv 派生超参（命令行优先）---------------------------------
    fed_cfg = config['federated']
    model_cfg = config['model']['params']

    numClient = args.num_client if args.num_client is not None else fed_cfg['numClient']
    numClient = max(1, int(numClient))
    numRound = args.num_rounds if args.num_rounds is not None else fed_cfg['numRound']
    numEpoch = args.num_epoch if args.num_epoch is not None else fed_cfg['numEpoch']
    dirichlet_alpha = args.dirichlet_alpha if args.dirichlet_alpha is not None else fed_cfg['dirichlet_alpha']
    algo = config.get('algo', 'fedcsl')
    use_client_selection = args.use_client_selection if args.use_client_selection else fed_cfg.get('use_client_selection', False)
    client_selection_ratio = args.client_selection_ratio if args.client_selection_ratio is not None else fed_cfg.get('client_selection_ratio', 0.6)
    min_selection_prob = args.min_selection_prob if args.min_selection_prob is not None else fed_cfg.get('min_selection_prob', 0.01)
    ema_alpha = args.ema_alpha if args.ema_alpha is not None else fed_cfg.get('ema_alpha', 0.3)
    client_selection_method = args.client_selection_method if args.client_selection_method is not None else fed_cfg.get('client_selection_method', None)
    # 默认: fedavg→uniform，其余→omp
    if client_selection_method is None:
        client_selection_method = 'uniform' if algo == 'fedavg' else 'omp'

    dataset = args.dataset if args.dataset is not None else config.get('dataset', dataset)
    dist_measure = model_cfg['dist_measure']
    eval_protocol_override = args.eval_protocol if args.eval_protocol is not None else None
    eval_train_test_fn, eval_tstcc_fn, eval_protocol_desc = _make_downstream_eval_fns(
        config, protocol_override=eval_protocol_override
    )
    round_eval_interval = _round_eval_interval(config, args)
    print(f"downstream evaluation: {eval_protocol_desc}; every {round_eval_interval} round(s)")

    # ----- 下游微调消融（协议 A）参数：--ft-ratios 为空则禁用 -----
    ft_ratios = None
    if args.ft_ratios:
        try:
            ft_ratios = [float(v.strip()) for v in args.ft_ratios.split(',') if v.strip()]
            if not ft_ratios or not all(0.0 < r <= 1.0 for r in ft_ratios):
                raise ValueError
        except ValueError:
            raise SystemExit(
                f"[ft-ablation] 非法 --ft-ratios: {args.ft_ratios!r}，"
                "应为逗号分隔的 (0,1] 比例列表，如 0.01,0.05,0.1,0.2,0.5,1.0"
            )
    ft_seeds = max(1, int(args.ft_seeds))
    ft_val_split = float(args.ft_val_split)
    ft_min_samples = max(1, int(args.ft_min_samples))
    if not 0.0 <= ft_val_split < 1.0:
        raise SystemExit(f"[ft-ablation] --ft-val-split 必须在 [0,1) 内，收到 {ft_val_split}")
    if ft_ratios is not None:
        print(
            f"[ft-ablation] enabled: ratios={ft_ratios} seeds={ft_seeds} "
            f"val_split={ft_val_split} min_val_samples={ft_min_samples} "
            "(frozen encoder + linear head, runs once after training on the final-round global model)",
            flush=True,
        )
    lr = model_cfg['lr']
    batch_size = args.batch_size if args.batch_size is not None else model_cfg['batch_size']
    wd = model_cfg.get('wd', 0.0001)
    momentum = model_cfg.get('momentum', 0.9)
    print(
        f"[optimizer] model.params effective: wd={wd} momentum={momentum} "
        f"(defaults if omitted: wd=1e-4, momentum=0.9)",
        flush=True,
    )
    ls = model_cfg['ls']
    l = model_cfg['l']
    beta = model_cfg.get('beta', 0.4)
    client_workers = int(
        args.client_workers if args.client_workers is not None
        else fed_cfg.get('client_workers', 3)
    )
    client_workers = max(1, client_workers)
    client_groups = [[] for _ in range(client_workers)]
    for idx in range(numClient):
        client_groups[idx % client_workers].append(idx)

    client_gpu_ids = (
        _parse_gpu_list(args.client_gpus)
        if args.client_gpus is not None
        else _parse_gpu_list(fed_cfg.get('client_gpus', None))
    )
    server_gpu = args.server_gpu if args.server_gpu is not None else fed_cfg.get('server_gpu', None)
    if not client_gpu_ids:
        if server_gpu is None:
            server_gpu = 0
        client_gpu_ids = [server_gpu]
    if server_gpu is None:
        server_gpu = client_gpu_ids[0]

    server_device = _make_device(server_gpu, to_cuda=to_cuda)
    client_devices = [
        _make_device(client_gpu_ids[worker_id % len(client_gpu_ids)], to_cuda=to_cuda)
        for worker_id in range(client_workers)
    ]
    client_device_by_idx = {
        idx: client_devices[worker_id]
        for worker_id, indices in enumerate(client_groups)
        for idx in indices
    }
    if server_device.type == "cuda":
        torch.cuda.set_device(server_device)

    if args.description is not None:
        config['description'] = args.description
    config['dataset'] = dataset
    config.setdefault('federated', {})
    config.setdefault('model', {}).setdefault('params', {})
    config['federated']['dirichlet_alpha'] = dirichlet_alpha
    config['federated']['numClient'] = numClient
    config['federated']['use_client_selection'] = use_client_selection
    config['federated']['client_selection_ratio'] = client_selection_ratio
    config['federated']['min_selection_prob'] = min_selection_prob
    config['federated']['ema_alpha'] = ema_alpha
    config['federated']['client_selection_method'] = client_selection_method
    config['federated']['client_workers'] = client_workers
    config['federated']['client_gpus'] = client_gpu_ids
    config['federated']['server_gpu'] = server_gpu
    config['model']['params']['batch_size'] = batch_size

    desc_safe = _sanitize_filename(config.get('description', ''))
    save_rounds = _parse_round_list(args.save_rounds)
    round_checkpoint_dir = None
    if save_rounds:
        if args.round_checkpoint_dir:
            round_checkpoint_dir = args.round_checkpoint_dir
            if not os.path.isabs(round_checkpoint_dir):
                round_checkpoint_dir = os.path.abspath(round_checkpoint_dir)
        else:
            round_checkpoint_dir = os.path.join(
                _result_root(), dataset, f"{desc_safe}_round_checkpoints"
            )
        os.makedirs(round_checkpoint_dir, exist_ok=True)
    formatted_date = datetime.now().strftime("%Y-%m-%d-%H") + desc_safe
    logTxt = os.path.join(
        _result_root(),
        dataset,
        f"{formatted_date}_l={l}_lr={lr}_epoch{numEpoch}_alphadir{dirichlet_alpha}_{desc_safe}.txt",
    )
    _ACTIVE_RESULT_LOG = logTxt
    os.makedirs(os.path.dirname(logTxt), exist_ok=True)

    header_lines = [
        "Details of Training:-----------------------",
        f"dataset: {dataset}",
        f"local train epochs: {numEpoch}",
        f"round num: {numRound}",
        f"batch size: {batch_size}",
        f"lr: {lr}",
        f"use_client_selection: {use_client_selection}",
        f"server_device: {server_device}",
        f"client_workers: {client_workers}",
        f"client_worker_devices: {[str(d) for d in client_devices]}",
        f"client_groups: {client_groups}",
    ]
    if use_client_selection:
        header_lines += [
            f"client_selection_ratio: {client_selection_ratio}",
            f"client_selection_method: {client_selection_method}",
            f"min_selection_prob: {min_selection_prob}",
            f"ema_alpha: {ema_alpha}",
        ]
    header_lines += [
        "-------------------------------------------",
        str(config.get('description', '')),
        f"PID: {os.getpid()}",
        f"PPID: {os.getppid()}",
        f"argv: {' '.join(sys.argv)}",
        f"effective_dataset: {dataset}",
        f"effective_dirichlet_alpha: {dirichlet_alpha}",
        f"effective_eval_every_n_rounds: {round_eval_interval}",
        f"effective_gamma: {model_cfg.get('gamma', 0.5)}",
        f"effective_beta: {model_cfg.get('beta', 0.4)}",
        f"effective_sleepedf_train_fraction: {args.sleepedf_train_fraction}",
        f"effective_sleepedf_test_fraction: {args.sleepedf_test_fraction}",
        f"effective_sleepedf_subset_seed: {args.sleepedf_subset_seed}",
        f"effective_algo: {config.get('algo', 'fedcsl')}",
        f"effective_ablation: {config.get('ablation', {})}",
        f"effective_scale_transfer: {_effective_scale_transfer}",
        f"effective_scale_cl: {config.get('scale_cl', {})}",
        f"effective_scale_reg: {config.get('scale_reg', {})}",
        f"effective_scale_dep: {config.get('scale_dep', {})}",
        f"effective_save_rounds: {sorted(save_rounds)}",
        f"effective_round_checkpoint_dir: {round_checkpoint_dir}",
        f"effective_result_root: {_result_root()}",
        f"effective_checkpoint_root: {_checkpoint_root()}",
        f"effective_loss_weights: base={model_cfg.get('loss_base_weight', 1.0)} "
        f"joint={model_cfg.get('loss_joint_weight', 1.0)} "
        f"scale_local={model_cfg.get('loss_scale_local_weight', 1.0)} "
        f"scale_global={model_cfg.get('loss_scale_global_weight', 1.0)}",
    ]
    if ft_ratios is not None:
        header_lines += [
            f"ft_ablation_ratios: {ft_ratios}",
            f"ft_ablation_seeds: {ft_seeds}",
            f"ft_ablation_val_split: {ft_val_split}",
            f"ft_ablation_min_val_samples: {ft_min_samples}",
        ]
    header_lines += [
        yaml.dump(config).replace('\n', ''),
    ]
    _append_text_to_log(logTxt, "\n".join(header_lines) + "\n")

    shapelet_weight_path = './algoutils/shapelet_weight_All.npy'
    shapelet_weight_X = (
        np.load(shapelet_weight_path) if os.path.isfile(shapelet_weight_path) else None
    )

    # ----- 加载数据集（统一入口：HAR / Epilepsy-TSTCC / SleepEDF / FD-A / 其他 UEA）
    has_val = False
    X_val, y_val = None, None

    if dataset == "HAR":
        X_all, y_all, X_test, y_test, X_fed, y_fed = LoadDataset_HAR(numClient, dirichlet_alpha, scoreX=shapelet_weight_X, scoreY=None)
        if os.path.isfile("./HAR/val.pt"):
            val_data = torch.load("./HAR/val.pt", weights_only=True)
            X_val = val_data["samples"].float()
            y_val = val_data["labels"].int()
            has_val = True
    elif dataset == "Epilepsy-TSTCC":
        X_all, y_all, X_test, y_test, X_fed, y_fed = LoadDataset_Epilepsy(numClient, dirichlet_alpha, scoreX=shapelet_weight_X, scoreY=None)
        val_data = torch.load("./Epilepsy/val.pt", weights_only=True)
        X_val = val_data["samples"].float()
        y_val = val_data["labels"].int()
        has_val = True
    elif dataset == "SleepEDF":
        X_all, y_all, X_test, y_test, X_fed, y_fed = LoadDataset_SleepEDF(
            numClient,
            dirichlet_alpha,
            scoreX=shapelet_weight_X,
            scoreY=None,
            train_fraction=args.sleepedf_train_fraction,
            test_fraction=args.sleepedf_test_fraction,
            subset_seed=args.sleepedf_subset_seed,
        )
        val_data = torch.load("./sleepEDF/val.pt", weights_only=True)
        X_val = val_data["samples"].float()
        y_val = val_data["labels"].int()
        val_idx = stratified_fraction_indices(
            y_val.numpy(), args.sleepedf_train_fraction, args.sleepedf_subset_seed + 2
        )
        if len(val_idx) < len(y_val):
            X_val = X_val[val_idx]
            y_val = y_val[val_idx]
            print(f"[subset] SleepEDF val={len(y_val)}", flush=True)
        has_val = True
    elif dataset == "FD-A":
        X_all, y_all, X_test, y_test, X_fed, y_fed = LoadDataset_FDA(numClient, dirichlet_alpha, scoreX=shapelet_weight_X, scoreY=None)
        val_data = torch.load("./FD-A/val.pt", weights_only=True)
        X_val = val_data["samples"].float()
        y_val = val_data["labels"].int()
        X_val = X_val.unsqueeze(1)
        has_val = True
    elif dataset != "":
        X_all, y_all, X_test, y_test, X_fed, y_fed = LoadDataset_UEA(dataset, numClient, dirchlet_alpha=dirichlet_alpha,
                                                                     scoreX=shapelet_weight_X, scoreY=None)
    else:
        print("dataset not found")
        exit(0)
    # ------------------------------------------------------------------------------------------------------------

    # 可选的可控协变量偏移。默认环境变量未设置时不改变任何行为；开启后
    # 只变换训练端客户端数据，测试集保持原始分布。
    covariate_meta, X_all, y_all, X_fed, y_fed = apply_covariate_shift_from_env(
        dataset=dataset,
        X_all=np.asarray(X_all),
        y_all=np.asarray(y_all),
        X_fed=X_fed,
        y_fed=y_fed,
        num_clients=numClient,
        seed=int(original_seed),
    )
    if covariate_meta is not None:
        print(
            f"[covariate-shift] scheme={covariate_meta['scheme']} "
            f"label_partition={covariate_meta['label_partition']} "
            f"alpha={covariate_meta['covariate_alpha']:.3g} "
            f"bin_mode={covariate_meta['bin_mode']} "
            f"label_client_nmi={covariate_meta['label_client_nmi']:.4f} "
            f"bin_client_nmi={covariate_meta['bin_client_nmi']:.4f}",
            flush=True,
        )
        with open(logTxt, mode="a", encoding="utf-8") as f:
            f.write("covariate_shift_meta: " + yaml.dump(covariate_meta).replace("\n", " ") + "\n")

    n_ts, n_channels, len_ts = X_all.shape
    loss_func = nn.CrossEntropyLoss()
    num_classes = len(set(y_all))
    shapelet_scales = max(1, int(args.shapelet_scales))
    shapelets_per_scale = max(1, int(args.shapelets_per_scale))
    shapelet_lengths = np.linspace(
        min(128, max(3, int(0.1 * len_ts))),
        int(0.8 * len_ts),
        shapelet_scales,
        dtype=int,
    )
    shapelets_size_and_len = {
        int(length): shapelets_per_scale for length in np.unique(shapelet_lengths)
    }
    mix_branch_counts = None
    print("shapelet initialized!")

    if args.shapelet_knapsack_plan:
        if args.capacity_csv:
            raise SystemExit(
                "[shapelet-knapsack] --shapelet-knapsack-plan is incompatible with --capacity-csv"
            )
        knapsack_plan = load_shapelet_knapsack_plan(args.shapelet_knapsack_plan)
        validate_plan_layout(knapsack_plan)
        original_sizes = knapsack_plan.get("original_shapelets_size_and_len") or {}
        if original_sizes:
            expected_full = {int(k): int(v) for k, v in original_sizes.items()}
            if expected_full != {int(k): int(v) for k, v in shapelets_size_and_len.items()}:
                raise SystemExit(
                    f"[shapelet-knapsack] plan original scales {sorted(expected_full.items())} != "
                    f"dataset scales {sorted((int(k), int(v)) for k, v in shapelets_size_and_len.items())}"
                )
        plan_channels = knapsack_plan.get("in_channels")
        if plan_channels is not None and int(plan_channels) != int(n_channels):
            raise SystemExit(
                f"[shapelet-knapsack] plan in_channels={plan_channels} != dataset channels={n_channels}"
            )
        shapelets_size_and_len = knapsack_plan["shapelets_size_and_len"]
        mix_branch_counts = knapsack_plan["mix_branch_counts"]
        _knapsack_msg = (
            f"[shapelet-knapsack] plan={args.shapelet_knapsack_plan} "
            f"target_rate={knapsack_plan.get('target_prune_rate')} "
            f"actual_rate={knapsack_plan.get('actual_prune_rate')} "
            f"budget_error={knapsack_plan.get('abs_budget_error')} "
            f"slots={knapsack_plan.get('retained_slots')}/{knapsack_plan.get('original_slots')} "
            f"scales={list(shapelets_size_and_len.keys())} "
            f"branch_counts={list(mix_branch_counts.values())}"
        )
        print(_knapsack_msg, flush=True)
        _append_text_to_log(logTxt, _knapsack_msg)

    # Pluggable capacity prune for shared-encoder SSL / FT of pruned SSL ckpt.
    if args.capacity_csv and (_is_ssl_baseline_algo(algo) or bool(args.capacity_arch_plug)):
        _full_slots = sum(int(v) for v in shapelets_size_and_len.values())
        shapelets_size_and_len, _cap_max = _prune_shapelets_size_and_len_from_capacity_csv(
            args.capacity_csv, shapelets_size_and_len
        )
        _pruned_slots = sum(int(v) for v in shapelets_size_and_len.values())
        _plug_msg = (
            f"[capacity-plug] algo={algo.lower()} csv={args.capacity_csv} "
            f"slots {_full_slots}->{_pruned_slots} "
            f"target_slots={_cap_max.get('target_slots')} "
            f"ratio={_cap_max.get('ratio')} "
            f"scales={list(shapelets_size_and_len.keys())} "
            f"caps={list(shapelets_size_and_len.values())} "
            f"widths={_cap_max.get('per_scale_width')} "
            f"per_scale_max={_cap_max.get('per_scale_max')}"
        )
        print(_plug_msg, flush=True)
        _append_text_to_log(logTxt, _plug_msg)

    # 有监督 FL-bench 风格基线：SCAFFOLD / FedProto / FedAvg-CE 不走 CSL 多尺度对比流程。
    if algo.lower() in ('scaffold', 'fedproto', 'fedavg_sup'):
        if args.capacity_csv and not bool(args.capacity_arch_plug):
            raise SystemExit(
                "[capacity] --capacity-csv requires --capacity-arch-plug for "
                "scaffold/fedproto/fedavg_sup"
            )
        from algo.baseline_runner import run_baseline
        run_baseline(
            algo=algo.lower(),
            config=config,
            seed=original_seed,
            dataset=dataset,
            shapelets_size_and_len=shapelets_size_and_len,
            n_channels=n_channels,
            num_classes=num_classes,
            X_all=X_all, y_all=y_all,
            X_test=X_test, y_test=y_test,
            X_fed=X_fed, y_fed=y_fed,
            X_val=X_val, y_val=y_val, has_val=has_val,
            num_rounds=numRound,
            num_epoch=numEpoch,
            batch_size=batch_size,
            lr=lr,
            wd=wd,
            dist_measure=dist_measure,
            to_cuda=to_cuda,
            logTxt=logTxt,
            formatted_date=formatted_date,
            eval_train_test_fn=eval_train_test_fn,
            eval_tstcc_fn=eval_tstcc_fn,
            save_model_fn=save_model,
            round_eval_interval=round_eval_interval,
            eval_last_n_rounds=int(args.eval_last_n_rounds or 0),
            eval_skip_round0=bool(args.eval_skip_round0),
        )
        return

    # 无监督联邦表征基线：BYOL / Orchestra / FedU2 / PatchTST + FedSSL extra 复用评估协议。
    if _is_ssl_baseline_algo(algo):
        from algo.ssl_runner import run_ssl_baseline
        run_ssl_baseline(
            algo=algo.lower(),
            config=config,
            seed=original_seed,
            dataset=dataset,
            shapelets_size_and_len=shapelets_size_and_len,
            n_channels=n_channels,
            num_classes=num_classes,
            X_all=X_all, y_all=y_all,
            X_test=X_test, y_test=y_test,
            X_fed=X_fed, y_fed=y_fed,
            X_val=X_val, y_val=y_val, has_val=has_val,
            num_rounds=numRound,
            num_epoch=numEpoch,
            batch_size=batch_size,
            lr=lr,
            wd=wd,
            dist_measure=dist_measure,
            to_cuda=to_cuda,
            checkpoint=bool(checkpoint),
            logTxt=logTxt,
            formatted_date=formatted_date,
            eval_train_test_fn=eval_train_test_fn,
            eval_tstcc_fn=eval_tstcc_fn,
            save_model_fn=save_model,
            round_eval_interval=round_eval_interval,
            eval_last_n_rounds=int(args.eval_last_n_rounds or 0),
            eval_skip_round0=bool(args.eval_skip_round0),
            save_rounds=save_rounds,
            round_checkpoint_dir=round_checkpoint_dir,
            description=desc_safe,
            mix_branch_counts=mix_branch_counts,
            load_state=args.load_state,
            shapelet_scalar_mask=args.shapelet_scalar_mask,
            save_final_checkpoint=bool(args.save_final_checkpoint),
            final_checkpoint_path=args.final_checkpoint_path,
        )
        return

    # train----------------------------------------------------------------------------------------------------
    # 使用共享 kwargs 避免 server/client 两段近乎相同的构造参数重复
    shared_kwargs = dict(
        shapelets_size_and_len=shapelets_size_and_len,
        in_channels=n_channels,
        num_classes=num_classes,
        loss_func=loss_func,
        to_cuda=to_cuda,
        verbose=0,
        dist_measure=dist_measure,
        l3=l,
        l4=ls,
        T=T,
        alpha=alpha,
        is_ddp=is_ddp,
        checkpoint=checkpoint,
        seed=seed,
        shapelet_weight=shapelet_weight_X,
        configDir=args.config,
        config=config,
        beta=beta,
        device=server_device,
        mix_branch_counts=mix_branch_counts,
    )

    w_locals = []
    clientList = []
    server = LearningShapeletsCL(**shared_kwargs)
    # 服务器模型只做前向（作为 Global_Model 供客户端蒸馏/对比），
    # 关闭 requires_grad 可避免 client.train() 中 forward 时构建反向图，显著省显存。
    for p in server.model.parameters():
        p.requires_grad_(False)

    for idx in range(numClient):
        client = LearningShapeletsCL(**{**shared_kwargs, "device": client_device_by_idx[idx]})
        optimizer = optim.SGD(client.model.parameters(), lr=lr, weight_decay=wd, momentum=momentum)
        client.set_optimizer(optimizer)
        clientList.append(client)

    print(f"All {len(clientList)} clients initialized.")
    print(f"Server device: {server_device}")
    print(f"Client worker groups: {client_groups}")
    print(f"Client worker devices: {[str(d) for d in client_devices]}")

    # ----- 分阶段执行：加载预训练好的 state_dict（微调/评估专用）----------------
    loaded_state_path = None
    if args.load_state:
        load_path = args.load_state
        if not os.path.isfile(load_path):
            raise SystemExit(f"[fedcsl] --load-state 文件不存在: {load_path}")
        try:
            loaded_state = torch.load(load_path, map_location="cpu", weights_only=True)
        except TypeError:  # 兼容不支持 weights_only 的旧版 torch
            loaded_state = torch.load(load_path, map_location="cpu")
        if isinstance(loaded_state, dict) and "server_state" in loaded_state:
            loaded_state = loaded_state["server_state"]
        _load_state_to_model(
            server.model,
            loaded_state,
            strict=bool(args.shapelet_knapsack_plan),
        )
        loaded_state_path = load_path
        print(f"[fedcsl] loaded model state ← {load_path}", flush=True)
    if scalar_mask is not None:
        apply_scalar_masks_to_model(server.model, scalar_mask)
        for c in clientList:
            apply_scalar_masks_to_model(c.model, scalar_mask)
        print(
            f"[shapelet-scalar-mask] applied to server + {len(clientList)} clients "
            f"from {args.shapelet_scalar_mask}",
            flush=True,
        )
    if int(numRound) <= 0 and loaded_state_path is None:
        raise SystemExit("[fedcsl] --num-rounds 0 需要配合 --load-state 使用")

    best_acc = 0.0
    best_round = -1
    best_state_dict = None  # 只保存 state_dict 的 CPU 副本，避免频繁 deepcopy GPU 模型

    # ----- 断点续训（auto-resume） ----------------------------------------
    ckpt_every = int(fed_cfg.get('checkpoint_every', 0) or 0)
    auto_resume = bool(fed_cfg.get('auto_resume', False))
    resume_path = _resume_ckpt_path(dataset, formatted_date)
    resume_ckpt_override = os.environ.get("RESUME_CKPT", "").strip()
    if resume_ckpt_override:
        override_path = resume_ckpt_override
        if not os.path.isabs(override_path):
            override_path = os.path.join(".", override_path)
        if os.path.isfile(override_path):
            resume_path = override_path
            print(f"[fedcsl] using resume checkpoint override: {resume_path}", flush=True)
        else:
            print(f"[fedcsl] resume checkpoint override not found: {resume_ckpt_override}", flush=True)
    start_round = 0
    if auto_resume:
        payload = _try_load_resume_ckpt(resume_path, server, clientList)
        if payload is not None:
            start_round = int(payload.get("round_idx", -1)) + 1
            best_acc = float(payload.get("best_acc", 0.0))
            best_round = int(payload.get("best_round", -1))
            best_state_dict = payload.get("best_state_dict", None)
            # w_locals 也恢复，保证首轮聚合时其它未被本轮训练的客户端权重不丢
            loaded_w_locals = payload.get("w_locals", [])
            if len(loaded_w_locals) == numClient:
                w_locals = [_state_dict_to_cpu(sd) for sd in loaded_w_locals]
                # 把恢复的权重同步给各 client.model（若 clients_state 字段缺失时兜底）
                for c, sd in zip(clientList, w_locals):
                    try:
                        _load_state_to_model(c.model, sd)
                    except Exception:
                        pass
    if scalar_mask is not None:
        apply_scalar_masks_to_model(server.model, scalar_mask)
        for c in clientList:
            apply_scalar_masks_to_model(c.model, scalar_mask)
        if isinstance(best_state_dict, dict):
            best_state_dict = apply_scalar_masks_to_state_dict(best_state_dict, scalar_mask)
        w_locals = [
            apply_scalar_masks_to_state_dict(sd, scalar_mask)
            if isinstance(sd, dict) else sd
            for sd in w_locals
        ]

    # ----- 客户端选择器：策略工厂见 algo/client_selection/ ----------------------
    selector = None
    if use_client_selection:
        if client_selection_method not in available_methods():
            raise ValueError(
                f"非法的 client_selection_method={client_selection_method!r}，"
                f"可选: {available_methods()}"
            )
        sample_nums_init = int(numClient * client_selection_ratio)
        selector = make_selector(
            client_selection_method,
            num_clients=numClient,
            sample_nums=sample_nums_init,
            seed=original_seed or 42,
            config=config,
            y_fed=y_fed,
            y_all_size=len(y_all),
            num_epoch=numEpoch,
            batch_size=batch_size,
            min_selection_prob=min_selection_prob,
            ema_alpha=ema_alpha,
        )
        print(f"客户端选择已启用，采样比例: {client_selection_ratio}, 选择方法: {client_selection_method}")
        print(f"最低选择概率: {min_selection_prob}, EMA平滑系数: {ema_alpha}")
    else:
        print("客户端选择未启用，所有客户端参与聚合")

    use_distribution = config['ablation'].get('UseDistribution', True)
    total_samples = len(X_all)
    use_scale_split_comm = bool(args.capacity_csv and not bool(args.capacity_arch_plug))
    if not w_locals:
        w_locals = [_state_dict_to_cpu(c.model.state_dict()) for c in clientList]
        if scalar_mask is not None:
            w_locals = [
                apply_scalar_masks_to_state_dict(sd, scalar_mask)
                if isinstance(sd, dict) else sd
                for sd in w_locals
            ]

    shapelet_diversity_log = getattr(args, 'shapelet_diversity_log', None)
    shapelet_diversity_every = max(1, int(getattr(args, 'shapelet_diversity_every', 1) or 1))
    if shapelet_diversity_log:
        shapelet_diversity_log = os.path.abspath(os.path.expanduser(shapelet_diversity_log))
        print(
            f"[shapelet-diversity] enabled log={shapelet_diversity_log} every={shapelet_diversity_every} round(s)",
            flush=True,
        )
        if start_round == 0:
            init_diversity = build_round_diversity_record(
                round_index=-1,
                client_states=w_locals,
                dataset=dataset,
                stage="initial",
            )
            append_round_diversity_record(shapelet_diversity_log, init_diversity)
            init_summary = init_diversity["summary"]["D"]
            print(
                f"[shapelet-diversity] initial clients={init_diversity['num_clients']} "
                f"mean_D={init_summary['mean']:.4f} std={init_summary['std']:.4f} "
                f"min={init_summary['min']:.4f} max={init_summary['max']:.4f}",
                flush=True,
            )

    # ── Phase 2: loss tracking for scale weighting ──
    client_cum_loss = np.zeros(numClient, dtype=np.float64)
    client_cum_total = np.zeros(numClient, dtype=np.float64)
    cached_client_scale_scores = None
    cached_client_scale_plans = None
    cached_scale_hist = None
    cached_capacity_slot_masks = None
    scale_score_prep_sec = 0.0
    # capacity-csv：发现式每客户端容量计划（槽位掩码模式；
    # --capacity-arch-plug 已在初始化阶段收缩架构，走非槽位路径）
    capacity_csv_path = args.capacity_csv
    if capacity_csv_path and not bool(args.capacity_arch_plug):
        if str(dist_measure).lower() != "mix":
            raise SystemExit("[capacity] --capacity-csv requires dist_measure=mix")
        _cap_cfg = config.setdefault("capacity", {})
        _cap_cfg["allocation_mode"] = "capacity_csv"
        _cap_cfg["selected_scale_training"] = "stitched"
        _cap_cfg["stitched_feature_source"] = "selected_scales_only"
        if args.description:
            config['description'] = args.description + "_capacity"

    if use_scale_split_comm:
        _cap_t0 = time.perf_counter()
        cached_client_scale_plans, cached_scale_hist, cached_capacity_slot_masks = \
            _plan_capacity_csv_client_scales(capacity_csv_path, server.model, y_fed)
        # 容量模式不做 NSV/period-score 打分：ones 分数 → 损失权重均匀，且跳过每批 period_score
        cached_client_scale_scores = [
            np.ones(len(server.model.shapelets_size_and_len), dtype=np.float32)
            for _ in range(len(X_fed))
        ]
        if args.capacity_eval == "union":
            server.Capacity_Slot_Masks = _capacity_union_slot_masks(
                cached_capacity_slot_masks, len(server.model.shapelets_size_and_len)
            )
        prep_msg = (f"[capacity] loaded {capacity_csv_path} in {time.perf_counter() - _cap_t0:.3f}s; "
                    f"eval={args.capacity_eval}; planned scale coverage: {cached_scale_hist.tolist()}")
        print(prep_msg, flush=True)
        _append_text_to_log(logTxt, prep_msg)
        _scale_lens = list(server.model.shapelets_size_and_len.keys())
        for cid, masks in enumerate(cached_capacity_slot_masks):
            detail = ", ".join(f"s{_scale_lens[si]}:{tri}" for si, tri in sorted(masks.items()))
            _append_text_to_log(logTxt, f"[capacity] client {cid} n={len(y_fed[cid])} slots: {detail}")
    train_client_scale_scores = cached_client_scale_scores

    train_client_scale_scores = cached_client_scale_scores
    for round in range(start_round, numRound):
        round_t0 = time.perf_counter()
        avg_loss = 0.0
        avg_loss_terms = {key: 0.0 for key in _LOSS_KEYS}
        client_losses = [0.0] * numClient  # 供 Oort 更新 reward
        client_scale_states = [None] * numClient
        client_scale_indices = [[] for _ in range(numClient)]
        client_actual_peaks = {i: None for i in range(numClient)}
        client_train_secs = {i: None for i in range(numClient)}

        # Standard cross-device FedAvg samples participants before local work.
        # The historical path applies the selector only at aggregation time; that
        # is a full-participation proxy and remains the default for compatibility.
        round_select_mask = None
        round_client_groups = client_groups
        if use_client_selection and selector is not None and args.select_before_local_training:
            if client_selection_method != 'uniform':
                raise SystemExit(
                    "--select-before-local-training currently supports only "
                    "--client-selection-method uniform"
                )
            round_select_mask = selector.on_round_start(
                round, client_losses=client_losses, y_fed=y_fed
            )
            round_client_groups = [
                [idx for idx in indices if round_select_mask[idx] != 0]
                for indices in client_groups
            ]
            selected_ids = [i for i, flag in enumerate(round_select_mask) if flag != 0]
            print(
                f"[participant-selection] round={round} selected={selected_ids} "
                f"({len(selected_ids)}/{numClient})",
                flush=True,
            )
            with open(logTxt, mode="a+", encoding="utf-8") as f:
                f.write(
                    f"[participant-selection] round={round} "
                    f"selected={selected_ids} ({len(selected_ids)}/{numClient})\n"
                )

        server_state_cpu = _state_dict_to_cpu(server.model.state_dict())
        # —— 方案二验证：下发全局原型 / 尺度关系矩阵（round 0 无全局知识）——
        _mp_verify = config.get("model", {}).get("params", {}) or {}
        _csl_verify_enabled = bool(_mp_verify.get("csl_official", False)) and (
            float(_mp_verify.get("proto_weight", 0.0)) > 0
            or float(_mp_verify.get("relation_weight", 0.0)) > 0
        )
        proto_payload = None
        relation_payload = None
        if _csl_verify_enabled and round != 0 and server.Global_Prototypes is not None:
            proto_payload = {
                "scales": {
                    int(r): t.detach().cpu()
                    for r, t in (server.Global_Prototypes.get("scales") or {}).items()
                },
                "joint": None,
            }
            if server.Global_Prototypes.get("joint") is not None:
                proto_payload["joint"] = server.Global_Prototypes["joint"].detach().cpu()
            if server.Global_Relation is not None:
                relation_payload = tuple(t.detach().cpu() for t in server.Global_Relation)
        client_scale_plans = cached_client_scale_plans

        # ----- 本地训练阶段：多个 client worker 并行训练，client 按 round-robin 均分到 worker -----
        train_stage_t0 = time.perf_counter()
        client_uploads = [None] * numClient
        with ThreadPoolExecutor(max_workers=client_workers) as executor:
            futures = []
            for worker_id, indices in enumerate(round_client_groups):
                if not indices:
                    continue
                futures.append(executor.submit(
                    _train_client_worker,
                    worker_id,
                    indices,
                    client_devices[worker_id],
                    clientList,
                    X_fed,
                    y_fed,
                    total_samples,
                    round,
                    numEpoch,
                    batch_size,
                    lr,
                    wd,
                    momentum,
                    use_scale_split_comm,
                    server_state_cpu,
                    w_locals,
                    beta,
                    shared_kwargs,
                    client_scale_plans,
                    train_client_scale_scores,
                    cached_capacity_slot_masks,
                    bool(args.sync_global_each_round),
                    proto_payload,
                    relation_payload,
                    scalar_mask,
                ))
            for future in as_completed(futures):
                for result in future.result():
                    idx = result["idx"]
                    sample_weight = len(y_fed[idx]) / total_samples
                    client_losses[idx] = result["loss"]
                    avg_loss += result["loss"] * sample_weight
                    breakdown = result.get("loss_breakdown") or {key: 0.0 for key in _LOSS_KEYS}
                    for key in _LOSS_KEYS:
                        avg_loss_terms[key] += float(breakdown.get(key, 0.0) or 0.0) * sample_weight
                    w_locals[idx] = result["state"]
                    if _csl_verify_enabled and result.get("proto_upload") is not None:
                        client_uploads[idx] = result["proto_upload"]
                    if result.get("scale_indices"):
                        client_scale_indices[idx] = list(result["scale_indices"])
                    if use_scale_split_comm and result.get("scale_states"):
                        client_scale_states[idx] = {
                            "scale_indices": list(result.get("scale_indices", [])),
                            "states": result["scale_states"],
                        }
                    # Collect actual peak for per-round summary
                    if result.get("actual_peak_mem_mb") is not None:
                        client_actual_peaks[idx] = result["actual_peak_mem_mb"]
                    if result.get("train_sec") is not None:
                        client_train_secs[idx] = result["train_sec"]
        train_stage_sec = time.perf_counter() - train_stage_t0

        # —— 方案二验证：服务端聚合全局原型 + 尺度关系矩阵（下一轮下发）——
        if _csl_verify_enabled:
            gp, gr = aggregate_global_prototypes(
                client_uploads,
                [int(v) for v in shapelets_size_and_len.values()],
                int(_mp_verify.get("proto_num", 8)),
                seed=42,
            )
            server.Global_Prototypes = gp
            server.Global_Relation = gr

        if shapelet_diversity_log and (round % shapelet_diversity_every == 0):
            active_client_states = [
                state if (round_select_mask is None or round_select_mask[idx] != 0) else None
                for idx, state in enumerate(w_locals)
            ]
            diversity_record = build_round_diversity_record(
                round_index=round,
                client_states=active_client_states,
                dataset=dataset,
                stage="after_local_update",
            )
            append_round_diversity_record(shapelet_diversity_log, diversity_record)
            diversity_summary = diversity_record["summary"]["D"]
            diversity_line = (
                f"[shapelet-diversity] round={round} clients={diversity_record['num_clients']} "
                f"mean_D={diversity_summary['mean']:.4f} std={diversity_summary['std']:.4f} "
                f"min={diversity_summary['min']:.4f} max={diversity_summary['max']:.4f}"
            )
            print(diversity_line, flush=True)
            with open(logTxt, mode="a+", encoding="utf-8") as f:
                f.write(diversity_line + "\n")

        # ----- per-client 实际训练时长（供演示系统流水线时空图使用） -----
        if any(v is not None for v in client_train_secs.values()):
            time_str = "  ".join(
                f"c{cid}:{client_train_secs[cid]:.2f}s"
                if client_train_secs[cid] is not None else f"c{cid}:N/A"
                for cid in sorted(client_train_secs)
            )
            time_line = f"[client-time] round={round} {time_str}"
            print(time_line, flush=True)
            with open(logTxt, mode="a+", encoding="utf-8") as f:
                f.write(time_line + "\n")

        # ----- per-round actual GPU peak memory summary -----
        if any(v is not None for v in client_actual_peaks.values()):
            peaks = [v for v in client_actual_peaks.values() if v is not None]
            peak_str = "  ".join(
                f"c{cid}:{client_actual_peaks[cid]:.0f}MB"
                if client_actual_peaks[cid] is not None else f"c{cid}:N/A"
                for cid in sorted(client_actual_peaks)
            )
            max_peak = max(peaks) if peaks else 0
            mem_line = (
                f"[round {round}] GPU 显存峰值(实测): {peak_str}  "
                f"| 最大={max_peak:.0f}MB  | 训练耗时={train_stage_sec:.1f}s"
            )
            print(mem_line, flush=True)
            with open(logTxt, mode="a+", encoding="utf-8") as f:
                f.write(mem_line + "\n")

        # ----- 分布打分：cal_score(predict) + normalize（UseDistribution=False 时退化为全 1） -----
        dist_stage_t0 = time.perf_counter()
        if not use_distribution:
            scores = [1] * numClient
        else:
            scores = []
            for idx, c in enumerate(clientList):
                if len(X_fed[idx]) == 0:
                    scores.append(1.0)
                    continue
                features = c.predict(X_fed[idx], batch_size=batch_size)
                if features.size == 0 or (features.ndim > 0 and features.shape[0] == 0):
                    scores.append(1.0)
                    continue
                scores.append(cal_score(features))
            scores = normalize_to_near_one(scores)
        dist_stage_sec = time.perf_counter() - dist_stage_t0

        # ----- 客户端选择 + 聚合（策略见 algo/client_selection/）-----
        agg_stage_t0 = time.perf_counter()
        if use_scale_split_comm:
            if use_client_selection and selector is not None:
                select_mask = (
                    round_select_mask
                    if round_select_mask is not None
                    else selector.on_round_start(round, client_losses=client_losses, y_fed=y_fed)
                )
                print(f"[{selector.name}] 选择掩码: {select_mask}")
                filtered_payloads = []
                for i, payload in enumerate(client_scale_states):
                    if payload is not None and select_mask[i] != 0:
                        filtered_payloads.append(payload)
                    else:
                        filtered_payloads.append({})
                w_global = _aggregate_scale_updates(
                    server_state_cpu, filtered_payloads, y_fed,
                    capacity_slot_masks=cached_capacity_slot_masks,
                    agg_weights=args.agg_weights,
                )
                _load_state_to_model(server.model, w_global)
                selector.on_round_end(
                    round,
                    w_locals=w_locals, w_global=w_global,
                    select_mask=select_mask, client_losses=client_losses,
                )
            else:
                filtered_payloads = [payload if payload is not None else {} for payload in client_scale_states]
                w_global = _aggregate_scale_updates(
                    server_state_cpu, filtered_payloads, y_fed,
                    capacity_slot_masks=cached_capacity_slot_masks,
                    agg_weights=args.agg_weights,
                )
                _load_state_to_model(server.model, w_global)

        elif use_client_selection and selector is not None:
            select_mask = (
                round_select_mask
                if round_select_mask is not None
                else selector.on_round_start(round, client_losses=client_losses, y_fed=y_fed)
            )
            print(f"[{selector.name}] 选择掩码: {select_mask}")
            w_global = selector.aggregate(w_locals, y_fed, scores, select_mask)
            if w_global is None:  # 策略未覆盖时回退默认 FedAvg
                combined_scores = [scores[i] * select_mask[i] for i in range(numClient)]
                w_global = fedavg(w_locals, y_fed, combined_scores)
            _load_state_to_model(server.model, w_global)
            selector.on_round_end(
                round,
                w_locals=w_locals, w_global=w_global,
                select_mask=select_mask, client_losses=client_losses,
            )
        else:
            w_global = fedavg(w_locals, y_fed, scores)
            _load_state_to_model(server.model, w_global)
        if scalar_mask is not None:
            apply_scalar_masks_to_model(server.model, scalar_mask)
        agg_stage_sec = time.perf_counter() - agg_stage_t0

        if round_checkpoint_dir is not None and (round + 1) in save_rounds:
            try:
                round_state = _state_dict_to_cpu(server.model.state_dict())
                if scalar_mask is not None:
                    round_state = apply_scalar_masks_to_state_dict(round_state, scalar_mask)
                round_ckpt_path = _save_round_checkpoint(
                    round_state,
                    round_checkpoint_dir,
                    desc_safe,
                    round + 1,
                )
                print(
                    f"[round {round}] saved checkpoint → {round_ckpt_path}",
                    flush=True,
                )
            except Exception as e:  # pragma: no cover
                print(f"[round {round}] 保存轮次 checkpoint 失败: {e}", flush=True)

        # ----- 下游 SVC 评估 -----
        eval_stage_t0 = time.perf_counter()
        do_eval = _should_eval_at_round(
            round,
            numRound,
            round_eval_interval,
            last_n=int(args.eval_last_n_rounds or 0),
            skip_round0=bool(args.eval_skip_round0),
        )
        if do_eval:
            transformation = server.transform(X_all, result_type='numpy', normalize=True, batch_size=batch_size)
            transformation_test = server.transform(X_test, result_type='numpy', normalize=True, batch_size=batch_size)
            scaler = RobustScaler()
            transformation = scaler.fit_transform(transformation)
            transformation_test = scaler.transform(transformation_test)
            if has_val and X_val is not None and y_val is not None:
                transformation_val = server.transform(X_val, result_type='numpy', normalize=True, batch_size=batch_size)
                transformation_val = scaler.transform(transformation_val)
                y_val_np = y_val.cpu().numpy() if hasattr(y_val, 'cpu') else np.asarray(y_val)
                train_acc, test_acc = eval_tstcc_fn(
                    transformation_train=transformation,
                    transformation_test=transformation_test,
                    transformation_val=transformation_val,
                    y_train=y_all, y_test=y_test, y_val=y_val_np,
                )
            else:
                train_acc, test_acc = eval_train_test_fn(transformation, transformation_test, y_train=y_all, y_test=y_test)
            eval_stage_sec = time.perf_counter() - eval_stage_t0

            if test_acc > best_acc:
                best_acc = test_acc
                best_round = round
                # 只 clone 到 CPU，避免 deepcopy 整个 GPU 模型（显著更快、更省显存）
                best_state_dict = _state_dict_to_cpu(server.model.state_dict())
                if scalar_mask is not None:
                    best_state_dict = apply_scalar_masks_to_state_dict(best_state_dict, scalar_mask)

            print(f"Classification: train={train_acc:.4f} test={test_acc:.4f} round={round}")
        else:
            train_acc, test_acc = float("nan"), float("nan")
            eval_stage_sec = 0.0
            print(
                f"[round {round}] downstream eval skipped (every {round_eval_interval} rounds)",
                flush=True,
            )
        round_total_sec = time.perf_counter() - round_t0

        # ── L1-A+: update cum_loss / cum_total ──
        for idx in range(numClient):
            if client_losses[idx] > 0:
                client_cum_loss[idx] += client_losses[idx]
                client_cum_total[idx] += 1.0

        print(
            f"[round {round}] timing train={train_stage_sec:.3f}s "
            f"distribution={dist_stage_sec:.3f}s agg={agg_stage_sec:.3f}s "
            f"eval={eval_stage_sec:.3f}s total={round_total_sec:.3f}s",
            flush=True,
        )

        avg_loss_str = str(avg_loss) if np.isfinite(avg_loss) else "nan"
        avg_loss_terms_str = " ".join(
            f"{key}:{avg_loss_terms[key]:.6f}" if np.isfinite(avg_loss_terms[key]) else f"{key}:nan"
            for key in _LOSS_KEYS
        )
        with open(logTxt, mode="a+", encoding="utf-8") as f:
            if do_eval:
                f.write(
                    f"dataset: {dataset}round:{round} server aggregation "
                    f" testACC:{test_acc} trainACC:{train_acc} avg_loss:{avg_loss_str} {avg_loss_terms_str}\n"
                )
            else:
                f.write(
                    f"dataset: {dataset}round:{round} server aggregation "
                    f" avg_loss:{avg_loss_str} {avg_loss_terms_str} eval_skipped:interval={round_eval_interval}\n"
                )
            f.write(
                f"[round {round}] timing train={train_stage_sec:.3f}s "
                f"distribution={dist_stage_sec:.3f}s agg={agg_stage_sec:.3f}s "
                f"eval={eval_stage_sec:.3f}s total={round_total_sec:.3f}s\n"
            )

        # 可观测性：把本轮指标写给 Prometheus exporter（未启用时无副作用）
        _emit_obs_progress({
            "dataset": dataset,
            "algo": algo,
            "alpha": dirichlet_alpha,
            "seed": original_seed,
            "round": round,
            "num_rounds": numRound,
            "train_acc": train_acc,
            "test_acc": test_acc,
            "best_acc": best_acc,
            "best_round": best_round,
            "avg_loss": avg_loss,
            "loss_terms": avg_loss_terms,
            "timings": {
                "train": train_stage_sec,
                "distribution": dist_stage_sec,
                "agg": agg_stage_sec,
                "eval": eval_stage_sec,
                "total": round_total_sec,
            },
            "eval_skipped": not do_eval,
            "result_log": logTxt,
        })

        # 断点续训：每 ckpt_every 轮覆盖保存一次
        if ckpt_every > 0 and (round + 1) % ckpt_every == 0:
            try:
                _save_resume_ckpt(
                    resume_path, round, server, clientList,
                    w_locals, best_acc, best_round, best_state_dict,
                    scalar_mask=scalar_mask,
                )
            except Exception as e:  # pragma: no cover
                print(f"[fedcsl] 保存 checkpoint 失败: {e}")

    if scalar_mask is not None:
        apply_scalar_masks_to_model(server.model, scalar_mask)
        if isinstance(best_state_dict, dict):
            best_state_dict = apply_scalar_masks_to_state_dict(best_state_dict, scalar_mask)
    print(f"best round is {best_round}, acc is {best_acc:.6f}")
    if best_state_dict is not None:
        save_model(best_state_dict, dataset, formatted_date)
    else:
        print("[warn] 没有任何一轮 test_acc > 0，跳过 best 模型保存")

    # 分阶段执行：预训练阶段显式落盘最终轮模型，供微调阶段加载。
    if args.save_final_checkpoint and ft_ratios is None:
        try:
            save_final_model(
                (
                    apply_scalar_masks_to_state_dict(
                        _state_dict_to_cpu(server.model.state_dict()), scalar_mask
                    )
                    if scalar_mask is not None
                    else _state_dict_to_cpu(server.model.state_dict())
                ),
                dataset, formatted_date,
                explicit_path=args.final_checkpoint_path,
            )
        except Exception as e:
            print(f"[fedcsl] 保存 final-round 模型失败: {e}", flush=True)

    # ----- 下游微调消融（协议 A：冻结表征 + 线性头）-----
    # 固定规则：基于训练结束时的最后一轮全局模型执行一次，
    # 各比例 x 各采样种子 分层抽样标注子集后训线性头（详见 docs/downstream_finetuning_ablation.md）。
    if ft_ratios is not None:
        print("[ft-ablation] 基于最后一轮全局模型执行下游微调消融...", flush=True)
        ft_t0 = time.perf_counter()
        # 保存最后一轮全局模型（协议 A 的 checkpoint 口径；best 模型另行保存，供 B 组对照）
        try:
            save_final_model(
                (
                    apply_scalar_masks_to_state_dict(
                        _state_dict_to_cpu(server.model.state_dict()), scalar_mask
                    )
                    if scalar_mask is not None
                    else _state_dict_to_cpu(server.model.state_dict())
                ),
                dataset, formatted_date,
                explicit_path=args.final_checkpoint_path,
            )
        except Exception as e:  # 保存失败不阻断消融
            print(f"[ft-ablation] 保存 final-round 模型失败: {e}", flush=True)
        try:
            transformation_ft = server.transform(X_all, result_type='numpy', normalize=True, batch_size=batch_size)
            transformation_test_ft = server.transform(X_test, result_type='numpy', normalize=True, batch_size=batch_size)
            scaler_ft = RobustScaler()
            transformation_ft = scaler_ft.fit_transform(transformation_ft)
            transformation_test_ft = scaler_ft.transform(transformation_test_ft)

            # 线性头超参与 linear_probe 协议同源（evaluation.linear_probe 字段可覆盖）
            ft_lp_params = _evaluation_config(config).get("linear_probe") or {}
            ft_results, ft_sampling = _finetune_subset_eval(
                transformation_ft, transformation_test_ft, y_all, y_test,
                ratios=ft_ratios, seeds=ft_seeds,
                val_split=ft_val_split, min_val_samples=ft_min_samples,
                params=ft_lp_params,
            )

            ft_sampling_line = (
                "[ft-sampling] "
                f"mode={ft_sampling['mode']} "
                f"n_train={ft_sampling['n_train']} n_classes={ft_sampling['n_classes']} "
                "subset_sizes="
                + ",".join(
                    f"{ratio:g}:{ft_sampling['subset_sizes'][ratio]}"
                    for ratio in sorted(ft_sampling["subset_sizes"])
                )
            )

            lines = [
                "",
                "===== downstream fine-tuning ablation (protocol A: frozen encoder + linear head) =====",
                f"checkpoint: final-round (round {numRound}) global model",
                f"val_split: {ft_val_split} (only applied when subset >= {ft_min_samples} samples; "
                "otherwise best-on-train, footnote in tables)",
                ft_sampling_line,
            ]
            if ft_sampling["mode"] == "quota":
                collision_text = ", ".join(
                    f"{r1:.2%}/{r2:.2%}" for r1, r2 in ft_sampling["collisions"]
                )
                lines.append(
                    f"sampling: quota (legacy per-class floor collapsed {collision_text}; "
                    "total quota allocated by largest remainder)"
                )
            else:
                lines.append("sampling: class-stratified (per-class minimum 1)")
            lines.append(
                "subset sizes: "
                + ", ".join(
                    f"{ratio:.2%}={ft_sampling['subset_sizes'][ratio]}/{ft_sampling['n_train']}"
                    for ratio in sorted(ft_sampling["subset_sizes"])
                )
            )
            lines.append("ratio | per-seed test acc | mean ± std")
            for ratio in sorted(ft_results):
                accs = [ft_results[ratio][s] for s in sorted(ft_results[ratio])]
                lines.append(
                    f"{ratio:.2%} | "
                    + ", ".join(f"{a:.4f}" for a in accs)
                    + f" | {np.mean(accs):.4f} ± {np.std(accs):.4f}"
                )
            block = "\n".join(lines) + "\n"
            print(block, flush=True)
            _append_text_to_log(logTxt, block)
            # —— 方案二验证：客户端级精度（全局模型在每客户端本地数据上的 acc）——
            clientwise_cfg = (config.get("evaluation") or {}).get("clientwise") or {}
            if clientwise_cfg.get("enabled", False):
                try:
                    # 与 FT 阶段同口径：seed 0 的分层子集 + 同一 class_to_idx 编码
                    _y_all_np = _to_numpy_labels(y_all)
                    _cw_classes = np.unique(_y_all_np)
                    _cw_map = {c: i for i, c in enumerate(_cw_classes.tolist())}
                    _y_all_enc = np.asarray(
                        [_cw_map[c] for c in _y_all_np.tolist()], dtype=np.int64
                    )
                    _cw_ratio = float(clientwise_cfg.get("ft_ratio", 0.01))
                    _cw_rng = np.random.default_rng(0)  # FT seed 0
                    _cw_idx = _stratified_subset_indices(_y_all_np, _cw_ratio, _cw_rng)
                    _y_test_enc = np.asarray(
                        [_cw_map[c] for c in _to_numpy_labels(y_test).tolist()],
                        dtype=np.int64,
                    )
                    _, _, _cw_probe = _train_linear_head(
                        transformation_ft[_cw_idx], _y_all_enc[_cw_idx],
                        transformation_test_ft, _y_test_enc,
                        num_classes=len(_cw_classes),
                        params=ft_lp_params, return_model=True,
                    )
                    _client_accs = []
                    for _k in range(numClient):
                        # y_fed 已是 y_train 的 LabelEncoder 整数编码（与 FT 的
                        # class_to_idx 排序一致，见 dataset_utils.LoadDataset_UEA）
                        _yk = np.asarray(_to_numpy_labels(y_fed[_k]), dtype=np.int64)
                        if len(_yk) == 0:
                            _client_accs.append(float("nan"))
                            continue
                        _zk = server.transform(
                            np.asarray(X_fed[_k]), result_type="numpy",
                            normalize=True, batch_size=batch_size,
                        )
                        _zk = scaler_ft.transform(_zk)
                        _cw_probe.eval()
                        with torch.no_grad():
                            _pred = _cw_probe(
                                torch.as_tensor(_zk, dtype=torch.float32)
                            ).argmax(dim=1).numpy()
                        _client_accs.append(float(np.mean(_pred == _yk)))
                    _valid = [a for a in _client_accs if np.isfinite(a)]
                    _cw_line = (
                        "clientACC:" + ",".join(f"{a:.4f}" for a in _client_accs)
                        + f" | mean={np.mean(_valid):.4f} ± {np.std(_valid):.4f}"
                    )
                    print(_cw_line, flush=True)
                    _append_text_to_log(logTxt, _cw_line + "\n")
                except Exception as _cw_e:
                    import traceback as _tb
                    _cw_warn = f"[clientwise-eval] failed: {_cw_e!r}\n" + _tb.format_exc()
                    print(_cw_warn, flush=True)
                    _append_text_to_log(logTxt, _cw_warn + "\n")
            _emit_obs_progress({
                "dataset": dataset,
                "algo": algo,
                "alpha": dirichlet_alpha,
                "seed": original_seed,
                "round": numRound,
                "num_rounds": numRound,
                "event": "finetune_completed",
                "loaded_state": loaded_state_path,
                "ft_ratios": ft_ratios,
                "ft_seeds": ft_seeds,
                "ft_sampling_mode": ft_sampling["mode"],
                "ft_subset_sizes": {
                    f"{ratio:.2f}": int(size)
                    for ratio, size in sorted(ft_sampling["subset_sizes"].items())
                },
                "ft_results": {
                    str(ratio): {str(s): ft_results[ratio][s] for s in ft_results[ratio]}
                    for ratio in ft_results
                },
                "result_log": logTxt,
            })
        except Exception as e:  # 消融失败不致命：记录后继续（保留主实验结果）
            msg = f"[ft-ablation] 微调消融失败: {e}\n{traceback.format_exc()}"
            print(msg, flush=True)
            _append_text_to_log(logTxt, msg)
            _emit_obs_progress({
                "dataset": dataset,
                "algo": algo,
                "alpha": dirichlet_alpha,
                "seed": original_seed,
                "round": numRound,
                "num_rounds": numRound,
                "event": "finetune_failed",
                "ft_error": str(e),
                "result_log": logTxt,
            })
        print(f"[ft-ablation] done in {time.perf_counter() - ft_t0:.1f}s", flush=True)


def save_model(state_dict, dataset, formatted_date):
    """保存 best state_dict 到 ./checkpoint/<dataset>/<date>_<dataset>_model.pt。"""
    checkpoint_dir = os.path.join(_checkpoint_root(), dataset)
    safe_date = _sanitize_filename(formatted_date) if formatted_date else formatted_date
    model_path = os.path.join(checkpoint_dir, f'{safe_date}_{dataset}_model.pt')
    os.makedirs(checkpoint_dir, exist_ok=True)
    torch.save(state_dict, model_path)
    print(f"Model saved to {model_path}")


def save_final_model(state_dict, dataset, formatted_date, explicit_path=None):
    """保存最后一轮全局模型；explicit_path 用于 Argo 步骤间使用固定交接路径。"""
    if explicit_path:
        model_path = explicit_path
    else:
        checkpoint_dir = os.path.join(_checkpoint_root(), dataset)
        safe_date = _sanitize_filename(formatted_date) if formatted_date else formatted_date
        model_path = os.path.join(checkpoint_dir, f'{safe_date}_{dataset}_model_final_round.pt')
    parent = os.path.dirname(model_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(state_dict, model_path)
    print(f"[fedcsl] final-round model saved to {model_path}", flush=True)
    return model_path


# ---------------------------------------------------------------------------
# 断点续训：每 N round 覆盖保存 server+clients state_dict + 元信息
# 文件：<checkpoint_root>/resume/fedcsl_<dataset>_<desc>.pt
# ---------------------------------------------------------------------------
def _resume_ckpt_path(dataset, formatted_date):
    resume_dir = _resume_dir()
    os.makedirs(resume_dir, exist_ok=True)
    safe = _sanitize_filename(formatted_date) if formatted_date else "default"
    return os.path.join(resume_dir, f"fedcsl_{dataset}_{safe}.pt")


def _save_resume_ckpt(path, round_idx, server, clientList,
                       w_locals, best_acc, best_round, best_state_dict,
                       scalar_mask=None):
    server_state = _state_dict_to_cpu(server.model.state_dict())
    clients_state = [_state_dict_to_cpu(c.model.state_dict()) for c in clientList]
    w_locals_cpu = [_state_dict_to_cpu(sd) for sd in w_locals]
    if scalar_mask is not None:
        server_state = apply_scalar_masks_to_state_dict(server_state, scalar_mask)
        clients_state = [
            apply_scalar_masks_to_state_dict(sd, scalar_mask) for sd in clients_state
        ]
        w_locals_cpu = [
            apply_scalar_masks_to_state_dict(sd, scalar_mask) for sd in w_locals_cpu
        ]
        if isinstance(best_state_dict, dict):
            best_state_dict = apply_scalar_masks_to_state_dict(best_state_dict, scalar_mask)
    payload = {
        "round_idx": int(round_idx),
        "server_state": server_state,
        "clients_state": clients_state,
        "w_locals": w_locals_cpu,
        "best_acc": float(best_acc),
        "best_round": int(best_round),
        "best_state_dict": best_state_dict,
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    print(f"[fedcsl] checkpoint saved → {path} (round={round_idx + 1})", flush=True)


def _try_load_resume_ckpt(path, server, clientList):
    if not os.path.isfile(path):
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        print(f"[fedcsl] 读取 checkpoint 失败（{path}）：{e}，从零开始", flush=True)
        return None
    try:
        _load_state_to_model(server.model, payload["server_state"])
        for c, state in zip(clientList, payload.get("clients_state", [])):
            _load_state_to_model(c.model, state)
    except Exception as e:
        print(f"[fedcsl] checkpoint 结构不兼容：{e}，从零开始", flush=True)
        return None
    resume_round = int(payload.get("round_idx", -1)) + 1
    print(
        f"[fedcsl] checkpoint loaded ← {path}，将从 round {resume_round + 1} 继续",
        flush=True,
    )
    return payload


if __name__ == '__main__':
    train(dataset=args.dataset, seed=args.seed, checkpoint=args.checkpoint)
