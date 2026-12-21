import csv
import os
import re

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from collections import OrderedDict
from utils import compute_gap_scores

from utils import generate_binomial_mask


_EUCLID_CDIST_MODE = (
    "use_mm_for_euclid_dist"
    if os.environ.get("FEDCSL_EUCLID_MM", "0").strip().lower() in {"1", "true", "yes", "on"}
    else "donot_use_mm_for_euclid_dist"
)

# capacity 槽位计算：active=只算前缀活跃槽再零填充；mask=旧路径全算再掩码
_CAPACITY_SLOT_COMPUTE = os.environ.get("FEDCSL_CAPACITY_SLOT_COMPUTE", "active").strip().lower()


# ---------------------------------------------------------------------------
# Scalar Shapelet mask support (zero_fill / skipmask)
# ---------------------------------------------------------------------------
_SCALAR_MASK_MODES = ("zero_fill", "skipmask")


def normalize_scalar_mask_mode(mode):
    value = str(mode or "zero_fill").strip().lower()
    if value not in _SCALAR_MASK_MODES:
        raise ValueError(
            f"unsupported scalar mask mode {mode!r}; expected one of {_SCALAR_MASK_MODES}"
        )
    return value


def _scalar_mask_slot_chunks(total_windows, kept_coords, max_elements=4_000_000):
    """Pick a window chunk size keeping one gathered slot below ``max_elements``."""
    kept = max(1, int(kept_coords))
    per_window = max(1, int(total_windows) * kept)
    if per_window <= max_elements:
        return max(1, int(total_windows))
    return max(1, int(max_elements // kept))


def _gather_windows_flat(x_win, idx_flat, window_start, window_count):
    """Gather only kept ``(channel, time)`` coordinates from folded windows.

    ``x_win`` has shape ``[B, C, W, L]``.  ``idx_flat`` contains flattened
    ``c * L + t`` coordinates.  Returns ``[B, K * Wc]`` for the selected
    window chunk without materialising the full ``[B, W, C * L]`` tensor.
    """
    batch, channels, windows, length = x_win.shape
    x_flat = x_win.reshape(batch, channels * windows * length)
    dev = x_win.device
    idx = idx_flat.to(device=dev, dtype=torch.long)
    channel = torch.div(idx, length, rounding_mode="floor")
    offset = idx - channel * length
    w_idx = torch.arange(
        int(window_start), int(window_start + window_count), device=dev, dtype=torch.long
    )
    flat_idx = (channel[:, None] * int(windows) + w_idx[None, :]) * int(length) + offset[:, None]
    flat_idx = flat_idx.reshape(1, -1).expand(int(batch), -1)
    return torch.gather(x_flat, 1, flat_idx)  # [B, K * Wc]


class _ScalarMaskBlockMixin:
    """Per-block scalar mask metadata shared by the three distance blocks."""

    def _init_scalar_mask_state(self):
        self._scalar_mask = None
        self._scalar_mask_mode = "zero_fill"
        self._scalar_mask_all_true = True
        self._scalar_mask_slots = None

    def set_scalar_mask(self, mask, mask_mode="zero_fill", *, slot_axis=1):
        mode = normalize_scalar_mask_mode(mask_mode)
        slot_axis = int(getattr(self, "_scalar_mask_slot_axis", slot_axis))
        expected_shape = self._scalar_mask_shape()
        if mask is None:
            self._scalar_mask = None
            self._scalar_mask_mode = mode
            self._scalar_mask_all_true = True
            self._scalar_mask_slots = None
            return
        tensor = torch.as_tensor(mask, dtype=torch.bool).detach().cpu().clone()
        if tuple(tensor.shape) != tuple(expected_shape):
            raise ValueError(
                f"scalar mask shape {tuple(tensor.shape)} != block shape {tuple(expected_shape)}"
            )
        all_true = bool(torch.all(tensor).item())
        self._scalar_mask = tensor
        self._scalar_mask_mode = mode
        self._scalar_mask_all_true = all_true
        self._scalar_mask_slots = None
        if mode == "skipmask" and not all_true:
            slots = []
            num_slots = int(tensor.shape[slot_axis])
            for slot_index in range(num_slots):
                if slot_axis == 1:
                    flat = tensor[:, slot_index, :].reshape(-1)
                else:
                    flat = tensor[slot_index].reshape(-1)
                kept = int(flat.sum().item())
                if kept == 0:
                    slots.append(("empty", None))
                elif kept == int(flat.numel()):
                    slots.append(("full", None))
                else:
                    indices = torch.nonzero(flat, as_tuple=False).reshape(-1).to(torch.int32)
                    slots.append(("partial", indices))
            self._scalar_mask_slots = slots

    def _scalar_mask_shape(self):
        raise NotImplementedError

    def _skipmask_slots(self, active_slots):
        if self._scalar_mask is None or self._scalar_mask_mode != "skipmask":
            return None
        if self._scalar_mask_all_true:
            return None
        if self._scalar_mask_slots is None:
            return None
        return self._scalar_mask_slots[: int(active_slots)]


def iter_scalar_mask_blocks(model):
    """Yield ``(module_name, block)`` for shapelet distance blocks with mask support."""
    for name, module in model.named_modules():
        if isinstance(
            module,
            (MinEuclideanDistBlock, MaxCosineSimilarityBlock, MaxCrossCorrelationBlock),
        ):
            yield str(name), module


def copy_scalar_mask_metadata(src_model, dst_model):
    """Copy scalar-mask metadata from one model tree to another by module name."""
    src_blocks = list(iter_scalar_mask_blocks(src_model))
    dst_blocks = dict(iter_scalar_mask_blocks(dst_model))
    copied = 0
    for src_name, src_block in src_blocks:
        dst_block = dst_blocks.get(src_name)
        if dst_block is None:
            suffix = src_name
            if suffix.startswith("encoder."):
                suffix = suffix[len("encoder."):]
            elif suffix.startswith("target_encoder."):
                suffix = suffix[len("target_encoder."):]
            candidates = [
                name
                for name in dst_blocks
                if name == suffix
                or name.endswith("." + suffix)
                or name.startswith("encoder." + suffix)
                or name.startswith("target_encoder." + suffix)
            ]
            if len(candidates) == 1:
                dst_block = dst_blocks[candidates[0]]
        if dst_block is None:
            continue
        mask = getattr(src_block, "_scalar_mask", None)
        mode = getattr(src_block, "_scalar_mask_mode", "zero_fill")
        dst_block.set_scalar_mask(mask, mode)
        copied += 1
    return copied


def _resolve_device(to_cuda=True, device=None):
    if device is not None:
        return torch.device(device)
    if to_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Capacity-plan slot masking helpers（--capacity-csv 模式专用，默认路径不调用）
# ---------------------------------------------------------------------------
def mix_slot_widths(m, num_slots):
    """容量 m -> (eu, co, cc) 三分支活跃槽数；与 __init__ 的 40 -> 13/13/14 拆分同源。"""
    m = max(0, min(int(m), int(num_slots)))
    return m // 3, m // 3, m - 2 * (m // 3)


def default_mix_branch_counts(shapelets_size_and_len):
    """返回与完整 mix encoder 一致的 (eu, co, cc) 分支槽数。"""
    return OrderedDict(
        (int(length), tuple(int(v) for v in mix_slot_widths(total, total)))
        for length, total in shapelets_size_and_len.items()
    )


def _capacity_ratio_from_filename(csv_path):
    stem = os.path.splitext(os.path.basename(str(csv_path)))[0]
    match = re.search(r"(?:^|_)r(\d+)$", stem)
    if not match:
        return None
    digits = match.group(1)
    return int(digits) / float(10 ** len(digits))


def strict_capacity_plan_from_csv(csv_path, shapelets_size_and_len, min_slots=3):
    """Build an exact-budget per-scale width plan from a capacity CSV.

    The CSV stores one exact slot budget per client; the shared baseline encoder
    cannot keep heterogeneous per-client widths, so we aggregate each scale's
    mean allocation and round by largest remainder to the exact same total
    budget. ``rXX`` in the filename fixes that budget to
    ``ceil((1 - rho) * full_slots)`` and is validated against the CSV.
    """
    if not os.path.isfile(csv_path):
        raise SystemExit(f"[capacity-plug] CSV not found: {csv_path}")
    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise SystemExit("[capacity-plug] empty CSV")
    header = [str(item).strip() for item in rows[0]]
    if not header or header[0].lower() != "client":
        raise SystemExit(f"[capacity-plug] bad CSV header: {header}")

    caps = OrderedDict((int(k), int(v)) for k, v in shapelets_size_and_len.items())
    lengths = list(caps.keys())
    col = {}
    for index, name in enumerate(header[1:], 1):
        if not name.lower().startswith("s"):
            raise SystemExit(f"[capacity-plug] bad scale column: {name}")
        try:
            scale = int(name[1:])
        except ValueError as exc:
            raise SystemExit(f"[capacity-plug] bad scale column: {name}") from exc
        if scale in col:
            raise SystemExit(f"[capacity-plug] duplicate scale column: {name}")
        col[scale] = index
    if sorted(col) != sorted(lengths):
        raise SystemExit(
            f"[capacity-plug] CSV scales {sorted(col)} != model pool {sorted(lengths)}"
        )

    values = []
    row_sums = []
    for row in rows[1:]:
        if not row or not str(row[0]).strip():
            continue
        per_scale = OrderedDict()
        for scale in lengths:
            try:
                m = int(str(row[col[scale]]).strip())
            except (IndexError, ValueError) as exc:
                raise SystemExit(
                    f"[capacity-plug] invalid value at client {row[0]} scale s{scale}"
                ) from exc
            if not 0 <= m <= caps[scale]:
                raise SystemExit(
                    f"[capacity-plug] scale s{scale}: m={m} outside [0,{caps[scale]}]"
                )
            per_scale[scale] = m
        values.append(per_scale)
        row_sums.append(sum(per_scale.values()))
    if not values:
        raise SystemExit("[capacity-plug] CSV has no client rows")
    if len(set(row_sums)) != 1:
        raise SystemExit(
            f"[capacity-plug] inconsistent per-client slot totals: {sorted(set(row_sums))}"
        )

    target_slots = int(row_sums[0])
    full_slots = int(sum(caps.values()))
    ratio = _capacity_ratio_from_filename(csv_path)
    if ratio is not None:
        expected_slots = int(np.ceil((1.0 - float(ratio)) * full_slots))
        if target_slots != expected_slots:
            raise SystemExit(
                f"[capacity-plug] CSV slot budget {target_slots} != "
                f"ratio rho={ratio:g} target {expected_slots}/{full_slots}"
            )
    if target_slots <= 0:
        raise SystemExit("[capacity-plug] all scales pruned to 0")

    num_clients = float(len(values))
    means = OrderedDict(
        (scale, sum(row[scale] for row in values) / num_clients)
        for scale in lengths
    )
    max_m = OrderedDict(
        (scale, max(row[scale] for row in values))
        for scale in lengths
    )
    kept = [scale for scale in lengths if max_m[scale] > 0]
    if not kept:
        raise SystemExit("[capacity-plug] all scales pruned to 0")

    min_width = max(0, int(min_slots))
    while kept and target_slots < min_width * len(kept):
        kept.remove(min(kept, key=lambda scale: (means[scale], scale)))
    if not kept:
        raise SystemExit(
            f"[capacity-plug] slot budget {target_slots} cannot satisfy min width {min_width}"
        )

    weights = OrderedDict((scale, max(0.0, float(means[scale]))) for scale in kept)
    weight_sum = float(sum(weights.values()))
    if weight_sum <= 0:
        weights = OrderedDict((scale, 1.0) for scale in kept)
        weight_sum = float(len(kept))
    raw = OrderedDict(
        (scale, target_slots * weights[scale] / weight_sum) for scale in kept
    )
    lows = OrderedDict(
        (scale, min(min_width, int(caps[scale]))) for scale in kept
    )
    widths = OrderedDict(
        (scale, min(max(int(np.floor(raw[scale])), lows[scale]), int(caps[scale])))
        for scale in kept
    )

    excess = int(sum(widths.values()) - target_slots)
    while excess > 0:
        candidates = [scale for scale in kept if widths[scale] > lows[scale]]
        if not candidates:
            raise SystemExit(
                f"[capacity-plug] cannot reduce slot plan to {target_slots}"
            )
        scale = max(
            candidates,
            key=lambda item: (widths[item] - raw[item], widths[item], item),
        )
        widths[scale] -= 1
        excess -= 1

    left = int(target_slots - sum(widths.values()))
    fractions = OrderedDict(
        (scale, raw[scale] - float(np.floor(raw[scale]))) for scale in kept
    )
    order = sorted(kept, key=lambda scale: (-fractions[scale], -weights[scale], scale))
    max_iters = len(order) * (max(caps.values()) + 2)
    index = 0
    while left > 0 and index < max_iters:
        scale = order[index % len(order)]
        if widths[scale] < caps[scale]:
            widths[scale] += 1
            left -= 1
        index += 1
    if left != 0 or sum(widths.values()) != target_slots:
        raise SystemExit(
            f"[capacity-plug] failed to allocate exact {target_slots}/{full_slots} slots"
        )

    pruned = OrderedDict(
        (scale, int(widths[scale])) for scale in kept if widths[scale] > 0
    )
    meta = {
        "target_slots": int(target_slots),
        "full_slots": int(full_slots),
        "ratio": ratio,
        "row_sums": sorted(set(int(value) for value in row_sums)),
        "num_clients": len(values),
        "per_scale_mean": {scale: round(float(means[scale]), 6) for scale in lengths},
        "per_scale_max": dict(max_m),
        "per_scale_width": dict(pruned),
    }
    return pruned, meta


def _masked_layer_norm(x, active, eps=1e-5):
    """仅对活跃维做 LayerNorm；被掩码维度输出精确为 0、梯度精确为 0。

    active: [W] bool 掩码。活跃维数 <= 1 时标准 LN 会全零化信号，改用恒等回退。
    """
    mask = active.to(dtype=x.dtype)
    count = mask.sum()
    if float(count) <= 1.0:
        return x * mask
    mean = (x * mask).sum(dim=1, keepdim=True) / count
    var = ((x - mean) ** 2 * mask).sum(dim=1, keepdim=True) / count
    return (x - mean) / torch.sqrt(var + eps) * mask


# ---------------------------------------------------------------------------
# MAST-style backward profiling wrappers (autograd.Function)
# _BwRangeOut → reset peak before block.backward
# _BwRangeIn  → record peak after block.backward
# The x.clone() in forward creates clean autograd boundaries.
# ---------------------------------------------------------------------------
class _BwRangeIn(torch.autograd.Function):
    """Inserted BEFORE block input. Backward: block.backward → _BwRangeIn.backward → x."""

    @staticmethod
    def forward(ctx, x, module):
        ctx.module = module
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        module = ctx.module
        if getattr(module, 'to_cuda', False):
            torch.cuda.synchronize(module.device)
            pre = getattr(module, '_bw_pre_mem', 0)
            if pre > 0:
                delta = max(
                    int(torch.cuda.max_memory_allocated(module.device) - pre), 0
                )
                # Keep the maximum across multiple backward passes
                if delta > module._bw_peak_mem_delta_bytes:
                    module._bw_peak_mem_delta_bytes = delta
            module._bw_peak_mem_measured = True
        return grad_output, None


class _BwRangeOut(torch.autograd.Function):
    """Inserted AFTER block output. Backward: cat → _BwRangeOut.backward → reset peak → block.backward."""

    @staticmethod
    def forward(ctx, x, module):
        ctx.module = module
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        module = ctx.module
        if getattr(module, 'to_cuda', False):
            torch.cuda.synchronize(module.device)
            torch.cuda.reset_peak_memory_stats(module.device)
            module._bw_pre_mem = torch.cuda.memory_allocated(module.device)
        return grad_output, None


class MinEuclideanDistBlock(_ScalarMaskBlockMixin, nn.Module):

    def __init__(self, shapelets_size, num_shapelets, in_channels=1, to_cuda=True, device=None):
        super(MinEuclideanDistBlock, self).__init__()
        self.device = _resolve_device(to_cuda, device)
        self.to_cuda = self.device.type == "cuda"
        self.num_shapelets = num_shapelets
        self.shapelets_size = shapelets_size
        self.in_channels = in_channels
        # Per-block forward memory tracking (peak delta in bytes, measured once on first forward)
        self._peak_mem_delta_bytes: int = 0
        self._peak_mem_measured: bool = False
        # Per-block backward memory tracking (measured on first backward pass)
        self._bw_peak_mem_delta_bytes: int = 0
        self._bw_peak_mem_measured: bool = False
        self._bw_pre_mem: int = 0
        # Retained activation size (output tensor bytes)
        self._retained_activation_bytes: int = 0

        # if not registered as parameter, the optimizer will not be able to see the parameters
        shapelets = torch.randn(self.in_channels, self.num_shapelets, self.shapelets_size, requires_grad=True,
                               dtype=torch.float)
        if self.to_cuda:
            shapelets = shapelets.to(self.device)
        self.shapelets = nn.Parameter(shapelets.contiguous())
        # otherwise gradients will not be backpropagated
        self.shapelets.retain_grad()
        self._init_scalar_mask_state()
        self._scalar_mask_slot_axis = 1

    def _scalar_mask_shape(self):
        return tuple(self.shapelets.shape)

    @property
    def peak_mem_measured(self) -> bool:
        """Whether the forward peak memory has been measured on this block."""
        return self._peak_mem_measured

    @property
    def peak_mem_mb(self) -> float:
        """Peak forward memory delta in MiB (0 if not measured yet or on CPU)."""
        return float(self._peak_mem_delta_bytes) / (1024.0 * 1024.0)

    @property
    def bw_peak_mem_measured(self) -> bool:
        return self._bw_peak_mem_measured

    @property
    def bw_peak_mem_mb(self) -> float:
        return float(self._bw_peak_mem_delta_bytes) / (1024.0 * 1024.0)

    @property
    def retained_activation_mb(self) -> float:
        return float(self._retained_activation_bytes) / (1024.0 * 1024.0)

    @property
    def param_mem_bytes(self) -> int:
        """Total parameter memory in bytes."""
        total = 0
        for p in self.parameters(recurse=True):
            total += p.numel() * p.element_size()
        return total

    def forward(self, x, masking=False, n_active=None):
        # ---- per-block forward memory profiling (MAST-style, device-local) ----
        if self.to_cuda and not self._peak_mem_measured:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            pre_mem = torch.cuda.memory_allocated(self.device)

        k = self.num_shapelets if n_active is None else int(n_active)
        k = max(0, min(k, self.num_shapelets))
        if k == 0:
            # [B,1,num_shapelets] 全零，与掩码路径非活跃槽一致
            return x.new_zeros(x.shape[0], 1, self.num_shapelets)

        skip_slots = self._skipmask_slots(k)
        if skip_slots is not None:
            x_win = x.unfold(2, self.shapelets_size, 1).contiguous()
            out = self._forward_skipmask(x_win, skip_slots, k)
            if self.to_cuda and not self._peak_mem_measured:
                torch.cuda.synchronize(self.device)
                self._peak_mem_delta_bytes = max(
                    int(torch.cuda.max_memory_allocated(self.device) - pre_mem), 0
                )
                self._peak_mem_measured = True
            return out

        # unfold time series to emulate sliding window
        x = x.unfold(2, self.shapelets_size, 1).contiguous()

        # Record retained activation: unfold output, saved by cdist backward
        if self.to_cuda and not self._peak_mem_measured:
            self._retained_activation_bytes = x.numel() * x.element_size()

        shapelets = self.shapelets if k == self.num_shapelets else self.shapelets[:, :k, :]
        # calculate euclidean distance
        x = torch.cdist(x, shapelets, p=2, compute_mode=_EUCLID_CDIST_MODE)

        # add up the distances of the channels in case of
        # multivariate time series
        x = torch.sum(x, dim=1, keepdim=True).transpose(2, 3)

        # hard min compared to soft-min from the paper
        x, _ = torch.min(x, 3)

        if k < self.num_shapelets:
            pad = x.new_zeros(x.shape[0], 1, self.num_shapelets - k)
            x = torch.cat([x, pad], dim=2)

        # ---- finalise forward memory measurement ----
        if self.to_cuda and not self._peak_mem_measured:
            torch.cuda.synchronize(self.device)
            self._peak_mem_delta_bytes = max(
                int(torch.cuda.max_memory_allocated(self.device) - pre_mem), 0
            )
            self._peak_mem_measured = True

        return x

    def _forward_skipmask(self, x_win, slots, k):
        """Euclidean distance over only retained scalar coordinates per slot."""
        batch, channels, windows, length = x_win.shape
        dev = x_win.device
        out = x_win.new_zeros(batch, 1, self.num_shapelets)
        full_slots = [idx for idx, (kind, _coords) in enumerate(slots) if kind == "full"]
        if full_slots:
            full_idx = torch.tensor(full_slots, device=dev, dtype=torch.long)
            sf = self.shapelets.index_select(1, full_idx)
            dist = torch.cdist(x_win, sf, p=2, compute_mode=_EUCLID_CDIST_MODE)
            dist = torch.sum(dist, dim=1, keepdim=True).transpose(2, 3)
            vals, _ = torch.min(dist, 3)
            out[:, :, full_idx] = vals

        for slot_idx, (kind, flat_idx) in enumerate(slots):
            if kind != "partial":
                continue
            kept = int(flat_idx.numel())
            channel = torch.div(flat_idx, int(length), rounding_mode="floor")
            channel_dev = channel.to(device=dev, dtype=torch.long)
            s_flat = self.shapelets[:, slot_idx, :].contiguous().reshape(-1)
            s_sel = s_flat.index_select(
                0, flat_idx.to(device=s_flat.device, dtype=torch.long)
            )
            chunk = int(_scalar_mask_slot_chunks(windows, kept))
            best = None
            for start in range(0, int(windows), chunk):
                count = min(chunk, int(windows) - start)
                xs = _gather_windows_flat(x_win, flat_idx, start, count)
                xs = xs.reshape(batch, kept, count).transpose(1, 2)
                diff2 = (xs - s_sel.view(1, 1, kept)).pow(2)
                per_channel = x_win.new_zeros(batch, count, channels)
                per_channel.scatter_add_(
                    2,
                    channel_dev.view(1, 1, kept).expand(batch, count, kept),
                    diff2,
                )
                dist = torch.sqrt(per_channel.clamp_min(0.0)).sum(dim=2)
                chunk_min = dist.min(dim=1).values
                best = chunk_min if best is None else torch.minimum(best, chunk_min)
            if best is not None:
                out[:, 0, slot_idx] = best
        return out




# 每个block 负责一个 scale的40个shapelets
class MaxCosineSimilarityBlock(_ScalarMaskBlockMixin, nn.Module):

    def __init__(self, shapelets_size, num_shapelets, in_channels=1, to_cuda=True, device=None):
        super(MaxCosineSimilarityBlock, self).__init__()
        self.device = _resolve_device(to_cuda, device)
        self.to_cuda = self.device.type == "cuda"
        self.num_shapelets = num_shapelets
        self.shapelets_size = shapelets_size
        self.in_channels = in_channels
        self.relu = nn.ReLU()
        self.mean = 0
        self.var  = 0
        # Per-block forward memory tracking (peak delta in bytes, measured once on first forward)
        self._peak_mem_delta_bytes: int = 0
        self._peak_mem_measured: bool = False
        # Per-block backward memory tracking
        self._bw_peak_mem_delta_bytes: int = 0
        self._bw_peak_mem_measured: bool = False
        self._bw_pre_mem: int = 0
        # Retained activation size
        self._retained_activation_bytes: int = 0

        # if not registered as parameter, the optimizer will not be able to see the parameters
        shapelets = torch.randn(self.in_channels, self.num_shapelets, self.shapelets_size, requires_grad=True,
                                dtype=torch.float)
        if self.to_cuda:
            shapelets = shapelets.to(self.device)
        self.shapelets = nn.Parameter(shapelets.contiguous())
        # otherwise gradients will not be backpropagated
        self.shapelets.retain_grad()
        self._init_scalar_mask_state()
        self._scalar_mask_slot_axis = 1


        # mmoe 专属，增加mlp
        self.prodictor = nn.Sequential(nn.Linear(self.num_shapelets, self.num_shapelets),
                                        nn.ReLU(),
                                        nn.Linear(self.num_shapelets, self.num_shapelets))

    def _scalar_mask_shape(self):
        return tuple(self.shapelets.shape)

    @property
    def peak_mem_measured(self) -> bool:
        return self._peak_mem_measured

    @property
    def peak_mem_mb(self) -> float:
        return float(self._peak_mem_delta_bytes) / (1024.0 * 1024.0)

    @property
    def bw_peak_mem_measured(self) -> bool:
        return self._bw_peak_mem_measured

    @property
    def bw_peak_mem_mb(self) -> float:
        return float(self._bw_peak_mem_delta_bytes) / (1024.0 * 1024.0)

    @property
    def retained_activation_mb(self) -> float:
        return float(self._retained_activation_bytes) / (1024.0 * 1024.0)

    @property
    def param_mem_bytes(self) -> int:
        total = 0
        for p in self.parameters(recurse=True):
            total += p.numel() * p.element_size()
        return total

    def forward(self, x, masking=False, n_active=None):
        # ---- per-block forward memory profiling ----
        if self.to_cuda and not self._peak_mem_measured:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            pre_mem = torch.cuda.memory_allocated(self.device)

        k = self.num_shapelets if n_active is None else int(n_active)
        k = max(0, min(k, self.num_shapelets))
        if k == 0:
            return x.new_zeros(x.shape[0], 1, self.num_shapelets)

        skip_slots = self._skipmask_slots(k)
        if skip_slots is not None:
            x_win = x.unfold(2, self.shapelets_size, 1).contiguous()
            out = self._forward_skipmask(x_win, skip_slots, k)
            if self.to_cuda and not self._peak_mem_measured:
                torch.cuda.synchronize(self.device)
                self._peak_mem_delta_bytes = max(
                    int(torch.cuda.max_memory_allocated(self.device) - pre_mem), 0
                )
                self._peak_mem_measured = True
            return out

        x = x.unfold(2, self.shapelets_size, 1).contiguous()

        # Record retained activation: unfold output, saved by matmul backward
        if self.to_cuda and not self._peak_mem_measured:
            self._retained_activation_bytes = x.numel() * x.element_size()

        x = x / x.norm(p=2, dim=3, keepdim=True).clamp(min=1e-8)

        shapelets = self.shapelets if k == self.num_shapelets else self.shapelets[:, :k, :]
        shapelets_norm = (shapelets / shapelets.norm(p=2, dim=2, keepdim=True).clamp(min=1e-8))
        x = torch.matmul(x, shapelets_norm.transpose(1, 2))

        gap_score_vector,gap_score = compute_gap_scores(x)

        n_dims = x.shape[1]
        x = torch.sum(x, dim=1, keepdim=True).transpose(2, 3) / n_dims

        x = self.relu(x)
        x, _ = torch.max(x, 3)

        if k < self.num_shapelets:
            pad = x.new_zeros(x.shape[0], 1, self.num_shapelets - k)
            x = torch.cat([x, pad], dim=2)

        # ---- finalise forward memory measurement ----
        if self.to_cuda and not self._peak_mem_measured:
            torch.cuda.synchronize(self.device)
            self._peak_mem_delta_bytes = max(
                int(torch.cuda.max_memory_allocated(self.device) - pre_mem), 0
            )
            self._peak_mem_measured = True

        return x

    def _forward_skipmask(self, x_win, slots, k):
        """Cosine similarity over only retained scalar coordinates per slot."""
        batch, channels, windows, length = x_win.shape
        dev = x_win.device
        out = x_win.new_zeros(batch, 1, self.num_shapelets)
        full_slots = [idx for idx, (kind, _coords) in enumerate(slots) if kind == "full"]
        if full_slots:
            full_idx = torch.tensor(full_slots, device=dev, dtype=torch.long)
            x_norm = x_win / x_win.norm(p=2, dim=3, keepdim=True).clamp(min=1e-8)
            sf = self.shapelets.index_select(1, full_idx)
            s_norm = sf / sf.norm(p=2, dim=2, keepdim=True).clamp(min=1e-8)
            vals = torch.matmul(x_norm, s_norm.transpose(1, 2))
            vals = torch.sum(vals, dim=1, keepdim=True).transpose(2, 3) / float(channels)
            vals = self.relu(vals)
            vals, _ = torch.max(vals, 3)
            out[:, :, full_idx] = vals

        for slot_idx, (kind, flat_idx) in enumerate(slots):
            if kind != "partial":
                continue
            kept = int(flat_idx.numel())
            channel = torch.div(flat_idx, int(length), rounding_mode="floor")
            channel_dev = channel.to(device=dev, dtype=torch.long)
            channel_expand = channel_dev.view(1, 1, kept)
            s_flat = self.shapelets[:, slot_idx, :].contiguous().reshape(-1)
            s_sel = s_flat.index_select(
                0, flat_idx.to(device=s_flat.device, dtype=torch.long)
            )
            s_sq = x_win.new_zeros(channels)
            s_sq.scatter_add_(0, channel_dev, s_sel.pow(2))
            s_den = torch.sqrt(s_sq.clamp_min(0.0)).clamp_min(1e-8).index_select(0, channel_dev)
            s_unit = s_sel / s_den
            chunk = int(_scalar_mask_slot_chunks(windows, kept))
            best = None
            for start in range(0, int(windows), chunk):
                count = min(chunk, int(windows) - start)
                xs = _gather_windows_flat(x_win, flat_idx, start, count)
                xs = xs.reshape(batch, kept, count).transpose(1, 2)
                x_sq = x_win.new_zeros(batch, count, channels)
                x_sq.scatter_add_(
                    2,
                    channel_expand.expand(batch, count, kept),
                    xs.pow(2),
                )
                x_den = torch.sqrt(x_sq.clamp_min(0.0)).clamp_min(1e-8)
                x_den = torch.gather(
                    x_den,
                    2,
                    channel_expand.expand(batch, count, kept),
                )
                products = (xs / x_den) * s_unit.view(1, 1, kept)
                per_channel = x_win.new_zeros(batch, count, channels)
                per_channel.scatter_add_(
                    2,
                    channel_expand.expand(batch, count, kept),
                    products,
                )
                dots = self.relu(per_channel.sum(dim=2) / float(channels))
                chunk_max = dots.max(dim=1).values
                best = chunk_max if best is None else torch.maximum(best, chunk_max)
            if best is not None:
                out[:, 0, slot_idx] = best
        return out




class MaxCrossCorrelationBlock(_ScalarMaskBlockMixin, nn.Module):

    def __init__(self, shapelets_size, num_shapelets, in_channels=1, to_cuda=True, device=None):
        super(MaxCrossCorrelationBlock, self).__init__()
        self.device = _resolve_device(to_cuda, device)
        self.shapelets = nn.Conv1d(in_channels, num_shapelets, kernel_size=shapelets_size)
        self.num_shapelets = num_shapelets
        self.shapelets_size = shapelets_size
        self.to_cuda = self.device.type == "cuda"
        # Per-block forward memory tracking
        self._peak_mem_delta_bytes: int = 0
        self._peak_mem_measured: bool = False
        # Per-block backward memory tracking
        self._bw_peak_mem_delta_bytes: int = 0
        self._bw_peak_mem_measured: bool = False
        self._bw_pre_mem: int = 0
        # Retained activation size
        self._retained_activation_bytes: int = 0

        if self.to_cuda:
            self.to(self.device)
        self._init_scalar_mask_state()
        self._scalar_mask_slot_axis = 0

    def _scalar_mask_shape(self):
        return tuple(self.shapelets.weight.shape)

    @property
    def peak_mem_measured(self) -> bool:
        return self._peak_mem_measured

    @property
    def peak_mem_mb(self) -> float:
        return float(self._peak_mem_delta_bytes) / (1024.0 * 1024.0)

    @property
    def bw_peak_mem_measured(self) -> bool:
        return self._bw_peak_mem_measured

    @property
    def bw_peak_mem_mb(self) -> float:
        return float(self._bw_peak_mem_delta_bytes) / (1024.0 * 1024.0)

    @property
    def retained_activation_mb(self) -> float:
        return float(self._retained_activation_bytes) / (1024.0 * 1024.0)

    @property
    def param_mem_bytes(self) -> int:
        total = 0
        for p in self.parameters(recurse=True):
            total += p.numel() * p.element_size()
        return total

    def forward(self, x, masking=False, n_active=None):
        # ---- per-block forward memory profiling ----
        if self.to_cuda and not self._peak_mem_measured:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            pre_mem = torch.cuda.memory_allocated(self.device)

        k = self.num_shapelets if n_active is None else int(n_active)
        k = max(0, min(k, self.num_shapelets))
        if k == 0:
            return x.new_zeros(x.shape[0], 1, self.num_shapelets)

        skip_slots = self._skipmask_slots(k)
        if skip_slots is not None:
            x_win = x.unfold(2, self.shapelets_size, 1).contiguous()
            out = self._forward_skipmask(x, x_win, skip_slots, k, masking=masking)
            if self.to_cuda and not self._peak_mem_measured:
                torch.cuda.synchronize(self.device)
                self._peak_mem_delta_bytes = max(
                    int(torch.cuda.max_memory_allocated(self.device) - pre_mem), 0
                )
                self._peak_mem_measured = True
            return out

        if k == self.num_shapelets:
            x = self.shapelets(x)
        else:
            # 只卷积前 k 个输出通道；与 nn.Conv1d 前 k 个 filter 等价
            w = self.shapelets.weight[:k]
            b = None if self.shapelets.bias is None else self.shapelets.bias[:k]
            x = F.conv1d(
                x, w, b,
                stride=self.shapelets.stride,
                padding=self.shapelets.padding,
                dilation=self.shapelets.dilation,
                groups=self.shapelets.groups,
            )

        # Record retained activation: Conv1d output, saved by max backward
        if self.to_cuda and not self._peak_mem_measured:
            self._retained_activation_bytes = x.numel() * x.element_size()

        if masking:
            mask = generate_binomial_mask(x.shape, device=x.device)
            x *= mask
        x, _ = torch.max(x, 2, keepdim=True)
        x = x.transpose(2, 1)  # [B,1,k]

        if k < self.num_shapelets:
            pad = x.new_zeros(x.shape[0], 1, self.num_shapelets - k)
            x = torch.cat([x, pad], dim=2)

        # ---- finalise forward memory measurement ----
        if self.to_cuda and not self._peak_mem_measured:
            torch.cuda.synchronize(self.device)
            self._peak_mem_delta_bytes = max(
                int(torch.cuda.max_memory_allocated(self.device) - pre_mem), 0
            )
            self._peak_mem_measured = True

        return x

    def _forward_skipmask(self, x, x_win, slots, k, masking=False):
        """Cross-correlation over only retained kernel coordinates per filter."""
        batch, channels, windows, length = x_win.shape
        dev = x_win.device
        out = x_win.new_zeros(batch, 1, self.num_shapelets)
        bin_mask = (
            generate_binomial_mask((batch, 1, int(k), int(windows)), device=dev)
            if masking
            else None
        )
        full_slots = [idx for idx, (kind, _coords) in enumerate(slots) if kind == "full"]
        if full_slots:
            full_idx = torch.tensor(full_slots, device=dev, dtype=torch.long)
            weight = self.shapelets.weight.index_select(0, full_idx)
            bias = (
                None
                if self.shapelets.bias is None
                else self.shapelets.bias.index_select(0, full_idx)
            )
            vals = F.conv1d(
                x,
                weight,
                bias,
                stride=self.shapelets.stride,
                padding=self.shapelets.padding,
                dilation=self.shapelets.dilation,
                groups=self.shapelets.groups,
            )
            if bin_mask is not None:
                vals = vals * bin_mask[:, 0, full_idx.to(dev), :]
            vals, _ = torch.max(vals, 2, keepdim=True)
            out[:, :, full_idx] = vals.transpose(2, 1)

        weight_flat = self.shapelets.weight.reshape(self.num_shapelets, -1)
        for slot_idx, (kind, flat_idx) in enumerate(slots):
            if kind != "partial":
                continue
            kept = int(flat_idx.numel())
            w_sel = weight_flat[slot_idx].index_select(
                0, flat_idx.to(device=weight_flat.device, dtype=torch.long)
            )
            bias = (
                x_win.new_zeros(())
                if self.shapelets.bias is None
                else self.shapelets.bias[slot_idx]
            )
            chunk = int(_scalar_mask_slot_chunks(windows, kept))
            best = None
            for start in range(0, int(windows), chunk):
                count = min(chunk, int(windows) - start)
                xs = _gather_windows_flat(x_win, flat_idx, start, count)
                xs = xs.reshape(batch, kept, count)
                vals = (xs * w_sel.view(1, kept, 1)).sum(dim=1) + bias
                if bin_mask is not None:
                    vals = vals * bin_mask[:, 0, slot_idx, start : start + count]
                chunk_max = vals.max(dim=1).values
                best = chunk_max if best is None else torch.maximum(best, chunk_max)
            if best is not None:
                out[:, 0, slot_idx] = best
        return out





class ShapeletsDistBlocks(nn.Module):

    def __init__(self, shapelets_size_and_len, in_channels=1, dist_measure='euclidean', to_cuda=True, checkpoint=False,shapelet_weight=None, device=None):
        super(ShapeletsDistBlocks, self).__init__()
        self.checkpoint = checkpoint
        self.device = _resolve_device(to_cuda, device)
        self.to_cuda = self.device.type == "cuda"
        self.shapelets_size_and_len = OrderedDict(sorted(shapelets_size_and_len.items(), key=lambda x: x[0]))
        self.in_channels = in_channels
        self.dist_measure = dist_measure
        self.shapelet_weight = shapelet_weight
        if dist_measure == 'euclidean':
            self.blocks = nn.ModuleList(
                [MinEuclideanDistBlock(shapelets_size=shapelets_size, num_shapelets=num_shapelets,
                                       in_channels=in_channels, to_cuda=self.to_cuda, device=self.device)
                 for shapelets_size, num_shapelets in self.shapelets_size_and_len.items()])
        elif dist_measure == 'cross-correlation':
            self.blocks = nn.ModuleList(
                [MaxCrossCorrelationBlock(shapelets_size=shapelets_size, num_shapelets=num_shapelets,
                                          in_channels=in_channels, to_cuda=self.to_cuda, device=self.device)
                 for shapelets_size, num_shapelets in self.shapelets_size_and_len.items()])
        elif dist_measure == 'cosine':
            self.blocks = nn.ModuleList(
                [MaxCosineSimilarityBlock(shapelets_size=shapelets_size, num_shapelets=num_shapelets,
                                          in_channels=in_channels, to_cuda=self.to_cuda, device=self.device)
                 for shapelets_size, num_shapelets in self.shapelets_size_and_len.items()])
        elif dist_measure == 'mix':
            module_list = []
            for shapelets_size, num_shapelets in self.shapelets_size_and_len.items():
                module_list.append(MinEuclideanDistBlock(shapelets_size=shapelets_size, num_shapelets=num_shapelets//3,
                                                         in_channels=in_channels, to_cuda=self.to_cuda, device=self.device))
                module_list.append(MaxCosineSimilarityBlock(shapelets_size=shapelets_size, num_shapelets=num_shapelets//3,
                                                         in_channels=in_channels, to_cuda=self.to_cuda, device=self.device))
                module_list.append(MaxCrossCorrelationBlock(shapelets_size=shapelets_size,
                                                            num_shapelets=num_shapelets - 2 * num_shapelets//3,
                                                            in_channels=in_channels, to_cuda=self.to_cuda, device=self.device))
            self.blocks = nn.ModuleList(module_list)

        else:
            raise ValueError("dist_measure must be either of 'euclidean', 'cross-correlation', 'cosine'")

    def _wrap_block_call(self, block, x, masking, n_active=None):
        """Call block optionally wrapped with BW profiling autograd.Function nodes."""
        if getattr(self, '_bw_profiling_enabled', False):
            x_in = _BwRangeIn.apply(x, block)
            block_out = block(x_in, masking, n_active=n_active)
            return _BwRangeOut.apply(block_out, block)
        else:
            return block(x, masking, n_active=n_active)

    def forward(self, x, masking=False):
        parts = []
        for block in self.blocks:
            if self.checkpoint and self.dist_measure != 'cross-correlation':
                parts.append(checkpoint(block, x, masking, use_reentrant=False))
            else:
                parts.append(self._wrap_block_call(block, x, masking))
        return torch.cat(parts, dim=2) #[8,1,320]

    def forward_scale(self, x, scale_idx, masking=False):
        """仅前向一个尺度对应的 block。"""
        if self.dist_measure == 'mix':
            base = int(scale_idx) * 3
            block_indices = range(base, base + 3)
        else:
            block_indices = [int(scale_idx)]
        parts = []
        for idx in block_indices:
            block = self.blocks[idx]
            if self.checkpoint and self.dist_measure != 'cross-correlation':
                parts.append(checkpoint(block, x, masking, use_reentrant=False))
            else:
                parts.append(self._wrap_block_call(block, x, masking))
        return torch.cat(parts, dim=2)

    def forward_subset(self, x, scale_indices, masking=False, active_widths=None):
        """active_widths: 与 scale_indices 对齐的每尺度活跃槽数（单分支）；None=全槽。"""
        parts = []
        for i, si in enumerate(scale_indices):
            si = int(si)
            n_active = None if active_widths is None else active_widths[i]
            if self.dist_measure == 'mix':
                base = si * 3
                block_indices = range(base, base + 3)
            else:
                block_indices = [si]
            for idx in block_indices:
                block = self.blocks[idx]
                if self.checkpoint and self.dist_measure != 'cross-correlation':
                    parts.append(checkpoint(block, x, masking, n_active, use_reentrant=False))
                else:
                    parts.append(self._wrap_block_call(block, x, masking, n_active=n_active))
        return torch.cat(parts, dim=2)

    # ---- per-scale memory aggregation (MAST-style, peak forward delta + param mem) ----
    def get_per_scale_peak_mem_mb(self) -> dict:
        """Return per-scale peak forward memory in MiB.

        For single distance measures: scale_i = block[i].peak_mem_mb.
        For 'mix': scale_i = euclidean[i] + cosine[i] + cross[i] (sum of 3 sub-blocks).

        Returns:
            OrderedDict[int, float]: scale_length → peak_mem_mb.
            Empty dict if no blocks have been forwarded yet.
        """
        lengths = list(self.shapelets_size_and_len.keys())
        if not lengths:
            return {}
        result = {}
        if self.dist_measure == 'mix':
            for i, L in enumerate(lengths):
                eu_mb = self.blocks[i * 3].peak_mem_mb
                co_mb = self.blocks[i * 3 + 1].peak_mem_mb
                cc_mb = self.blocks[i * 3 + 2].peak_mem_mb
                result[L] = eu_mb + co_mb + cc_mb
        else:
            for i, L in enumerate(lengths):
                result[L] = self.blocks[i].peak_mem_mb
        return result

    def get_per_scale_param_mem_mb(self) -> dict:
        """Return per-scale parameter memory in MiB (same grouping as peak mem).

        Returns:
            OrderedDict[int, float]: scale_length → param_mem_mb.
        """
        lengths = list(self.shapelets_size_and_len.keys())
        if not lengths:
            return {}
        result = {}
        if self.dist_measure == 'mix':
            for i, L in enumerate(lengths):
                eu_bytes = self.blocks[i * 3].param_mem_bytes
                co_bytes = self.blocks[i * 3 + 1].param_mem_bytes
                cc_bytes = self.blocks[i * 3 + 2].param_mem_bytes
                result[L] = (eu_bytes + co_bytes + cc_bytes) / (1024.0 * 1024.0)
        else:
            for i, L in enumerate(lengths):
                result[L] = float(self.blocks[i].param_mem_bytes) / (1024.0 * 1024.0)
        return result

    def get_per_scale_memory_summary(self) -> dict:
        """Combined per-scale memory summary (peak + param, all in MiB).

        Returns:
            dict with keys:
              - 'peak_mem_mb', 'param_mem_mb', 'total_mem_mb': per-scale values
              - 'per_scale_measured': bool per scale — ALL blocks for this scale
                have been forwarded at least once (peak memory is valid)
              - 'per_branch': (mix only) per-sub-module breakdown with measured flags
        """
        peak = self.get_per_scale_peak_mem_mb()
        param = self.get_per_scale_param_mem_mb()
        total = {}
        for L in peak:
            total[L] = peak.get(L, 0.0) + param.get(L, 0.0)

        # Per-scale measurement status: True only if ALL blocks for this scale were measured
        lengths = list(self.shapelets_size_and_len.keys())
        per_scale_measured = {}
        if self.dist_measure == 'mix':
            for i, L in enumerate(lengths):
                per_scale_measured[L] = (
                    self.blocks[i * 3].peak_mem_measured
                    and self.blocks[i * 3 + 1].peak_mem_measured
                    and self.blocks[i * 3 + 2].peak_mem_measured
                )
        else:
            for i, L in enumerate(lengths):
                per_scale_measured[L] = self.blocks[i].peak_mem_measured

        result = {
            "peak_mem_mb": peak,
            "param_mem_mb": param,
            "total_mem_mb": total,
            "per_scale_measured": per_scale_measured,
        }

        if self.dist_measure == 'mix':
            eu_peak, co_peak, cc_peak = {}, {}, {}
            eu_param, co_param, cc_param = {}, {}, {}
            eu_measured, co_measured, cc_measured = {}, {}, {}
            for i, L in enumerate(lengths):
                eu_peak[L] = self.blocks[i * 3].peak_mem_mb
                co_peak[L] = self.blocks[i * 3 + 1].peak_mem_mb
                cc_peak[L] = self.blocks[i * 3 + 2].peak_mem_mb
                eu_param[L] = float(self.blocks[i * 3].param_mem_bytes) / (1024.0 * 1024.0)
                co_param[L] = float(self.blocks[i * 3 + 1].param_mem_bytes) / (1024.0 * 1024.0)
                cc_param[L] = float(self.blocks[i * 3 + 2].param_mem_bytes) / (1024.0 * 1024.0)
                eu_measured[L] = self.blocks[i * 3].peak_mem_measured
                co_measured[L] = self.blocks[i * 3 + 1].peak_mem_measured
                cc_measured[L] = self.blocks[i * 3 + 2].peak_mem_measured
            result["per_branch"] = {
                "euclidean":  {"peak": eu_peak,  "param": eu_param,  "measured": eu_measured},
                "cosine":     {"peak": co_peak,  "param": co_param,  "measured": co_measured},
                "cross_corr": {"peak": cc_peak,  "param": cc_param,  "measured": cc_measured},
            }

        return result


class LearningShapeletsModel(nn.Module):

    def __init__(self, shapelets_size_and_len, in_channels=1, num_classes=2, dist_measure='euclidean',
                 to_cuda=True, checkpoint=False,shapelet_weight=None, device=None):
        super(LearningShapeletsModel, self).__init__()

        self.device = _resolve_device(to_cuda, device)
        self.to_cuda = self.device.type == "cuda"
        self.checkpoint = checkpoint
        self.shapelets_size_and_len = shapelets_size_and_len
        self.num_shapelets = sum(shapelets_size_and_len.values())
        self.shapelets_blocks = ShapeletsDistBlocks(in_channels=in_channels,
                                                    shapelets_size_and_len=shapelets_size_and_len,
                                                    dist_measure=dist_measure, to_cuda=self.to_cuda,
                                                    checkpoint=checkpoint, device=self.device)

        self.linear = nn.Linear(self.num_shapelets, num_classes)

        # LayerNorm：按特征维归一化，batch_size=1 也可用（BatchNorm1d 训练时要求 N>1）
        self.projection = nn.Sequential(nn.LayerNorm(self.num_shapelets),
                                            #   nn.Linear(self.model.num_shapelets, 256),
                                            #   nn.ReLU(),
                                            #   nn.Linear(self.num_shapelets, 128)
                                            # nn.Linear(self.num_shapelets, 256),
                                            # nn.ReLU(),
                                            # nn.Linear(256, 128)
                                            # 这里有buggggggggg！！！！！！！
                                        )

        self.projection2 = nn.Sequential(nn.Linear(self.num_shapelets, 256),
                                              nn.ReLU(),
                                              nn.Linear(256, 128))

        self.prodictor = nn.Sequential(nn.LayerNorm(self.num_shapelets),
                                        nn.Linear(self.num_shapelets, self.num_shapelets),
                                        nn.ReLU(),
                                        nn.Linear(self.num_shapelets, self.num_shapelets))

        if self.to_cuda:
            self.to(self.device)

    def _scale_feature_bounds(self, scale_idx):
        dims = list(self.shapelets_size_and_len.values())
        if scale_idx < 0 or scale_idx >= len(dims):
            raise IndexError(f"scale_idx={scale_idx} 超出范围 [0, {len(dims) - 1}]")
        start = int(sum(dims[:scale_idx]))
        end = start + int(dims[scale_idx])
        return start, end

    def slice_scale_features(self, feat, scale_idx):
        start, end = self._scale_feature_bounds(scale_idx)
        return feat[:, start:end]

    def _scale_state_prefixes(self, scale_idx):
        if self.shapelets_blocks.dist_measure == 'mix':
            base = int(scale_idx) * 3
            return [f"shapelets_blocks.blocks.{idx}." for idx in range(base, base + 3)]
        return [f"shapelets_blocks.blocks.{int(scale_idx)}."]

    def scale_state_dict(self, scale_idx, clone=True, cpu=False):
        prefixes = self._scale_state_prefixes(scale_idx)
        state = self.state_dict()
        picked = {}
        for key, value in state.items():
            if any(key.startswith(prefix) for prefix in prefixes):
                tensor = value.detach()
                if clone:
                    tensor = tensor.clone()
                if cpu:
                    tensor = tensor.cpu()
                picked[key] = tensor
        return picked

    def encode_scale(self, x, scale_idx, masking=False, normalize=False):
        """仅编码一个尺度，输出该尺度的小模型特征。"""
        x = self.shapelets_blocks.forward_scale(x, scale_idx, masking)
        x = torch.squeeze(x, 1)
        if normalize:
            x = nn.functional.layer_norm(x, (x.shape[1],))
        return x

    def get_per_scale_memory_summary(self) -> dict:
        """Delegate to ShapeletsDistBlocks per-scale memory aggregation."""
        return self.shapelets_blocks.get_per_scale_memory_summary()

    def forward(self, x, optimize='acc', masking=False,isProdictor=False):


        # encoder
        x = self.shapelets_blocks(x, masking) #
        x = torch.squeeze(x, 1)  #[8,320]

        # 对embedding 进行切割并加权乘 再concat--------------------------------------------------------
        # weighted_tensors = []
        # split_tensors = torch.split(x, 40, dim=1)
        # for i, tensor in enumerate(split_tensors):
        #     # Convert the ith row of weights to a tensor with shape [1, -1] for broadcasting
        #     weight_tensor = torch.tensor(self.shapelet_weight[:, i]).view(-1, 1)

        #     # Multiply the tensor by the weight
        #     weighted_tensor = tensor * weight_tensor

        #     # Append the result to the list
        #     weighted_tensors.append(weighted_tensor)

        # # Step 3: Concatenate all weighted tensors back into one tensor of shape [8, 320]
        # x = torch.cat(weighted_tensors, dim=1)

        #---------------------------------------------------------------------------

        # test torch.cat
        #x = torch.cat((x[:, :x.shape[1] // 2], x[:, x.shape[1] // 2:]), dim=1)

        if isProdictor:
            x = self.projection(x)
            x = self.prodictor(x)
            return x

        # projector
        x = self.projection(x)

        if optimize == 'acc':
            x = self.linear(x)


        return x # [batchsize, 320]





class LearningShapeletsModelMixDistances(nn.Module):

    def __init__(self, shapelets_size_and_len, in_channels=1, num_classes=2, dist_measure='mix',
                 to_cuda=True, checkpoint=False, device=None, mix_branch_counts=None):
        super(LearningShapeletsModelMixDistances, self).__init__()

        self.checkpoint = checkpoint
        self.device = _resolve_device(to_cuda, device)
        self.to_cuda = self.device.type == "cuda"
        self.shapelets_size_and_len = OrderedDict(
            sorted((int(k), int(v)) for k, v in shapelets_size_and_len.items())
        )
        self.num_shapelets = sum(self.shapelets_size_and_len.values())

        if mix_branch_counts is None:
            normalized_counts = default_mix_branch_counts(self.shapelets_size_and_len)
        else:
            normalized_counts = OrderedDict(
                (int(k), tuple(int(v) for v in vals))
                for k, vals in mix_branch_counts.items()
            )
            if sorted(normalized_counts) != sorted(self.shapelets_size_and_len):
                raise ValueError(
                    f"mix_branch_counts scales {sorted(normalized_counts)} != "
                    f"shapelets_size_and_len scales {sorted(self.shapelets_size_and_len)}"
                )
            for length, total in self.shapelets_size_and_len.items():
                counts = normalized_counts[length]
                if len(counts) != 3 or min(counts) < 0 or sum(counts) != int(total):
                    raise ValueError(
                        f"scale {length}: mix_branch_counts={counts} must be 3 non-negative "
                        f"counts summing to {total}"
                    )
        self.mix_branch_counts = OrderedDict(
            (length, normalized_counts[length]) for length in self.shapelets_size_and_len
        )
        self._mix_branch_widths = [self.mix_branch_counts[length] for length in self.shapelets_size_and_len]
        eu_widths = OrderedDict(
            (length, int(counts[0])) for length, counts in self.mix_branch_counts.items()
        )
        co_widths = OrderedDict(
            (length, int(counts[1])) for length, counts in self.mix_branch_counts.items()
        )
        cc_widths = OrderedDict(
            (length, int(counts[2])) for length, counts in self.mix_branch_counts.items()
        )

        self.shapelets_euclidean = ShapeletsDistBlocks(in_channels=in_channels,
                                                    shapelets_size_and_len=eu_widths,
                                                    dist_measure='euclidean', to_cuda=self.to_cuda,
                                                    checkpoint=checkpoint, device=self.device)


        self.shapelets_cosine = ShapeletsDistBlocks(in_channels=in_channels,
                                                    shapelets_size_and_len=co_widths,
                                                    dist_measure='cosine', to_cuda=self.to_cuda,
                                                    checkpoint=checkpoint, device=self.device)

        self.shapelets_cross_correlation = ShapeletsDistBlocks(in_channels=in_channels,
                                                    shapelets_size_and_len=cc_widths,
                                                    dist_measure='cross-correlation', to_cuda=self.to_cuda,
                                                    checkpoint=checkpoint, device=self.device)


        self.linear = nn.Linear(self.num_shapelets, num_classes)

        self.projection = nn.Sequential(nn.LayerNorm(self.num_shapelets),
                                              #nn.Linear(self.model.num_shapelets, 256),
                                              #nn.ReLU(),
                                              #nn.Linear(self.num_shapelets, 128)
                                        )

        _neu = sum(int(counts[0]) for counts in self.mix_branch_counts.values())
        _nco = sum(int(counts[1]) for counts in self.mix_branch_counts.values())
        _n3 = sum(int(counts[2]) for counts in self.mix_branch_counts.values())
        self.ln1 = nn.LayerNorm(_neu)
        self.ln2 = nn.LayerNorm(_nco)
        self.ln3 = nn.LayerNorm(_n3)

        self.projection2 = nn.Sequential(nn.Linear(self.num_shapelets, 256),
                                              nn.ReLU(),
                                              nn.Linear(256, 128))

        if self.to_cuda:
            self.to(self.device)

    def _scale_feature_bounds(self, scale_idx):
        dims = list(self.shapelets_size_and_len.values())
        if scale_idx < 0 or scale_idx >= len(dims):
            raise IndexError(f"scale_idx={scale_idx} 超出范围 [0, {len(dims) - 1}]")
        start = int(sum(dims[:scale_idx]))
        end = start + int(dims[scale_idx])
        return start, end

    def slice_scale_features(self, feat, scale_idx):
        start, end = self._scale_feature_bounds(scale_idx)
        return feat[:, start:end]

    def _scale_state_prefixes(self, scale_idx):
        scale_idx = int(scale_idx)
        return [
            f"shapelets_euclidean.blocks.{scale_idx}.",
            f"shapelets_cosine.blocks.{scale_idx}.",
            f"shapelets_cross_correlation.blocks.{scale_idx}.",
        ]

    def scale_state_dict(self, scale_idx, clone=True, cpu=False):
        prefixes = self._scale_state_prefixes(scale_idx)
        state = self.state_dict()
        picked = {}
        for key, value in state.items():
            if any(key.startswith(prefix) for prefix in prefixes):
                tensor = value.detach()
                if clone:
                    tensor = tensor.clone()
                if cpu:
                    tensor = tensor.cpu()
                picked[key] = tensor
        return picked

    def encode_scale(self, x, scale_idx, masking=False, normalize=False):
        """仅编码一个尺度，保留 mix-distance 的三个分支，但只跑该尺度。"""
        eu = torch.squeeze(self.shapelets_euclidean.forward_scale(x, scale_idx, masking), 1)
        co = torch.squeeze(self.shapelets_cosine.forward_scale(x, scale_idx, masking), 1)
        cc = torch.squeeze(self.shapelets_cross_correlation.forward_scale(x, scale_idx, masking), 1)
        out = torch.cat((eu, co, cc), dim=1)
        if normalize:
            out = nn.functional.layer_norm(out, (out.shape[1],))
        return out

    def get_per_scale_memory_summary(self) -> dict:
        """Combine per-scale memory from all three mix-distance branches.

        Each scale = euclidean[scale_idx] + cosine[scale_idx] + cross[scale_idx].

        Returns:
            dict with keys:
              - peak_mem_mb / param_mem_mb / total_mem_mb: per-scale aggregated
              - per_scale_measured: bool per scale — ALL 3 sub-blocks forwarded
              - per_branch: dict with per-branch peak/param/measured by scale
        """
        lengths = list(self.shapelets_size_and_len.keys())
        if not lengths:
            return {"peak_mem_mb": {}, "param_mem_mb": {}, "total_mem_mb": {}}

        eu_blocks = self.shapelets_euclidean.blocks
        co_blocks = self.shapelets_cosine.blocks
        cc_blocks = self.shapelets_cross_correlation.blocks

        eu_peak = self.shapelets_euclidean.get_per_scale_peak_mem_mb()
        co_peak = self.shapelets_cosine.get_per_scale_peak_mem_mb()
        cc_peak = self.shapelets_cross_correlation.get_per_scale_peak_mem_mb()
        eu_param = self.shapelets_euclidean.get_per_scale_param_mem_mb()
        co_param = self.shapelets_cosine.get_per_scale_param_mem_mb()
        cc_param = self.shapelets_cross_correlation.get_per_scale_param_mem_mb()

        peak = {}
        param = {}
        total = {}
        per_scale_measured = {}
        eu_measured, co_measured, cc_measured = {}, {}, {}
        for i, L in enumerate(lengths):
            peak[L] = eu_peak.get(L, 0.0) + co_peak.get(L, 0.0) + cc_peak.get(L, 0.0)
            param[L] = eu_param.get(L, 0.0) + co_param.get(L, 0.0) + cc_param.get(L, 0.0)
            total[L] = peak[L] + param[L]
            eu_measured[L] = eu_blocks[i].peak_mem_measured
            co_measured[L] = co_blocks[i].peak_mem_measured
            cc_measured[L] = cc_blocks[i].peak_mem_measured
            per_scale_measured[L] = (
                eu_measured[L] and co_measured[L] and cc_measured[L]
            )

        per_branch = {
            "euclidean":  {"peak": eu_peak,  "param": eu_param,  "measured": eu_measured},
            "cosine":     {"peak": co_peak,  "param": co_param,  "measured": co_measured},
            "cross_corr": {"peak": cc_peak,  "param": cc_param,  "measured": cc_measured},
        }

        return {
            "peak_mem_mb": peak,
            "param_mem_mb": param,
            "total_mem_mb": total,
            "per_scale_measured": per_scale_measured,
            "per_branch": per_branch,
        }

    def _split_mix_branch_flat(self, flat, selected_scales_int, branch, shapelets_size_and_len=None):
        """将某分支上「所选尺度按顺序拼接」的向量切回各尺度行片段。"""
        parts = []
        offset = 0
        for si in selected_scales_int:
            counts = self._mix_branch_widths[int(si)]
            if branch in ("eu", "co"):
                w = int(counts[0 if branch == "eu" else 1])
            elif branch == "cc":
                w = int(counts[2])
            else:
                raise ValueError(branch)
            parts.append(flat[:, offset : offset + w])
            offset += w
        if offset != flat.shape[1]:
            raise RuntimeError(
                f"分支 {branch} 拼接宽度不匹配：期望 {offset}，实际 {flat.shape[1]}"
            )
        return parts

    def _branch_active_masks(self, scales_int, slot_masks, device):
        """按 (eu, co, cc) 分支拼接顺序生成活跃槽掩码。

        slot_masks: 全局尺度索引 -> (eu_w, co_w, cc_w) 活跃宽度三元组
        （来自容量计划的 m，经 mix_slot_widths 拆分）。返回三分支各一维 bool 掩码，
        顺序与 forward_subset 输出的拼接顺序一致。
        """
        parts = {"eu": [], "co": [], "cc": []}
        for si in scales_int:
            caps = self._mix_branch_widths[int(si)]
            tri = slot_masks.get(int(si), (0, 0, 0))
            widths = tuple(max(0, min(int(v), cap)) for v, cap in zip(tri, caps))
            for key, cap, w in zip(("eu", "co", "cc"), caps, widths):
                parts[key].append(torch.arange(cap, device=device) < w)
        return torch.cat(parts["eu"]), torch.cat(parts["co"]), torch.cat(parts["cc"])

    def encode_mix_forward_selected_scales(self, x, selected_scales, masking=False, slot_masks=None):
        """FedCSL ``forward(optimize=None)`` 同源顺序：分支 concat → LN → 按尺度切分 → 三分支沿特征维拼接 → 展平。

        与全模 ``forward`` 的区别仅为：各分支用 ``forward_subset`` 只计算 ``selected_scales``，
        LN 作用在「当前尺度集合在该分支上的拼接维」上（与 ``ln1``/``ln2``/``ln3`` 对全长向量归一化同源，
        但此处用 ``functional.layer_norm``，维度为子集宽度）。

        Returns:
            stitched: ``[B, sum_j dims[scale_j]]``，尺度顺序与 ``selected_scales`` 一致。
            per_scale_cat: 全局尺度索引 → 该尺度 mix 向量（与 ``slice_scale_features(stitched_global, si)``
            在全局次序下的切片语义一致，但此处 stitched 仅含所选尺度按序拼接）。
        """
        if not selected_scales:
            raise ValueError("selected_scales must be non-empty")
        scales_int = [int(s) for s in selected_scales]
        sd = self.shapelets_size_and_len

        eu_widths = co_widths = cc_widths = None
        use_active = (
            slot_masks is not None
            and os.environ.get("FEDCSL_CAPACITY_SLOT_COMPUTE", "active").strip().lower() in {"active", "1", "true", "yes", "on"}
        )
        if use_active:
            eu_widths, co_widths, cc_widths = [], [], []
            for si in scales_int:
                caps = self._mix_branch_widths[int(si)]
                tri = slot_masks.get(int(si), (0, 0, 0))
                widths = tuple(max(0, min(int(v), cap)) for v, cap in zip(tri, caps))
                eu_widths.append(widths[0])
                co_widths.append(widths[1])
                cc_widths.append(widths[2])

        eu_raw = torch.squeeze(
            self.shapelets_euclidean.forward_subset(x, scales_int, masking, active_widths=eu_widths), 1
        )
        co_raw = torch.squeeze(
            self.shapelets_cosine.forward_subset(x, scales_int, masking, active_widths=co_widths), 1
        )
        cc_raw = torch.squeeze(
            self.shapelets_cross_correlation.forward_subset(x, scales_int, masking, active_widths=cc_widths), 1
        )

        if slot_masks is None:
            eu_ln = torch.nn.functional.layer_norm(eu_raw, (eu_raw.shape[1],))
            co_ln = torch.nn.functional.layer_norm(co_raw, (co_raw.shape[1],))
            cc_ln = torch.nn.functional.layer_norm(cc_raw, (cc_raw.shape[1],))
        else:
            # 活跃槽前缀计算 + 零填充后，与全算再掩码在活跃维上数值对齐；仍走 masked LN
            eu_m, co_m, cc_m = self._branch_active_masks(scales_int, slot_masks, eu_raw.device)
            eu_ln = _masked_layer_norm(eu_raw, eu_m)
            co_ln = _masked_layer_norm(co_raw, co_m)
            cc_ln = _masked_layer_norm(cc_raw, cc_m)

        eu_rows = self._split_mix_branch_flat(eu_ln, scales_int, "eu", sd)
        co_rows = self._split_mix_branch_flat(co_ln, scales_int, "co", sd)
        cc_rows = self._split_mix_branch_flat(cc_ln, scales_int, "cc", sd)

        mix_per_position = [
            torch.cat([eu_rows[i], co_rows[i], cc_rows[i]], dim=1) for i in range(len(scales_int))
        ]
        stitched = torch.cat(mix_per_position, dim=1)
        per_scale_cat = {scales_int[i]: mix_per_position[i] for i in range(len(scales_int))}
        return stitched, per_scale_cat

    def forward(self, x, optimize='acc', masking=False):



        n_samples = x.shape[0]
        dims = [int(value) for value in self.shapelets_size_and_len.values()]
        eu_widths = [int(counts[0]) for counts in self._mix_branch_widths]
        co_widths = [int(counts[1]) for counts in self._mix_branch_widths]
        cc_widths = [int(counts[2]) for counts in self._mix_branch_widths]

        x_out = self.shapelets_euclidean(x, masking)
        x_out = torch.squeeze(x_out, 1)
        #x_out = torch.nn.functional.normalize(x_out, dim=1)
        x_out = self.ln1(x_out)
        eu_rows = torch.split(x_out, eu_widths, dim=1)

        x_out = self.shapelets_cosine(x, masking)
        x_out = torch.squeeze(x_out, 1)
        #x_out = torch.nn.functional.normalize(x_out, dim=1)
        x_out = self.ln2(x_out)
        co_rows = torch.split(x_out, co_widths, dim=1)

        x_out = self.shapelets_cross_correlation(x, masking)
        x_out = torch.squeeze(x_out, 1)
        #x_out = torch.nn.functional.normalize(x_out, dim=1)
        x_out = self.ln3(x_out)
        cc_rows = torch.split(x_out, cc_widths, dim=1)

        out = torch.cat(
            [
                torch.cat((eu_rows[i], co_rows[i], cc_rows[i]), dim=1)
                for i in range(len(dims))
            ],
            dim=1,
        )



        #print(out.shape)
        #out = self.projection(out)

        if optimize == 'acc':
            out = self.linear(out)


        return out

