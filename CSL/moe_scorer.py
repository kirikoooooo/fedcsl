"""Client-local MoE linear scorer for distance-module knapsack values.

The scorer is evaluated on raw (non-z-normalized) series while the CSL
shapelet encoder still receives z-normalized series.  ``meanstd`` pools each
channel into mean/std, ``flatten`` uses the flattened ``C*T`` series, and
``cnn`` uses a small 1D CNN; all modes finish with a linear layer producing
``n_modules`` raw logits (mix = 24).  Those raw logits are used directly as
standard 0-1 knapsack values: the server solves the exact knapsack with solo
module memory cost as item weight and ``budget - pre_forward`` as capacity.
Logits are never shifted to positive values and no value-density greedy rule
is used.  Non-positive raw logits do not enter the maximizing subset.

Federated protocol
------------------
* Each client keeps its own scorer across rounds.
* After local training, client scorers are sample-count-weighted averaged
  on the server.
* The aggregated scorer is **not** redispatched.  Clients continue from
  their locally updated networks.
* Global evaluation enables all shapelet modules and weights their features
  by the aggregated scorer's clean softmax scores, for both joint and
  separate MoE.  Scorer inputs are raw (not z-normalized) series.

Learning modes
--------------
The current mainline is joint training (``--scorer-joint``): scorer weights
multiply the module features in the local CSL forward pass and both networks
are updated by the same CSL loss.  The legacy separate mode is retained for
historical comparison and fits the scorer after local CSL against observed
module-gradient utilities:

* active slots are supervised by the observed loss-gradient utility;
* inactive slots keep the last known utility (init = 1);
* a small entropy bonus prevents the logits from collapsing onto one slot.

Official noisy gating (optional)
--------------------------------
Shazeer et al. 2017 / tensor2tensor ``noisy_top_k_gating`` add a second
trainable matrix ``W_noise`` so the gate does not collapse onto a few
experts too early:

``H_i = (x · W_g)_i + N(0, 1) · (Softplus((x · W_noise)_i) + noise_epsilon)``

Default ``noise_epsilon = 1e-2``.  Noise is applied only at train-time
scoring / scorer fitting, matching the official ``train`` flag.  ``W_noise``
is zero-initialized and has no bias, as in the official matmul.

``noise_epsilon`` is only a floor under Softplus, so it barely changes
intensity.  Use ``noise_scale`` to multiply the official noise term:
``H = clean + noise_scale · N(0,1) · (Softplus(x W_noise) + noise_epsilon)``.
Official intensity is ``noise_scale = 1``.

Standard load balancing (optional)
----------------------------------
Joint training can add the Switch Transformer auxiliary load-balancing loss
``L_bal = M * sum_i f_i * P_i``.  Here ``P_i`` is the batch-mean softmax
routing probability of module ``i`` and ``f_i`` is the fraction of samples
whose argmax routing choice is module ``i`` (the hard assignment is used only
for the load estimate; the forward pass still uses soft routing).  The loss
is 1 for balanced routing and increases up to ``M`` when routing collapses.
"""

from __future__ import annotations

from bisect import bisect_right
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim

from distance_module import ModuleIndex, ModuleMemoryProfile

ALGORITHM_NAME = "moe_knapsack"
ALGORITHM_NAME_JOINT = "moe_joint"
ALGORITHM_NAME_TOPK = "moe_topk"
DEFAULT_UTILITY = 1.0
OFFICIAL_NOISE_EPSILON = 1e-2
OFFICIAL_NOISE_SCALE = 1.0


class MoELinearModuleScorer(nn.Module):
    """Linear MoE gate: series features -> one logit per distance module.

    ``feature_mode='meanstd'`` uses pooled channel mean/std (2*C);
    ``feature_mode='flatten'`` uses a flattened (C*T) vector + Linear;
    ``feature_mode='cnn'`` uses a small 1D CNN + adaptive average pooling
    (feature dim 16) + Linear.
    """

    def __init__(
        self,
        in_channels: int,
        n_modules: int,
        *,
        noisy_gating: bool = False,
        noise_epsilon: float = OFFICIAL_NOISE_EPSILON,
        noise_scale: float = OFFICIAL_NOISE_SCALE,
        feature_mode: str = "meanstd",
        series_length: Optional[int] = None,
    ):
        super().__init__()
        if int(in_channels) < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}")
        if int(n_modules) < 1:
            raise ValueError(f"n_modules must be >= 1, got {n_modules}")
        if float(noise_epsilon) <= 0:
            raise ValueError(f"noise_epsilon must be > 0, got {noise_epsilon}")
        if float(noise_scale) <= 0:
            raise ValueError(f"noise_scale must be > 0, got {noise_scale}")
        self.in_channels = int(in_channels)
        self.n_modules = int(n_modules)
        feature_mode = str(feature_mode).lower()
        if feature_mode not in ("meanstd", "flatten", "cnn"):
            raise ValueError(
                "feature_mode must be 'meanstd', 'flatten' or 'cnn', "
                f"got {feature_mode!r}"
            )
        self.cnn = None
        if feature_mode == "flatten":
            if series_length is None or int(series_length) < 1:
                raise ValueError("flatten feature_mode requires positive series_length")
            self.series_length = int(series_length)
            self.feature_dim = self.in_channels * self.series_length
        elif feature_mode == "cnn":
            self.series_length = None
            self.cnn_hidden = 16
            self.feature_dim = int(self.cnn_hidden)
            self.cnn = nn.Sequential(
                nn.Conv1d(self.in_channels, self.cnn_hidden, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(self.cnn_hidden, self.cnn_hidden, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
            )
        else:
            self.series_length = None
            self.feature_dim = 2 * int(in_channels)
        self.feature_mode = feature_mode
        self.noisy_gating = bool(noisy_gating)
        self.noise_epsilon = float(noise_epsilon)
        self.noise_scale = float(noise_scale)
        self.linear = nn.Linear(self.feature_dim, self.n_modules)
        self.noise_linear = None
        if self.noisy_gating:
            # Official w_noise: [input_size, num_experts], no bias, zeros init.
            self.noise_linear = nn.Linear(
                self.feature_dim, self.n_modules, bias=False
            )
            nn.init.zeros_(self.noise_linear.weight)

    def pool_features(self, x: torch.Tensor) -> torch.Tensor:
        """Summarize ``x`` of shape ``(B, C, T)`` without touching shapelets."""
        if x.dim() != 3:
            raise ValueError(f"expected series tensor (B, C, T), got {tuple(x.shape)}")
        if int(x.shape[1]) != self.in_channels:
            raise ValueError(
                f"scorer in_channels={self.in_channels} != input channels={int(x.shape[1])}"
            )
        mean = x.mean(dim=-1)
        std = x.std(dim=-1, unbiased=False)
        return torch.cat([mean, std], dim=-1)

    def prepare_features(self, x: torch.Tensor) -> torch.Tensor:
        """Map raw series batch to scorer input features.

        ``meanstd``: pooled channel mean/std (2*C).
        ``flatten``: flattened (C*T) time series vector for a Linear gate.
        """
        if self.feature_mode in ("flatten", "cnn"):
            if x.dim() != 3:
                raise ValueError(f"expected series tensor (B, C, T), got {tuple(x.shape)}")
            if int(x.shape[1]) != self.in_channels:
                raise ValueError(
                    f"scorer in_channels={self.in_channels} != input channels={int(x.shape[1])}"
                )
            if self.feature_mode == "flatten":
                if int(x.shape[2]) != int(self.series_length or 0):
                    raise ValueError(
                        f"flatten scorer expected series_length={self.series_length}, "
                        f"got {int(x.shape[2])}"
                    )
                return x.reshape(int(x.shape[0]), -1).contiguous()
            return self.cnn(x)
        return self.pool_features(x)

    def noise_stddev(self, features: torch.Tensor) -> torch.Tensor:
        """Official learned noise scale: Softplus(x W_noise) + noise_epsilon."""
        if self.noise_linear is None:
            raise RuntimeError("noise_stddev requested but noisy_gating is disabled")
        raw_noise_stddev = self.noise_linear(features)
        return F.softplus(raw_noise_stddev) + self.noise_epsilon

    def forward_from_features(
        self,
        features: torch.Tensor,
        *,
        apply_noise: Optional[bool] = None,
    ) -> torch.Tensor:
        """Return logits from precomputed pooled mean/std features."""
        clean_logits = self.linear(features)
        if apply_noise is None:
            apply_noise = bool(self.noisy_gating and self.training)
        if not apply_noise:
            return clean_logits
        if not self.noisy_gating or self.noise_linear is None:
            raise RuntimeError("apply_noise=True requires noisy_gating")
        noise_stddev = self.noise_stddev(features)
        return (
            clean_logits
            + self.noise_scale * torch.randn_like(clean_logits) * noise_stddev
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        apply_noise: Optional[bool] = None,
    ) -> torch.Tensor:
        """Return logits of shape ``(B, n_modules)``.

        ``apply_noise=None`` follows the official rule: add learned Gaussian
        noise only when ``noisy_gating`` is on and the module is in train mode.
        """
        features = self.prepare_features(x)
        return self.forward_from_features(features, apply_noise=apply_noise)


def logits_to_score_dict(logits: torch.Tensor) -> Dict[ModuleIndex, float]:
    """Convert a 1-D logit vector into ``{slot: logit}``."""
    values = logits.detach().reshape(-1).cpu().tolist()
    return {int(idx): float(value) for idx, value in enumerate(values)}


def solve_zero_one_knapsack(
    values: Mapping[ModuleIndex, float],
    weights: Mapping[ModuleIndex, int],
    capacity: int,
) -> Set[ModuleIndex]:
    """Solve the exact 0-1 knapsack using raw logits and integer byte weights.

    Non-positive-value slots are never useful for maximizing the raw-logit
    sum and are omitted.  With 24 distance modules, meet-in-the-middle solves
    the exact optimum over all feasible subsets in O(2^(M/2)) time.
    """
    capacity = int(capacity)
    if capacity <= 0:
        return set()

    items = [
        int(idx)
        for idx in sorted(values)
        if float(values[idx]) > 0.0 and int(weights[idx]) <= capacity
    ]
    if not items:
        return set()
    if sum(int(weights[idx]) for idx in items) <= capacity:
        return set(items)

    def enumerate_half(indices):
        entries = [(0, 0.0, 0)]
        for bit, idx in enumerate(indices):
            weight = int(weights[idx])
            value = float(values[idx])
            additions = []
            for total_weight, total_value, mask in entries:
                candidate_weight = total_weight + weight
                if candidate_weight <= capacity:
                    additions.append(
                        (
                            candidate_weight,
                            total_value + value,
                            mask | (1 << bit),
                        )
                    )
            entries.extend(additions)
        return entries

    split = len(items) // 2
    left_items = items[:split]
    right_items = items[split:]
    left_entries = enumerate_half(left_items)
    right_entries = sorted(
        enumerate_half(right_items), key=lambda entry: (entry[0], -entry[1], entry[2])
    )

    right_weights = []
    right_best_values = []
    right_best_masks = []
    best_value = float("-inf")
    best_mask = 0
    for weight, value, mask in right_entries:
        if value > best_value:
            best_value = value
            best_mask = mask
        right_weights.append(weight)
        right_best_values.append(best_value)
        right_best_masks.append(best_mask)

    best_total_value = 0.0
    best_total_weight = 0
    best_selected = ()
    for left_weight, left_value, left_mask in left_entries:
        remaining = capacity - left_weight
        pos = bisect_right(right_weights, remaining) - 1
        if pos < 0:
            total_value = left_value
            total_weight = left_weight
            right_mask = 0
        else:
            total_value = left_value + right_best_values[pos]
            right_mask = right_best_masks[pos]
            right_weight = sum(
                int(weights[right_items[bit]])
                for bit in range(len(right_items))
                if right_mask & (1 << bit)
            )
            total_weight = left_weight + right_weight
        selected_mask = left_mask | (right_mask << len(left_items))
        selected = tuple(
            items[bit]
            for bit in range(len(items))
            if selected_mask & (1 << bit)
        )
        candidate = (total_value, -total_weight, selected)
        current = (best_total_value, -best_total_weight, best_selected)
        if candidate > current:
            best_total_value = total_value
            best_total_weight = total_weight
            best_selected = selected
    return set(best_selected)


def utilities_to_targets(
    utilities: Mapping[ModuleIndex, float],
    n_modules: int,
) -> torch.Tensor:
    """Z-score module utilities into a stable regression target."""
    values = torch.tensor(
        [float(utilities.get(idx, DEFAULT_UTILITY)) for idx in range(int(n_modules))],
        dtype=torch.float32,
    )
    std = float(values.std(unbiased=False).item())
    if std < 1e-6:
        return values - values.mean()
    return (values - values.mean()) / std


def score_series(
    scorer: MoELinearModuleScorer,
    X: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    apply_noise: Optional[bool] = None,
) -> Dict[ModuleIndex, float]:
    """Average scorer logits over local series; does not update the scorer.

    Knapsack selection is a train-time gate, so official noisy gating is
    enabled here when the scorer was built with ``noisy_gating``.
    """
    if apply_noise is None:
        apply_noise = bool(scorer.noisy_gating)
    if apply_noise:
        scorer.train()
    else:
        scorer.eval()
    n_samples = int(X.shape[0])
    if n_samples <= 0:
        raise ValueError("cannot score an empty client partition")
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X),
        batch_size=max(1, min(int(batch_size), n_samples)),
        shuffle=False,
        drop_last=False,
    )
    weighted = None
    total = 0
    with torch.no_grad():
        for (xb,) in loader:
            logits = scorer(
                xb.to(device=device, dtype=torch.float32),
                apply_noise=apply_noise,
            )
            batch_sum = logits.sum(dim=0)
            weighted = batch_sum if weighted is None else weighted + batch_sum
            total += int(xb.shape[0])
    mean_logits = weighted / float(total)
    return logits_to_score_dict(mean_logits)


def train_scorer_on_utilities(
    scorer: MoELinearModuleScorer,
    optimizer: optim.Optimizer,
    X: torch.Tensor,
    utilities: Mapping[ModuleIndex, float],
    *,
    batch_size: int,
    device: torch.device,
    epochs: int = 1,
    entropy_weight: float = 0.01,
) -> float:
    """Fit local logits to the latest module utilities."""
    scorer.train()
    n_samples = int(X.shape[0])
    effective_bs = max(2, min(int(batch_size), n_samples))
    if n_samples < 2:
        return float("nan")
    target = utilities_to_targets(utilities, scorer.n_modules).to(device)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X),
        batch_size=effective_bs,
        shuffle=True,
        drop_last=True,
    )
    losses: List[float] = []
    for _ in range(max(1, int(epochs))):
        for (xb,) in loader:
            xb = xb.to(device=device, dtype=torch.float32)
            logits = scorer(xb, apply_noise=bool(scorer.noisy_gating))
            pred = logits.mean(dim=0)
            fit_loss = torch.mean((pred - target) ** 2)
            probs = torch.softmax(logits, dim=-1).clamp_min(1e-8)
            entropy = -(probs * probs.log()).sum(dim=-1).mean()
            loss = fit_loss - float(entropy_weight) * entropy
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


def module_feature_layout(model) -> List[Tuple[int, int]]:
    """Return ``(slot, width)`` in the encoder flatten order."""
    from blocks import LearningShapeletsModelMixDistances, ShapeletsDistBlocks

    if isinstance(model, LearningShapeletsModelMixDistances):
        n_lengths = len(model.shapelets_size_and_len)
        layout: List[Tuple[int, int]] = []
        containers = (
            model.shapelets_euclidean,
            model.shapelets_cosine,
            model.shapelets_cross_correlation,
        )
        for length_i in range(n_lengths):
            for dist_i, container in enumerate(containers):
                block = container.blocks[length_i]
                slot = dist_i * n_lengths + length_i
                layout.append((int(slot), int(block.num_shapelets)))
        return layout

    containers = [
        module for module in model.modules() if isinstance(module, ShapeletsDistBlocks)
    ]
    if len(containers) != 1:
        raise ValueError(
            f"expected one ShapeletsDistBlocks container, got {len(containers)}"
        )
    return [
        (int(idx), int(block.num_shapelets))
        for idx, block in enumerate(containers[0].blocks)
    ]


def weight_module_features(
    features: torch.Tensor,
    logits: torch.Tensor,
    layout: Sequence[Tuple[int, int]],
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Scale each module slice by ``n_modules * softmax(logit / T)``.

    Equal logits recover the original unweighted concatenation.  Inactive
    modules already contribute a zero slice, so their weights do not change
    the representation except through the softmax denominator.
    """
    if features.dim() != 2:
        raise ValueError(f"expected features (B, D), got {tuple(features.shape)}")
    if logits.dim() != 2:
        raise ValueError(f"expected logits (B, M), got {tuple(logits.shape)}")
    if int(features.shape[0]) != int(logits.shape[0]):
        raise ValueError("feature batch and logit batch must match")
    if float(temperature) <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    n_modules = int(logits.shape[1])
    weights = torch.softmax(logits / float(temperature), dim=-1) * float(n_modules)
    pieces = []
    start = 0
    for slot, width in layout:
        end = start + int(width)
        if end > int(features.shape[1]):
            raise ValueError("module layout exceeds feature width")
        scale = weights[:, int(slot)].unsqueeze(1)
        pieces.append(features[:, start:end] * scale)
        start = end
    if start != int(features.shape[1]):
        raise ValueError(
            f"module layout width {start} != feature width {int(features.shape[1])}"
        )
    return torch.cat(pieces, dim=1)


def load_balancing_loss(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Standard Switch Transformer load-balancing auxiliary loss.

    ``L_bal = M * sum_i f_i * P_i``, where ``P_i`` is the batch-mean softmax
    routing probability and ``f_i`` is the fraction of samples whose argmax
    routing decision selects module ``i``.  Perfectly uniform routing gives
    ``1.0``; complete collapse gives ``M``.
    """
    if logits.dim() != 2:
        raise ValueError(f"expected logits (B, M), got {tuple(logits.shape)}")
    if int(logits.shape[0]) < 1 or int(logits.shape[1]) < 1:
        raise ValueError("load balancing requires a non-empty batch and module set")
    if float(temperature) <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    n_modules = int(logits.shape[1])
    probs = torch.softmax(logits / float(temperature), dim=-1)
    with torch.no_grad():
        routed = probs.argmax(dim=-1)
        dispatch = F.one_hot(routed, num_classes=n_modules).to(dtype=probs.dtype)
        fraction = dispatch.mean(dim=0)
    mean_prob = probs.mean(dim=0)
    return float(n_modules) * torch.sum(fraction * mean_prob)


def attach_joint_scorer(
    model,
    scorer: MoELinearModuleScorer,
    *,
    temperature: float = 1.0,
    load_balance_weight: float = 0.0,
    raw_features: Optional[torch.Tensor] = None,
    raw_series: Optional[torch.Tensor] = None,
):
    """Make encoder features depend on scorer weights during local training.

    ``raw_features`` optionally supplies precomputed pooled mean/std features
    from the un-z-normalized local series (one row per local sample).  When
    training batches carry sample indices via ``model._joint_batch_indices``,
    joint_forward uses those raw features for the scorer while the encoder
    still receives the z-normalized batch.
    """
    if getattr(model, "_joint_scorer_attached", False):
        raise RuntimeError("joint scorer already attached")
    if float(load_balance_weight) < 0:
        raise ValueError(
            f"load_balance_weight must be >= 0, got {load_balance_weight}"
        )
    layout = module_feature_layout(model)
    if len(layout) != int(scorer.n_modules):
        raise ValueError(
            f"layout modules {len(layout)} != scorer.n_modules {scorer.n_modules}"
        )
    original_forward = model.forward

    def joint_forward(x, optimize="acc", masking=False):
        features = original_forward(x, optimize=None, masking=masking)
        # Official noisy top-k gating adds the learned Gaussian noise term
        # during training only; local_train puts the scorer in train mode.
        apply_noise = bool(scorer.noisy_gating and scorer.training)
        raw_all = getattr(model, "_joint_raw_features_all", None)
        raw_series_all = getattr(model, "_joint_raw_series_all", None)
        batch_idx = getattr(model, "_joint_batch_indices", None)
        has_raw = raw_series_all is not None or raw_all is not None
        if has_raw and batch_idx is None:
            raise RuntimeError(
                "raw MoE scorer features require model._joint_batch_indices"
            )
        if raw_series_all is not None:
            idx = batch_idx.to(device=raw_series_all.device, dtype=torch.long)
            if int(idx.numel()) != int(x.shape[0]):
                raise ValueError(
                    f"batch index count {int(idx.numel())} != batch size {int(x.shape[0])}"
                )
            logits = scorer(
                raw_series_all.index_select(0, idx), apply_noise=apply_noise
            )
        elif raw_all is not None:
            idx = batch_idx.to(device=raw_all.device, dtype=torch.long)
            if int(idx.numel()) != int(x.shape[0]):
                raise ValueError(
                    f"batch index count {int(idx.numel())} != batch size {int(x.shape[0])}"
                )
            selected = raw_all.index_select(0, idx)
            if selected.dim() == 3:
                logits = scorer(selected, apply_noise=apply_noise)
            else:
                logits = scorer.forward_from_features(
                    selected, apply_noise=apply_noise
                )
        else:
            logits = scorer(x, apply_noise=apply_noise)
        load_balance_weight = float(
            getattr(model, "_joint_load_balance_weight", 0.0)
        )
        if load_balance_weight > 0.0 and scorer.training:
            model._joint_last_load_balance_loss = load_balancing_loss(
                logits,
                temperature=temperature,
            )
        else:
            model._joint_last_load_balance_loss = None
        weighted = weight_module_features(
            features, logits, layout, temperature=temperature
        )
        if optimize == "acc":
            return model.linear(weighted)
        return weighted

    model.forward = joint_forward
    model._joint_scorer_attached = True
    model._joint_scorer_original_forward = original_forward
    model._joint_load_balance_weight = float(load_balance_weight)
    model._joint_last_load_balance_loss = None
    if raw_features is not None:
        model._joint_raw_features_all = raw_features
        model._joint_batch_indices = None
    if raw_series is not None:
        model._joint_raw_series_all = raw_series
        model._joint_batch_indices = None
    return model


def detach_joint_scorer(model) -> None:
    """Restore the original encoder forward after local joint training."""
    if not getattr(model, "_joint_scorer_attached", False):
        return
    model.forward = model._joint_scorer_original_forward
    delattr(model, "_joint_scorer_attached")
    delattr(model, "_joint_scorer_original_forward")
    if hasattr(model, "_joint_raw_features_all"):
        delattr(model, "_joint_raw_features_all")
    if hasattr(model, "_joint_raw_series_all"):
        delattr(model, "_joint_raw_series_all")
    if hasattr(model, "_joint_batch_indices"):
        delattr(model, "_joint_batch_indices")
    if hasattr(model, "_joint_load_balance_weight"):
        delattr(model, "_joint_load_balance_weight")
    if hasattr(model, "_joint_last_load_balance_loss"):
        delattr(model, "_joint_last_load_balance_loss")


class JointScorerOptimizer:
    """Step the shapelet optimizer and the scorer optimizer on the same loss."""

    def __init__(self, model_optimizer: optim.Optimizer, scorer_optimizer: optim.Optimizer):
        self.model_optimizer = model_optimizer
        self.scorer_optimizer = scorer_optimizer

    def zero_grad(self):
        self.model_optimizer.zero_grad()
        self.scorer_optimizer.zero_grad()

    def step(self):
        self.model_optimizer.step()
        self.scorer_optimizer.step()


def fedavg_scorer_states(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    sample_counts: Sequence[int],
) -> Dict[str, torch.Tensor]:
    """Sample-count-weighted average of client scorer state dicts."""
    if not state_dicts:
        raise ValueError("Need at least one scorer state dict to aggregate")
    total = float(sum(sample_counts))
    if total <= 0:
        raise ValueError("Total sample count must be positive")
    aggregated: Dict[str, torch.Tensor] = {}
    reference = state_dicts[0]
    for key, ref_tensor in reference.items():
        if ref_tensor.is_floating_point():
            acc = torch.zeros_like(ref_tensor, dtype=torch.float64)
            for state, count in zip(state_dicts, sample_counts):
                acc += state[key].detach().to(torch.float64) * (float(count) / total)
            aggregated[key] = acc.to(dtype=ref_tensor.dtype)
        else:
            dominant = int(np.argmax(sample_counts))
            aggregated[key] = state_dicts[dominant][key].detach().clone()
    return aggregated


class MoeKnapsackPruner:
    """Server-side exact 0-1 knapsack using the latest raw MoE logits."""

    name = ALGORITHM_NAME
    requires_client_scores = True
    uses_client_moe_scores = True

    def __init__(
        self,
        profile: ModuleMemoryProfile,
        client_budgets: Sequence[Optional[int]],
    ):
        self.profile = profile
        self.client_budgets = list(client_budgets)
        self.all_indices = frozenset(stat.module.index for stat in profile.stats)
        self._cost_bytes: Dict[ModuleIndex, int] = {
            idx: profile.module_solo_cost_bytes(idx) for idx in self.all_indices
        }
        self._round_logits: Dict[int, Dict[ModuleIndex, float]] = {}

    def set_round_logits(
        self,
        client_ids: Sequence[int],
        client_logits: Sequence[Mapping[ModuleIndex, float]],
    ) -> None:
        if len(client_ids) != len(client_logits):
            raise ValueError("client_ids and client_logits must have the same length")
        self._round_logits = {}
        for client_id, logits in zip(client_ids, client_logits):
            raw = {int(idx): float(val) for idx, val in (logits or {}).items()}
            missing = self.all_indices - set(raw)
            if missing:
                raise ValueError(
                    f"client {client_id} MoE logits missing slots {sorted(missing)}"
                )
            self._round_logits[int(client_id)] = raw

    def _fits(self, selected: Set[ModuleIndex], idx: ModuleIndex, budget_bytes: int) -> bool:
        return self.profile.estimated_peak_bytes(selected | {idx}) <= budget_bytes

    def plan_submodel(self, client_id: int, round_idx: int) -> Set[ModuleIndex]:
        budget_bytes = self.client_budgets[client_id]
        if budget_bytes is None:
            return set(self.all_indices)
        if budget_bytes <= 0:
            return set()
        if int(client_id) not in self._round_logits:
            raise RuntimeError(
                f"{self.name} has no logits for client {client_id} in round {round_idx}"
            )

        capacity_bytes = int(budget_bytes) - int(self.profile.pre_forward_bytes)
        if capacity_bytes < 0:
            raise ValueError(
                f"Memory budget {budget_bytes} bytes is below the pre-forward "
                f"baseline {self.profile.pre_forward_bytes} bytes"
            )
        logits = self._round_logits[int(client_id)]
        selected = solve_zero_one_knapsack(
            logits,
            self._cost_bytes,
            capacity_bytes,
        )
        selected_peak = self.profile.estimated_peak_bytes(selected)
        if selected_peak > budget_bytes:
            raise RuntimeError(
                f"{self.name} selected peak {selected_peak} bytes exceeds "
                f"budget {budget_bytes} bytes"
            )

        logits_fmt = {
            int(k): round(float(self._round_logits[int(client_id)][k]), 4)
            for k in sorted(self.all_indices)
        }
        total_logit = sum(float(logits[idx]) for idx in selected)
        print(
            f"[{self.name}] round={round_idx} client={client_id} "
            f"logits={logits_fmt} total_logit={total_logit:.4f} "
            f"selected={sorted(selected)} "
            f"capacity_MB={capacity_bytes / (1024 * 1024):.2f} "
            f"est_peak_MB={selected_peak / (1024 * 1024):.2f} "
            f"budget_MB={budget_bytes / (1024 * 1024):.2f}",
            flush=True,
        )
        return selected

    def observe_round(
        self,
        round_idx: int,
        client_masks: Sequence[Optional[Set[ModuleIndex]]],
        client_scores: Sequence[Mapping[ModuleIndex, float]],
        client_counts: Sequence[int],
        client_ids=None,
    ) -> None:
        """Knapsack values come from the next round's client logits."""
        del round_idx, client_masks, client_scores, client_counts, client_ids


class MoeTopkPruner(MoeKnapsackPruner):
    """Keep modules by MoE score rank; skip a slot if it would exceed budget."""

    name = ALGORITHM_NAME_TOPK

    def _rank_key(self, client_id: int, idx: ModuleIndex):
        logit = self._round_logits[client_id][idx]
        return (logit, -idx)

    def plan_submodel(self, client_id: int, round_idx: int) -> Set[ModuleIndex]:
        budget_bytes = self.client_budgets[client_id]
        if budget_bytes is None:
            return set(self.all_indices)
        if budget_bytes <= 0:
            return set()
        if int(client_id) not in self._round_logits:
            raise RuntimeError(
                f"{self.name} has no logits for client {client_id} in round {round_idx}"
            )

        selected: Set[ModuleIndex] = set()
        skipped: list[int] = []
        for idx in sorted(
            self.all_indices,
            key=lambda slot: self._rank_key(int(client_id), slot),
            reverse=True,
        ):
            if self._fits(selected, idx, budget_bytes):
                selected.add(idx)
            else:
                skipped.append(int(idx))

        logits_fmt = {
            int(k): round(float(self._round_logits[int(client_id)][k]), 4)
            for k in sorted(self.all_indices)
        }
        print(
            f"[{self.name}] round={round_idx} client={client_id} "
            f"logits={logits_fmt} selected={sorted(selected)} "
            f"skipped={skipped} "
            f"est_peak_MB={self.profile.estimated_peak_bytes(selected) / (1024 * 1024):.2f} "
            f"budget_MB={budget_bytes / (1024 * 1024):.2f}",
            flush=True,
        )
        return selected


PRUNING_ALGORITHMS = {
    MoeKnapsackPruner.name: MoeKnapsackPruner,
    ALGORITHM_NAME_JOINT: MoeKnapsackPruner,
    MoeTopkPruner.name: MoeTopkPruner,
}
