#!/usr/bin/env python3
"""Demo5 federated, forward-free Shapelet pruning experiments.

This runner reuses the completed Demo5 20-round full checkpoints and evaluates:

  * federated SAX motif banks aggregated from client word statistics
  * local client SAX scoring followed by server-side score-moment aggregation
  * zero-forward parameter RMS magnitude scoring
  * score fusion with within-scale/branch rank normalization
  * load-balanced global knapsack allocation on compute/memory proxies

Each arm is isolated under ``result/demo5_federated_pruning`` and is evaluated
with the same frozen-encoder linear probe protocol used by Demo5.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_demo5_shapelet_knapsack as d5  # noqa: E402
from algo.federated_pruning import (  # noqa: E402
    build_federated_sax_bundles,
    fuse_shapelet_score_sources,
    score_shapelets_with_local_sax_aggregation,
    score_shapelets_with_ln_affine,
    score_shapelets_with_param_magnitude,
    score_shapelets_with_param_structure,
)
from algo.shapelet_knapsack import (  # noqa: E402
    extract_encoder_state,
    infer_shapelet_layout,
    torch_load,
    unwrap_state_dict,
)
from algo.shapelet_scoring import save_sax_motif_bank, score_payload, score_shapelets_with_sax  # noqa: E402


DEFAULT_PY = Path("/opt/conda/envs/fedcsl/bin/python")
PY = os.environ.get("PY_BIN") or (str(DEFAULT_PY) if DEFAULT_PY.is_file() else sys.executable)

OUT_ROOT = ROOT / "result" / "demo5_federated_pruning"
DATA_MD = ROOT / "data" / "demo5_federated_pruning.md"
DOCS_MD = ROOT / "docs" / "demo5_federated_pruning.md"
BASELINE_ROOT = ROOT / "result" / "demo5_shapelet_knapsack"
PARAM_ROOT = ROOT / "result" / "demo5_parameter_constrained_ep_uw" / "knapsack"
BALANCED_ROOT = ROOT / "result" / "demo5_balanced_branch_ep_uw" / "knapsack"

DATASETS = (
    "Epilepsy",
    "UWaveGestureLibrary",
    "SelfRegulationSCP1",
    "LSST",
    "HAR",
)
BACKBONES = ("fedavg", "fedu2")
DEFAULT_VARIANTS = (
    "fed_sax_freq",
    "fed_sax_freq_local",
    "fed_sax_ig",
    "param_magnitude",
    "fed_hybrid_sax_mag",
)
DEFAULT_ALLOCATIONS = ("load_balanced",)

NUM_CLIENTS = 10
ALPHA = 0.1
SEED = 42
BATCH_SIZE = 32
FULL_ROUNDS = 20
PRUNE_RATE = 0.50
MIN_SLOTS_PER_SCALE = 3
BUDGET_MODE = "closest"
FT_RATIOS = "0.01,0.05,1.0"
FT_SEEDS = 3
FT_VAL_SPLIT = 0.2
FT_MIN_SAMPLES = 50
PROTOCOL_ID = "demo5_federated_pruning_v1"

SAX_MAX_WINDOWS = 4096
SAX_ALPHABET = 4
SAX_SEGMENTS = 4
SAX_MAX_MOTIFS = 64
SAX_MIN_WORD_COUNT = 4
DEFAULT_BRANCH_LOAD_COEFFS = "eu=1.0,co=0.6,cc=0.5"

_NEW_SAX_VARIANTS: Dict[str, Tuple[str, Dict[str, Any]]] = {
    "fed_sax_std_freq": ("sax_freq", {"method": "sax_freq_std", "standardize": True}),
    "fed_sax_std_ig": ("sax_ig", {"method": "sax_ig_std", "standardize": True}),
    "fed_sax_std_cig": ("sax_cig", {"method": "sax_cig_std", "standardize": True}),
    "fed_sax_std_mig": ("sax_mig", {"method": "sax_mig_std", "standardize": True}),
    "fed_sax_channel_std_freq": (
        "sax_freq",
        {
            "method": "sax_freq_channelwise_std",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
            "standardize": True,
        },
    ),
    "fed_sax_channel_std_ig": (
        "sax_ig",
        {
            "method": "sax_ig_channelwise_std",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
            "standardize": True,
        },
    ),
    "fed_sax_channel_std_cig": (
        "sax_cig",
        {
            "method": "sax_cig_channelwise_std",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
            "standardize": True,
        },
    ),
    "fed_sax_channel_std_mig": (
        "sax_mig",
        {
            "method": "sax_mig_channelwise_std",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
            "standardize": True,
        },
    ),
    "fed_sax_chanmean_ig": (
        "sax_ig",
        {
            "method": "sax_ig_channelwise_chanmean",
            "descriptor_mode": "channelwise",
            "channel_agg": "mean",
            "standardize": True,
        },
    ),
    "fed_sax_chanmean_freq": (
        "sax_freq",
        {
            "method": "sax_freq_channelwise_chanmean",
            "descriptor_mode": "channelwise",
            "channel_agg": "mean",
            "standardize": True,
        },
    ),
    "fed_sax_chanmean_cig": (
        "sax_cig",
        {
            "method": "sax_cig_channelwise_chanmean",
            "descriptor_mode": "channelwise",
            "channel_agg": "mean",
            "standardize": True,
        },
    ),
    "fed_sax_chanmean_mig": (
        "sax_mig",
        {
            "method": "sax_mig_channelwise_chanmean",
            "descriptor_mode": "channelwise",
            "channel_agg": "mean",
            "standardize": True,
        },
    ),
    "fed_sax_coeq_ig": (
        "sax_ig",
        {
            "method": "sax_ig_channelwise_coequal",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
            "channel_policy": "co_equal",
            "standardize": True,
        },
    ),
    "fed_sax_coeq_freq": (
        "sax_freq",
        {
            "method": "sax_freq_channelwise_coequal",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
            "channel_policy": "co_equal",
            "standardize": True,
        },
    ),
    "fed_sax_coeq_cig": (
        "sax_cig",
        {
            "method": "sax_cig_channelwise_coequal",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
            "channel_policy": "co_equal",
            "standardize": True,
        },
    ),
    "fed_sax_coeq_mig": (
        "sax_mig",
        {
            "method": "sax_mig_channelwise_coequal",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
            "channel_policy": "co_equal",
            "standardize": True,
        },
    ),
    "fed_sax_balign_ig": (
        "sax_ig",
        {
            "method": "sax_ig_branch_aligned",
            "channel_policy": "branch_aligned",
            "standardize": True,
        },
    ),
    "fed_sax_balign_freq": (
        "sax_freq",
        {
            "method": "sax_freq_branch_aligned",
            "channel_policy": "branch_aligned",
            "standardize": True,
        },
    ),
    "fed_sax_balign_cig": (
        "sax_cig",
        {
            "method": "sax_cig_branch_aligned",
            "channel_policy": "branch_aligned",
            "standardize": True,
        },
    ),
    "fed_sax_balign_mig": (
        "sax_mig",
        {
            "method": "sax_mig_branch_aligned",
            "channel_policy": "branch_aligned",
            "standardize": True,
        },
    ),
    "fed_sax_balign_top3_ig": (
        "sax_ig",
        {
            "method": "sax_ig_branch_aligned_top3",
            "channel_policy": "branch_aligned",
            "motif_agg": "top3",
            "standardize": True,
        },
    ),
    "fed_sax_balign_top3_cig": (
        "sax_cig",
        {
            "method": "sax_cig_branch_aligned_top3",
            "channel_policy": "branch_aligned",
            "motif_agg": "top3",
            "standardize": True,
        },
    ),
    "fed_sax_balign_top3_mig": (
        "sax_mig",
        {
            "method": "sax_mig_branch_aligned_top3",
            "channel_policy": "branch_aligned",
            "motif_agg": "top3",
            "standardize": True,
        },
    ),
    "fed_sax_channel_cos_ig": (
        "sax_ig",
        {
            "method": "sax_ig_channelwise_cos",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
            "similarity_mode": "cos",
            "standardize": True,
        },
    ),
    "fed_sax_channel_cos_cig": (
        "sax_cig",
        {
            "method": "sax_cig_channelwise_cos",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
            "similarity_mode": "cos",
            "standardize": True,
        },
    ),
    "fed_sax_channel_cos_mig": (
        "sax_mig",
        {
            "method": "sax_mig_channelwise_cos",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
            "similarity_mode": "cos",
            "standardize": True,
        },
    ),
}

_SAX_FAMILY_BANK_KEYS = {
    "freq": "sax_freq",
    "ig": "sax_ig",
    "cig": "sax_cig",
    "mig": "sax_mig",
}
for _family, _bank_key in _SAX_FAMILY_BANK_KEYS.items():
    _NEW_SAX_VARIANTS[f"fed_sax_channel_cos_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_channelwise_cos",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_chanmean_cos_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_channelwise_chanmean_cos",
            "descriptor_mode": "channelwise",
            "channel_agg": "mean",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_balign_cos_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_branch_aligned_cos",
            "channel_policy": "branch_aligned",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_branchsimco_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_branch_aligned_simco",
            "channel_policy": "branch_aligned",
            "similarity_policy": "cos_co",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_coexact_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_coexact",
            "descriptor_mode": "channelwise",
            "channel_agg": "mean",
            "channel_policy": "co_equal",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_coexact_mean_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_coexact_mean",
            "descriptor_mode": "channelwise",
            "channel_agg": "mean",
            "channel_policy": "co_equal",
            "motif_agg": "mean",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_chanmean_norm2_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_channelwise_chanmean_norm2",
            "descriptor_mode": "channelwise",
            "channel_agg": "mean",
            "channel_weight_mode": "norm2",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_all_equal_cos_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_all_equal_cos",
            "channel_policy": "all_equal",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_pos_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_channelwise_positive",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
            "similarity_mode": "positive",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_balign_pos_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_branch_aligned_positive",
            "channel_policy": "branch_aligned",
            "similarity_mode": "positive",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_chanmean_pos_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_channelwise_chanmean_positive",
            "descriptor_mode": "channelwise",
            "channel_agg": "mean",
            "similarity_mode": "positive",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_all_equal_pos_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_all_equal_positive",
            "channel_policy": "all_equal",
            "similarity_mode": "positive",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_{_family}_cos"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_consensus_cos",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_{_family}_cos_top3"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_consensus_cos_top3",
            "motif_agg": "top3",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_{_family}_cos_peak"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_consensus_cos_peak",
            "motif_agg": "peak",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_channel_cos_{_family}_top3"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_channelwise_cos_top3",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
            "motif_agg": "top3",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_channel_cos_{_family}_max"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_channelwise_cos_max",
            "descriptor_mode": "channelwise",
            "channel_agg": "max",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_balign_cos_{_family}_top3"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_branch_aligned_cos_top3",
            "channel_policy": "branch_aligned",
            "motif_agg": "top3",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_balign_cos_{_family}_peak"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_branch_aligned_cos_peak",
            "channel_policy": "branch_aligned",
            "motif_agg": "peak",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_all_equal_cos_{_family}_top3"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_all_equal_cos_top3",
            "channel_policy": "all_equal",
            "motif_agg": "top3",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_chanmean_cos_{_family}_top3"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_channelwise_chanmean_cos_top3",
            "descriptor_mode": "channelwise",
            "channel_agg": "mean",
            "motif_agg": "top3",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_branchsim_euco_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_branch_aligned_cos_eu_co",
            "channel_policy": "branch_aligned",
            "similarity_policy": "cos_eu_co",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_branchsim_posco_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_branch_aligned_positive_co",
            "channel_policy": "branch_aligned",
            "similarity_policy": "positive_co",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_bnorm2_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_branch_norm2_cos",
            "channel_policy": "branch_norm2",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_bnorm2_{_family}_top3"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_branch_norm2_cos_top3",
            "channel_policy": "branch_norm2",
            "motif_agg": "top3",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_coeq_cos_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_channelwise_coequal_cos",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
            "channel_policy": "co_equal",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_{_family}_mc3"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_consensus_mc3",
            "max_channels": 3,
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_{_family}_mc4"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_consensus_mc4",
            "max_channels": 4,
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_channel_cos_{_family}_mc3"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_channelwise_cos_mc3",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
            "max_channels": 3,
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_balign_cos_{_family}_mc3"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_branch_aligned_cos_mc3",
            "channel_policy": "branch_aligned",
            "max_channels": 3,
            "similarity_mode": "cos",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_{_family}_sharp"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_sharp",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_{_family}_abs"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_consensus_abs",
            "similarity_mode": "abs",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_{_family}_abs_top3"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_consensus_abs_top3",
            "motif_agg": "top3",
            "similarity_mode": "abs",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_balign_abs_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_branch_aligned_abs",
            "channel_policy": "branch_aligned",
            "similarity_mode": "abs",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_all_equal_abs_{_family}"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_all_equal_abs",
            "channel_policy": "all_equal",
            "similarity_mode": "abs",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_{_family}_equal"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_consensus_equal",
            "channel_weight_mode": "equal",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_{_family}_norm2"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_consensus_norm2",
            "channel_weight_mode": "norm2",
            "standardize": True,
        },
    )
    _NEW_SAX_VARIANTS[f"fed_sax_{_family}_cos_mean"] = (
        _bank_key,
        {
            "method": f"sax_{_family}_consensus_cos_mean",
            "motif_agg": "mean",
            "similarity_mode": "cos",
            "standardize": True,
        },
    )

_BRANCH_FUSE_SAX_BASES = {
    "freq": "fed_sax_channel_freq",
    "ig": "fed_sax_channel_ig",
    "cig": "fed_sax_channel_cig",
    "mig": "fed_sax_channel_mig",
}
for _variant_name in _NEW_SAX_VARIANTS:
    _short_name = (
        _variant_name[len("fed_sax_") :]
        if _variant_name.startswith("fed_sax_")
        else _variant_name
    )
    _BRANCH_FUSE_SAX_BASES.setdefault(_short_name, _variant_name)

_LEGACY_SAX_VARIANT_SPECS = {
    "fed_sax_freq": (
        "sax_freq",
        {
            "method": "sax_freq",
        },
    ),
    "fed_sax_ig": (
        "sax_ig",
        {
            "method": "sax_ig",
        },
    ),
    "fed_sax_cig": (
        "sax_cig",
        {
            "method": "sax_cig",
        },
    ),
    "fed_sax_mig": (
        "sax_mig",
        {
            "method": "sax_mig",
        },
    ),
    "fed_sax_channel_freq": (
        "sax_freq",
        {
            "method": "sax_freq_channelwise",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
        },
    ),
    "fed_sax_channel_ig": (
        "sax_ig",
        {
            "method": "sax_ig_channelwise",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
        },
    ),
    "fed_sax_channel_cig": (
        "sax_cig",
        {
            "method": "sax_cig_channelwise",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
        },
    ),
    "fed_sax_channel_mig": (
        "sax_mig",
        {
            "method": "sax_mig_channelwise",
            "descriptor_mode": "channelwise",
            "channel_agg": "mixed",
        },
    ),
}
_DIVERSITY_VARIANT_SPECS = (
    ("fed_sax_mig", 0.20),
    ("fed_sax_mig", 0.35),
    ("fed_sax_cig", 0.20),
    ("fed_sax_cig", 0.35),
    ("fed_sax_freq", 0.20),
    ("fed_sax_channel_ig", 0.20),
    ("fed_sax_channel_ig", 0.35),
    ("fed_sax_channel_cig", 0.20),
    ("fed_sax_channel_cig", 0.35),
    ("fed_sax_channel_mig", 0.20),
    ("fed_sax_channel_mig", 0.35),
    ("fed_sax_channel_freq", 0.20),
    ("fed_sax_chanmean_cig", 0.20),
    ("fed_sax_chanmean_cig", 0.35),
    ("fed_sax_balign_cig", 0.20),
    ("fed_sax_balign_cig", 0.35),
    ("fed_sax_channel_cos_ig", 0.20),
    ("fed_sax_channel_cos_ig", 0.35),
    ("fed_sax_balign_cos_ig", 0.20),
    ("fed_sax_balign_cos_ig", 0.35),
    ("fed_sax_chanmean_cos_ig", 0.20),
    ("fed_sax_chanmean_cos_ig", 0.35),
    ("fed_sax_balign_cos_cig", 0.20),
    ("fed_sax_balign_cos_cig", 0.35),
    ("fed_sax_balign_cos_mig", 0.20),
    ("fed_sax_balign_cos_mig", 0.35),
    ("fed_sax_chanmean_cos_cig", 0.20),
    ("fed_sax_chanmean_cos_cig", 0.35),
    ("fed_sax_chanmean_cos_freq", 0.20),
    ("fed_sax_chanmean_cos_freq", 0.35),
    ("fed_sax_channel_cos_freq", 0.20),
)
for _base_variant, _penalty in _DIVERSITY_VARIANT_SPECS:
    if _base_variant in _NEW_SAX_VARIANTS:
        _bank_key, _base_kwargs = _NEW_SAX_VARIANTS[_base_variant]
    else:
        _bank_key, _base_kwargs = _LEGACY_SAX_VARIANT_SPECS[_base_variant]
    _suffix = f"_div{int(round(_penalty * 100))}"
    _div_kwargs = dict(_base_kwargs)
    _div_kwargs["diversity_penalty"] = float(_penalty)
    _div_kwargs["method"] = f"{_base_kwargs.get('method', _base_variant)}{_suffix}"
    _NEW_SAX_VARIANTS[_base_variant + _suffix] = (_bank_key, _div_kwargs)

_BRANCH_FUSE_SAX_BASES.update(
    {
        "ig_peak": "fed_sax_ig_peak",
        "cig_peak": "fed_sax_cig_peak",
        "mig_peak": "fed_sax_mig_peak",
    }
)
for _variant_name in _NEW_SAX_VARIANTS:
    _short_name = (
        _variant_name[len("fed_sax_") :]
        if _variant_name.startswith("fed_sax_")
        else _variant_name
    )
    _BRANCH_FUSE_SAX_BASES.setdefault(_short_name, _variant_name)

_ENSEMBLE_ALIASES = {
    "mig": "fed_sax_mig",
    "cig": "fed_sax_cig",
    "ig": "fed_sax_ig",
    "freq": "fed_sax_freq",
    "ln": "ln_affine",
    "mag": "param_magnitude",
    "ac": "param_ac",
    "dc": "param_dc",
    "chig": "fed_sax_channel_ig",
    "chcig": "fed_sax_channel_cig",
    "chmig": "fed_sax_channel_mig",
    "chcosig": "fed_sax_channel_cos_ig",
    "cmcig": "fed_sax_chanmean_cig",
    "balmig": "fed_sax_balign_mig",
    "balcig": "fed_sax_balign_cig",
    "balcosig": "fed_sax_balign_cos_ig",
    "balcoscig": "fed_sax_balign_cos_cig",
    "balposig": "fed_sax_balign_pos_ig",
    "balposcig": "fed_sax_balign_pos_cig",
    "cmcosfreq": "fed_sax_chanmean_cos_freq",
    "alleqcosmig": "fed_sax_all_equal_cos_mig",
    "alleqcosig": "fed_sax_all_equal_cos_ig",
    "alleqposig": "fed_sax_all_equal_pos_ig",
    "migcos": "fed_sax_mig_cos",
    "cigcos": "fed_sax_cig_cos",
    "migcos3": "fed_sax_mig_cos_top3",
    "cigcos3": "fed_sax_cig_cos_top3",
    "balcosmig3": "fed_sax_balign_cos_mig_top3",
    "balcoscig3": "fed_sax_balign_cos_cig_top3",
    "alleqmig3": "fed_sax_all_equal_cos_mig_top3",
    "alleqcig3": "fed_sax_all_equal_cos_cig_top3",
}


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _rel(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=1)
        handle.write("\n")
    os.replace(tmp, path)


def _ensure_dirs() -> None:
    for path in (
        OUT_ROOT,
        OUT_ROOT / "configs",
        OUT_ROOT / "federated_banks",
        OUT_ROOT / "scores",
        OUT_ROOT / "plans",
        OUT_ROOT / "checkpoints",
        OUT_ROOT / "stripped",
        OUT_ROOT / "logs",
        OUT_ROOT / "runs",
        DATA_MD.parent,
        DOCS_MD.parent,
    ):
        path.mkdir(parents=True, exist_ok=True)


def _prepare_configs(datasets: Sequence[str]) -> None:
    for dataset in datasets:
        for method in BACKBONES:
            cfg = d5._control_config(
                dataset, method, FULL_ROUNDS, f"d5fp_{dataset}_{method}_protocol"
            )
            path = OUT_ROOT / "configs" / f"cfg_{dataset}_{method}.yml"
            path.write_text(
                yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
            )
        probe_cfg = d5._control_config(
            dataset, "fedavg", 0, f"d5fp_{dataset}_probe_protocol"
        )
        probe_cfg["description"] = f"d5fp_{dataset}_probe_protocol"
        (OUT_ROOT / "configs" / f"cfg_{dataset}_probe.yml").write_text(
            yaml.safe_dump(probe_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )


def _load_records() -> Dict[str, Dict[str, Any]]:
    path = OUT_ROOT / "status.jsonl"
    records: Dict[str, Dict[str, Any]] = {}
    if not path.is_file():
        return records
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        records[str(rec.get("key"))] = rec
    return records


def _append_record(records: Dict[str, Dict[str, Any]], rec: Dict[str, Any]) -> None:
    with (OUT_ROOT / "status.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    records[str(rec["key"])] = rec


def _key(dataset: str, method: str, variant: str, allocation: str, stage: str) -> str:
    return f"{dataset}|{method}|{variant}|{allocation}|{stage}"


def _latest_ok(records: Mapping[str, Mapping[str, Any]], key: str, files: Sequence[Path]) -> bool:
    rec = records.get(key)
    if not rec or rec.get("status") != "ok":
        return False
    return all(path.is_file() and path.stat().st_size > 0 for path in files)


def _base_env(run_id: str, gpu: int, client_gpus: str) -> Dict[str, str]:
    run_root = OUT_ROOT / "runs" / run_id
    return {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", str(gpu)),
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get(
            "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
        ),
        "FEDCSL_RESULT_ROOT": str(run_root / "result"),
        "FEDCSL_CHECKPOINT_ROOT": str(run_root / "checkpoint"),
        "FEDCSL_RESUME_DIR": str(run_root / "resume"),
    }


def _run_cmd(
    cmd: Sequence[str],
    *,
    log_path: Path,
    run_id: str,
    gpu: int,
    client_gpus: str,
) -> Tuple[int, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **_base_env(run_id, gpu, client_gpus)}
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as handle:
        proc = subprocess.run(
            list(cmd),
            cwd=str(ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
        )
    return int(proc.returncode), float(time.perf_counter() - started)


def _load_client_data(dataset: str) -> Dict[str, Any]:
    from dataset_utils import LoadDataset_HAR, LoadDataset_UEA

    warnings.filterwarnings("ignore")
    np.random.seed(SEED + 1)
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        if dataset == "HAR":
            X_all, _y_all, _X_test, _y_test, X_fed, y_fed = LoadDataset_HAR(
                NUM_CLIENTS, dirchlet_alpha=ALPHA
            )
        else:
            X_all, _y_all, _X_test, _y_test, X_fed, y_fed = LoadDataset_UEA(
                dataset, NUM_CLIENTS, dirchlet_alpha=ALPHA
            )
    client_Xs = [np.asarray(x, dtype=np.float32) for x in X_fed]
    client_ys = [np.asarray(y).reshape(-1) for y in y_fed]
    series_length = int(np.asarray(X_all).shape[-1])
    return {
        "dataset": dataset,
        "client_Xs": client_Xs,
        "client_ys": client_ys,
        "n_samples": int(np.asarray(X_all).shape[0]),
        "in_channels": int(np.asarray(X_all).shape[1]),
        "series_length": series_length,
        "client_sizes": [int(x.shape[0]) for x in client_Xs],
    }


def _load_checkpoint(dataset: str, method: str) -> Tuple[Path, Dict[str, Any], Dict[str, Any]]:
    path = BASELINE_ROOT / "checkpoints" / dataset / method / "full_r20.pt"
    if not path.is_file():
        raise FileNotFoundError(f"full checkpoint missing: {path}")
    encoder_state, is_wrapper = extract_encoder_state(unwrap_state_dict(torch_load(str(path))))
    layout = infer_shapelet_layout(encoder_state)
    return path, encoder_state, layout


def _build_or_load_bundles(
    data: Mapping[str, Any],
    layout: Mapping[str, Any],
    *,
    max_windows: int,
    max_motifs: int,
    min_word_count: int,
    alphabet: int,
    sax_segments: int,
    resume: bool,
    records: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    dataset = str(data["dataset"])
    bank_dir = OUT_ROOT / "federated_banks" / dataset
    meta_path = bank_dir / "bundle_meta.json"
    bank_paths = {
        method: bank_dir / f"motif_bank_{method}.json"
        for method in ("sax_ig", "sax_freq", "sax_cig", "sax_mig")
    }
    required = [meta_path] + list(bank_paths.values())
    key = _key(dataset, "shared", "sax_bundle", "build", "bundle")
    if resume and _latest_ok(records, key, required):
        print(
            f"[{_now()}] CACHE {dataset} SAX bundle artifacts found; rebuilding in-memory client banks",
            flush=True,
        )
    print(f"[{_now()}] START {dataset} federated SAX bundle", flush=True)
    t0 = time.perf_counter()
    bundles = build_federated_sax_bundles(
        data["client_Xs"],
        data["client_ys"],
        layout["scale_lengths"],
        methods=("sax_ig", "sax_freq", "sax_cig", "sax_mig"),
        max_windows=int(max_windows),
        alphabet=int(alphabet),
        sax_segments=int(sax_segments),
        max_motifs=int(max_motifs),
        min_word_count=int(min_word_count),
        seed=SEED,
    )
    wall = float(time.perf_counter() - t0)
    for method, bank in bundles["global_banks"].items():
        save_sax_motif_bank(bank, str(bank_paths[method]))
    meta = {
        "dataset": dataset,
        "scale_lengths": [int(v) for v in layout["scale_lengths"]],
        "series_length": int(data["series_length"]),
        "in_channels": int(data["in_channels"]),
        "n_samples": int(data["n_samples"]),
        "client_sizes": list(data["client_sizes"]),
        "client_window_budgets": list(bundles["client_window_budgets"]),
        "scale_profile": bundles["scale_profile"],
        "timing_sec": bundles["timing_sec"],
        "communication": bundles["communication"],
        "n_classes": int(bundles["n_classes"]),
        "max_windows": int(max_windows),
        "max_motifs": int(max_motifs),
        "min_word_count": int(min_word_count),
        "alphabet": int(alphabet),
        "sax_segments": int(sax_segments),
    }
    _write_json(meta, meta_path)
    rec = {
        "ts": _now(),
        "protocol_id": PROTOCOL_ID,
        "key": key,
        "stage": "bundle",
        "dataset": dataset,
        "method": "shared",
        "variant": "sax_bundle",
        "allocation": "build",
        "status": "ok",
        "wall_sec": round(wall, 2),
        "meta_path": _rel(meta_path),
        "bank_paths": {k: _rel(v) for k, v in bank_paths.items()},
        "scale_profile": bundles["scale_profile"],
        "communication": bundles["communication"],
        "timing_sec": bundles["timing_sec"],
    }
    _append_record(records, rec)
    print(
        f"[{_now()}] END {dataset} SAX bundle wall={wall:.1f}s "
        f"upload={bundles['communication']['global_bank_word_stats_upload_mb']}MB",
        flush=True,
    )
    return {
        "bundles": bundles,
        "meta": meta,
        "from_cache": False,
    }


def _score_summary(result: Mapping[str, Any]) -> Dict[str, Any]:
    meta = dict(result.get("meta", {}))
    payload = {
        "schema_version": 1,
        "method": meta.get("method"),
        "score_source": meta.get("score_source"),
        "meta": meta,
    }
    return payload


def _sharp_ig_bank(bank: Mapping[str, Any], power: float = 1.0) -> Dict[str, Any]:
    """Convert linear (1 + IG/max_IG) SAX-IG weights to normalized IG power weights."""
    out = dict(bank)
    scales: Dict[Any, Any] = {}
    for scale, entry in dict(bank.get("scales", {})).items():
        weights = np.asarray(entry.get("weights", []), dtype=np.float64).reshape(-1)
        relative = np.clip(weights - 1.0, 0.0, None)
        if relative.size == 0:
            sharp = weights
        elif float(relative.max()) > 1e-12:
            sharp = np.power(relative / float(relative.max()), float(power))
            sharp = np.maximum(sharp, 1e-4)
        else:
            sharp = np.ones_like(weights)
        updated = dict(entry)
        updated["weights"] = sharp.astype(np.float32)
        updated["stats"] = {
            **dict(entry.get("stats", {})),
            "weight_transform": f"ig_power_{power:g}",
        }
        scales[scale] = updated
    out["scales"] = scales
    out["weight_transform"] = f"ig_power_{power:g}"
    return out


def _compute_variant_result(
    variant: str,
    encoder_state: Mapping[str, Any],
    layout: Mapping[str, Any],
    bundles: Mapping[str, Any],
    cache: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    def get_base(name: str) -> Dict[str, Any]:
        if name in cache:
            return cache[name]
        if name == "fed_sax_freq":
            cache[name] = score_shapelets_with_sax(
                encoder_state, bundles["global_banks"]["sax_freq"], layout, method="sax_freq"
            )
        elif name == "fed_sax_channel_freq":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                bundles["global_banks"]["sax_freq"],
                layout,
                method="sax_freq_channelwise",
                descriptor_mode="channelwise",
                channel_agg="mixed",
            )
        elif name == "fed_sax_ig":
            cache[name] = score_shapelets_with_sax(
                encoder_state, bundles["global_banks"]["sax_ig"], layout, method="sax_ig"
            )
        elif name == "fed_sax_cig":
            cache[name] = score_shapelets_with_sax(
                encoder_state, bundles["global_banks"]["sax_cig"], layout, method="sax_cig"
            )
        elif name == "fed_sax_mig":
            cache[name] = score_shapelets_with_sax(
                encoder_state, bundles["global_banks"]["sax_mig"], layout, method="sax_mig"
            )
        elif name == "fed_sax_ig_peak":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                bundles["global_banks"]["sax_ig"],
                layout,
                method="sax_ig_peak",
                motif_agg="peak",
            )
        elif name == "fed_sax_cig_peak":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                bundles["global_banks"]["sax_cig"],
                layout,
                method="sax_cig_peak",
                motif_agg="peak",
            )
        elif name == "fed_sax_mig_peak":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                bundles["global_banks"]["sax_mig"],
                layout,
                method="sax_mig_peak",
                motif_agg="peak",
            )
        elif name == "fed_sax_ig_top3":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                bundles["global_banks"]["sax_ig"],
                layout,
                method="sax_ig_top3",
                motif_agg="top3",
            )
        elif name == "fed_sax_cig_top3":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                bundles["global_banks"]["sax_cig"],
                layout,
                method="sax_cig_top3",
                motif_agg="top3",
            )
        elif name == "fed_sax_mig_top3":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                bundles["global_banks"]["sax_mig"],
                layout,
                method="sax_mig_top3",
                motif_agg="top3",
            )
        elif name == "fed_sax_ig_sharp":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                _sharp_ig_bank(bundles["global_banks"]["sax_ig"], power=1.0),
                layout,
                method="sax_ig_sharp",
            )
        elif name in {
            "fed_sax_freq_sharp",
            "fed_sax_cig_sharp",
            "fed_sax_mig_sharp",
        }:
            family = name[len("fed_sax_") : -len("_sharp")]
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                _sharp_ig_bank(
                    bundles["global_banks"][_SAX_FAMILY_BANK_KEYS[family]],
                    power=1.0,
                ),
                layout,
                method=f"sax_{family}_sharp",
                standardize=True,
            )
        elif name == "fed_sax_channel_ig":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                bundles["global_banks"]["sax_ig"],
                layout,
                method="sax_ig_channelwise",
                descriptor_mode="channelwise",
                channel_agg="mixed",
            )
        elif name == "fed_sax_channel_cig":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                bundles["global_banks"]["sax_cig"],
                layout,
                method="sax_cig_channelwise",
                descriptor_mode="channelwise",
                channel_agg="mixed",
            )
        elif name == "fed_sax_channel_mig":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                bundles["global_banks"]["sax_mig"],
                layout,
                method="sax_mig_channelwise",
                descriptor_mode="channelwise",
                channel_agg="mixed",
            )
        elif name == "fed_sax_channel_ig_peak":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                bundles["global_banks"]["sax_ig"],
                layout,
                method="sax_ig_channelwise_peak",
                descriptor_mode="channelwise",
                channel_agg="mixed",
                motif_agg="peak",
            )
        elif name == "fed_sax_channel_cig_peak":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                bundles["global_banks"]["sax_cig"],
                layout,
                method="sax_cig_channelwise_peak",
                descriptor_mode="channelwise",
                channel_agg="mixed",
                motif_agg="peak",
            )
        elif name == "fed_sax_channel_mig_peak":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                bundles["global_banks"]["sax_mig"],
                layout,
                method="sax_mig_channelwise_peak",
                descriptor_mode="channelwise",
                channel_agg="mixed",
                motif_agg="peak",
            )
        elif name == "fed_sax_channel_ig_top3":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                bundles["global_banks"]["sax_ig"],
                layout,
                method="sax_ig_channelwise_top3",
                descriptor_mode="channelwise",
                channel_agg="mixed",
                motif_agg="top3",
            )
        elif name == "fed_sax_channel_cig_top3":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                bundles["global_banks"]["sax_cig"],
                layout,
                method="sax_cig_channelwise_top3",
                descriptor_mode="channelwise",
                channel_agg="mixed",
                motif_agg="top3",
            )
        elif name == "fed_sax_channel_mig_top3":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                bundles["global_banks"]["sax_mig"],
                layout,
                method="sax_mig_channelwise_top3",
                descriptor_mode="channelwise",
                channel_agg="mixed",
                motif_agg="top3",
            )
        elif name == "fed_sax_ig_sharp_channel":
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                _sharp_ig_bank(bundles["global_banks"]["sax_ig"], power=1.0),
                layout,
                method="sax_ig_sharp_channelwise",
                descriptor_mode="channelwise",
                channel_agg="mixed",
            )
        elif name == "fed_sax_freq_local":
            cache[name] = score_shapelets_with_local_sax_aggregation(
                encoder_state, bundles["client_banks"]["sax_freq"], layout, method="sax_freq"
            )
        elif name == "fed_sax_ig_local":
            cache[name] = score_shapelets_with_local_sax_aggregation(
                encoder_state, bundles["client_banks"]["sax_ig"], layout, method="sax_ig"
            )
        elif name == "fed_sax_cig_local":
            cache[name] = score_shapelets_with_local_sax_aggregation(
                encoder_state, bundles["client_banks"]["sax_cig"], layout, method="sax_cig"
            )
        elif name == "fed_sax_mig_local":
            cache[name] = score_shapelets_with_local_sax_aggregation(
                encoder_state, bundles["client_banks"]["sax_mig"], layout, method="sax_mig"
            )
        elif name == "param_magnitude":
            cache[name] = score_shapelets_with_param_magnitude(encoder_state, layout)
        elif name == "param_ac":
            cache[name] = score_shapelets_with_param_structure(
                encoder_state, layout, component="ac"
            )
        elif name == "param_dc":
            cache[name] = score_shapelets_with_param_structure(
                encoder_state, layout, component="dc"
            )
        elif name == "ln_affine":
            cache[name] = score_shapelets_with_ln_affine(encoder_state, layout, mode="gain")
        elif name in _NEW_SAX_VARIANTS:
            bank_key, kwargs = _NEW_SAX_VARIANTS[name]
            cache[name] = score_shapelets_with_sax(
                encoder_state,
                bundles["global_banks"][bank_key],
                layout,
                **kwargs,
            )
        else:
            raise ValueError(f"unknown base score variant: {name}")
        return cache[name]

    if variant in {
        "fed_sax_freq",
        "fed_sax_channel_freq",
        "fed_sax_ig",
        "fed_sax_cig",
        "fed_sax_mig",
        "fed_sax_ig_peak",
        "fed_sax_cig_peak",
        "fed_sax_mig_peak",
        "fed_sax_ig_top3",
        "fed_sax_cig_top3",
        "fed_sax_mig_top3",
        "fed_sax_ig_sharp",
        "fed_sax_channel_ig",
        "fed_sax_channel_cig",
        "fed_sax_channel_mig",
        "fed_sax_channel_ig_peak",
        "fed_sax_channel_cig_peak",
        "fed_sax_channel_mig_peak",
        "fed_sax_channel_ig_top3",
        "fed_sax_channel_cig_top3",
        "fed_sax_channel_mig_top3",
        "fed_sax_ig_sharp_channel",
        "fed_sax_freq_local",
        "fed_sax_ig_local",
        "fed_sax_cig_local",
        "fed_sax_mig_local",
        "param_magnitude",
        "param_ac",
        "param_dc",
        "ln_affine",
        *_NEW_SAX_VARIANTS.keys(),
    }:
        return get_base(variant)
    if variant == "fed_hybrid_sax_mag":
        result = fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_freq"), "mag": get_base("param_magnitude")},
            {"sax": 0.7, "mag": 0.3},
            layout,
            method=variant,
        )
        return result
    if variant == "fed_hybrid_mag07":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_freq"), "mag": get_base("param_magnitude")},
            {"sax": 0.3, "mag": 0.7},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_ig_mag":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_ig"), "mag": get_base("param_magnitude")},
            {"sax": 0.7, "mag": 0.3},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_ig_mag07":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_ig"), "mag": get_base("param_magnitude")},
            {"sax": 0.3, "mag": 0.7},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_local_mag":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_freq_local"), "mag": get_base("param_magnitude")},
            {"sax": 0.7, "mag": 0.3},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_local_mag07":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_freq_local"), "mag": get_base("param_magnitude")},
            {"sax": 0.3, "mag": 0.7},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_equal":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_freq"), "mag": get_base("param_magnitude")},
            {"sax": 0.5, "mag": 0.5},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_cig_mag":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_cig"), "mag": get_base("param_magnitude")},
            {"sax": 0.7, "mag": 0.3},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_cig_mag07":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_cig"), "mag": get_base("param_magnitude")},
            {"sax": 0.3, "mag": 0.7},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_mig_mag":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_mig"), "mag": get_base("param_magnitude")},
            {"sax": 0.7, "mag": 0.3},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_mig_mag07":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_mig"), "mag": get_base("param_magnitude")},
            {"sax": 0.3, "mag": 0.7},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_channel_ig_mag":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_channel_ig"), "mag": get_base("param_magnitude")},
            {"sax": 0.7, "mag": 0.3},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_channel_cig_mag":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_channel_cig"), "mag": get_base("param_magnitude")},
            {"sax": 0.7, "mag": 0.3},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_channel_mig_mag":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_channel_mig"), "mag": get_base("param_magnitude")},
            {"sax": 0.7, "mag": 0.3},
            layout,
            method=variant,
        )
    if variant == "fed_fuse_freq_ig":
        return fuse_shapelet_score_sources(
            {"freq": get_base("fed_sax_freq"), "ig": get_base("fed_sax_ig")},
            {"freq": 0.5, "ig": 0.5},
            layout,
            method=variant,
        )
    if variant == "fed_fuse_freq_cig":
        return fuse_shapelet_score_sources(
            {"freq": get_base("fed_sax_freq"), "cig": get_base("fed_sax_cig")},
            {"freq": 0.5, "cig": 0.5},
            layout,
            method=variant,
        )
    if variant == "fed_fuse_freq_mig":
        return fuse_shapelet_score_sources(
            {"freq": get_base("fed_sax_freq"), "mig": get_base("fed_sax_mig")},
            {"freq": 0.5, "mig": 0.5},
            layout,
            method=variant,
        )
    if variant == "fed_fuse_channel_ig_cig":
        return fuse_shapelet_score_sources(
            {
                "ig": get_base("fed_sax_channel_ig"),
                "cig": get_base("fed_sax_channel_cig"),
            },
            {"ig": 0.5, "cig": 0.5},
            layout,
            method=variant,
        )
    if variant == "fed_fuse_channel_cig_mig":
        return fuse_shapelet_score_sources(
            {
                "cig": get_base("fed_sax_channel_cig"),
                "mig": get_base("fed_sax_channel_mig"),
            },
            {"cig": 0.5, "mig": 0.5},
            layout,
            method=variant,
        )
    if variant == "fed_fuse_channel_ig_mig":
        return fuse_shapelet_score_sources(
            {
                "ig": get_base("fed_sax_channel_ig"),
                "mig": get_base("fed_sax_channel_mig"),
            },
            {"ig": 0.5, "mig": 0.5},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_channel_cig_mag_eq":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_channel_cig"), "mag": get_base("param_magnitude")},
            {"sax": 0.5, "mag": 0.5},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_channel_mig_mag_eq":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_channel_mig"), "mag": get_base("param_magnitude")},
            {"sax": 0.5, "mag": 0.5},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_channel_ig_mag_eq":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_channel_ig"), "mag": get_base("param_magnitude")},
            {"sax": 0.5, "mag": 0.5},
            layout,
            method=variant,
        )
    if variant == "fed_fuse_ig_cons_ch":
        return fuse_shapelet_score_sources(
            {
                "cons": get_base("fed_sax_ig"),
                "channel": get_base("fed_sax_channel_ig"),
            },
            {"cons": 0.5, "channel": 0.5},
            layout,
            method=variant,
        )
    if variant == "fed_fuse_cig_cons_ch":
        return fuse_shapelet_score_sources(
            {
                "cons": get_base("fed_sax_cig"),
                "channel": get_base("fed_sax_channel_cig"),
            },
            {"cons": 0.5, "channel": 0.5},
            layout,
            method=variant,
        )
    if variant == "fed_fuse_mig_cons_ch":
        return fuse_shapelet_score_sources(
            {
                "cons": get_base("fed_sax_mig"),
                "channel": get_base("fed_sax_channel_mig"),
            },
            {"cons": 0.5, "channel": 0.5},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_channel_mig_ln":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_channel_mig"), "ln": get_base("ln_affine")},
            {"sax": 0.7, "ln": 0.3},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_mig_ln":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_mig"), "ln": get_base("ln_affine")},
            {"sax": 0.7, "ln": 0.3},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_channel_ig_ln":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_channel_ig"), "ln": get_base("ln_affine")},
            {"sax": 0.7, "ln": 0.3},
            layout,
            method=variant,
        )
    if variant == "fed_hybrid_channel_cig_ln":
        return fuse_shapelet_score_sources(
            {"sax": get_base("fed_sax_channel_cig"), "ln": get_base("ln_affine")},
            {"sax": 0.7, "ln": 0.3},
            layout,
            method=variant,
        )
    if (
        variant.startswith("fed_hybrid_")
        and not variant.startswith("fed_hybrid_branch_")
        and variant.endswith(("_ac", "_dc"))
    ):
        component = variant[-2:]
        base_part = variant[len("fed_hybrid_") : -3]
        sax_name = f"fed_sax_{base_part}"
        struct_name = "param_ac" if component == "ac" else "param_dc"
        return fuse_shapelet_score_sources(
            {"sax": get_base(sax_name), "struct": get_base(struct_name)},
            {"sax": 0.8, "struct": 0.2},
            layout,
            method=variant,
        )
    if variant.startswith("fed_hybrid_branch_"):
        tail = variant[len("fed_hybrid_branch_") :]
        if tail.endswith("_mag_eq"):
            core_name = tail[: -len("_mag_eq")]
            struct_name = "param_magnitude"
            mix = 0.5
        elif tail.endswith("_mag80"):
            core_name = tail[: -len("_mag80")]
            struct_name = "param_magnitude"
            mix = 0.8
        elif tail.endswith("_mag30"):
            core_name = tail[: -len("_mag30")]
            struct_name = "param_magnitude"
            mix = 0.3
        elif tail.endswith("_mag"):
            core_name = tail[: -len("_mag")]
            struct_name = "param_magnitude"
            mix = 0.7
        elif tail.endswith("_ln_eq"):
            core_name = tail[: -len("_ln_eq")]
            struct_name = "ln_affine"
            mix = 0.5
        elif tail.endswith("_ln"):
            core_name = tail[: -len("_ln")]
            struct_name = "ln_affine"
            mix = 0.7
        elif tail.endswith("_ac50"):
            core_name = tail[: -len("_ac50")]
            struct_name = "param_ac"
            mix = 0.5
        elif tail.endswith("_ac"):
            core_name = tail[: -len("_ac")]
            struct_name = "param_ac"
            mix = 0.8
        elif tail.endswith("_dc50"):
            core_name = tail[: -len("_dc50")]
            struct_name = "param_dc"
            mix = 0.5
        elif tail.endswith("_dc"):
            core_name = tail[: -len("_dc")]
            struct_name = "param_dc"
            mix = 0.8
        else:
            raise ValueError(f"unknown branch fusion suffix: {variant}")
        if core_name not in _BRANCH_FUSE_SAX_BASES:
            raise ValueError(f"unknown branch fusion SAX base: {core_name}")
        sax_base = _BRANCH_FUSE_SAX_BASES[core_name]
        return fuse_shapelet_score_sources(
            {"sax": get_base(sax_base), "struct": get_base(struct_name)},
            {"sax": mix, "struct": 1.0 - mix},
            layout,
            method=variant,
            branch_weights={
                "eu": {"sax": mix, "struct": 1.0 - mix},
                "co": {"sax": 1.0, "struct": 0.0},
                "cc": {"sax": mix, "struct": 1.0 - mix},
            },
        )
    if variant.startswith("fed_ens_"):
        names = [name for name in variant[len("fed_ens_") :].split("__") if name]
        names = [_ENSEMBLE_ALIASES.get(name, name) for name in names]
        if len(names) < 2:
            raise ValueError(f"ensemble variant requires at least two components: {variant}")
        components = {f"s{idx}": get_base(name) for idx, name in enumerate(names)}
        weights = {f"s{idx}": 1.0 for idx in range(len(names))}
        return fuse_shapelet_score_sources(components, weights, layout, method=variant)
    if variant.startswith("fed_wens_"):
        match = re.fullmatch(r"fed_wens_((?:[0-9]+(?:\.[0-9]+)?_)+)(.+)", variant)
        if match is None:
            raise ValueError(f"invalid weighted ensemble variant: {variant}")
        weight_parts = [
            float(part) for part in match.group(1).rstrip("_").split("_") if part
        ]
        names = [name for name in match.group(2).split("__") if name]
        if len(names) < 2 or len(weight_parts) != len(names):
            raise ValueError(
                f"weighted ensemble weights/names mismatch: {variant} "
                f"({len(weight_parts)} weights, {len(names)} names)"
            )
        names = [_ENSEMBLE_ALIASES.get(name, name) for name in names]
        components = {f"s{idx}": get_base(name) for idx, name in enumerate(names)}
        weights = {f"s{idx}": weight_parts[idx] for idx in range(len(names))}
        return fuse_shapelet_score_sources(components, weights, layout, method=variant)
    raise ValueError(f"unknown score variant: {variant}")


def _score_paths(dataset: str, method: str, variant: str) -> Dict[str, Path]:
    return {
        "score": OUT_ROOT / "scores" / dataset / method / f"{variant}.json",
        "bank_dir": OUT_ROOT / "federated_banks" / dataset,
    }


def _prepare_score(
    dataset: str,
    method: str,
    variant: str,
    encoder_state: Mapping[str, Any],
    layout: Mapping[str, Any],
    bundles: Mapping[str, Any],
    cache: Dict[str, Dict[str, Any]],
    records: Dict[str, Dict[str, Any]],
    args: argparse.Namespace,
) -> Path:
    paths = _score_paths(dataset, method, variant)
    score_path = paths["score"]
    key = _key(dataset, method, variant, "-", "score")
    if args.resume and _latest_ok(records, key, [score_path]):
        print(f"[{_now()}] SKIP {dataset}/{method}/{variant}/score", flush=True)
        return score_path
    print(f"[{_now()}] START {dataset}/{method}/{variant}/score", flush=True)
    t0 = time.perf_counter()
    result = _compute_variant_result(variant, encoder_state, layout, bundles, cache)
    elapsed = float(time.perf_counter() - t0)
    payload = {
        "schema_version": 1,
        "dataset": dataset,
        "backbone": method,
        "method": variant,
        "score_source": result.get("meta", {}).get("score_source"),
        "scores": score_payload(result["scores"]),
        "meta": {
            **dict(result.get("meta", {})),
            "score_variant": variant,
            "score_compute_sec": round(elapsed, 4),
            "uses_data_forward": False,
            "uses_federated_client_stats": True,
        },
    }
    _write_json(payload, score_path)
    rec = {
        "ts": _now(),
        "protocol_id": PROTOCOL_ID,
        "key": key,
        "stage": "score",
        "dataset": dataset,
        "method": method,
        "variant": variant,
        "allocation": "-",
        "status": "ok",
        "wall_sec": round(elapsed, 3),
        "score_json": _rel(score_path),
        "score_meta": payload["meta"],
    }
    _append_record(records, rec)
    print(
        f"[{_now()}] END {dataset}/{method}/{variant}/score wall={elapsed:.2f}s",
        flush=True,
    )
    return score_path


def _allocation_spec(name: str, args: argparse.Namespace) -> Dict[str, Any]:
    base = {
        "name": name,
        "mode": "load_balanced",
        "scale_target": "uniform",
        "branch_load_weight": float(args.branch_load_weight),
        "branch_count_weight": float(args.branch_count_weight),
        "branch_importance_weight": float(args.branch_importance_weight),
        "scale_load_weight": float(args.scale_load_weight),
        "scale_rate_weight": float(args.scale_rate_weight),
        "scale_min_share": args.scale_min_share,
        "scale_max_share": args.scale_max_share,
    }
    if name == "load_balanced":
        return base
    if name == "load_balanced_rate05":
        base["scale_rate_weight"] = 0.5
        return base
    if name == "load_balanced_rate10":
        base["scale_rate_weight"] = 1.0
        return base
    if name == "load_balanced_branch08":
        base["branch_load_weight"] = 0.8
        base["branch_count_weight"] = 0.2
        return base
    if name == "load_balanced_scalehalf":
        base["scale_load_weight"] = 0.5
        base["scale_rate_weight"] = 0.5
        return base
    if name == "load_balanced_demand":
        base["scale_target"] = "demand_weighted"
        return base
    if name == "parameter_constrained":
        return {
            "name": name,
            "mode": "parameter_constrained",
            "scale_target": "none",
            "branch_load_weight": 0.0,
            "branch_count_weight": 1.0,
            "branch_importance_weight": 0.0,
            "scale_load_weight": 0.0,
            "scale_rate_weight": 0.0,
            "scale_min_share": None,
            "scale_max_share": None,
        }
    raise ValueError(f"unknown allocation spec: {name}")


def _arm_paths(dataset: str, method: str, variant: str, allocation: str) -> Dict[str, Path]:
    stem = f"{variant}__{allocation}"
    arm_root = OUT_ROOT / "checkpoints" / dataset / method
    return {
        "plan": OUT_ROOT / "plans" / dataset / method / variant / f"{allocation}_plan.json",
        "pruned_encoder": arm_root / f"{stem}_encoder.pt",
        "pruned_full": arm_root / f"{stem}_full.pt",
        "stripped": OUT_ROOT / "stripped" / dataset / method / f"{stem}_pre_ft.pt",
        "log_dir": OUT_ROOT / "logs" / dataset / method / stem,
    }


def _summarize_plan(plan_path: Path) -> Dict[str, Any]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    load = plan.get("load_balance", {})
    per_scale_load = []
    for entry in plan.get("per_scale", []):
        per_scale_load.append(
            {
                "length": int(entry["length"]),
                "retained_slots": int(entry["retained_slots"]),
                "retained_branch_counts": entry.get("retained_branch_counts"),
                "deleted_branch_counts": entry.get("deleted_branch_counts"),
                "original_load": entry.get("original_load"),
                "retained_load": entry.get("retained_load"),
                "target_load_share": entry.get("target_load_share"),
                "actual_load_share": entry.get("actual_load_share"),
                "target_load_deviation": entry.get("target_load_deviation"),
            }
        )
    actual_shares = [
        float(v["actual_load_share"])
        for v in per_scale_load
        if v.get("actual_load_share") is not None
    ]
    return {
        "plan_method": plan.get("method"),
        "method_label": plan.get("method_label"),
        "allocation_mode": plan.get("allocation_mode"),
        "budget_metric": plan.get("budget_metric"),
        "budget_mode": plan.get("budget_mode"),
        "total_parameters": int(plan.get("total_parameters", plan["total_cost"])),
        "target_deleted_parameters": float(
            plan.get("target_deleted_parameters", plan["target_budget"])
        ),
        "actual_deleted_parameters": int(
            plan.get("actual_deleted_parameters", plan["actual_deleted_cost"])
        ),
        "abs_parameter_budget_error": float(plan.get("abs_parameter_budget_error", plan["abs_budget_error"])),
        "exact_budget_feasible": plan.get("exact_budget_feasible"),
        "actual_parameter_prune_rate": float(plan.get("actual_parameter_prune_rate", plan["actual_prune_rate"])),
        "original_slots": int(plan["original_slots"]),
        "retained_slots": int(plan["retained_slots"]),
        "deleted_slots": int(plan["deleted_slots"]),
        "retained_branch_totals": plan.get("retained_branch_totals"),
        "deleted_branch_totals": plan.get("deleted_branch_totals"),
        "load_balance": {
            key: load.get(key)
            for key in (
                "enabled",
                "target_mode",
                "series_length",
                "branch_load_coefficients",
                "target_load_sse_relative",
                "actual_share_sse",
                "max_actual_share_deviation",
                "actual_load_prune_rate",
                "share_bounds_satisfied",
                "share_violations",
            )
            if key in load
        },
        "actual_share_min": min(actual_shares) if actual_shares else None,
        "actual_share_max": max(actual_shares) if actual_shares else None,
        "per_scale_load": per_scale_load,
    }


def _prune_cmd(
    *,
    dataset: str,
    full_checkpoint: Path,
    score_json: Path,
    paths: Mapping[str, Path],
    spec: Mapping[str, Any],
    series_length: int,
    demand_json: Path | None,
    prune_rate: float,
    min_slots: int,
    budget_mode: str,
    method: str,
) -> List[str]:
    cmd = [
        PY,
        "-u",
        str(ROOT / "scripts" / "tools" / "prune_shapelet_scored.py"),
        "--dataset",
        dataset,
        "--load-state",
        str(full_checkpoint),
        "--score-json",
        str(score_json),
        "--prune-rate",
        str(prune_rate),
        "--min-slots-per-scale",
        str(min_slots),
        "--budget-mode",
        budget_mode,
        "--allocation-mode",
        str(spec["mode"]),
        "--plan-out",
        str(paths["plan"]),
        "--pruned-encoder-out",
        str(paths["pruned_encoder"]),
        "--force",
    ]
    if spec["mode"] == "load_balanced":
        cmd += [
            "--series-length",
            str(int(series_length)),
            "--scale-load-balance",
            str(spec["scale_target"]),
            "--branch-load-coeffs",
            str(spec.get("branch_load_coeffs", DEFAULT_BRANCH_LOAD_COEFFS)),
            "--branch-load-weight",
            str(float(spec["branch_load_weight"])),
            "--branch-count-weight",
            str(float(spec["branch_count_weight"])),
            "--branch-importance-weight",
            str(float(spec["branch_importance_weight"])),
            "--scale-load-weight",
            str(float(spec["scale_load_weight"])),
            "--scale-rate-weight",
            str(float(spec["scale_rate_weight"])),
        ]
        if demand_json is not None:
            cmd += ["--scale-demand-json", str(demand_json)]
        if spec.get("scale_min_share") is not None:
            cmd += ["--scale-min-share", str(float(spec["scale_min_share"]))]
        if spec.get("scale_max_share") is not None:
            cmd += ["--scale-max-share", str(float(spec["scale_max_share"]))]
    if method == "fedu2":
        cmd += ["--pruned-full-out", str(paths["pruned_full"])]
    return cmd


def _run_prune(
    *,
    dataset: str,
    method: str,
    variant: str,
    allocation: str,
    full_checkpoint: Path,
    score_json: Path,
    paths: Mapping[str, Path],
    spec: Mapping[str, Any],
    series_length: int,
    demand_json: Path | None,
    records: Dict[str, Dict[str, Any]],
    args: argparse.Namespace,
) -> bool:
    key = _key(dataset, method, variant, allocation, "prune")
    required = [paths["plan"], paths["pruned_encoder"]]
    if method == "fedu2":
        required.append(paths["pruned_full"])
    if args.resume and _latest_ok(records, key, required):
        print(f"[{_now()}] SKIP {dataset}/{method}/{variant}/{allocation}/prune", flush=True)
        return True
    paths["log_dir"].mkdir(parents=True, exist_ok=True)
    log_path = paths["log_dir"] / "prune.log"
    cmd = _prune_cmd(
        dataset=dataset,
        full_checkpoint=full_checkpoint,
        score_json=score_json,
        paths=paths,
        spec=spec,
        series_length=series_length,
        demand_json=demand_json,
        prune_rate=float(args.prune_rate),
        min_slots=int(args.min_slots_per_scale),
        budget_mode=str(args.budget_mode),
        method=method,
    )
    print(f"[{_now()}] START {dataset}/{method}/{variant}/{allocation}/prune", flush=True)
    rc, wall = _run_cmd(
        cmd,
        log_path=log_path,
        run_id=f"{dataset}_{method}_{variant}_{allocation}_prune_{int(time.time())}",
        gpu=int(args.gpu),
        client_gpus=str(args.client_gpus),
    )
    ok = rc == 0 and all(p.is_file() and p.stat().st_size > 0 for p in required)
    rec: Dict[str, Any] = {
        "ts": _now(),
        "protocol_id": PROTOCOL_ID,
        "key": key,
        "stage": "prune",
        "dataset": dataset,
        "method": method,
        "variant": variant,
        "allocation": allocation,
        "spec": dict(spec),
        "status": "ok" if ok else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall, 2),
        "log": _rel(log_path),
        "source_checkpoint": _rel(full_checkpoint),
        "score_json": _rel(score_json),
        "plan": _rel(paths["plan"]),
        "pruned_encoder": _rel(paths["pruned_encoder"]),
        "pruned_full": _rel(paths["pruned_full"]) if method == "fedu2" else None,
        "cmd": cmd,
        "error": None if ok else f"rc={rc}",
    }
    if ok:
        rec.update(_summarize_plan(paths["plan"]))
    _append_record(records, rec)
    _write_summary(records)
    print(
        f"[{_now()}] END {dataset}/{method}/{variant}/{allocation}/prune "
        f"status={rec['status']} wall={wall:.1f}s",
        flush=True,
    )
    return ok


def _run_ft(
    *,
    dataset: str,
    method: str,
    variant: str,
    allocation: str,
    paths: Mapping[str, Path],
    probe_config: Path,
    records: Dict[str, Dict[str, Any]],
    args: argparse.Namespace,
) -> bool:
    key = _key(dataset, method, variant, allocation, "ft")
    if args.resume and _latest_ok(records, key, [paths["stripped"]]):
        print(f"[{_now()}] SKIP {dataset}/{method}/{variant}/{allocation}/ft", flush=True)
        return True
    paths["log_dir"].mkdir(parents=True, exist_ok=True)
    paths["stripped"].parent.mkdir(parents=True, exist_ok=True)
    strip_log = paths["log_dir"] / "ft_strip.log"
    strip_cmd = d5._strip_cmd(paths["pruned_encoder"], paths["stripped"])
    rc_s, wall_s = _run_cmd(
        strip_cmd,
        log_path=strip_log,
        run_id=f"{dataset}_{method}_{variant}_{allocation}_strip_{int(time.time())}",
        gpu=int(args.gpu),
        client_gpus=str(args.client_gpus),
    )
    if rc_s != 0 or not paths["stripped"].is_file():
        rec = {
            "ts": _now(),
            "protocol_id": PROTOCOL_ID,
            "key": key,
            "stage": "ft",
            "dataset": dataset,
            "method": method,
            "variant": variant,
            "allocation": allocation,
            "status": "fail",
            "returncode": int(rc_s),
            "wall_sec": round(wall_s, 2),
            "strip_log": _rel(strip_log),
            "error": f"strip rc={rc_s}",
        }
        _append_record(records, rec)
        _write_summary(records)
        return False
    ft_log = paths["log_dir"] / "ft.log"
    desc = f"d5fp_{dataset}_{method}_{variant}_{allocation}_ft"
    ft_cmd = d5._ft_cmd(
        dataset=dataset,
        probe_config=probe_config,
        encoder_checkpoint=paths["stripped"],
        description=desc,
        plan=paths["plan"],
        gpu=int(args.gpu),
        client_gpus=str(args.client_gpus),
    )
    print(f"[{_now()}] START {dataset}/{method}/{variant}/{allocation}/ft", flush=True)
    rc, wall = _run_cmd(
        ft_cmd,
        log_path=ft_log,
        run_id=f"{dataset}_{method}_{variant}_{allocation}_ft_{int(time.time())}",
        gpu=int(args.gpu),
        client_gpus=str(args.client_gpus),
    )
    parsed = d5._parse_ft_log(ft_log) if ft_log.is_file() else {}
    ok = (
        rc == 0
        and parsed.get("ft1p_mean") is not None
        and parsed.get("ft5p_mean") is not None
        and parsed.get("ft100p_mean") is not None
    )
    rec = {
        "ts": _now(),
        "protocol_id": PROTOCOL_ID,
        "key": key,
        "stage": "ft",
        "dataset": dataset,
        "method": method,
        "variant": variant,
        "allocation": allocation,
        "status": "ok" if ok else "fail",
        "returncode": int(rc),
        "wall_sec": round(wall + wall_s, 2),
        "ft_wall_sec": round(wall, 2),
        "strip_wall_sec": round(wall_s, 2),
        "log": _rel(ft_log),
        "strip_log": _rel(strip_log),
        "source_checkpoint": _rel(paths["pruned_encoder"]),
        "prepared_encoder_checkpoint": _rel(paths["stripped"]),
        "plan": _rel(paths["plan"]),
        "description": desc,
        "cmd": ft_cmd,
        **parsed,
        "error": None if ok else f"rc={rc}",
    }
    _append_record(records, rec)
    _write_summary(records)
    print(
        f"[{_now()}] END {dataset}/{method}/{variant}/{allocation}/ft status={rec['status']} "
        f"wall={wall + wall_s:.1f}s "
        f"ft={rec.get('ft1p_mean')}/{rec.get('ft5p_mean')}/{rec.get('ft100p_mean')}",
        flush=True,
    )
    return ok


def _load_full_baselines() -> Dict[Tuple[str, str], Dict[str, Any]]:
    path = BASELINE_ROOT / "summary.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for rec in data.get("records", []):
        if rec.get("stage") == "full_r20_ft" and rec.get("status") == "ok":
            out[(str(rec["dataset"]), str(rec["method"]))] = rec
    return out


def _fmt3(value: Any) -> str:
    if value is None:
        return "-"
    return f"{float(value):.4f}"


def _fmt_ft(rec: Mapping[str, Any] | None) -> str:
    if not rec:
        return "-"
    return "/".join(
        _fmt3(rec.get(key)) for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean")
    )


def _fmt_delta(rec: Mapping[str, Any] | None, base: Mapping[str, Any] | None) -> str:
    if not rec or not base:
        return "-"
    parts = []
    for key in ("ft1p_mean", "ft5p_mean", "ft100p_mean"):
        if rec.get(key) is None or base.get(key) is None:
            parts.append("-")
        else:
            parts.append(f"{100.0 * (float(rec[key]) - float(base[key])):+.2f}pp")
    return "/".join(parts)


def _render_summary(records: Mapping[str, Mapping[str, Any]]) -> str:
    baselines = _load_full_baselines()
    arm_records: Dict[Tuple[str, str, str, str], Dict[str, Dict[str, Any]]] = {}
    for rec in records.values():
        key = (str(rec.get("dataset")), str(rec.get("method")), str(rec.get("variant")), str(rec.get("allocation")))
        arm_records.setdefault(key, {})[str(rec.get("stage"))] = rec
    arms = []
    for key, stages in arm_records.items():
        if "prune" not in stages and "ft" not in stages:
            continue
        arms.append((key, stages))
    arms.sort(
        key=lambda item: (
            DATASETS.index(item[0][0]) if item[0][0] in DATASETS else 99,
            BACKBONES.index(item[0][1]) if item[0][1] in BACKBONES else 99,
            item[0][2],
            item[0][3],
        )
    )
    ok_ft = sum(1 for _, stages in arms if stages.get("ft", {}).get("status") == "ok")
    fail_count = sum(1 for r in records.values() if r.get("status") == "fail")
    status = "DONE" if arms and ok_ft == len(arms) and fail_count == 0 else "RUNNING"
    lines = [
        "# Demo5 联邦无前向 Shapelet 剪枝实验",
        "",
        f"- 更新：{_now()}",
        f"- 状态：{status}",
        f"- 进度：arms {ok_ft}/{len(arms)}；stages {len(records)}（fail={fail_count}）",
        "- 协议：复用 Demo5 的 20r full checkpoint；K=10，α=0.1，seed=42，batch=32；剪枝后直接冻结 encoder 做 FT 1%/5%/100% 线性探针（3 seeds，val_split=0.2，max_epoch=200）。",
        f"- 剪枝：目标实际参数剪枝率 `p={PRUNE_RATE}`，`c_i=D*L_i`，`min_slots_per_scale={MIN_SLOTS_PER_SCALE}`，预算模式 `{BUDGET_MODE}`。",
        "- 评分：SAX motif 由客户端本地数据挖掘并上传紧凑词统计/局部评分摘要，服务端聚合与决策；参数幅度评分只读 Shapelet 参数，不跑 encoder 前向。",
        "- 负载均衡：`load_balanced` 使用 `kappa_b * D * L * (T-L+1)` 作为计算/显存代理，其中默认 `kappa=(EU=1.0, CO=0.6, CC=0.5)`；在满足实际参数预算后最小化各尺度保留负载相对目标份额的偏差。",
        "- 实时状态：`result/demo5_federated_pruning/status.jsonl`。",
        "",
        "## 1. 精度对比",
        "",
        "数值顺序：`FT 1% / 5% / 100%`；Δ 相对同 dataset/backbone 的 `Full@20`（单位 pp）。",
        "",
        "| Dataset | Backbone | Score | Allocation | Full@20 | Arm FT | Δ vs Full@20 |",
        "|---|---|---|---|---|---|---|",
    ]
    for (dataset, method, variant, allocation), stages in arms:
        full = baselines.get((dataset, method))
        ft = stages.get("ft") if stages.get("ft", {}).get("status") == "ok" else None
        lines.append(
            f"| {dataset} | {method} | {variant} | {allocation} | {_fmt_ft(full)} | "
            f"{_fmt_ft(ft)} | {_fmt_delta(ft, full)} |"
        )
    if not arms:
        lines.append("| - | - | - | - | - | - | - |")
    lines += [
        "",
        "## 2. 结构预算与全局负载",
        "",
        "| Dataset | Backbone | Score | Allocation | Retained | Cost prune | Budget err | EU/CO/CC deleted | Load share min–max | Max dev | Share SSE |",
        "|---|---|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for (dataset, method, variant, allocation), stages in arms:
        prune = stages.get("prune") if stages.get("prune", {}).get("status") == "ok" else None
        if not prune:
            lines.append(f"| {dataset} | {method} | {variant} | {allocation} | - | - | - | - | - | - | - |")
            continue
        del_tot = prune.get("deleted_branch_totals") or {}
        del_text = "/".join(str(del_tot.get(branch, "-")) for branch in ("eu", "co", "cc"))
        lb = prune.get("load_balance") or {}
        share_text = "-"
        if prune.get("actual_share_min") is not None:
            share_text = f"{float(prune['actual_share_min']):.3f}–{float(prune['actual_share_max']):.3f}"
        lines.append(
            f"| {dataset} | {method} | {variant} | {allocation} | "
            f"{prune.get('retained_slots')}/{prune.get('original_slots')} | "
            f"{_fmt3(prune.get('actual_parameter_prune_rate'))} | "
            f"{prune.get('abs_parameter_budget_error')} | {del_text} | {share_text} | "
            f"{_fmt3(lb.get('max_actual_share_deviation'))} | {_fmt3(lb.get('actual_share_sse'))} |"
        )
    if not arms:
        lines.append("| - | - | - | - | - | - | - | - | - | - | - |")
    lines += [
        "",
        "## 3. 每尺度负载明细（最新完成臂）",
        "",
    ]
    detailed = [item for item in arms if item[1].get("prune", {}).get("status") == "ok"]
    if detailed:
        dataset, method, variant, allocation = detailed[-1][0]
        prune = detailed[-1][1]["prune"]
        rows = prune.get("per_scale_load") or []
        lines += [
            f"当前展示：`{dataset}/{method}/{variant}/{allocation}`。括号顺序为 `EU/CO/CC`。",
            "",
            "| Scale L | Retained slots | Deleted branches | Target share | Actual share | Retained load |",
            "|---:|---:|---|---:|---:|---:|",
        ]
        for row in rows:
            del_counts = row.get("deleted_branch_counts") or {}
            del_text = "/".join(str(del_counts.get(b, "-")) for b in ("eu", "co", "cc"))
            lines.append(
                f"| {row['length']} | {row['retained_slots']} | {del_text} | "
                f"{_fmt3(row.get('target_load_share'))} | {_fmt3(row.get('actual_load_share'))} | "
                f"{_fmt3(row.get('retained_load'))} |"
            )
    else:
        lines.append("- 尚无完成的 prune 阶段。")
    lines += [
        "",
        "## 4. 产物",
        "",
        f"- 状态流水：`{_rel(OUT_ROOT / 'status.jsonl')}`",
        f"- 汇总 JSON：`{_rel(OUT_ROOT / 'summary.json')}`",
        f"- 联邦 bank：`{_rel(OUT_ROOT / 'federated_banks')}`",
        f"- 评分 JSON：`{_rel(OUT_ROOT / 'scores')}`",
        f"- 剪枝计划：`{_rel(OUT_ROOT / 'plans')}`",
        f"- 日志与权重：`{_rel(OUT_ROOT / 'logs')}`、`{_rel(OUT_ROOT / 'checkpoints')}`",
        "",
    ]
    return "\n".join(lines)


def _write_summary(records: Mapping[str, Mapping[str, Any]]) -> None:
    text = _render_summary(records)
    DATA_MD.write_text(text, encoding="utf-8")
    DOCS_MD.write_text(text, encoding="utf-8")
    (OUT_ROOT / "summary.md").write_text(text, encoding="utf-8")
    payload = {
        "updated_at": _now(),
        "protocol_id": PROTOCOL_ID,
        "protocol": {
            "datasets": list(DATASETS),
            "backbones": list(BACKBONES),
            "num_clients": NUM_CLIENTS,
            "alpha": ALPHA,
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "prune_rate": PRUNE_RATE,
            "min_slots_per_scale": MIN_SLOTS_PER_SCALE,
            "budget_mode": BUDGET_MODE,
            "ft_ratios": FT_RATIOS,
            "ft_seeds": FT_SEEDS,
        },
        "records": list(records.values()),
    }
    _write_json(payload, OUT_ROOT / "summary.json")


def _demand_json(dataset: str, bundles: Mapping[str, Any], allocation: str) -> Path | None:
    if allocation != "load_balanced_demand":
        return None
    profile = bundles.get("scale_profile", {})
    demand = {int(k): float(v.get("demand", 1.0)) for k, v in profile.items()}
    path = OUT_ROOT / "federated_banks" / dataset / "scale_demand.json"
    _write_json({str(k): v for k, v in demand.items()}, path)
    return path


def main() -> int:
    global OUT_ROOT, DATA_MD, DOCS_MD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--backbones", default=",".join(BACKBONES))
    parser.add_argument("--variants", default=",".join(DEFAULT_VARIANTS))
    parser.add_argument("--allocations", default=",".join(DEFAULT_ALLOCATIONS))
    parser.add_argument("--max-windows", type=int, default=SAX_MAX_WINDOWS)
    parser.add_argument("--alphabet", type=int, default=SAX_ALPHABET)
    parser.add_argument("--sax-segments", type=int, default=SAX_SEGMENTS)
    parser.add_argument("--max-motifs", type=int, default=SAX_MAX_MOTIFS)
    parser.add_argument("--min-word-count", type=int, default=SAX_MIN_WORD_COUNT)
    parser.add_argument("--prune-rate", type=float, default=PRUNE_RATE)
    parser.add_argument("--min-slots-per-scale", type=int, default=MIN_SLOTS_PER_SCALE)
    parser.add_argument("--budget-mode", choices=["closest", "at_most"], default=BUDGET_MODE)
    parser.add_argument("--branch-load-coeffs", default=DEFAULT_BRANCH_LOAD_COEFFS)
    parser.add_argument("--branch-load-weight", type=float, default=0.5)
    parser.add_argument("--branch-count-weight", type=float, default=0.5)
    parser.add_argument("--branch-importance-weight", type=float, default=0.1)
    parser.add_argument("--scale-load-weight", type=float, default=1.0)
    parser.add_argument("--scale-rate-weight", type=float, default=0.0)
    parser.add_argument("--scale-min-share", type=float, default=None)
    parser.add_argument("--scale-max-share", type=float, default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--client-gpus", default="0")
    parser.add_argument("--tag", default="", help="Optional subdirectory tag for isolated experiments")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    if args.tag:
        tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(args.tag)).strip("_")
        if not tag:
            raise SystemExit("invalid --tag")
        OUT_ROOT = OUT_ROOT / tag
        DATA_MD = DATA_MD.with_name(f"{DATA_MD.stem}_{tag}{DATA_MD.suffix}")
        DOCS_MD = DOCS_MD.with_name(f"{DOCS_MD.stem}_{tag}{DOCS_MD.suffix}")
    args.resume = not bool(args.no_resume)
    datasets = [v.strip() for v in args.datasets.split(",") if v.strip()]
    backbones = [v.strip() for v in args.backbones.split(",") if v.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    allocations = [v.strip() for v in args.allocations.split(",") if v.strip()]
    for dataset in datasets:
        if dataset not in DATASETS:
            raise SystemExit(f"unsupported dataset: {dataset}")
    for backbone in backbones:
        if backbone not in BACKBONES:
            raise SystemExit(f"unsupported backbone: {backbone}")
    specs = {name: _allocation_spec(name, args) for name in allocations}

    _ensure_dirs()
    _prepare_configs(datasets)
    records = _load_records()
    _write_summary(records)
    for dataset in datasets:
        arms_needed = []
        for backbone in backbones:
            for variant in variants:
                for allocation in allocations:
                    paths = _arm_paths(dataset, backbone, variant, allocation)
                    required = [paths["plan"], paths["pruned_encoder"], paths["stripped"]]
                    if backbone == "fedu2":
                        required.append(paths["pruned_full"])
                    prune_files = [paths["plan"], paths["pruned_encoder"]]
                    if backbone == "fedu2":
                        prune_files.append(paths["pruned_full"])
                    if not (
                        args.resume
                        and _latest_ok(
                            records,
                            _key(dataset, backbone, variant, allocation, "prune"),
                            prune_files,
                        )
                        and _latest_ok(
                            records,
                            _key(dataset, backbone, variant, allocation, "ft"),
                            [paths["stripped"]],
                        )
                    ):
                        arms_needed.append((backbone, variant, allocation))
        if args.resume and not arms_needed:
            print(f"[{_now()}] SKIP dataset {dataset}: all arms complete", flush=True)
            continue
        data = _load_client_data(dataset)
        print(
            f"[{_now()}] LOADED {dataset}: X_fed={len(data['client_Xs'])} clients "
            f"sizes={data['client_sizes']} T={data['series_length']}",
            flush=True,
        )
        probe_config = OUT_ROOT / "configs" / f"cfg_{dataset}_probe.yml"
        checkpoint_info = {
            backbone: _load_checkpoint(dataset, backbone) for backbone in backbones
        }
        first_backbone = backbones[0]
        first_layout = checkpoint_info[first_backbone][2]
        bundle_info = _build_or_load_bundles(
            data,
            first_layout,
            max_windows=int(args.max_windows),
            max_motifs=int(args.max_motifs),
            min_word_count=int(args.min_word_count),
            alphabet=int(args.alphabet),
            sax_segments=int(args.sax_segments),
            resume=bool(args.resume),
            records=records,
        )
        bundles = bundle_info["bundles"]
        for backbone in backbones:
            full_checkpoint, encoder_state, layout = checkpoint_info[backbone]
            if [int(v) for v in layout["scale_lengths"]] != [
                int(v) for v in first_layout["scale_lengths"]
            ]:
                raise RuntimeError(f"{dataset}: backbone layouts differ between {first_backbone} and {backbone}")
            if [int(v) for v in layout["scale_lengths"]] and int(data["series_length"]) < max(layout["scale_lengths"]):
                raise RuntimeError(
                    f"{dataset}: series length {data['series_length']} < max scale {max(layout['scale_lengths'])}"
                )
            score_cache: Dict[str, Dict[str, Any]] = {}
            for variant in variants:
                try:
                    score_json = _prepare_score(
                        dataset,
                        backbone,
                        variant,
                        encoder_state,
                        layout,
                        bundles,
                        score_cache,
                        records,
                        args,
                    )
                except Exception as exc:
                    rec = {
                        "ts": _now(),
                        "protocol_id": PROTOCOL_ID,
                        "key": _key(dataset, backbone, variant, "-", "score"),
                        "stage": "score",
                        "dataset": dataset,
                        "method": backbone,
                        "variant": variant,
                        "allocation": "-",
                        "status": "fail",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    _append_record(records, rec)
                    _write_summary(records)
                    print(f"[{_now()}] FAIL score {dataset}/{backbone}/{variant}: {exc}", flush=True)
                    continue
                for allocation in allocations:
                    spec = dict(specs[allocation])
                    spec["branch_load_coeffs"] = str(args.branch_load_coeffs)
                    paths = _arm_paths(dataset, backbone, variant, allocation)
                    demand_json = _demand_json(dataset, bundles, allocation)
                    if not _run_prune(
                        dataset=dataset,
                        method=backbone,
                        variant=variant,
                        allocation=allocation,
                        full_checkpoint=full_checkpoint,
                        score_json=score_json,
                        paths=paths,
                        spec=spec,
                        series_length=int(data["series_length"]),
                        demand_json=demand_json,
                        records=records,
                        args=args,
                    ):
                        continue
                    _run_ft(
                        dataset=dataset,
                        method=backbone,
                        variant=variant,
                        allocation=allocation,
                        paths=paths,
                        probe_config=probe_config,
                        records=records,
                        args=args,
                    )
    _write_summary(records)
    failures = [r for r in records.values() if r.get("status") == "fail"]
    print(f"[{_now()}] SUMMARY {len(records)} records, failures={len(failures)}", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

