# -*- coding: utf-8 -*-
"""One-shot patcher: capacity active-slot compute in blocks.py."""
from pathlib import Path

path = Path(__file__).resolve().parents[2] / "blocks.py"
text = path.read_text(encoding="utf-8")

old_imp = "from torch import nn\n"
new_imp = "from torch import nn\nimport torch.nn.functional as F\n"
if "import torch.nn.functional as F" not in text:
    text = text.replace(old_imp, new_imp, 1)

needle = '''_EUCLID_CDIST_MODE = (
    "use_mm_for_euclid_dist"
    if os.environ.get("FEDCSL_EUCLID_MM", "0").strip().lower() in {"1", "true", "yes", "on"}
    else "donot_use_mm_for_euclid_dist"
)
'''
insert = needle + '''
# capacity 槽位计算：active=只算前缀活跃槽再零填充；mask=旧路径全算再掩码
_CAPACITY_SLOT_COMPUTE = os.environ.get("FEDCSL_CAPACITY_SLOT_COMPUTE", "active").strip().lower()
'''
if "_CAPACITY_SLOT_COMPUTE" not in text:
    text = text.replace(needle, insert, 1)

eu_old = '''    def forward(self, x, masking=False):
        # ---- per-block forward memory profiling (MAST-style, device-local) ----
        if self.to_cuda and not self._peak_mem_measured:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            pre_mem = torch.cuda.memory_allocated(self.device)

        # unfold time series to emulate sliding window
        x = x.unfold(2, self.shapelets_size, 1).contiguous()

        # Record retained activation: unfold output, saved by cdist backward
        if self.to_cuda and not self._peak_mem_measured:
            self._retained_activation_bytes = x.numel() * x.element_size()

        # calculate euclidean distance
        x = torch.cdist(x, self.shapelets, p=2, compute_mode=_EUCLID_CDIST_MODE)

        # add up the distances of the channels in case of
        # multivariate time series
        x = torch.sum(x, dim=1, keepdim=True).transpose(2, 3)

        # hard min compared to soft-min from the paper
        x, _ = torch.min(x, 3)

        # ---- finalise forward memory measurement ----
        if self.to_cuda and not self._peak_mem_measured:
            torch.cuda.synchronize(self.device)
            self._peak_mem_delta_bytes = max(
                int(torch.cuda.max_memory_allocated(self.device) - pre_mem), 0
            )
            self._peak_mem_measured = True

        return x
'''

eu_new = '''    def forward(self, x, masking=False, n_active=None):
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
'''
if eu_old not in text:
    raise SystemExit("eu_old not found")
text = text.replace(eu_old, eu_new, 1)

co_old = '''    def forward(self, x, masking=False):
        # ---- per-block forward memory profiling ----
        if self.to_cuda and not self._peak_mem_measured:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            pre_mem = torch.cuda.memory_allocated(self.device)

        x = x.unfold(2, self.shapelets_size, 1).contiguous()

        # Record retained activation: unfold output, saved by matmul backward
        if self.to_cuda and not self._peak_mem_measured:
            self._retained_activation_bytes = x.numel() * x.element_size()

        x = x / x.norm(p=2, dim=3, keepdim=True).clamp(min=1e-8)

        shapelets_norm = (self.shapelets / self.shapelets.norm(p=2, dim=2, keepdim=True).clamp(min=1e-8))
        x = torch.matmul(x, shapelets_norm.transpose(1, 2))

        gap_score_vector,gap_score = compute_gap_scores(x)

        n_dims = x.shape[1]
        x = torch.sum(x, dim=1, keepdim=True).transpose(2, 3) / n_dims

        x = self.relu(x)
        x, _ = torch.max(x, 3)

        # ---- finalise forward memory measurement ----
        if self.to_cuda and not self._peak_mem_measured:
            torch.cuda.synchronize(self.device)
            self._peak_mem_delta_bytes = max(
                int(torch.cuda.max_memory_allocated(self.device) - pre_mem), 0
            )
            self._peak_mem_measured = True

        return x
'''

co_new = '''    def forward(self, x, masking=False, n_active=None):
        # ---- per-block forward memory profiling ----
        if self.to_cuda and not self._peak_mem_measured:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            pre_mem = torch.cuda.memory_allocated(self.device)

        k = self.num_shapelets if n_active is None else int(n_active)
        k = max(0, min(k, self.num_shapelets))
        if k == 0:
            return x.new_zeros(x.shape[0], 1, self.num_shapelets)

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
'''
if co_old not in text:
    raise SystemExit("co_old not found")
text = text.replace(co_old, co_new, 1)

cc_old = '''    def forward(self, x, masking=False):
        # ---- per-block forward memory profiling ----
        if self.to_cuda and not self._peak_mem_measured:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            pre_mem = torch.cuda.memory_allocated(self.device)

        x = self.shapelets(x)

        # Record retained activation: Conv1d output, saved by max backward
        if self.to_cuda and not self._peak_mem_measured:
            self._retained_activation_bytes = x.numel() * x.element_size()

        if masking:
            mask = generate_binomial_mask(x.shape, device=x.device)
            x *= mask
        x, _ = torch.max(x, 2, keepdim=True)

        # ---- finalise forward memory measurement ----
        if self.to_cuda and not self._peak_mem_measured:
            torch.cuda.synchronize(self.device)
            self._peak_mem_delta_bytes = max(
                int(torch.cuda.max_memory_allocated(self.device) - pre_mem), 0
            )
            self._peak_mem_measured = True

        return x.transpose(2, 1)
'''

cc_new = '''    def forward(self, x, masking=False, n_active=None):
        # ---- per-block forward memory profiling ----
        if self.to_cuda and not self._peak_mem_measured:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            pre_mem = torch.cuda.memory_allocated(self.device)

        k = self.num_shapelets if n_active is None else int(n_active)
        k = max(0, min(k, self.num_shapelets))
        if k == 0:
            return x.new_zeros(x.shape[0], 1, self.num_shapelets)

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
'''
if cc_old not in text:
    raise SystemExit("cc_old not found")
text = text.replace(cc_old, cc_new, 1)

wrap_old = '''    def _wrap_block_call(self, block, x, masking):
        """Call block optionally wrapped with BW profiling autograd.Function nodes."""
        if getattr(self, '_bw_profiling_enabled', False):
            x_in = _BwRangeIn.apply(x, block)
            block_out = block(x_in, masking)
            return _BwRangeOut.apply(block_out, block)
        else:
            return block(x, masking)
'''
wrap_new = '''    def _wrap_block_call(self, block, x, masking, n_active=None):
        """Call block optionally wrapped with BW profiling autograd.Function nodes."""
        if getattr(self, '_bw_profiling_enabled', False):
            x_in = _BwRangeIn.apply(x, block)
            block_out = block(x_in, masking, n_active=n_active)
            return _BwRangeOut.apply(block_out, block)
        else:
            return block(x, masking, n_active=n_active)
'''
if wrap_old not in text:
    raise SystemExit("wrap_old not found")
text = text.replace(wrap_old, wrap_new, 1)

fs_old = '''    def forward_subset(self, x, scale_indices, masking=False):
        parts = []
        for si in scale_indices:
            si = int(si)
            if self.dist_measure == 'mix':
                base = si * 3
                block_indices = range(base, base + 3)
            else:
                block_indices = [si]
            for idx in block_indices:
                block = self.blocks[idx]
                if self.checkpoint and self.dist_measure != 'cross-correlation':
                    parts.append(checkpoint(block, x, masking))
                else:
                    parts.append(self._wrap_block_call(block, x, masking))
        return torch.cat(parts, dim=2)
'''
fs_new = '''    def forward_subset(self, x, scale_indices, masking=False, active_widths=None):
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
                    # checkpoint 位置参数：(x, masking, n_active)
                    parts.append(checkpoint(block, x, masking, n_active))
                else:
                    parts.append(self._wrap_block_call(block, x, masking, n_active=n_active))
        return torch.cat(parts, dim=2)
'''
if fs_old not in text:
    raise SystemExit("fs_old not found")
text = text.replace(fs_old, fs_new, 1)

enc_old = '''        scales_int = [int(s) for s in selected_scales]
        sd = self.shapelets_size_and_len

        eu_raw = torch.squeeze(self.shapelets_euclidean.forward_subset(x, scales_int, masking), 1)
        co_raw = torch.squeeze(self.shapelets_cosine.forward_subset(x, scales_int, masking), 1)
        cc_raw = torch.squeeze(self.shapelets_cross_correlation.forward_subset(x, scales_int, masking), 1)

        if slot_masks is None:
            eu_ln = torch.nn.functional.layer_norm(eu_raw, (eu_raw.shape[1],))
            co_ln = torch.nn.functional.layer_norm(co_raw, (co_raw.shape[1],))
            cc_ln = torch.nn.functional.layer_norm(cc_raw, (cc_raw.shape[1],))
        else:
            eu_m, co_m, cc_m = self._branch_active_masks(scales_int, slot_masks, eu_raw.device)
            eu_ln = _masked_layer_norm(eu_raw, eu_m)
            co_ln = _masked_layer_norm(co_raw, co_m)
            cc_ln = _masked_layer_norm(cc_raw, cc_m)
'''

enc_new = '''        scales_int = [int(s) for s in selected_scales]
        sd = self.shapelets_size_and_len

        eu_widths = co_widths = cc_widths = None
        use_active = (
            slot_masks is not None
            and _CAPACITY_SLOT_COMPUTE in {"active", "1", "true", "yes", "on"}
        )
        if use_active:
            dims = list(self.shapelets_size_and_len.values())
            eu_widths, co_widths, cc_widths = [], [], []
            for si in scales_int:
                num = int(dims[int(si)])
                caps = (num // 3, num // 3, num - 2 * (num // 3))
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
'''
if enc_old not in text:
    raise SystemExit("enc_old not found")
text = text.replace(enc_old, enc_new, 1)

path.write_text(text, encoding="utf-8")
print("patched", path)
print("n_active mentions", text.count("n_active"))
