"""顺序训练器：对应 FL-bench ``src/utils/trainer.py`` 中非并行分支的行为。

FL-bench 的 ``FLbenchTrainer`` 把多个客户端按 Ray / 线程并行起来。本仓库不需要并行，
保留顺序行为即可；接口上暴露 ``train(selected_clients) -> OrderedDict[cid, package]``
与 ``test`` 占位方法，使 ``scaffold.py`` / ``fedproto.py`` 完全不修改仍可工作。
"""
from __future__ import annotations

import os
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Sequence


def _ssl_mem_log_enabled() -> bool:
    return os.environ.get("SSL_MEM_LOG", "").strip() == "1"


class SequentialTrainer:
    """顺序执行客户端训练，保持与 FL-bench 相同的 ``client_packages`` 返回结构。"""

    def __init__(self, server, clients: Sequence) -> None:
        self.server = server
        self.clients = list(clients)

    def train(self, selected_clients: Iterable[int] | None = None) -> "OrderedDict[int, Dict[str, Any]]":
        if selected_clients is None:
            selected_clients = self.server.selected_clients
        out: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()
        mem_log = _ssl_mem_log_enabled()
        peaks_mb = []
        for cid in selected_clients:
            if mem_log and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            server_package = self.server.package(cid)
            client_package = self.clients[cid].train(server_package)
            if mem_log and torch.cuda.is_available():
                torch.cuda.synchronize()
                peaks_mb.append(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
            out[int(cid)] = client_package
            # 与 FL-bench FLbenchTrainer 同步行为：把 client 的 personal/optimizer/lr 状态
            # 回写 server，保证下一轮 server.package(cid) 能下发正确的个性化参数。
            if hasattr(self.server, "clients_personal_model_params"):
                self.server.clients_personal_model_params.setdefault(int(cid), OrderedDict()).update(
                    client_package.get("personal_model_params", {}) or {}
                )
            if hasattr(self.server, "client_optimizer_states"):
                self.server.client_optimizer_states[int(cid)] = client_package.get("optimizer_state", {})
            if hasattr(self.server, "client_lr_scheduler_states"):
                self.server.client_lr_scheduler_states[int(cid)] = client_package.get("lr_scheduler_state", {})
        if mem_log and peaks_mb:
            _mean = sum(peaks_mb) / len(peaks_mb)
            _max = max(peaks_mb)
            _round = getattr(self.server, "current_epoch", None)
            print(
                f"[ssl-mem] round={_round} n_clients={len(peaks_mb)} "
                f"mean_client_peak={_mean:.1f}MB round_max={_max:.1f}MB",
                flush=True,
            )
        return out

    def test(self, clients: Iterable[int] | None = None, results: dict | None = None) -> None:  # pragma: no cover
        # 未使用：FedCSL 的全局 SVC 评估由 runner 统一处理，不走 FL-bench 子集评估路径。
        return None


try:  # 延迟导入 torch：仅显存日志路径需要
    import torch  # noqa: E402
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
