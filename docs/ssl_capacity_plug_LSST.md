# SSL × capacity prune plug（LSST）

驱动：`scripts/run_ssl_capacity_plug_lsst.py`
结果：`data/ssl_capacity_plug_LSST.md`
日志：`result/ssl_capacity_plug_lsst/`

容量剪枝作为可插拔模块：对共享 shapelet encoder 按 discovery CSV 收窄槽位，
再接到 FedBYOL / FedU2 / Orchestra；表内同时放入 FedCSL（原生 slot-mask）作对照。
