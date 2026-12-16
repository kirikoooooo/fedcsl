# FedCSL Dashboard

轻量 Web 控制台，对齐论文流程：hetero 分区 → SCALA / SAX-prune 可视化 → 预训练 / 微调；并支持私有数据集上传做分区与 SAX 演示。

主要能力：

1. **论文流程实验页**：Dirichlet 分区校准、SAX 槽预算、真实预训练子进程与 FT。
2. **SAX capacity**：按尺度长度展示挖掘槽分布（均值柱、客户端总量、单客户端 plan + heatmap）。
3. **私有数据**：ZIP（`X_train.npy`/`y_train.npy`）或 CSV/TSV 上传；用于分区 / SAX；GPU 预训练仍走内置数据集名。
4. **系统**：`nvidia-smi` GPU 监控；旧版控制台见 `/legacy`。

---

## 安装

```bash
# 推荐在 CSL conda 环境
pip install -r dashboard/requirements.txt
```

## 启动

```bash
# 在项目根目录执行（推荐）
python -m dashboard.app --host 127.0.0.1 --port 8765

# 或
cd dashboard && python app.py --host 127.0.0.1 --port 8765
```

浏览器打开 <http://localhost:8765>

> 远程：`--host 0.0.0.0` 后，本地 `ssh -L 8765:localhost:8765 <user>@<server>`。

SAX Discover 粗估：小数据集约 30–90s，UEA 长序列约 1–3min（结果有进程内缓存）。

## 目录说明

```
dashboard/
├── app.py               # FastAPI 主程序
├── sax_capacity.py      # SAX 挖掘 + 槽预算 JSON
├── private_data.py      # 私有上传 / 分区加载
├── training.py          # 分区校准与训练辅助
├── requirements.txt
├── static/
│   └── index.html       # 单页前端（无需构建）
├── uploads/             # 私有数据集落盘
├── runs.json            # 任务记录
└── logs/                # 任务日志
```

## API 速览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/datasets` | 内置 + 私有数据集列表 |
| POST | `/api/datasets/upload` | 私有 ZIP/CSV 上传（multipart） |
| POST | `/api/sax/discover` | SAX motif → 槽/长度分布 |
| GET | `/api/gpus` | nvidia-smi 状态 |
| GET | `/api/scripts` | 扫描可启动脚本 |
| GET/PUT | `/api/configs` … | YAML 读写 |
| POST | `/api/runs` | 启动脚本 |
| GET | `/api/runs/{id}/log` | 日志尾 |
| POST | `/api/runs/{id}/stop` | 终止任务 |

## 安全

- **无鉴权**：默认监听本机 127.0.0.1；如需暴露公网请自行加反向代理 + 鉴权。
- 脚本启动路径强制限制在项目根下，禁止目录穿越。
