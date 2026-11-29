# 飞书驱动的 CICD 闭环设计（Feishu × Agent × Jenkins）

> 版本：v1 设计稿（2026-10-25）
> 状态：**仅设计，未实现**
> 关联文档：`docs/jenkins_dashboard_cicd.md`（现有 Jenkins 部署链路）

---

## 1. 目标与范围

### 1.1 目标

构建一个以飞书群为唯一交互入口的 CICD 闭环：

```
开发者在飞书群 @机器人 描述需求
   → Agent 修改代码 → 提交 → 推送
   → Jenkins 定时检测到新提交 → 部署 dashboard
   → 飞书群收到「构建开始」和「构建完成/失败」两条消息
```

### 1.2 本期范围

| 能力 | 是否本期 |
|---|---|
| Jenkins 构建开始/结束消息推送飞书群（msg1/msg2） | ✅ |
| 飞书群 @机器人 触发 Agent 改代码 | ✅ |
| Agent 改完后自动 commit + push，失败回报飞书 | ✅ |
| 依赖现有 Jenkins 轮询检测并部署 | ✅（无需改造 watcher） |
| 群内卡片按钮（批准/回滚/重试） | ⏳ 预留 |
| 多仓库 / 多分支 | ❌ 不做（固定 `feat/muti-routine`） |

### 1.3 非目标

- 不做多人并行改码（Agent 任务**串行**执行，避免 git 冲突）
- 不做公网暴露（Jenkins 仍只监听 127.0.0.1；飞书事件走**长连接**）
- 不做生产级多租户鉴权（单团队、单群、白名单制）

---

## 2. 现状与约束

现有链路（详见 `jenkins_dashboard_cicd.md`）：

```
GitHub(feat/muti-routine) ← git ls-remote ← Jenkins(容器, 127.0.0.1:8080, cron H/15)
        ↑                                            │ 写 /deploy/request.json
        │ 推送                                        ▼
   Agent(待建)                              本机 watcher(每分钟)
        │                                            │ git fetch + checkout dashboard/
        └──────────── 飞书群(待建) ←── 通知(待建) ────┴ 重启 dashboard(8765) + 健康检查
```

关键约束：

| 约束 | 影响 |
|---|---|
| Jenkins 只绑 `127.0.0.1`，无公网入口 | 飞书不能回调 Jenkins；通知必须**由我方主动调用飞书 API** |
| 本机可能处于 NAT 后 | 飞书事件订阅采用 **WebSocket 长连接**（无需公网 IP / 内网穿透） |
| `git` 全局代理 `127.0.0.1:7892` 已失效 | Agent 的所有 git 操作需 `-c http.proxy= -c https.proxy=` |
| 仓库分支 `feat/muti-routine` 是唯一部署源 | Agent 只允许推送该分支 |
| 工作区有大量未提交研究代码 | Agent 必须用**独立 worktree** 操作，绝不污染主工作区 |
| Jenkins 轮询周期 15 分钟 | 从 push 到构建开始最多 15 分钟；可选“立即触发”优化（见 §9.4） |

---

## 3. 总体架构

```mermaid
flowchart LR
  subgraph Feishu[飞书群]
    U[开发者]
    B1[自定义机器人<br/>Webhook 出站]
    B2[应用机器人<br/>事件订阅 入站]
  end

  subgraph Host[代码编辑服务器（本机）]
    NS[通知服务 notify_service<br/>:8781]
    AS[Agent 服务 agent_service<br/>WebSocket 长连接]
    W[Git worktree<br/>独立分支目录]
    DB[(任务状态<br/>SQLite)]
  end

  subgraph Jenkins[Jenkins 容器]
    P[dashboard-deploy 流水线]
  end

  subgraph Deploy[部署链路]
    GW[watcher 计划任务]
    D[dashboard :8765]
  end

  U -->|@机器人 修改需求| B2
  B2 -->|事件（长连接）| AS
  AS --> DB
  AS --> W
  AS -->|commit + push| GH[(GitHub)]
  AS -->|进度/结果卡片| B1
  B1 --> Feishu

  GH -->|git ls-remote 每15分钟| P
  P -->|构建开始/结束| NS
  NS -->|卡片| B1
  P -->|/deploy/request.json| GW
  GW --> D
  D -->|健康检查| GW
```

### 3.1 组件职责

| 组件 | 位置 | 职责 |
|---|---|---|
| **通知服务** `notify_service` | 本机常驻（FastAPI，:8781） | 接收 Jenkins 的构建事件 → 渲染飞书卡片 → 调飞书 API 发送；负责签名、重试、去重 |
| **Agent 服务** `agent_service` | 本机常驻（Python，长连接） | 订阅飞书群消息 → 解析指令 → 排队 → 调 Agent 改码 → 校验 → commit/push → 回帖 |
| **Agent 执行器** | 由 agent_service 调起 | 实际改码（如 Claude Code headless CLI 或内部 LLM 流程），在独立 worktree 内运行 |
| **Jenkins 流水线** | 容器 | 现有检测/部署逻辑 + 新增两个通知步骤（开始/结束） |
| **watcher** | 计划任务 | 保持不变 |

---

## 4. 飞书侧设计

### 4.1 机器人选择（两个机器人，职责分离）

| 机器人 | 类型 | 用途 | 关键配置 |
|---|---|---|---|
| **CICD 通知助手** | 群自定义机器人（Webhook） | 只负责**出站**：构建开始/结束卡片 | Webhook URL + 可选签名密钥；不接收消息 |
| **编码助手** | 企业自建应用机器人 | 负责**入站**：接收 @ 消息；也可出站回帖 | 开启「事件订阅-长连接」，订阅 `im.message.receive_v1`；权限：`im:message`、`im:message:send_as_bot`、`im:chat:readonly` |

> 也可合并为一个应用机器人（同时具备事件订阅与发消息能力），但分离后通知服务的权限面更小、故障互不影响。**推荐分离**。

### 4.2 群配置

- 新建群：`FedCSL CICD`
- 拉入两个机器人
- 固定 `chat_id`，写入配置（服务端只处理白名单 chat）
- 群公告写明指令格式与生效范围（见 §6）

### 4.3 需要的凭据（全部走环境变量/密钥文件，不入库）

| 变量 | 说明 |
|---|---|
| `FEISHU_WEBHOOK_URL` | 自定义机器人 Webhook |
| `FEISHU_WEBHOOK_SECRET` | Webhook 签名密钥（若开启） |
| `FEISHU_APP_ID` / `FEISHU_APP_SECRET` | 应用机器人（长连接鉴权 + 发消息） |
| `FEISHU_CHAT_ID` | 允许的群 ID |
| `FEISHU_ALLOWED_USERS` | 允许触发 Agent 的 user_open_id 列表 |

---

## 5. 消息设计（msg1 / msg2）

飞书消息统一使用**交互卡片（interactive card）**，便于后续加按钮和状态更新。

### 5.1 msg1：构建开始

触发时机：Jenkins 流水线检测到**新 commit** 并开始执行部署阶段时（即当前 `DetectAndDeploy` 判定有变更之后）。

```json
{
  "msg_type": "interactive",
  "card": {
    "header": {
      "template": "blue",
      "title": {"tag": "plain_text", "content": "🚀 构建开始 · FedCSL Dashboard"}
    },
    "elements": [
      {"tag": "div", "fields": [
        {"is_short": true, "text": {"tag": "lark_md", "content": "**提交**\n`{{commit_short}}`"}},
        {"is_short": true, "text": {"tag": "lark_md", "content": "**分支**\n`feat/muti-routine`"}},
        {"is_short": true, "text": {"tag": "lark_md", "content": "**来源**\n{{trigger_source}}"}},
        {"is_short": true, "text": {"tag": "lark_md", "content": "**构建号**\n#{{build_number}}"}}
      ]},
      {"tag": "div", "text": {"tag": "lark_md", "content": "**提交说明**\n{{commit_subject}}"}},
      {"tag": "action", "actions": [
        {"tag": "button", "text": {"tag": "plain_text", "content": "查看 Jenkins"},
         "url": "{{build_url}}", "type": "primary"}
      ]},
      {"tag": "note", "elements": [{"tag": "plain_text", "content": "{{timestamp}} · 本次变更将更新 dashboard 并重启服务"}]}
    ]
  }
}
```

### 5.2 msg2：构建完成 / 失败

```json
{
  "msg_type": "interactive",
  "card": {
    "header": {
      "template": "{{green_if_success_else_red}}",
      "title": {"tag": "plain_text", "content": "{{✅ 构建成功 | ❌ 构建失败}} · FedCSL Dashboard"}
    },
    "elements": [
      {"tag": "div", "fields": [
        {"is_short": true, "text": {"tag": "lark_md", "content": "**提交**\n`{{commit_short}}`"}},
        {"is_short": true, "text": {"tag": "lark_md", "content": "**耗时**\n{{duration}}s"}},
        {"is_short": true, "text": {"tag": "lark_md", "content": "**状态**\n{{status_text}}"}},
        {"is_short": true, "text": {"tag": "lark_md", "content": "**服务**\n{{dashboard_url}}"}}
      ]},
      {"tag": "div", "text": {"tag": "lark_md", "content": "**详情**\n{{description_or_error}}"}},
      {"tag": "action", "actions": [
        {"tag": "button", "text": {"tag": "plain_text", "content": "构建日志"}, "url": "{{build_url}}"},
        {"tag": "button", "text": {"tag": "plain_text", "content": "打开 Dashboard"}, "url": "http://localhost:8765/"}
      ]},
      {"tag": "note", "elements": [{"tag": "plain_text", "content": "{{timestamp}}"}]}
    ]
  }
}
```

**状态映射**

| Jenkins 结果 | 卡片颜色 | 标题 | 附加说明 |
|---|---|---|---|
| `SUCCESS` + `deployed` | green | ✅ 构建成功 | 含新 pid、部署耗时 |
| `SUCCESS` + `no_changes` | green（低饱和） | ✅ 构建成功（无文件变更） | 按策略仍重启 |
| `FAILURE` | red | ❌ 构建失败 | 附错误摘要（日志尾部 ≤ 20 行） |
| `NOT_BUILT` | grey，**不发送** | — | 轮询无更新，静默 |

### 5.3 消息关联

- 每条卡片都携带 `commit`、`build_number`，便于与 Agent 的回帖对应
- 后续可用 **卡片更新**（更新同一 `message_id`）替代“发两条消息”，但 v1 按需求分开发送 msg1/msg2

---

## 6. Agent 交互协议（入站）

### 6.1 指令格式

```
@编码助手 修改 <自然语言需求>
@编码助手 状态
@编码助手 停止            # 终止当前任务（仅发起人或管理员）
```

规则：
1. 必须 **@ 机器人**且消息来自白名单用户（`user_open_id` ∈ `FEISHU_ALLOWED_USERS`）
2. 必须位于白名单群（`chat_id`）
3. 指令前缀固定，其余为自然语言需求
4. 单条需求长度 ≤ 2000 字；超长拒绝并提示拆分

### 6.2 处理流程（Ack → 执行 → 回报）

```mermaid
sequenceDiagram
  participant U as 开发者(飞书)
  participant A as agent_service
  participant G as Agent执行器
  participant GH as GitHub
  participant J as Jenkins
  participant N as notify_service

  U->>A: @编码助手 修改 dashboard 增加 XXX
  A->>A: 鉴权/去重(消息ID)/入队
  A-->>U: 卡片「✅ 已受理 task#123，排队中」
  A->>A: 加锁，创建独立 worktree
  A->>G: 执行任务（超时 20 分钟）
  alt 成功
    G-->>A: 代码修改完成
    A->>A: 预检（语法/构建/lint/git diff 限额）
    A->>GH: commit + push（feat/muti-routine）
    A-->>U: 卡片「✅ 已推送 abc1234，等待 Jenkins 检测（≤15 分钟）」
    GH-->>J: 下一次 cron 轮询检测到新 commit
    J->>N: 构建开始事件
    N-->>U: msg1 🚀 构建开始
    J->>N: 构建结束事件
    N-->>U: msg2 ✅/❌ 构建结果
  else 失败（改码/校验/推送）
    A->>GH: 丢弃 worktree 改动
    A-->>U: 卡片「❌ task#123 失败」+ 错误摘要 + 日志路径
  end
```

### 6.3 Agent 执行环境（安全边界）

| 项 | 设计 |
|---|---|
| 工作目录 | **独立 git worktree**：`C:\agent\worktrees\<task_id>`，基于 `origin/feat/muti-routine` 新建临时分支 `agent/task-<id>` |
| 允许修改路径 | 默认全仓库可读；**写入白名单**：`dashboard/`、`docs/`、`scripts/`；禁止 `.git/`、`.env*`、`Jenkinsfile` 类敏感文件 |
| 变更规模上限 | ≤ 15 个文件、≤ 800 行 diff；超限则中止并回报（需人工拆分） |
| 预检 | Python 文件 `py_compile`；JS 提取后 `node --check`；`git diff --check`（空白错误） |
| 提交规范 | `agent: <需求摘要>` + `Co-Authored-By: Feishu Agent`；单任务单提交 |
| 推送 | 仅 `feat/muti-routine`；推送前 `git fetch` + 确认无并发新提交（否则 rebase 重试 1 次，仍失败则回报） |
| 并发 | **全局单任务锁**（SQLite 行锁 + 文件锁），同一时间只允许 1 个 Agent 任务 |
| 超时 | Agent 20 分钟；git 操作 5 分钟；超时强制终止进程组 |
| 审计 | 每个任务记录：需求原文、diff 摘要、commit、耗时、执行者 → `agent/logs/tasks.jsonl` |

> **默认不自动推送敏感变更**：若 diff 触及白名单外路径或规模超限，任务转为“待人工确认”状态，在飞书卡片中给出 diff 摘要与 approve/reject 按钮（按钮能力见 §10 预留）。

### 6.4 Agent 实现接口（不限定具体实现）

agent_service 通过子进程调用执行器，接口约定：

```bash
<AGENT_CMD> --task "<需求原文>" --cwd "<worktree>" --max-minutes 20 --json-out "<result.json>"
```

- `AGENT_CMD` 可配置为 Claude Code headless 模式（`claude -p ...`）或其他内部 agent
- `result.json` 约定字段：`{status, summary, changed_files[], notes, error}`
- 执行器 stdout 全量落盘，供失败排查

---

## 7. Jenkins 侧改造

### 7.1 流水线新增两个通知点

现有流水线（`init.groovy.d/01-create-pipeline-job.groovy` 内联定义）需要：

1. 在「检测到新提交、写部署请求之前」发送 **msg1**
2. 在构建结束（`post { always { ... } }`）发送 **msg2**
3. **通知失败绝不影响构建结果**（try/catch 包裹）

调用方式（Jenkins 容器 → 宿主机 notify_service）：

```bash
curl -sS --max-time 10 -X POST http://host.docker.internal:8781/api/build-event \
  -H 'Content-Type: application/json' \
  -d '{"event":"started","build_number":"$BUILD_NUMBER","commit":"$COMMIT_HASH",
       "commit_subject":"...","trigger":"cron","build_url":"$BUILD_URL"}'
```

> 容器到宿主机使用 `host.docker.internal`（Docker Desktop 默认支持，需在 §11 测试项中验证）。

### 7.2 事件负载（Jenkins → notify_service）

```json
{
  "event": "started | finished",
  "build_number": 57,
  "build_url": "http://localhost:8080/job/dashboard-deploy/57/",
  "commit": "ccf02dd...",
  "commit_subject": "feat(dashboard): ...",
  "trigger": "cron | agent",
  "status": "SUCCESS | FAILURE | NOT_BUILT",     // 仅 finished
  "result_status": "deployed | no_changes | failed", // 仅 finished，来自 watcher
  "duration_ms": 12345,
  "description": "deployed: ccf02dd",
  "log_tail": "..."                                // 仅 FAILURE，≤ 20 行
}
```

### 7.3 notify_service 内部逻辑

1. 校验来源（共享 token，`X-Notify-Token`）
2. 去重：`build_number + event` 幂等键（内存 + SQLite，TTL 24h）
3. 渲染卡片 → 调飞书 Webhook（若配置签名则按时间戳+密钥计算 HMAC）
4. 重试：3 次指数退避（1s/3s/9s）；仍失败写入 `notify_failed.jsonl` 并本地日志告警
5. **永不向 Jenkins 返回 5xx 导致构建失败**：始终 200 + `{"ok": true/false}`

---

## 8. 数据与状态

### 8.1 Agent 任务状态机

```
RECEIVED → QUEUED → RUNNING → VALIDATING → PUSHED → WAITING_BUILD → DONE
                        └─────────────┴──────────────┴→ FAILED
                                                    └→ CANCELLED
```

- 状态存 SQLite（`agent/tasks.db`），字段：`task_id, message_id, chat_id, user_id, prompt, branch, worktree, commit, status, error, created_at, updated_at`
- 飞书消息 ID 用于后续更新卡片（v1 只发新消息）

### 8.2 幂等与去重

| 场景 | 机制 |
|---|---|
| 飞书事件重推 | 按 `event_id` / `message_id` 去重（Feishu 至少一次投递） |
| Jenkins 重复通知 | `build_number + event` 幂等键 |
| Agent 重复执行 | 单任务锁 + 状态机（非 QUEUED 不重复执行） |

---

## 9. 可靠性设计

### 9.1 服务可用性

- agent_service / notify_service 以 Windows 服务（NSSM 或 计划任务 `-AtStartup`）常驻，崩溃自动重启
- 长连接断开：SDK 自动重连；重连后拉取未处理事件（按 last_event_time 补偿）
- 服务启动自检：飞书鉴权、GitHub 连通（绕过代理）、worktree 根目录可写

### 9.2 失败处理矩阵

| 失败点 | 表现 | 处理 |
|---|---|---|
| 飞书事件解析失败 | 服务日志报错 | 忽略并记录，不回复（避免噪声） |
| Agent 执行超时 | 子进程无响应 | 杀进程组，worktree 清理，飞书回报 ❌ |
| 预检不通过 | 语法/规模超限 | 不推送，回滚 worktree，飞书回报原因 + diff 摘要 |
| push 被拒（远端更新） | non-fast-forward | fetch + rebase 重试 1 次；仍失败回报 |
| 推送成功但 Jenkins 未检测 | 15 分钟内无构建 | 可选手动触发 Jenkins（§9.4） |
| 飞书发送失败 | API 5xx/限流 | 指数退避 3 次；失败落盘，不影响构建 |
| 通知服务宕机 | Jenkins 调用超时（10s） | 构建继续；下一事件恢复；落盘日志补偿 |

### 9.3 限流

- 飞书自定义机器人限流 100 条/分钟、5 条/秒 → notify_service 内部令牌桶（4 req/s）
- Agent 任务队列上限 5，超限提示“队列已满，请稍后再试”

### 9.4 可选优化：push 后立即触发构建

现状最长 15 分钟等待。可选方案：

- 在 notify/agent 服务中调用 Jenkins API 触发构建（需要 Jenkins API Token + crumb，且 Jenkins 仅本机可访问 → 由**本机**服务调用 `http://127.0.0.1:8080/job/dashboard-deploy/build` 即可，无需公网）
- 触发后 Jenkins 仍会走 `git ls-remote` 比对 → 幂等，不会重复部署
- v1 不做，列为 §12 阶段二

---

## 10. 安全设计

| 面 | 措施 |
|---|---|
| 入站鉴权 | 长连接使用 App ID/Secret；事件解密（Encrypt Key）；白名单 chat + user |
| 出站鉴权 | Webhook 签名（timestamp + secret HMAC-SHA256） |
| 凭证管理 | `C:\jenkins\feishu\secrets.env`（ACL 限制当前用户），不入 git；文档只写变量名 |
| Jenkins 通知接口 | 绑定 127.0.0.1 + `X-Notify-Token` 共享令牌；仅容器网段可访问 |
| Agent 执行 | 独立 worktree；写入白名单；变更规模上限；禁止改 `.git`/密钥文件；超时杀进程组 |
| 供应链 | Agent 只能推送到自己的临时分支 → 合并到 `feat/muti-routine` 由服务端 fast-forward 完成；禁止 force push |
| 审计 | `tasks.jsonl` 保留 90 天；飞书卡片保留操作人 |
| 敏感操作 | 后续加“approve”按钮才能落入主干（v2） |

> 说明：v1 按需求采用“改完直接推送”，已通过白名单/规模上限/预检降低风险；如后续需要强管控，切换为“待批准”模式。

---

## 11. 配置设计

`C:\jenkins\feishu\config.yaml`（结构示意）：

```yaml
feishu:
  chat_id: "oc_xxx"
  webhook:
    url_env: FEISHU_WEBHOOK_URL
    secret_env: FEISHU_WEBHOOK_SECRET
  app:
    id_env: FEISHU_APP_ID
    secret_env: FEISHU_APP_SECRET
  allowed_users: ["ou_xxx", "ou_yyy"]

agent:
  repo_root: "C:\\Users\\lxf\\Nutstore\\1\\我的坚果云\\Golang ReStudy\\论文\\draw\\fedcsl"
  worktree_root: "C:\\agent\\worktrees"
  branch_source: "feat/muti-routine"
  branch_push: "feat/muti-routine"
  allowed_write_paths: ["dashboard/", "docs/", "scripts/"]
  max_changed_files: 15
  max_diff_lines: 800
  task_timeout_minutes: 20
  max_queue: 5
  agent_cmd: ["claude", "-p", "--output-format", "json"]

notify:
  listen: "127.0.0.1:8781"
  token_env: NOTIFY_TOKEN
  retry: {attempts: 3, backoff_seconds: [1, 3, 9]}
  rate_limit_rps: 4
```

---

## 12. 实施阶段（建议）

| 阶段 | 内容 | 验收 |
|---|---|---|
| **P0** | 飞书群 + 两个机器人；notify_service 雏形 | 手工 curl 能发卡片到群 |
| **P1** | Jenkins 接入 msg1/msg2（含失败不影响构建） | 真实构建触发两条卡片；断网时构建仍成功 |
| **P2** | agent_service 长连接 + 指令解析 + 队列 + 任务状态 | @机器人 “状态” 有回应；非白名单被拒 |
| **P3** | Agent 执行器接入 + 预检 + push | 一次真实小需求端到端跑通 |
| **P4** | 可靠性：重连、幂等、限流、审计 | 故障注入测试通过（§13） |
| **P5（可选）** | push 后立即触发构建；卡片 approve/rollback 按钮 | 延迟 < 1 分钟；未授权操作被拒 |

---

## 13. 测试计划

| 类别 | 用例 |
|---|---|
| 单元 | 指令解析、白名单过滤、卡片渲染、HMAC 签名、幂等键 |
| 集成（测试群） | @机器人 改一个小需求 → 自动推送 → Jenkins 检测 → 两条卡片 |
| 失败注入 | Agent 超时；预检失败；push 冲突；飞书 5xx；notify 端口不通；Jenkins 容器访问 host.docker.internal |
| 安全 | 非白名单用户 @；非白名单群；伪造 Webhook 签名；超大 diff；触碰 `.git` |
| 回归 | 现有 dashboard 部署链路（`docs/jenkins_dashboard_cicd.md` §7）仍全部通过 |

---

## 14. 风险与待决策

| # | 风险/问题 | 建议 |
|---|---|---|
| R1 | Agent 自动改码质量不稳定 | 先限定低风险路径（docs/、dashboard/ 文案），逐步放开 |
| R2 | 15 分钟轮询延迟影响体验 | P5 立即触发构建 |
| R3 | 飞书长连接依赖 App 权限审批 | 提前申请 `im:message` 等权限 |
| R4 | worktree 磁盘占用 | 任务完成 24h 后自动清理 |
| R5 | 多任务并发导致 git 冲突 | 单任务锁（v1 已定） |
| D1 | 是否需要人工 approve 才推送？ | v1 不做；如需要，P5 加按钮 |
| D2 | Agent 用哪个模型/CLI？ | 建议 Claude Code headless，接口已抽象（§6.4） |
| D3 | 通知是否更新同一条卡片而非两条消息？ | v1 两条；v2 可合并 |

---

## 15. 附：端到端时序（完整闭环）

```mermaid
sequenceDiagram
  autonumber
  participant Dev as 开发者
  participant FS as 飞书群
  participant AG as agent_service
  participant EX as Agent执行器
  participant GH as GitHub
  participant JK as Jenkins(cron)
  participant NS as notify_service
  participant WT as watcher
  participant DB as dashboard

  Dev->>FS: @编码助手 修改 dashboard 文案
  FS-->>AG: im.message.receive_v1 (长连接)
  AG-->>FS: ✅ 已受理 task#42
  AG->>EX: 在独立 worktree 执行
  EX-->>AG: 修改完成 + result.json
  AG->>AG: 预检（语法/diff限额）
  AG->>GH: push (feat/muti-routine)
  AG-->>FS: ✅ 已推送 abc1234，等待 Jenkins
  loop 每 15 分钟
    JK->>GH: git ls-remote
  end
  JK->>NS: started
  NS-->>FS: 🚀 msg1 构建开始
  JK->>WT: 写 /deploy/request.json
  WT->>DB: 更新文件 + 重启 + 健康检查
  WT-->>JK: result.json (deployed)
  JK->>NS: finished
  NS-->>FS: ✅ msg2 构建成功（pid, 耗时, 链接）
```
