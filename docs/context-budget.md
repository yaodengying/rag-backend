# 上下文预算与输出预留

> 对应 `.dsh/skills/rag-context-budget`、`rag-context-eval`、`rag-retrieval-pipeline` 三个 skill。
> 检索层（召回 / 融合 / 去重 / 重排 / 多样性）见 [pipeline.md](pipeline.md)；
> 调参方法见 [tuning.md](tuning.md)。

## 1. 它解决什么问题

改造前，"取几条"由 `RERANK_TOP_N` 决定，但**没有任何地方知道这些内容一共多少 token**：

- `format_context` 按字符截断（每块 1200 字），不与模型窗口挂钩；
- 历史按条数截（最近 6 条），单条长度不限；
- 输出上限没有下发（`max_tokens` 缺省），答案被后端截断时系统只把"空串"当异常；
- 超限时由后端**静默截断**提示词，没有任何日志。

于是三种失败都不可见：证据被挤掉一条、历史涨到把资料顶出去、回答只说了半句。

现在由 `app/rag/budget.py` 在**组装提示词之前**统一装箱：

```
A = W - R - F                       # W=实际服务窗口，R=输出预留，F=system+问题+模板
M = A × CONTEXT_MARGIN_RATIO        # 安全余量
H_cap = A × (1 - CONTEXT_EVIDENCE_SHARE) - M
证据上限 = A - 历史实际占用 - M      # 历史一涨，证据额度立刻缩水（按轮重算）
```

- `F` 每次请求实测（不是写死的常量），`R` 与下发给模型的输出上限是**同一个数**；
- 证据按分数降序贪心装箱，装不下就**跳过、继续看更短的**（不 break）；
- 证据条数还有一道硬上限 `CONTEXT_MAX_EVIDENCE`（默认 12）：预算够**不代表**
  应该塞满——长上下文正中间的证据会被模型忽略，成本却按条线性涨；
- 每条证据计 `CONTEXT_META_TOKENS`（默认 24）的元数据开销，10 条就是 240 token；
- 历史从最新往前装，装不下**整条丢弃**（不切半句），丢弃数量进 `usage`；
- 单条证据超过 `CONTEXT_SNIPPET_LIMIT` 时按**头 60% + 尾 40%** 裁剪：
  只留开头会把段尾的结论截掉。

算例（默认配置 8k 窗口 / 2k 输出预留）：

```
W=8192, R=2048, F≈300  → A≈5844, M≈292
H_cap≈2630；无历史时证据上限≈5552
每条证据 ≈ 300 字 + 24 元数据 ≈ 200~220 token → 4 条远未触顶
```

也就是说：**默认配置下预算不改变任何现有提示词**（`check_context_budget.py` 有逐字节断言），
它是一道只在超限时才生效的护栏。

## 2. 降级阶梯（禁止静默截断）

按 skill 的顺序，本项目的实现边界如下：

| 阶梯 | 状态 | 实现位置 |
|---|---|---|
| ① 丢分数最低的证据 | ✅ | `_pack_evidence`，丢弃数进 `usage.dropped_evidence` |
| ② 历史压缩为滚动摘要 | ⚠️ 只做到"丢最旧" | 没有摘要器，丢整条并计数；接摘要器时替换 `_pack_history` 即可 |
| ③ 证据抽取式压缩 | ❌ 未做 | 需要句级相关性模型，属于独立评估项 |
| ④ 拆问题多轮检索 | ❌ 未做 | 与查询改写共用入口，改动面大 |
| ⑤ 明确失败 | ✅ | 连一条证据都放不下 → `ContextWindowExceeded`（500，带 `detail`） |

第 ⑤ 条是刻意选的"报错而不是硬塞"：`LLM_CONTEXT_WINDOW` 填成界面声明值、或 `LLM_MAX_TOKENS`
大于窗口时，硬塞的结果是后端从中间截断提示词——模型看到的是残缺资料，却会照常生成一条
看起来正常的回答，这是最难排查的一类。

## 3. 输出预留与截断检测

`LLM_MAX_TOKENS`（默认 2048）同时做两件事：

1. 作为输出上限下发给模型（`infrastructure/llm.py`）。不传时上限由后端默认值决定
   （Ollama 的 `num_predict` 随版本变化，历史版本默认 128 token）。
2. 作为预算里的输出预留 `R` 扣掉。

> **字段名是个坑（已修）**：langchain-openai 1.7 会把 `max_tokens` 参数改写成
> `max_completion_tokens`，而 Ollama / vLLM 的兼容层只认 `max_tokens`。实测
> Ollama 0.40.5：传 `max_completion_tokens=8` 时限制被完全忽略（输出 477 token、
> `finish_reason=stop`）；传 `max_tokens=8` 才得到 8 token 与 `finish_reason=length`。
> 所以本项目**不走** ChatOpenAI 的 `max_tokens` 参数，而是用 `extra_body` 按
> `LLM_MAX_TOKENS_FIELD`（默认 `max_tokens`）原样下发；OpenAI 云端较新的模型
> 把该配置改成 `max_completion_tokens`。

模型真的撞到上限时（`finish_reason` 为 `length` / `max_tokens` / `max_output_tokens`）：

- 适配器记一条 WARNING，并把收尾原因写进 contextvar（`app/core/llm_state.py`）；
- `/chat` 响应带 `truncated=true`，`/chat/stream` 的 `done` 事件同样带；
- 评估里每题记录 `truncated`，报告汇总"截断 N 题"。

如果后端**不返回** `finish_reason`，适配器会退一步看 token 用量：输出 token 已顶到
`max_tokens` 就按截断处理（宁可信其有）；两者都拿不到才放弃判断。
**不改写答案文本**：把半句话补成"……"只会掩盖"上限设小了"这个事实。

## 4. 配置项

| 变量 | 默认 | 说明 |
|---|---|---|
| `LLM_MAX_TOKENS` | 2048 | 输出预留 R，也是下发的输出上限 |
| `LLM_MAX_TOKENS_FIELD` | `max_tokens` | 本地后端用 `max_tokens`；OpenAI 云端较新模型改 `max_completion_tokens` |
| `LLM_CONTEXT_WINDOW` | 8192 | **实际服务窗口**。Ollama 填 `num_ctx`，vLLM 填 `--max-model-len` |
| `CONTEXT_EVIDENCE_SHARE` | 0.5 | 证据份额；小窗口 4k~16k 用 0.4~0.45，大窗口可到 0.6 |
| `CONTEXT_MARGIN_RATIO` | 0.05 | 安全余量（占 A 的比例） |
| `CONTEXT_META_TOKENS` | 24 | 每条证据的来源/标题开销，20~40 是 skill 的经验区间 |
| `CONTEXT_SNIPPET_LIMIT` | 1200 | 单条证据参与预算的最大字符数，必须与 `format_context` 的截断一致 |
| `CONTEXT_MAX_EVIDENCE` | 12 | 证据条数上限（skill 的 `k_cap`）：预算够也不把 20 条碎片全塞进去 |
| `TOKEN_ESTIMATOR` | `auto` | `auto` / `tokenizer` / `tiktoken` / `chars` |
| `TOKENIZER_PATH` | 空 | 本地 tokenizer 目录（应与 `LLM_MODEL` 同源）；留空则 `auto` 走 tiktoken |
| `CHARS_PER_TOKEN` | 1.2 | 字符估算系数；取 1.2 是刻意**高估** token |

### 部署时怎么对齐（每个环境做一次）

`W` 必须是**模型服务正在使用的窗口**，不是模型元数据里的最大上下文，也不是界面里的声明值。
以本机实测为例（Ollama 0.40.5 + qwen2:7b）：

```
模型最大上下文: 32768     ← /api/show 的 qwen2.context_length
服务端实际窗口: 4096      ← /api/ps 的 context_length（默认值，未显式设置）
配置窗口 W    : 8192      ← .env，未对齐
```

两者不一致时，超出实际窗口的部分由服务端**静默截断**（通常是中段资料）——这正是
`scripts/check_context_window.py` 要抓的。

```powershell
# 1. 先把模型加载起来（--load 会触发一次最小生成），再看真实窗口
.\.venv\Scripts\python.exe scripts\check_context_window.py --load
# 退出码：0 一致 / 1 不一致（会打印两种改法）/ 2 无法判定（不是 Ollama 或未加载）
```

**方式 A（推荐）：把服务端调到配置值**，质量更好，`W` 不用改：

| 后端 | 做法 |
|---|---|
| Ollama（Windows 桌面版） | `setx OLLAMA_CONTEXT_LENGTH 8192`，然后**退出托盘图标再重开**（环境变量只在新进程生效） |
| Ollama（systemd） | `systemctl edit ollama` → `[Service]` 下加 `Environment="OLLAMA_CONTEXT_LENGTH=8192"` → `systemctl restart ollama` |
| Ollama（Docker） | `docker run -e OLLAMA_CONTEXT_LENGTH=8192 ...`，或 compose 的 `environment:` |
| Ollama（按模型固定） | 写 `Modelfile`：`FROM qwen2:7b` + `PARAMETER num_ctx 8192`，`ollama create qwen2-8k -f Modelfile`，再把 `LLM_MODEL` 改成 `qwen2-8k` |
| vLLM | `--max-model-len 8192`（≤ 模型上限，且要放得下 KV cache） |
| LM Studio | 模型设置里的 Context Length 改成 8192 |
| llama.cpp | `-c 8192` / `--ctx-size 8192` |

**方式 B：把配置降到服务端值**。不会截断，但
`4096 - 2048(预留) - ~640(固定) ≈ 1.4k` 要同时放证据和历史：多轮对话会开始丢历史、
证据可能只剩 2~3 条。只适合"暂时没法重启服务"的过渡期。

```dotenv
# .env —— 新增这一行（.env.example 只是模板，不会被自动加载；
#       .env 里很可能原本就没有 LLM_CONTEXT_WINDOW，用的是类默认值 8192）
LLM_CONTEXT_WINDOW=4096
```

改完必须重跑 `check_context_window.py` 确认 ✅；之后 `usage.utilization` 才是相对真实窗口的比例。
启动日志里也会写明这个值来自 **.env** 还是**类默认值**——只写了默认值而没有显式配置时，
日志会打一条 WARNING，提醒你先核对再上线。
注意 Ollama 的 `num_ctx` 是**提示词 + 生成**共用的总窗口，`LLM_MAX_TOKENS` 已经从里面扣过，
不要再拿 `W` 当"只给提示词的额度"。

### token 计数为什么有三种策略

skill 明确把"用字符数估 token"列为第一个必须避免的错误（中文误差可达 30%）。但精确计数需要
**该模型自己的 tokenizer**：

1. `tokenizer`：`TOKENIZER_PATH` 指向模型目录时用 `transformers.AutoTokenizer`（精确）；
2. `tiktoken`：没有本地词表时的近似（cl100k 对中文通常**偏多**，方向安全），首次加载需要
   BPE 文件，离线环境会降级；
3. `chars`：兜底，按 `CHARS_PER_TOKEN` 向上取整。

实际用了哪一种会写进 `usage.tokenizer` 与日志——悄悄降级是这里最不能接受的事，
因为预算"看起来在生效"、其实偏了 30%。

## 5. 可观测性

每次生成都会产生一份 `usage`：

```json
{
  "window": 8192, "output_reserve": 2048,
  "prompt_tokens": 1268, "fixed_tokens": 312,
  "evidence_tokens": 796, "history_tokens": 160,
  "evidence_count": 4, "dropped_evidence": 0, "dropped_history": 0,
  "utilization": 0.1548, "tokenizer": "tiktoken"
}
```

- `/chat` 响应的 `usage` 字段；
- `/chat/stream` 的 `done` 事件（拒答路径为 `null`）；
- 非流式日志：`输入token=... 窗口利用率=... 截断=...`；
- 评估报告：`context_usage` 段（均值 + 丢弃总数 + 截断题数）。

`utilization` 长期 < 40% 说明预算分配过保守（skill 的决策规则）；接近 100% 则是临界，
下次加 `RERANK_TOP_N` 就会触发丢弃。

## 6. 与检索层的分工

| 事情 | 在哪做 | 为什么 |
|---|---|---|
| 召回深度 / RRF / 精确去重 + 近重复合并 | `rag/retrieval.py` + `rag/fusion.py` | 与查询相关，且发生在重排之前 |
| 重排与阈值 | `infrastructure/rerank.py` | 交叉编码器的 logits 尺度只能按模型校准 |
| token 装箱 / 历史裁剪 / 明确失败 | `rag/budget.py` | 只依赖"最终候选 + 历史"，与检索实现无关 |
| 证据放置顺序 | 保持重排降序、问题在末尾 | skill：最相关放开头/结尾，别放长上下文正中间 |

### 本层**没有**做的事（及原因）

- **MMR 多样性**：需要可信的相关性分数与块向量。当前 `ranked` 已按交叉编码器分数降序，
  在 4 条量级上做 MMR 的收益没有数据支撑；接入点是 `nodes.make_rerank_node`（rerank 之后）。
- **相邻块合并（small-to-big）**：需要回取父块/邻块，属于检索层能力，不是装箱能补的。
- **滚动摘要**：没有摘要器，历史超预算时只能整条丢弃（有计数）。接摘要器时替换
  `budget._pack_history` 即可，降级阶梯的其它环节不用改。
- **召回量的 skill 建议是 50~100**：本项目语料只有 15 块，评估显示 `top_k ≥ 6` 即饱和
  （见 [tuning.md](tuning.md)），所以默认 8/8。等库里有几百份文档、召回开始漏时，
  再按 `scripts/tune_retrieval.py` 的分数分布往上调，而不是照抄 50。

### 评测对接（rag-context-eval）

已落地的是**系统层**指标：每请求输入 token、证据/历史占比、窗口利用率、丢弃条数、截断数，
写进 `ChatResponse.usage`、`done` 事件、`samples.jsonl`、`scores.csv` 与报告头。

尚未落地的是评估方法论里的**位置鲁棒性**（同一条金标证据放头/中/尾各跑一遍）与
**消融矩阵**：两者都需要真实语料 + 多次重跑（每次几十分钟），属于评估工程，
不是运行时能力。当前可以先用 `scripts/tune_retrieval.py` 做 k / 权重 / 重排的消融，
位置鲁棒性建议在扩到 50+ 题时一起补。

## 7. 验证

```powershell
.\.venv\Scripts\python.exe scripts\check_context_budget.py   # 43 项，无需 Milvus
```

覆盖：预算公式、历史/证据装箱、元数据开销、截断口径一致、溢出降级、明确失败、
默认配置下提示词逐字节不变、`finish_reason=length` 检测、字符估算兜底。
