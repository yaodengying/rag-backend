# -*- coding: utf-8 -*-
"""上下文预算：把「取几条」升级为「这些内容一共多少 token，装不下按什么顺序降级」。

算法来源：`.dsh/skills/rag-context-budget` 的核心版 + 工程化修正。

    F = token(system) + token(question) + 模板开销
    A = W - R - F                      # W=实际服务窗口，R=输出预留
    H_cap = A × (1 - 证据份额) - M     # M = A × 安全余量
    证据上限 = A - 历史实际占用 - M    # 历史一涨，证据额度立刻缩水（按轮重算）

为什么证据额度要用「历史实际占用」而不是固定的 `A × 0.5`：
    写死一半会让空闲的历史份额白白浪费，写死另一半又会让历史的增长静默
    挤占证据。用实际占用反推，等效于"历史先拿它该拿的，剩下的全给证据"，
    并且天然满足 skill 里那条 `E` 必须按轮重算。

三条工程约束（来自 skill 的"五个必须避免的错误"）：
    1. **不用字符数估 token**：优先 `TOKENIZER_PATH` 指向的模型 tokenizer，
       其次 tiktoken（近似，对中文偏保守），都没有才退回字符估算，
       且字符估算只作为初算——外面还有 5% 安全余量兜着。
    2. **每条证据计元数据开销**：`[n] 来源：文件名 第N页` 与分隔符按
       `CONTEXT_META_TOKENS`（默认 24）计入，10 条就是 240 token，不能忽略。
    3. **溢出必须走降级阶梯，禁止静默截断**：
       ① 丢分数最低的证据 → ② 丢最旧的历史（带滚动摘要时对应"压缩"这一步；
       当前没有摘要器，所以只能丢，且丢了多少会写进 usage）
       → ③ 连一条证据都放不下时抛 `ContextWindowExceeded`（明确失败，
       而不是让后端把提示词从中间截断）。

为什么不在这里做 MMR / 相邻块合并：那是 `rag-retrieval-pipeline` 的职责
（去重与多样性在检索层完成），本模块只负责"装箱"。把两件事混在一起，
出了效果问题就分不清是选错了还是装不下。
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from app.core.config import get_settings
from app.core.exceptions import ContextWindowExceeded
from app.domain.models import RetrievedChunk

logger = logging.getLogger(__name__)

# 聊天模板本身的开销（角色标记、分隔符）。不同后端略有差异，
# 取一个保守的小常量——它远小于 5% 安全余量，不值得为它单独测一次。
_TEMPLATE_OVERHEAD = 16
# 每条历史的角色前缀（"用户："）与换行。
_HISTORY_TURN_TOKENS = 8
# 历史块的说明段落（"历史对话（仅供理解上下文…）"）。
_HISTORY_HEADER_TOKENS = 32


def clip_for_prompt(text: str, limit: int) -> str:
    """把片段正文裁到预算口径，**保留开头与结尾**。

    为什么不是简单截前 N 字：块被切得很长时（误配 CHUNK_SIZE），结论往往在
    段尾；只留开头等于"召回到了，却被自己的截断丢掉"。首 60% + 尾 40%
    至少让两端的句子都还在。截断口径必须与 `prompts.format_context` 完全
    一致，否则预算按一个长度算、渲染按另一个长度截，预算会系统性偏高或偏低。
    """
    text = text or ""
    if limit <= 0 or len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = max(0, limit - head - 1)  # 省略号占 1 个字符
    if tail <= 0:
        return text[:limit] + "…"
    return f"{text[:head]}…{text[-tail:]}"


class TokenCounter:
    """token 计数器：真实 tokenizer 优先，字符估算兜底。

    为什么不直接在函数里 `if tiktoken: ...`：
        计数会在每个请求里被调用几十次，tokenizer 的加载必须只发生一次；
        而"用哪种策略"要能被日志与自检读到——字符估算误差可达 30%，
        悄悄降级会让预算看起来生效、其实偏了。
    """

    def __init__(
        self,
        strategy: str = "auto",
        tokenizer_path: str = "",
        chars_per_token: float = 1.2,
    ) -> None:
        self._requested = str(strategy or "auto").strip().lower()
        self._path = (tokenizer_path or "").strip()
        # 1.2 而不是 1.5：中文一 token 大约 1.2~1.5 个汉字，取小的那个
        # 意味着"高估 token"，超出预算时宁可少装一条，也不要被后端截断。
        self._ratio = max(0.5, float(chars_per_token))
        self._encoder: Callable[[str], list] | None = None
        self._resolved = ""
        self._lock = threading.Lock()

    @property
    def strategy(self) -> str:
        """实际生效的策略：tokenizer / tiktoken / chars（未加载时为 pending）。"""
        return self._resolved or "pending"

    def count(self, text: str) -> int:
        """估算一段文本的 token 数。空串为 0。"""
        if not text:
            return 0
        encoder = self._resolve()
        if encoder is None:
            return max(1, math.ceil(len(text) / self._ratio))
        try:
            return len(encoder(text))
        except Exception:  # noqa: BLE001 - 计数失败不该打断问答，退回估算
            return max(1, math.ceil(len(text) / self._ratio))

    def _resolve(self) -> Callable[[str], list] | None:
        if self._resolved:
            return self._encoder
        with self._lock:
            if self._resolved:
                return self._encoder
            self._encoder, self._resolved = self._load()
        return self._encoder

    def _load(self) -> tuple[Callable[[str], list] | None, str]:
        if self._requested == "chars":
            # 显式要求字符估算，不告警：告警是留给"想要精确但拿不到"的场景。
            logger.debug("token 计数使用字符估算（显式配置）")
            return None, "chars"
        if self._requested in {"auto", "tokenizer"} and self._path:
            encoder = self._load_transformers()
            if encoder is not None:
                return encoder, "tokenizer"
        if self._requested in {"auto", "tiktoken"}:
            encoder = self._load_tiktoken()
            if encoder is not None:
                return encoder, "tiktoken"
        logger.warning(
            "token 计数退回字符估算（%.1f 字/token）：误差可达 30%%，"
            "仅用于初算。要精确请设 TOKENIZER_PATH 指向模型目录",
            self._ratio,
        )
        return None, "chars"

    def _load_transformers(self) -> Callable[[str], list] | None:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                self._path, local_files_only=True
            )
        except Exception as exc:  # noqa: BLE001 - 权重目录可缺，属正常降级
            logger.warning("TOKENIZER_PATH 加载失败，改用其它策略：%s", exc)
            return None
        logger.info("token 计数使用本地 tokenizer：%s", self._path)
        return lambda text: tokenizer.encode(text, add_special_tokens=False)

    @staticmethod
    def _load_tiktoken() -> Callable[[str], list] | None:
        try:
            import tiktoken

            encoding = tiktoken.get_encoding("cl100k_base")
        except Exception as exc:  # noqa: BLE001 - 离线环境取不到 BPE 文件
            logger.info("tiktoken 不可用（%s），将退回字符估算", exc)
            return None
        logger.info("token 计数使用 tiktoken cl100k_base（近似，非本模型 tokenizer）")
        return lambda text: encoding.encode(text)


@lru_cache(maxsize=8)
def _cached_counter(strategy: str, path: str, ratio: float) -> TokenCounter:
    return TokenCounter(strategy=strategy, tokenizer_path=path, chars_per_token=ratio)


def get_token_counter() -> TokenCounter:
    """按当前配置取计数器（同参数复用同一个实例，tokenizer 只加载一次）。"""
    settings = get_settings()
    return _cached_counter(
        str(settings.token_estimator),
        str(settings.tokenizer_path),
        float(settings.chars_per_token),
    )


@dataclass(frozen=True, slots=True)
class ContextBudget:
    """一次请求可用的预算参数（与 Settings 一一对应，便于测试注入）。"""

    window: int
    output_reserve: int
    evidence_share: float
    margin_ratio: float
    meta_tokens: int
    snippet_limit: int
    max_evidence: int

    @classmethod
    def from_settings(cls) -> "ContextBudget":
        settings = get_settings()
        return cls(
            window=int(settings.llm_context_window),
            output_reserve=int(settings.llm_max_tokens),
            evidence_share=float(settings.context_evidence_share),
            margin_ratio=float(settings.context_margin_ratio),
            meta_tokens=int(settings.context_meta_tokens),
            snippet_limit=int(settings.context_snippet_limit),
            max_evidence=int(settings.context_max_evidence),
        )


@dataclass(slots=True)
class ContextPlan:
    """上下文装箱结果：装进去的、丢掉的、以及为什么。

    `dropped_*` 不是装饰：skill 明确要求"超出时走降级阶梯并留下可追溯信息"，
    没有这两个计数，线上只能看到"某天开始只返回 3 条"，无法归因。
    """

    evidence: list[RetrievedChunk]
    history: list[dict[str, str]]
    window: int
    output_reserve: int
    fixed_tokens: int
    evidence_cap: int
    history_cap: int
    evidence_tokens: int
    history_tokens: int
    dropped_evidence: int
    dropped_history: int
    tokenizer: str

    @property
    def prompt_tokens(self) -> int:
        """提示词总 token（固定开销 + 证据 + 历史）。"""
        return self.fixed_tokens + self.evidence_tokens + self.history_tokens

    @property
    def utilization(self) -> float:
        """窗口利用率 = 提示词 token / 窗口。持续 < 40% 说明预算分配过保守。"""
        return round(self.prompt_tokens / self.window, 4) if self.window else 0.0

    def as_usage(self) -> dict:
        """可 JSON 序列化的用量快照（进 done 事件 / 响应 / 日志 / 评估报告）。"""
        return {
            "window": self.window,
            "output_reserve": self.output_reserve,
            "prompt_tokens": self.prompt_tokens,
            "fixed_tokens": self.fixed_tokens,
            "evidence_tokens": self.evidence_tokens,
            "history_tokens": self.history_tokens,
            "evidence_count": len(self.evidence),
            "dropped_evidence": self.dropped_evidence,
            "dropped_history": self.dropped_history,
            "utilization": self.utilization,
            "tokenizer": self.tokenizer,
        }


def plan_context(
    chunks: Sequence[RetrievedChunk],
    history: Sequence[dict[str, str]] | None,
    question: str,
    *,
    system_prompt: str,
    budget: ContextBudget | None = None,
    counter: TokenCounter | None = None,
) -> ContextPlan:
    """把候选片段与历史装进预算，返回装箱结果。

    Args:
        chunks: 已重排、已去重、按分数降序的候选（调用方保证）
        history: 最近 N 轮历史（最新在后）；None / 空表示没有历史
        question: 用户问题原文
        system_prompt: 本次使用的系统提示（token 数计入固定开销 F）
        budget: 预算参数；None 时读 Settings
        counter: 计数器；None 时用全局缓存的实例

    Returns:
        ContextPlan。**不会为了"塞满"而改变顺序**：证据仍是分数降序，
        问题仍在最后（skill：最相关的放开头/结尾，别放长上下文正中间）。

    Raises:
        ContextWindowExceeded: 预算扣掉固定开销后已无空间，
            或连一条证据都放不下。宁可明确失败，也不让后端静默截断。
    """
    budget = budget or ContextBudget.from_settings()
    counter = counter or get_token_counter()

    fixed = (
        counter.count(system_prompt) + counter.count(question) + _TEMPLATE_OVERHEAD
    )
    available = budget.window - budget.output_reserve - fixed
    if available <= 0:
        raise ContextWindowExceeded(
            "上下文窗口不足：窗口 "
            f"{budget.window} - 输出预留 {budget.output_reserve} - 固定开销 {fixed} "
            f"<= 0。请调大 LLM_CONTEXT_WINDOW（要填**实际服务窗口**，"
            "如 Ollama 的 num_ctx）或调小 LLM_MAX_TOKENS",
            detail={
                "window": budget.window,
                "output_reserve": budget.output_reserve,
                "fixed_tokens": fixed,
            },
        )

    margin = int(available * budget.margin_ratio)
    history_cap = max(0, int(available * (1.0 - budget.evidence_share)) - margin)
    kept_history, history_tokens, dropped_history = _pack_history(
        history, history_cap, counter
    )
    if kept_history:
        history_tokens += _HISTORY_HEADER_TOKENS

    evidence_cap = max(0, available - history_tokens - margin)
    evidence, evidence_tokens, dropped_evidence = _pack_evidence(
        chunks, evidence_cap, budget, counter
    )

    if chunks and not evidence:
        # 最相关的一条都放不下：继续下去只能让后端把提示词截断在中段，
        # 那正是 skill 里"禁止静默截断"要挡的情况。
        raise ContextWindowExceeded(
            "预算不足以放入任何一条证据："
            f"证据上限 {evidence_cap} token，最小片段约 "
            f"{min(counter.count((c.chunk.text or '')[: budget.snippet_limit]) + budget.meta_tokens for c in chunks)} token。"
            "请调大 LLM_CONTEXT_WINDOW、调小 RERANK_TOP_N / CONTEXT_META_TOKENS",
            detail={
                "evidence_cap": evidence_cap,
                "evidence_candidates": len(chunks),
                "window": budget.window,
                "output_reserve": budget.output_reserve,
                "fixed_tokens": fixed,
            },
        )

    return ContextPlan(
        evidence=list(evidence),
        history=list(kept_history),
        window=budget.window,
        output_reserve=budget.output_reserve,
        fixed_tokens=fixed,
        evidence_cap=evidence_cap,
        history_cap=history_cap,
        evidence_tokens=evidence_tokens,
        history_tokens=history_tokens,
        dropped_evidence=dropped_evidence,
        dropped_history=dropped_history,
        tokenizer=counter.strategy,
    )


def _pack_evidence(
    chunks: Sequence[RetrievedChunk],
    cap: int,
    budget: ContextBudget,
    counter: TokenCounter,
) -> tuple[list[RetrievedChunk], int, int]:
    """按分数降序贪心装箱，装不下就**跳过**继续看后面的短片段。

    为什么不 break：第 3 条是一条 1200 字的表格式长块、第 4 条是 200 字的
    精确答案，在有限预算下让第 4 条进来比空着更划算（skill 的装箱示例
    明确写了"装不下就跳过，继续看更短的"）。
    """
    chosen: list[RetrievedChunk] = []
    spent = 0
    dropped = 0
    for item in chunks:
        # 条数上限（skill 的 k_cap）：单点事实 3~4、解释 6~8、对比 8~10，
        # 默认 12。它挡的是"把窗口塞满"——预算够不代表 30 条碎片都该进，
        # 长上下文正中间的证据本来就会被模型忽略（lost in the middle）。
        if len(chosen) >= budget.max_evidence:
            dropped += 1
            continue
        text = clip_for_prompt(item.chunk.text or "", budget.snippet_limit)
        cost = counter.count(text) + budget.meta_tokens
        if spent + cost <= cap:
            chosen.append(item)
            spent += cost
        else:
            dropped += 1
    return chosen, spent, dropped


def _pack_history(
    history: Sequence[dict[str, str]] | None,
    cap: int,
    counter: TokenCounter,
) -> tuple[list[dict[str, str]], int, int]:
    """从最新一轮往前装，装不下的整条丢弃（不切半句）。

    为什么不截断单条消息：半句话进入历史比少一轮更容易误导模型
    （"助手：客服须在 48 小时"读起来像结论）。丢整条至少语义完整，
    丢了多少会记进 `dropped_history`。
    """
    if not history:
        return [], 0, 0

    kept_rev: list[dict[str, str]] = []
    spent = 0
    dropped = 0
    for turn in reversed(history):
        role = str(turn.get("role") or "user")
        content = " ".join(str(turn.get("content") or "").split())
        if not content:
            dropped += 1
            continue
        cost = counter.count(content) + _HISTORY_TURN_TOKENS
        if spent + cost <= cap:
            kept_rev.append({"role": role, "content": content})
            spent += cost
        else:
            dropped += 1
    return list(reversed(kept_rev)), spent, dropped
