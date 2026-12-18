# -*- coding: utf-8 -*-
"""最近一次 LLM 调用的收尾原因（用于发现"回答被输出上限截断"）。

为什么需要它：
    `LLM_MAX_TOKENS` 一旦小于模型想说的话，后端会返回**半句话**，而
    `finish_reason == "length"`。如果没人读这个字段，半句话会以"正常回答"
    返回给用户——这是 skill（rag-context-budget）里"禁止静默截断"要挡的
    一类问题，只不过截断发生在输出侧而不是上下文侧。

为什么用 ContextVar 而不是改 `LLMPort.generate` 的返回值：
    端口契约是"返回字符串"，改签名会波及 5 个假实现与两条调用路径；而
    "这次调用是不是被截断"属于**调用上下文**，不是答案文本的一部分。
    contextvar 天然跟着当前线程/任务走：`/chat` 在线程池里跑图、
    `/chat/stream` 在事件循环任务里跑，两边的读与写都发生在同一个上下文，
    不会串到别的请求上。

读法约定：
    服务层必须在**发起生成之前** `reset_finish_reason()`，生成结束后再读
    `is_truncated()`。不 reset 的话，同一线程上一次请求的 length 会残留，
    把一次正常的拒答标成"被截断"。
"""

from __future__ import annotations

from contextvars import ContextVar

_FINISH_REASON: ContextVar[str | None] = ContextVar("rag_llm_finish_reason", default=None)


def set_finish_reason(reason: str | None) -> None:
    """记录最近一次生成的收尾原因（适配器内部调用）。"""
    _FINISH_REASON.set(reason)


def reset_finish_reason() -> None:
    """清空收尾原因（服务层在每次生成前调用）。"""
    _FINISH_REASON.set(None)


def last_finish_reason() -> str | None:
    """读最近一次生成的收尾原因；未生成过 / 已 reset 时为 None。"""
    return _FINISH_REASON.get()


def is_truncated() -> bool:
    """最近一次回答是否因达到输出上限而被截断。"""
    return last_finish_reason() == "length"
