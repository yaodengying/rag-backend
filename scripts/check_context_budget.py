# -*- coding: utf-8 -*-
"""上下文预算自检：验证「token 预算 → 装箱 → 降级 → 用量上报」这一段。

为什么需要这个脚本：
    `rag-context-budget` 的算法一旦算错，症状是**沉默**的——证据少了一条、
    历史丢了一轮、或者提示词超窗后由后端从中间截断。没有任何异常，只有
    答案质量慢慢变差。所以这里把每个公式都钉成断言。

覆盖（对应 skill 的检查清单）：

    | 检查项                | 期望                                                      |
    |----------------------|-----------------------------------------------------------|
    | 预算公式              | A=W-R-F；H_cap=A×(1-share)-M；E_cap=A-历史-M              |
    | 证据装箱              | 装不下就跳过、继续看更短的；顺序仍是分数降序              |
    | 元数据开销            | 每条证据计入 CONTEXT_META_TOKENS，不能忽略                |
    | 截断口径              | 计数用的长度与 format_context 渲染的长度一致              |
    | 历史装箱              | 从最新往前装；装不下整条丢弃（不切半句），并计数          |
    | 溢出降级              | 先缩证据、再缩历史；连一条都放不下 → ContextWindowExceeded |
    | 默认无害              | 默认配置下 4 条证据全部保留，提示词与不装箱时逐字节一致   |
    | 输出预留              | finish_reason=length → is_truncated()，不许静默返回半句   |
    | 计数策略              | chars 策略可复现；auto 策略能报出实际用的是哪一种          |

运行（不需要 Milvus / 模型权重）：
    .venv\\Scripts\\python.exe scripts\\check_context_budget.py

退出码：0 全部通过；1 存在失败项。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

from app.core.config import get_settings  # noqa: E402
from app.core.exceptions import ContextWindowExceeded  # noqa: E402
from app.core.llm_state import (  # noqa: E402
    is_truncated,
    last_finish_reason,
    reset_finish_reason,
)
from app.domain.models import Chunk, RetrievedChunk  # noqa: E402
from app.infrastructure.llm import OpenAICompatibleLLM  # noqa: E402
from app.rag.budget import (  # noqa: E402
    ContextBudget,
    TokenCounter,
    clip_for_prompt,
    plan_context,
)
from app.rag.prompts import (  # noqa: E402
    build_answer_prompts,
    build_answer_prompts_planned,
)

_failures: list[str] = []
_checks = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global _checks
    _checks += 1
    if condition:
        print(f"  [ok]   {label}")
    else:
        print(f"  [FAIL] {label}" + (f"  -> {detail}" if detail else ""))
        _failures.append(label)


def section(title: str) -> None:
    print(f"\n{title}")


class CharCounter:
    """1 字符 = 1 token 的确定性计数器：把预算公式的算术钉死。

    真实 tokenizer 的分词不可控，用它断言"E_cap 应该等于 674"这种精确值
    会变成测 tokenizer 而不是测预算。
    """

    strategy = "test"

    def count(self, text: str) -> int:
        return len(text)


def chunk(text: str, index: int = 0, *, doc_id: str = "doc-1") -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            id=f"{doc_id}-{index}",
            kb_id="kb-test",
            doc_id=doc_id,
            text=text,
            chunk_index=index,
            filename="manual.txt",
            page_start=1,
            page_end=1,
        )
    )


def budget(**overrides) -> ContextBudget:
    base = dict(
        window=1000,
        output_reserve=200,
        evidence_share=0.5,
        margin_ratio=0.0,
        meta_tokens=10,
        snippet_limit=1000,
        max_evidence=12,
    )
    base.update(overrides)
    return ContextBudget(**base)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 1. 预算公式
# ---------------------------------------------------------------------------


def check_budget_math() -> None:
    section("1. 预算公式（A = W - R - F；历史先拿它的份额，剩余全给证据）")
    counter = CharCounter()
    chunks = [chunk("x" * 300, i) for i in range(3)]
    # F = 100 + 10 + 模板 16 = 126 → A = 1000 - 200 - 126 = 674
    plan = plan_context(
        chunks, None, "q" * 10, system_prompt="s" * 100, budget=budget(), counter=counter
    )
    check("固定开销 = system + question + 模板开销", plan.fixed_tokens == 126,
          f"实际 {plan.fixed_tokens}")
    check("历史上限 = A × (1-share) - M", plan.history_cap == 337, f"实际 {plan.history_cap}")
    check("无历史时证据上限 = A - M", plan.evidence_cap == 674, f"实际 {plan.evidence_cap}")
    # 每条 300 字符 + 10 元数据 = 310；674 只装得下 2 条
    check("证据按分数降序装箱，装不下就跳过", len(plan.evidence) == 2,
          f"实际 {len(plan.evidence)}")
    check("被跳过的证据有计数（不是静默丢弃）", plan.dropped_evidence == 1,
          f"实际 {plan.dropped_evidence}")
    check("证据 token 已计入元数据开销", plan.evidence_tokens == 620,
          f"实际 {plan.evidence_tokens}")

    # 安全余量从历史上限与证据上限里各扣一次（M = A × margin_ratio）
    plan_m = plan_context(
        chunks, None, "q" * 10, system_prompt="s" * 100,
        budget=budget(margin_ratio=0.1), counter=counter,
    )
    check("安全余量 M = A × ratio（证据侧同样扣除）", plan_m.evidence_cap == 607,
          f"实际 {plan_m.evidence_cap}")
    check("安全余量也从历史上限里扣", plan_m.history_cap == 270,
          f"实际 {plan_m.history_cap}")


# ---------------------------------------------------------------------------
# 2. 历史装箱
# ---------------------------------------------------------------------------


def check_history_packing() -> None:
    section("2. 历史装箱：从最新往前、整条丢弃、并让证据额度实时缩水")
    counter = CharCounter()
    history = [
        {"role": "user", "content": "a" * 200},
        {"role": "assistant", "content": "b" * 200},
    ]
    chunks = [chunk("x" * 300, i) for i in range(3)]
    plan = plan_context(
        chunks, history, "q" * 10, system_prompt="s" * 100,
        budget=budget(), counter=counter,
    )
    # H_cap=337；每条 200+8=208 → 只装得下最新一条
    check("历史从最新往前装（保留最近一轮）", len(plan.history) == 1,
          f"实际 {len(plan.history)}")
    check("保留的是最新那一条", plan.history and plan.history[0]["content"].startswith("b"),
          f"实际 {plan.history}")
    check("丢掉的历史有计数", plan.dropped_history == 1, f"实际 {plan.dropped_history}")
    check("历史 token 计入说明段落开销", plan.history_tokens == 240,
          f"实际 {plan.history_tokens}")
    # A=674，历史实际占 240 → E_cap = 674 - 240 = 434 → 只装得下 1 条
    check("历史占用会实时挤占证据额度（E 按轮重算）", plan.evidence_cap == 434,
          f"实际 {plan.evidence_cap}")
    check("证据因此少装一条", len(plan.evidence) == 1, f"实际 {len(plan.evidence)}")
    check("少装的那条也计入 dropped", plan.dropped_evidence == 2,
          f"实际 {plan.dropped_evidence}")

    # 历史份额极小 → 整条历史都放不下，也不能切半句塞进去
    tight = plan_context(
        chunks, history, "q" * 10, system_prompt="s" * 100,
        budget=budget(evidence_share=0.99), counter=counter,
    )
    check("历史份额不足时整条丢弃（不切半句）", tight.history == [], f"{tight.history}")
    check("历史全丢也有计数", tight.dropped_history == 2, f"实际 {tight.dropped_history}")


# ---------------------------------------------------------------------------
# 3. 溢出降级与明确失败
# ---------------------------------------------------------------------------


def check_overflow() -> None:
    section("3. 溢出降级：先缩证据/历史，连一条都放不下时明确失败")
    counter = CharCounter()

    # 窗口本身就不够：300 - 200 预留 - 126 固定 < 0
    try:
        plan_context(
            [chunk("x" * 10)], None, "q" * 10, system_prompt="s" * 100,
            budget=budget(window=300), counter=counter,
        )
        check("窗口 < 预留 + 固定开销 → ContextWindowExceeded", False, "没有抛异常")
    except ContextWindowExceeded as exc:
        check("窗口 < 预留 + 固定开销 → ContextWindowExceeded", True)
        check("异常里带可行动的 detail", bool(exc.detail), f"detail={exc.detail}")

    # 窗口够放固定开销，但一条 300 字的证据都放不下
    try:
        plan_context(
            [chunk("x" * 300)], None, "q" * 10, system_prompt="s" * 100,
            budget=budget(window=450), counter=counter,
        )
        check("一条证据都放不下 → ContextWindowExceeded", False, "没有抛异常")
    except ContextWindowExceeded:
        check("一条证据都放不下 → ContextWindowExceeded", True)


# ---------------------------------------------------------------------------
# 4. 截断口径与贪心装箱
# ---------------------------------------------------------------------------


def check_packing_details() -> None:
    section("4. 装箱细节：计数长度 = 渲染长度；短片段可以插队")
    counter = CharCounter()
    long_chunk = chunk("y" * 5000, 0)
    plan = plan_context(
        [long_chunk], None, "q", system_prompt="s",
        budget=budget(snippet_limit=100), counter=counter,
    )
    check("计数按 snippet_limit 截断（与 format_context 一致）",
          plan.evidence_tokens == 110, f"实际 {plan.evidence_tokens}")

    # cap=283：大块 310 装不下，后面的两个小块（60+60）应当补上
    chunks = [chunk("L" * 300, 0), chunk("s" * 50, 1), chunk("m" * 50, 2)]
    plan_skip = plan_context(
        chunks, None, "q", system_prompt="",
        budget=budget(window=300, output_reserve=0, evidence_share=1.0, meta_tokens=10),
        counter=counter,
    )
    check("大块装不下时继续看后面更短的片段（不 break）",
          len(plan_skip.evidence) == 2 and plan_skip.dropped_evidence == 1,
          f"kept={[len(i.chunk.text) for i in plan_skip.evidence]} dropped={plan_skip.dropped_evidence}")
    check("插队不影响原有相对顺序",
          [i.chunk.chunk_index for i in plan_skip.evidence] == [1, 2],
          f"实际 {[i.chunk.chunk_index for i in plan_skip.evidence]}")

    # 条数上限（k_cap）：预算再大也不把 20 条碎片全塞进去
    many = [chunk("x" * 10, i) for i in range(20)]
    capped = plan_context(
        many, None, "q", system_prompt="",
        budget=budget(evidence_share=1.0, max_evidence=5), counter=counter,
    )
    check("证据条数上限生效（k_cap=5）", len(capped.evidence) == 5,
          f"实际 {len(capped.evidence)}")
    check("超过条数上限的部分计入 dropped", capped.dropped_evidence == 15,
          f"实际 {capped.dropped_evidence}")

    # 长块按「头 60% + 尾 40%」裁剪：结论在段尾时不会被截没
    long_text = "开头" + "中" * 5000 + "结论在段尾TAIL"
    clipped = clip_for_prompt(long_text, 100)
    check("长块保留段尾（不只留开头）", "TAIL" in clipped, clipped[-20:])
    check("裁剪后的长度不超过口径", len(clipped) == 100, f"实际 {len(clipped)}")


# ---------------------------------------------------------------------------
# 5. 默认配置无害 + 提示词逐字节一致
# ---------------------------------------------------------------------------


def check_default_noop() -> None:
    section("5. 默认配置下不改变现有提示词（预算只在超限时生效）")
    chunks = [chunk("巡检周期为每季度一次。" * 10, i) for i in range(4)]
    history = [{"role": "user", "content": "上一个问题"}, {"role": "assistant", "content": "上一个回答"}]
    question = "多久需要做一次检查？"

    plain = build_answer_prompts(chunks, question, history=history)
    system, user, plan = build_answer_prompts_planned(chunks, question, history=history)
    check("默认预算下 4 条证据全部保留", len(plan.evidence) == 4,
          f"实际 {len(plan.evidence)}")
    check("默认预算下不丢历史", plan.dropped_history == 0, f"实际 {plan.dropped_history}")
    check("带 plan 与不带 plan 的提示词逐字节一致", plain == (system, user))
    check("参考资料编号连续", all(f"[{i}]" in user for i in range(1, 5)),
          "缺少编号")
    check("usage 含 token 与策略字段",
          {"prompt_tokens", "evidence_tokens", "utilization", "tokenizer"} <= set(plan.as_usage()),
          f"{plan.as_usage()}")
    check("计数策略已解析（不是 pending）", plan.tokenizer in {"tokenizer", "tiktoken", "chars"},
          f"实际 {plan.tokenizer}")


# ---------------------------------------------------------------------------
# 6. 输出预留：截断检测
# ---------------------------------------------------------------------------


class _Resp:
    def __init__(self, text: str, reason: str | None) -> None:
        self.content = text
        metadata = {} if reason is None else {"finish_reason": reason}
        self.response_metadata = metadata


class _Client:
    def __init__(self, response: _Resp) -> None:
        self._response = response

    def invoke(self, messages):  # noqa: ANN001, ANN201
        return self._response


def check_truncation() -> None:
    section("6. 输出预留：finish_reason=length 必须被看见，而不是当正常回答")
    reset_finish_reason()
    llm = OpenAICompatibleLLM(client=_Client(_Resp("半句话", "length")), base_url="http://fake", model="m")
    text = llm.generate("system", "user")
    check("截断时仍返回模型给的文本", text == "半句话", text)
    check("finish_reason=length 被记录", last_finish_reason() == "length",
          f"实际 {last_finish_reason()}")
    check("is_truncated() 为 True", is_truncated())

    normal = OpenAICompatibleLLM(client=_Client(_Resp("完整回答。", "stop")), base_url="http://fake", model="m")
    normal.generate("system", "user")
    check("正常结束时 is_truncated() 为 False", not is_truncated())

    unknown = OpenAICompatibleLLM(client=_Client(_Resp("没有元数据", None)), base_url="http://fake", model="m")
    unknown.generate("system", "user")
    check("后端不给 finish_reason 时不臆测截断",
          last_finish_reason() is None and not is_truncated())
    check("输出上限来自配置（LLM_MAX_TOKENS 是预算与下发的同一个数）",
          get_settings().llm_max_tokens > 0)


# ---------------------------------------------------------------------------
# 7. 字符估算兜底
# ---------------------------------------------------------------------------


def check_char_fallback() -> None:
    section("7. 字符估算兜底：确定性、可复现、且宁可高估也不低估")
    counter = TokenCounter(strategy="chars", chars_per_token=1.2)
    check("1.2 字/token：12 字 → 10 token", counter.count("字" * 12) == 10,
          f"实际 {counter.count('字' * 12)}")
    check("空串 → 0", counter.count("") == 0)
    check("策略名可观测", counter.strategy == "chars", counter.strategy)
    check("取整向上（宁多算不少算）", counter.count("字" * 13) == 11,
          f"实际 {counter.count('字' * 13)}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    print("上下文预算自检（rag-context-budget）")
    check_budget_math()
    check_history_packing()
    check_overflow()
    check_packing_details()
    check_default_noop()
    check_truncation()
    check_char_fallback()

    print()
    if _failures:
        print(f"结果：{_checks} 项断言，{len(_failures)} 项失败")
        for label in _failures:
            print(f"  - {label}")
        return 1
    print(f"结果：{_checks} 项断言全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
