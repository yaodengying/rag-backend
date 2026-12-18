# -*- coding: utf-8 -*-
"""top-k 的解析与自适应选择（检索层唯一入口）。

为什么单独一个模块：
    「本次到底取几条」过去有三个答案——请求体 schema 的默认值、Settings 的
    默认值、RetrievalService 自己缓存的一份。三处只要漂一处，症状就是
    "改 .env 没反应"或者"接口查到的与问答用的不是同一套检索"，而且**没有
    任何报错**。现在收敛成两个纯函数，谁要 k 谁调它们，不再各自取默认值。

两个阶段：
    resolve_k   —— 请求值 / 配置默认 → 一个确定的整数（含服务端硬上限）。
    adaptive_k  —— adaptive 模式下，按**这一路自己的分数**把上面那个值再收缩。

为什么自适应不能看融合分（RRF）：
    融合分 = weight / (k + rank)，只由名次决定，与"有多相关"无关。
    拿它算落差，任何语料、任何查询都会得到同一条曲线——切出来的 k 与内容
    无关，等于换了个写法的固定值。所以自适应只作用于每路的原始分数：
    稠密路的余弦相似度、稀疏路的 BM25 分。

为什么 adaptive 默认关闭：
    它会改变每次请求实际返回的候选条数，而既有评估基线（README 里的 MRR
    表）是在固定 k 上量出来的。换了 k 的口径却不重跑评估，等于拿旧分数解释
    新行为。要开就显式设 `RETRIEVE_K_MODE=adaptive`，并先看
    `scripts/tune_retrieval.py` 打印的真实分数分布。
"""

from __future__ import annotations

from collections.abc import Sequence

from app.core.config import RERANK_K_HARD_LIMIT, TOP_K_HARD_LIMIT

__all__ = [
    "RERANK_K_HARD_LIMIT",
    "TOP_K_HARD_LIMIT",
    "adaptive_k",
    "resolve_k",
]


def resolve_k(
    requested: int | None,
    *,
    default: int,
    hard_limit: int = TOP_K_HARD_LIMIT,
) -> int:
    """把「请求传的 / 配置默认的」收敛成生效值。

    Args:
        requested: 调用方显式给的值；None 表示没表态，用 default
        default: 配置里的默认值（Settings 那一份，不是 schema 里另抄的）
        hard_limit: 服务端硬上限。HTTP 层的 `le` 校验是可以绕过的
            （直接调 service、以后加个新入口），这里是最后一道：一次
            10000 条的 Milvus limit 足够把检索拖垮，而症状只是"变慢了"。

    Returns:
        生效的 k。**不抬下限**：0 与负数原样返回，由下游按"<=0 就返回空"
        处理——那是调参时明确表达的"这一路先关掉"，不该被悄悄改成 1。

    为什么硬上限不止放在 schema 里：
        请求体校验只覆盖走 HTTP 的路径，而 `scripts/` 下的调参脚本都是
        直接构造 service 的。两处各写一个上限，迟早出现"接口最多 50、
        脚本能给 100"这种只在排查时才发现的偏差。
    """
    value = int(default if requested is None else requested)
    return min(value, int(hard_limit))


def adaptive_k(
    scores: Sequence[float],
    *,
    k_min: int,
    k_max: int,
    drop_ratio: float,
) -> int:
    """按「本路分数的最大相对落差」决定保留几条。

    Args:
        scores: 本路召回结果按其分数**降序**排列的分数（余弦 / BM25）
        k_min: 下限。宁可多留几条，也不要因为一条断崖切到只剩 1 条
        k_max: 上限，同时也是本次已经取到的条数——函数不会凭空多要
        drop_ratio: 断层判据：相邻两条的落差 ≥ drop_ratio × 本路最高分，
            才算"这里换主题了"。0 → 任何落差都算；1 → 几乎不切。

    Returns:
        保留条数，落在 `[min(k_min, n), min(k_max, n)]`。

    算法（确定性，便于测试）：
        1. 只考察让保留条数落在 [lo, hi] 的切点 `cut = lo .. hi-1`；
        2. 落差按**本路最高分**归一化——余弦的分数量级随查询变化
           （中文短查询整体落在 0.28~0.35），绝对落差没有可比性；
        3. 取落差最大的切点；并列时取**更靠前**的（少留）；
        4. 最大落差都不到 drop_ratio 就返回 hi：没有断层，按上限取。

    例（k_min=2, k_max=8, drop_ratio=0.25）：
        [0.90, 0.88, 0.30, 0.28] → 2
            （0.88→0.30 的落差是本路最高分的 0.64，断在这里）
        [0.30, 0.29, 0.28, 0.27] → 4
            （平滑衰减，最大落差仅 0.033，不构成断层，取满）
        [0.31] 且 k_min=4 → 1
            （本来就只有一条，下限不能凭空造出结果）
    """
    n = len(scores)
    if n == 0:
        return 0

    hi = min(int(k_max), n)
    lo = min(max(int(k_min), 1), hi)
    if hi <= lo:
        return hi

    top = abs(float(scores[0]))
    if top == 0.0:
        # 全为 0 分时没有任何可供判断的信息，按上限取——
        # 至少不会因为除零算出一个假切点。
        return hi

    best_cut = hi
    best_gap = 0.0
    for cut in range(lo, hi):
        gap = (float(scores[cut - 1]) - float(scores[cut])) / top
        if gap > best_gap:
            best_cut, best_gap = cut, gap

    if best_gap < float(drop_ratio):
        return hi
    return best_cut
