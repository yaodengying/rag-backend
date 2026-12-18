# -*- coding: utf-8 -*-
"""核对「配置的上下文窗口」「输出预留」与模型服务的实际行为是否一致。

为什么需要单独一个脚本：
    `LLM_CONTEXT_WINDOW` 是整个上下文预算公式里的 `W`。填错了不会有任何
    报错——预算照算、提示词照发，只是后端按它自己的 `num_ctx` 悄悄截断，
    而截断发生在中段：模型看到的是残缺资料，却会照常生成一条通顺的回答。
    这是 skill（rag-context-budget）列的第一个计算错误，也是唯一能让
    整套预算静默失效的因素。

    `LLM_MAX_TOKENS` 同理：字段名不对时后端会**直接忽略**它（实测 Ollama
    对 max_completion_tokens 完全无视），输出预留等于没设。所以本脚本除窗口外，
    还会用一次 8 token 的最小生成验证"输出上限真的生效"。

怎么拿到"实际值"：
    Ollama 从 0.1x 起在 `/api/ps` 里给出已加载模型的 `context_length`，
    这是**运行时真实生效**的 num_ctx（不是模型元数据里的最大上下文）。
    同时 `/api/show` 能给出"Modelfile 里是否显式写了 num_ctx"以及模型
    支持的最大上下文——两者不是一回事：
        模型最大 32768  ≠  服务端实际给 4096
    vLLM / LM Studio / llama.cpp 没有这个接口，脚本会如实报"未知"并给出
    手工对齐方式，不会瞎猜一个数字。

退出码：
    0 窗口一致且输出上限生效
    1 窗口不一致，或后端忽略了输出上限（按提示修改）
    2 无法判定窗口（服务没起 / 模型未加载 / 不是 Ollama），需要人工核对

运行：
    .venv\\Scripts\\python.exe scripts\\check_context_window.py
    .venv\\Scripts\\python.exe scripts\\check_context_window.py --load   # 允许先加载模型
    .venv\\Scripts\\python.exe scripts\\check_context_window.py --window 4096
    .venv\\Scripts\\python.exe scripts\\check_context_window.py --skip-output-check
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

import httpx  # noqa: E402

from app.core.config import get_settings  # noqa: E402

_NUM_CTX_RE = re.compile(r"^\s*num_ctx\s+(\d+)\s*$", re.MULTILINE)
_OK = "✅"
_WARN = "⚠️ "
_FAIL = "❌"


def _root_of(base_url: str) -> str:
    """把 OpenAI 兼容端点还原成 Ollama 原生根地址。

    `LLM_BASE_URL` 形如 http://<host>:11434/v1；原生接口在同一个 host 的
    /api/* 下。只剥末尾的 /v1，不动其它路径（反代可能挂在 /ollama/v1）。
    """
    root = (base_url or "").strip().rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    return root


def _show(root: str, model: str) -> dict | None:
    """POST /api/show：模型元数据（是否显式 num_ctx、模型最大上下文）。"""
    try:
        response = httpx.post(
            f"{root}/api/show", json={"model": model}, timeout=10.0
        )
        response.raise_for_status()
        return response.json()
    except Exception:  # noqa: BLE001 - 不是 Ollama 或版本太老，按"未知"处理
        return None


def _ps(root: str) -> list[dict] | None:
    """GET /api/ps：已加载模型列表（含运行时 context_length）。"""
    try:
        response = httpx.get(f"{root}/api/ps", timeout=5.0)
        response.raise_for_status()
        body = response.json()
        models = body.get("models")
        return models if isinstance(models, list) else None
    except Exception:  # noqa: BLE001
        return None


def _load_model(root: str, model: str) -> bool:
    """触发一次最小生成，把模型加载进内存（之后 /api/ps 才有数据）。"""
    try:
        response = httpx.post(
            f"{root}/api/generate",
            json={
                "model": model,
                "prompt": "hi",
                "stream": False,
                "keep_alive": "120s",
                "options": {"num_predict": 1},
            },
            timeout=180.0,
        )
        response.raise_for_status()
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  [warn] 加载模型失败：{exc}")
        return False


def _pick(entries: list[dict], model: str) -> dict | None:
    """在 /api/ps 里找到目标模型（容忍 name 带 tag）。"""
    for entry in entries:
        name = str(entry.get("name") or entry.get("model") or "")
        if name == model or name.split(":")[0] == model.split(":")[0]:
            return entry
    return None


def _explicit_num_ctx(show: dict | None) -> int | None:
    """Modelfile/请求里**显式**设置的 num_ctx（没有就是 None，不代表 0）。"""
    parameters = str((show or {}).get("parameters") or "")
    match = _NUM_CTX_RE.search(parameters)
    return int(match.group(1)) if match else None


def _model_max_ctx(show: dict | None) -> int | None:
    """模型架构支持的最大上下文（qwen2.context_length 等）。"""
    info = (show or {}).get("model_info") or {}
    for key, value in info.items():
        if key.endswith(".context_length") and isinstance(value, int):
            return value
    return None


def _print_fix(configured: int, actual: int) -> None:
    print("\n对齐方式（二选一，改完都要重新核对）：")
    print(f"  A. 把服务端窗口调到配置值 {configured}（推荐：质量更好）")
    print(f"     systemd:  Environment=OLLAMA_CONTEXT_LENGTH={configured}")
    print(f"     docker :  docker run -e OLLAMA_CONTEXT_LENGTH={configured} ...")
    print("     或 Modelfile:  PARAMETER num_ctx " + str(configured))
    print("                    ollama create <name> -f Modelfile")
    print(f"  B. 把应用窗口降到服务端值 {actual}（会更快触发证据/历史裁剪）")
    print(f"     .env 新增/修改：LLM_CONTEXT_WINDOW={actual}")
    print("     （.env.example 只是模板，不会被自动加载；.env 里原本可能没有这一项）")
    print("\n注意：Ollama 的 num_ctx 是「提示词 + 生成」共用的总窗口，")
    print("      LLM_MAX_TOKENS（输出预留）已经从这个窗口里扣掉。")


def _check_output_cap(
    base_url: str, model: str, api_key: str, field: str, limit: int = 8
) -> bool | None:
    """发一次 8 token 的最小生成，验证"输出上限"是否真的被后端执行。

    为什么必须实测而不是看配置：字段名不对时后端不报错、只是忽略它。
    实测 Ollama 0.40.5 对 `max_completion_tokens` 完全无视（限制 8 token
    却输出 477，finish_reason 仍是 stop），换回 `max_tokens` 才得到 8 token
    与 finish_reason=length。只看配置永远发现不了这件事。
    """
    url = f"{base_url.rstrip('/')}/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "用中文写一段300字的巡检说明。"}],
        "stream": False,
        field: limit,
    }
    try:
        response = httpx.post(
            url,
            json=body,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=180.0,
        )
        response.raise_for_status()
        data = response.json()
    except Exception as exc:  # noqa: BLE001 - 探测失败不阻断窗口检查
        print(f"\n{_WARN} 输出预留检查未执行（{exc}）")
        return None

    choice = (data.get("choices") or [{}])[0]
    reason = str(choice.get("finish_reason") or "")
    tokens = (data.get("usage") or {}).get("completion_tokens")
    print(
        f"\n输出预留检查（{field}={limit}）：finish_reason={reason or '未知'}，"
        f"completion_tokens={tokens}"
    )
    honored = reason.lower() in {"length", "max_tokens", "max_output_tokens"} or (
        isinstance(tokens, int) and tokens <= limit + 1
    )
    if honored:
        print(f"{_OK} 输出上限生效：答案不会被静默截断")
        return True
    print(f"{_FAIL} 后端**忽略**了 {field}={limit}（实际输出 {tokens} token）——输出预留等于没设。")
    print("   改 LLM_MAX_TOKENS_FIELD（本地后端应为 max_tokens），")
    print("   或确认后端支持该字段；两条都做不到时，只能靠 truncated 兜底（也检测不到）。")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="核对窗口与输出预留是否与服务端实际行为一致")
    parser.add_argument("--base-url", default=None, help="默认取 LLM_BASE_URL")
    parser.add_argument("--model", default=None, help="默认取 LLM_MODEL")
    parser.add_argument("--window", type=int, default=None, help="默认取 LLM_CONTEXT_WINDOW")
    parser.add_argument(
        "--load", action="store_true", help="模型未加载时先触发一次最小生成"
    )
    parser.add_argument(
        "--skip-output-check", action="store_true", help="跳过一次 8 token 的输出上限探测"
    )
    args = parser.parse_args()

    settings = get_settings()
    base_url = args.base_url or settings.llm_base_url
    model = args.model or settings.llm_model
    configured = int(args.window or settings.llm_context_window)
    root = _root_of(base_url)

    print("上下文窗口与输出预留 对齐检查")
    print(f"  端点        : {base_url}")
    print(f"  Ollama 根   : {root}")
    print(f"  模型        : {model}")
    print(f"  配置窗口 W  : {configured}")
    print(
        "  配置来源    : "
        + (
            ".env / 环境变量"
            if "llm_context_window" in settings.model_fields_set
            else "类默认值（.env 里没有 LLM_CONTEXT_WINDOW）"
        )
    )
    print(f"  输出预留 R  : {settings.llm_max_tokens}（字段 {settings.llm_max_tokens_field}）")

    cap_ok: bool | None = None
    if not args.skip_output_check:
        cap_ok = _check_output_cap(
            base_url,
            model,
            settings.llm_api_key_or_placeholder,
            settings.llm_max_tokens_field,
        )

    show = _show(root, model)
    if show is None:
        print(f"\n{_WARN} 无法访问 {root}/api/show —— 不是 Ollama，或服务未启动。")
        print("   vLLM:     启动参数 --max-model-len 必须等于 LLM_CONTEXT_WINDOW")
        print("   LM Studio: 模型设置里的 Context Length 必须等于 LLM_CONTEXT_WINDOW")
        print("   llama.cpp: -c/--ctx-size 必须等于 LLM_CONTEXT_WINDOW")
        print("   云端 API:  以厂商文档的上下文上限为准，并留出输出预留")
        return 1 if cap_ok is False else 2

    explicit = _explicit_num_ctx(show)
    model_max = _model_max_ctx(show)
    print(f"  显式 num_ctx: {explicit if explicit is not None else '未设置（用服务端默认）'}")
    print(f"  模型最大上下文: {model_max if model_max is not None else '未知'}")

    entries = _ps(root) or []
    entry = _pick(entries, model)
    if entry is None and args.load:
        print("\n  模型未加载，按 --load 触发一次最小生成 ...")
        if _load_model(root, model):
            entry = _pick(_ps(root) or [], model)

    actual: int | None = None
    if entry is not None:
        raw = entry.get("context_length")
        if isinstance(raw, int):
            actual = raw
    if actual is None:
        print(f"\n{_WARN} 模型未加载或该 Ollama 版本不返回 context_length，无法判定。")
        print("   先加载一次（或加 --load 重跑），或按下面的方式手工确认：")
        print("     ollama ps                       # 新版会显示 context 列")
        print("     OLLAMA_DEBUG=1 ollama serve     # 加载日志里搜 n_ctx")
        return 1 if cap_ok is False else 2

    print(f"  运行时窗口  : {actual}")
    window_ok = actual == configured
    if window_ok:
        print(f"\n{_OK} 窗口一致：预算公式用的就是真实窗口。")
    else:
        print(f"\n{_FAIL} 窗口不一致：配置 {configured}，实际 {actual}。")
        if configured > actual:
            print(
                f"   预算会按 {configured} 计算，但服务端只有 {actual}："
                "提示词超出的部分会被**静默截断**（通常是中段资料）。"
            )
        else:
            print(
                f"   预算比服务端保守（{configured} < {actual}）：不会截断，"
                "但证据被过度裁剪、利用率偏低。"
            )
        _print_fix(configured, actual)

    if window_ok and cap_ok is not False:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
