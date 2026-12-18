# -*- coding: utf-8 -*-
"""PDF 版面感知解析自检（MinerU content_list → 每页 Document）。

为什么需要这个脚本：
    MinerU 返回的 content_list 是一串带类型/页码的元素。把它渲染成每页文本时，
    标题层级、表格、阅读顺序、页眉页脚过滤、空页占位任何一处错了，都不会抛异常，
    只会让后续切块/检索/引用悄悄变差。本脚本把渲染规则逐条钉死。

判据：

    | 检查项            | 期望                                                    |
    |------------------|---------------------------------------------------------|
    | 每页一个 Document | 3 页（含 1 个空页）→ 3 个 Document，page=0,1,2，total_pages=3 |
    | 标题层级          | text_level=1 → ``# 标题``；text_level 超 6 截到 6 个 ``#``   |
    | 表格              | HTML 表格 → 表题 + 管道表（含 ``| --- |``）+ 表注，不残留标签 |
    | 公式 / 图片 / 列表 / 代码 | LaTeX ``$$``、``[图] 图注``、``- 项``、围栏代码块   |
    | 版式噪音          | header / footer / page_number / aside_text 被丢弃       |
    | 阅读顺序          | 输出顺序与 content_list 顺序一致（MinerU 已按版面排好）   |
    | 无图注图片        | 跳过，不产出空块/占位噪音                                 |
    | 空页占位          | 无任何块的页保留空文本 Document（页码不串位）             |
    | 页内去重          | 相邻重复块只保留一次                                      |
    | 服务不可达        | MineruClient 抛 MineruError（不是 httpx 异常/静默空列表） |
    | 真实 PDF（在线）  | 可连 MinerU 时解析 fixtures/pdf/*.pdf：页数、标题层级、页码 1 起 |

运行：
    .venv\\Scripts\\python.exe scripts\\check_pdf_layout.py

    第 [4] 节需要本地 MinerU 服务（.env 的 MINERU_API_URL）在跑；
    没启动时打印 [skip] 并跳过，不影响前 3 节的纯函数检查。

退出码：0 全部通过；1 存在失败项。
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from app.infrastructure.pdf_layout import (  # noqa: E402
    MineruClient,
    MineruError,
    content_list_to_documents,
    html_table_to_rows,
    render_content_item,
)

FAILURES: list[str] = []
TOTAL = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global TOTAL
    TOTAL += 1
    if condition:
        print(f"  [ok]   {label}")
    else:
        print(f"  [FAIL] {label} {detail}")
        FAILURES.append(label)


def sample_content_list() -> list[dict]:
    """覆盖所有渲染分支的合成 content_list（页 0 有内容、页 1 为空、页 2 列表+代码）。"""
    return [
        {"type": "header", "text": "内部资料 请勿外传", "page_idx": 0},
        {"type": "text", "text": "年度费用报告", "text_level": 1, "page_idx": 0},
        {"type": "text", "text": "左栏第一段：差旅报销执行新标准。", "page_idx": 0},
        {"type": "text", "text": "左栏第二段：住宿标准按城市分级。", "page_idx": 0},
        {"type": "text", "text": "右栏正文：跨栏阅读顺序不得错乱。", "page_idx": 0},
        {
            "type": "table",
            "table_caption": ["表1 差旅费用明细"],
            "table_body": (
                "<table><tr><th>项目</th><th>金额</th></tr>"
                "<tr><td>交通</td><td>1200</td></tr>"
                "<tr><td>住宿</td><td>800</td></tr></table>"
            ),
            "table_footnote": ["单位：元"],
            "page_idx": 0,
        },
        {"type": "equation", "text": "E = mc^2", "page_idx": 0},
        {"type": "image", "image_caption": ["图1 系统架构"], "page_idx": 0},
        {"type": "image", "img_path": "images/logo.jpg", "page_idx": 0},
        {"type": "page_number", "text": "1", "page_idx": 0},
        {"type": "footer", "text": "第 1 页 共 3 页", "page_idx": 0},
        {"type": "list", "list_items": ["第一项", "第二项"], "page_idx": 2},
        {
            "type": "code",
            "code_body": "print('hello')",
            "code_language": "python",
            "page_idx": 2,
        },
        {"type": "aside_text", "text": "侧边批注", "page_idx": 2},
        {"type": "unknown_kind", "text": "未知类型但有正文", "page_idx": 2},
    ]


def check_rendering() -> None:
    print("\n[1] content_list → 每页 Document")
    docs = content_list_to_documents(sample_content_list(), "/tmp/demo.pdf")
    meta = [d.metadata for d in docs]
    check("3 页（含 1 空页）产出 3 个 Document", len(docs) == 3, f"实际 {len(docs)}")
    check("page 元数据 0 起连续", [m["page"] for m in meta] == [0, 1, 2])
    check("total_pages 一致为 3", all(m["total_pages"] == 3 for m in meta))
    check("parser 标记为 mineru", all(m["parser"] == "mineru" for m in meta))
    check("source 原样写入", all(m["source"] == "/tmp/demo.pdf" for m in meta))

    page0 = docs[0].page_content
    page2 = docs[2].page_content
    check("标题按层级加 # 前缀", page0.startswith("# 年度费用报告"), page0[:30])
    check("阅读顺序与 content_list 顺序一致",
          page0.find("左栏第一段") < page0.find("左栏第二段") < page0.find("右栏正文"))
    check("表格保留表题", "表：表1 差旅费用明细" in page0)
    check("表格转成管道表（含表头分隔线）",
          "| 项目 | 金额 |" in page0 and "| --- | --- |" in page0, page0)
    check("表格数据行保留", "| 交通 | 1200 |" in page0 and "| 住宿 | 800 |" in page0)
    check("表注保留", "注：单位：元" in page0)
    check("表格无 HTML 标签残留", "<table>" not in page0 and "<td>" not in page0)
    check("公式渲染为 $$ 块", "$$" in page0 and "E = mc^2" in page0)
    check("图片保留图注", "[图] 图1 系统架构" in page0)
    check("页眉被丢弃", "内部资料 请勿外传" not in page0)
    check("页码/页脚被丢弃", "第 1 页 共 3 页" not in page0 and "[图] 1" not in page0)
    check("空页产出空文本占位", docs[1].page_content == "", repr(docs[1].page_content))
    check("列表渲染为连字符项", "- 第一项\n- 第二项" in page2, page2)
    check("代码块带语言围栏", "```python" in page2 and "print('hello')" in page2)
    check("页边批注被丢弃", "侧边批注" not in page2)
    check("未知类型有正文则保留", "未知类型但有正文" in page2)

    print("\n[1.1] 边界与去重")
    dedup_items = [
        {"type": "text", "text": "重复水印", "page_idx": 0},
        {"type": "text", "text": "重复水印", "page_idx": 0},
        {"type": "text", "text": "正文", "page_idx": 0},
    ]
    d = content_list_to_documents(dedup_items, "x.pdf")
    check("相邻重复块只保留一次", d[0].page_content.count("重复水印") == 1, d[0].page_content)
    deep = render_content_item({"type": "text", "text": "很深的标题", "text_level": 9})
    check("标题层级上限 6 个 #", deep == "###### 很深的标题", deep)
    empty = content_list_to_documents([], "x.pdf", total_pages=2)
    check("空 content_list + total_pages=2 → 2 个空页占位",
          len(empty) == 2 and all(not e.page_content for e in empty))
    check("空 content_list 且无 total_pages → 空列表",
          content_list_to_documents([], "x.pdf") == [])
    rows = html_table_to_rows("<table><tr><td>A</td><td>B</td></tr></table>")
    check("HTML 表格行解析", rows == [["A", "B"]], repr(rows))
    plain = html_table_to_rows("无表格标签的纯文本")
    check("无 <tr> 时降级为去标签文本", plain == [["无表格标签的纯文本"]], repr(plain))


def check_client_errors() -> None:
    print("\n[2] 服务不可达时的错误语义")
    fixture = PROJECT_ROOT / "tests" / "fixtures" / "sample.pdf"
    client = MineruClient("http://127.0.0.1:1", timeout=2)
    form = client._form_data()
    check("parse_method 默认 auto 并随请求发送", form.get("parse_method") == "auto", form)
    check("parse_method 可由构造参数覆盖",
          MineruClient("http://127.0.0.1:1", parse_method="ocr")._form_data().get("parse_method") == "ocr")
    try:
        client.parse(str(fixture))
        check("不可达地址抛 MineruError", False, "没有抛异常")
    except MineruError as exc:
        check("不可达地址抛 MineruError", True, str(exc))
        check("错误信息包含地址", "127.0.0.1:1" in str(exc), str(exc))
    except Exception as exc:  # noqa: BLE001
        check("不可达地址抛 MineruError", False, f"抛了 {type(exc).__name__}: {exc}")


def check_live() -> None:
    print("\n[3] 真实 PDF 在线解析（需要 MinerU 服务）")
    from app.core.config import get_settings

    settings = get_settings()
    if settings.pdf_parse_mode != "mineru":
        print("  [skip] PDF_PARSE_MODE != mineru，跳过在线解析")
        return
    try:
        client = MineruClient(
            settings.mineru_api_url,
            timeout=settings.mineru_timeout_seconds,
            backend=settings.mineru_backend,
            parse_method=settings.mineru_parse_method,
            lang_list=settings.mineru_lang_list,
            table_enable=settings.mineru_table_enable,
            formula_enable=settings.mineru_formula_enable,
            image_analysis=settings.mineru_image_analysis,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  [skip] 构造客户端失败：{exc}")
        return

    fixture = PROJECT_ROOT / "tests" / "fixtures" / "pdf" / "IT运维规范.pdf"
    try:
        docs = client.parse(str(fixture))
    except MineruError as exc:
        print(f"  [skip] MinerU 服务不可用（{settings.mineru_api_url}）：{exc}")
        return

    check("真实 PDF 解析出多页", len(docs) == 4, f"实际 {len(docs)}")
    check("metadata parser=mineru", all(d.metadata.get("parser") == "mineru" for d in docs))
    check("page 0 起且 total_pages 正确",
          [d.metadata["page"] for d in docs] == list(range(len(docs)))
          and all(d.metadata["total_pages"] == len(docs) for d in docs))
    text = "\n".join(d.page_content for d in docs)
    check("标题层级被识别为 Markdown 标题（# 前缀）",
          any(line.startswith("#") and "IT 运维规范" in line for line in text.splitlines()),
          text[:120])
    check("小节标题与正文完整可检索",
          "第 1 节 数据备份" in text and "全量备份" in text and "故障响应时限 15 分钟" in text)

    from app.infrastructure.parsing import CompositeDocumentParser

    pages = CompositeDocumentParser().parse(str(fixture))
    check("上游 CompositeDocumentParser 映射页码 1 起",
          [p.page_no for p in pages] == list(range(1, len(docs) + 1)),
          f"实际 {[p.page_no for p in pages]}")


def main() -> int:
    print("被测：app/infrastructure/pdf_layout.py（版面感知解析渲染）")
    check_rendering()
    check_client_errors()
    check_live()
    print(f"\n结果：{TOTAL - len(FAILURES)}/{TOTAL} 通过")
    if FAILURES:
        print("失败项：" + "；".join(FAILURES))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
