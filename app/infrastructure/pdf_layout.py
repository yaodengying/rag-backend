# -*- coding: utf-8 -*-
"""PDF 版面感知语义解析：调用本地 MinerU API，把 PDF 解析成「每页一份结构化文本」。

为什么不直接用 PyPDFLoader：
    PyPDFLoader 只按字符流抽文本，拿不到版面信息：
      - 双栏/多栏文档按行切，左右栏内容交错，阅读顺序是错的；
      - 标题、正文、表格、图注全混成一段纯文本，语义层级丢失；
      - 扫描件（图片型 PDF）抽不出任何文字，只能整份拒绝。
    MinerU 做的是版面感知解析：版面检测（标题/正文/表格/图片/公式）→ 阅读顺序重排
    → 表格还原为 HTML → 公式 LaTeX → 扫描页 OCR，输出按阅读顺序排列的 content_list。

本模块只负责两件事（框架相关，不碰数据库/切分）：
    1. ``MineruClient.parse(path)``：上传 PDF 到 MinerU ``/file_parse``，取回 content_list；
    2. ``content_list_to_documents(items, source)``：把 content_list 渲染成
       **每页一个 LangChain Document**（metadata 的 page 保持 0 起，与 PyPDFLoader 一致），
       供上游 ``loading.LangChainDocumentLoader`` 统一交给 parsing.py 映射为 Page。

渲染规则（保留语义、去掉版式噪音）：
    | content_list 元素 | 渲染结果                                     |
    |------------------|----------------------------------------------|
    | text（无 text_level） | 正文段落                                  |
    | text（text_level=N）/ title | ``#`` × N 开头的 Markdown 标题        |
    | table            | 表题 + 管道分隔 Markdown 表格 + 表注          |
    | equation         | ``$$ ... $$`` LaTeX 块                       |
    | image / chart    | ``[图] 图注``（无图注的纯图片直接跳过，不塞噪音） |
    | list             | 每个条目一行 ``- ...``                       |
    | code             | 围栏代码块                                   |
    | header / footer / page_number / aside_text | 丢弃（页眉页脚、印刷页码是版式噪音） |
    块之间用空行分隔；页内相邻完全相同的块去重（重复标题/水印）。

页码语义：
    content_list 的 ``page_idx`` 是 0 起物理页序号。即便某页没有任何可输出块
    （例如纯插图页），也会产出一个空文本 Document 占位，保证后面页的
    page_idx 与物理页一一对应、不串页。``total_pages`` 取 max(page_idx)+1
    与调用方给的页数（mineru 响应里没有单独总页数）两者较大值。

错误语义：
    本模块的网络/响应失败一律抛 ``MineruError``（不抛 AppError）——是否降级
    由加载层决定（``MINERU_FALLBACK``），这样「MinerU 挂了」与「PDF 本身坏了」
    能区分开：前者可回退 PyPDFLoader，后者回退也没用。
"""

from __future__ import annotations

import json
import logging
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable

import httpx
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# 丢弃的版式噪音类型：页眉、页脚、印刷页码、页边注记
_NOISE_TYPES = {"header", "footer", "page_number", "aside_text"}

# 渲染块在页内的分隔符：空行让 RecursiveCharacterTextSplitter 优先按段落切
_BLOCK_SEPARATOR = "\n\n"

_WS_RE = re.compile(r"[ \t\r\f\v]+")
_TAG_RE = re.compile(r"<[^>]+>")


class MineruError(RuntimeError):
    """MinerU 调用或响应解析失败（网络、超时、HTTP 错误、响应缺字段）。"""


# ---------------------------------------------------------------------------
# 表格：MinerU 的 table_body 是 HTML，转成可读、对 LLM 友好的管道表格
# ---------------------------------------------------------------------------


class _TableHTMLParser(HTMLParser):
    """从 ``<table>`` HTML 里抽取二维单元格文本（忽略 colspan/rowspan 的合并语义）。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self._row = []
        elif tag in {"td", "th"}:
            self._cell = []
        elif tag in {"br", "p", "div"} and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"}:
            if self._cell is not None and self._row is not None:
                self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr":
            if self._row is not None and any(cell for cell in self._row):
                self.rows.append(self._row)
            self._row = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def html_table_to_rows(html: str) -> list[list[str]]:
    """把 HTML 表格解析成二维文本行；解析不出 ``<tr>`` 时退回去标签纯文本。"""
    if not html or not html.strip():
        return []
    parser = _TableHTMLParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # noqa: BLE001 - 畸形 HTML 不该让整份文档失败
        logger.debug("表格 HTML 解析异常，降级为去标签文本")
    if parser.rows:
        return parser.rows
    text = " ".join(_TAG_RE.sub(" ", html).split())
    return [[text]] if text else []


def _render_table_rows(rows: list[list[str]]) -> str:
    """二维单元格 → Markdown 管道表（首行当表头，带分隔线）。"""
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]

    def cell(text: str) -> str:
        return text.replace("|", "\\|").replace("\n", " ").strip()

    lines = ["| " + " | ".join(cell(c) for c in padded[0]) + " |"]
    lines.append("| " + " | ".join("---" for _ in range(width)) + " |")
    for row in padded[1:]:
        lines.append("| " + " | ".join(cell(c) for c in row) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# content_list 元素 → 文本块
# ---------------------------------------------------------------------------


def _as_text_list(value: object) -> list[str]:
    """MinerU 的 caption/footnote 可能是字符串或字符串列表，统一成非空字符串列表。"""
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif isinstance(item, dict):
                text = str(item.get("text") or "").strip()
                if text:
                    out.append(text)
        return out
    return [str(value).strip()] if str(value).strip() else []


def _render_table(item: dict[str, Any]) -> str:
    lines: list[str] = []
    for cap in _as_text_list(item.get("table_caption")):
        lines.append(f"表：{cap}")
    html = str(item.get("table_body") or item.get("html") or item.get("text") or "")
    table = _render_table_rows(html_table_to_rows(html))
    if table:
        lines.append(table)
    for note in _as_text_list(item.get("table_footnote")):
        lines.append(f"注：{note}")
    return "\n".join(lines)


def _render_image(item: dict[str, Any]) -> str:
    """图片只保留图注/图注脚（OCR 文本由 MinerU 以 text 块单独给出）。"""
    lines: list[str] = []
    captions = _as_text_list(item.get("image_caption")) or _as_text_list(
        item.get("chart_caption")
    )
    for cap in captions:
        lines.append(f"[图] {cap}")
    for note in _as_text_list(item.get("image_footnote")) or _as_text_list(
        item.get("chart_footnote")
    ):
        lines.append(f"注：{note}")
    return "\n".join(lines)


def _render_equation(item: dict[str, Any]) -> str:
    raw = str(item.get("text") or item.get("content") or item.get("latex") or "").strip()
    if not raw:
        return ""
    if raw.startswith("$$") and raw.endswith("$$"):
        return raw
    return f"$$\n{raw}\n$$"


def _render_list(item: dict[str, Any]) -> str:
    entries = item.get("list_items")
    if not isinstance(entries, list):
        text = str(item.get("text") or "").strip()
        return text
    lines: list[str] = []
    for entry in entries:
        text = str(entry).strip() if not isinstance(entry, str) else entry.strip()
        if not text:
            continue
        lines.append(text if text.startswith(("- ", "* ")) else f"- {text}")
    return "\n".join(lines)


def _render_code(item: dict[str, Any]) -> str:
    body = str(item.get("code_body") or item.get("text") or "").strip()
    if not body:
        return ""
    lines: list[str] = [f"```{item.get('code_language') or ''}".rstrip()]
    lines.append(body)
    lines.append("```")
    return "\n".join(lines)


def _render_heading(text: str, level: int) -> str:
    level = max(1, min(int(level), 6))
    stripped = text.lstrip()
    if stripped.startswith("#"):
        return text
    return f"{'#' * level} {text}"


def render_content_item(item: dict[str, Any]) -> str:
    """把单个 content_list 元素渲染成文本块；应丢弃的元素返回空串。"""
    if not isinstance(item, dict):
        return ""
    kind = str(item.get("type") or "").strip().lower()
    if kind in _NOISE_TYPES:
        return ""
    if kind in {"title", "heading"}:
        text = str(item.get("text") or "").strip()
        level = item.get("text_level") or item.get("level") or 1
        return _render_heading(text, int(level)) if text else ""
    if kind == "text":
        text = str(item.get("text") or "").strip()
        if not text:
            return ""
        level = item.get("text_level")
        if isinstance(level, int) and not isinstance(level, bool) and level >= 1:
            return _render_heading(text, level)
        return text
    if kind == "table":
        return _render_table(item)
    if kind == "equation":
        return _render_equation(item)
    if kind in {"image", "chart"}:
        return _render_image(item)
    if kind == "list":
        return _render_list(item)
    if kind == "code":
        return _render_code(item)
    # 未知类型：有正文就保留，没有就丢弃（不猜语义）
    return str(item.get("text") or "").strip()


# ---------------------------------------------------------------------------
# content_list → 每页一个 Document
# ---------------------------------------------------------------------------


def content_list_to_documents(
    items: Iterable[dict[str, Any]],
    source: str,
    total_pages: int | None = None,
) -> list[Document]:
    """把 MinerU content_list 按页分组并渲染成 Document 列表（0 起 page 元数据）。

    Args:
        items: content_list（按阅读顺序排列的元素列表）
        source: 源文件路径（写入 metadata["source"]）
        total_pages: 已知总页数；None 时由最大的 page_idx 推断

    Returns:
        每页一个 Document（含空页占位），metadata 含 source/page/total_pages/parser。
    """
    pages: dict[int, list[str]] = {}
    max_page_idx = -1
    for item in items or []:
        if not isinstance(item, dict):
            continue
        raw_idx = item.get("page_idx", 0)
        try:
            page_idx = int(raw_idx)
        except (TypeError, ValueError):
            page_idx = 0
        if page_idx < 0:
            page_idx = 0
        max_page_idx = max(max_page_idx, page_idx)
        block = render_content_item(item).strip()
        if not block:
            continue
        bucket = pages.setdefault(page_idx, [])
        # 页内相邻重复块去重（同一标题被重复检测、水印文字等）
        if bucket and bucket[-1] == block:
            continue
        bucket.append(block)

    page_count = max(max_page_idx + 1, int(total_pages or 0))
    if page_count <= 0:
        return []

    documents: list[Document] = []
    for page_idx in range(page_count):
        text = _BLOCK_SEPARATOR.join(pages.get(page_idx, []))
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": source,
                    "page": page_idx,  # 0 起，与 PyPDFLoader 对齐；parsing.py 统一 +1
                    "total_pages": page_count,
                    "parser": "mineru",
                },
            )
        )
    return documents


# ---------------------------------------------------------------------------
# MinerU HTTP 客户端
# ---------------------------------------------------------------------------


class MineruClient:
    """MinerU 3.x ``POST /file_parse`` 客户端（同步 httpx）。"""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 180.0,
        backend: str = "pipeline",
        parse_method: str = "auto",
        lang_list: str = "ch",
        table_enable: bool = True,
        formula_enable: bool = True,
        image_analysis: bool = True,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = float(timeout)
        self._backend = backend
        self._parse_method = parse_method
        self._lang_list = lang_list
        self._table_enable = table_enable
        self._formula_enable = formula_enable
        self._image_analysis = image_analysis

    @property
    def base_url(self) -> str:
        """服务根地址（无尾斜杠）。"""
        return self._base_url

    def _form_data(self) -> dict[str, str]:
        return {
            "backend": self._backend,
            "lang_list": self._lang_list,
            "parse_method": self._parse_method,
            "table_enable": "true" if self._table_enable else "false",
            "formula_enable": "true" if self._formula_enable else "false",
            "image_analysis": "true" if self._image_analysis else "false",
            "return_md": "false",
            "return_content_list": "true",
            "return_middle_json": "false",
            "return_model_output": "false",
            "return_images": "false",
            "response_format_zip": "false",
        }

    def parse(self, file_path: str) -> list[Document]:
        """解析 PDF 并返回按页的 Document 列表。

        Raises:
            MineruError: 连接失败、超时、HTTP 非 200、任务失败或响应缺 content_list
        """
        path = Path(file_path)
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise MineruError(f"读取 PDF 失败：{exc}") from exc

        # 固定用 ASCII 文件名上传：MinerU 内部会用上传文件名建目录，中文文件名在
        # 部分 Windows/HTTP 组合下会被错误解码（实测出现乱码文件名）。
        files = {"files": ("document.pdf", data, "application/pdf")}
        url = f"{self._base_url}/file_parse"
        try:
            with httpx.Client(timeout=self._timeout, trust_env=False) as client:
                response = client.post(url, files=files, data=self._form_data())
        except httpx.TimeoutException as exc:
            raise MineruError(
                f"请求超时（>{self._timeout:g}s，{self._base_url}），"
                "可在 .env 调大 MINERU_TIMEOUT_SECONDS"
            ) from exc
        except httpx.HTTPError as exc:
            raise MineruError(f"无法连接 MinerU（{self._base_url}）：{exc}") from exc

        if response.status_code != 200:
            detail = self._error_detail(response)
            raise MineruError(f"MinerU 返回 HTTP {response.status_code}：{detail}")

        try:
            payload = response.json()
        except ValueError as exc:
            raise MineruError("MinerU 响应不是合法 JSON") from exc

        if not isinstance(payload, dict) or payload.get("status") != "completed":
            error = payload.get("error") if isinstance(payload, dict) else None
            status = payload.get("status") if isinstance(payload, dict) else None
            raise MineruError(f"MinerU 解析未完成（status={status}）：{error or '未知错误'}")

        results = payload.get("results")
        entry: Any = None
        if isinstance(results, dict) and results:
            entry = next(iter(results.values()))
        elif isinstance(results, list) and results:
            entry = results[0]
        if not isinstance(entry, dict):
            raise MineruError("MinerU 响应缺少 results")

        raw = entry.get("content_list")
        if isinstance(raw, str):
            try:
                items = json.loads(raw)
            except ValueError as exc:
                raise MineruError("content_list 不是合法 JSON") from exc
        elif isinstance(raw, list):
            items = raw
        else:
            raise MineruError("MinerU 响应缺少 content_list")
        if not isinstance(items, list):
            raise MineruError("content_list 不是数组")

        documents = content_list_to_documents(items, str(path))
        logger.debug(
            "MinerU 解析完成：%s → %s 页（%s 个元素）", path.name, len(documents), len(items)
        )
        return documents

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        try:
            payload = response.json()
        except ValueError:
            return response.text.strip()[:200] or "无错误详情"
        if isinstance(payload, dict):
            for key in ("error", "detail", "message"):
                value = payload.get(key)
                if value:
                    return str(value)[:300]
        return str(payload)[:300]
