"""文档相关 DTO。

status 用 Literal 收窄取值范围：上游写错状态时在序列化处就暴露，
而不是让前端拿到一个它不认识的值。
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    """文档元数据响应。

    status 语义：
        processing 解析中（前端应轮询或提示等待）
        ready      可检索
        failed     失败，error 字段给出原因
    """

    id: str
    kb_id: str
    filename: str
    status: Literal["processing", "ready", "failed"] = "processing"
    chunk_count: int = 0
    error: str = ""
    created_at: datetime | None = None
    content_hash: str = Field(
        "", description="原始文件正文 SHA-256（十六进制）；空串表示未计算"
    )
    file_size: int = Field(0, ge=0, description="原始文件字节数；0 表示未知")


class DocumentChunkOut(BaseModel):
    """文档切片详情。

    chunk_index 为文档内 0 起的顺序号；text 是完整片段正文（不截断）。
    page 与检索引用口径一致：形如「第3页」/「第3-5页」，未知为 null；
    page_start / page_end 为原始页码区间（1-based，未知为 null）。
    char_count / byte_count 为正文的字符数与 UTF-8 字节数。
    """

    chunk_id: str
    doc_id: str
    chunk_index: int = 0
    page: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    char_count: int = 0
    byte_count: int = 0
    text: str = ""


class UploadResponse(BaseModel):
    """单文件上传结果。"""

    document: DocumentOut
    message: str = Field("", description="附加提示，如失败原因")
