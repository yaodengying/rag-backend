# ... existing code ...
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# 本文件位于 app/infrastructure/ 下，要多上一级才到仓库根
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from app.infrastructure.loading import TEXT_ENCODINGS, _resolve_text_encoding  # noqa: E402

TEXT = "文档加载是 RAG 的第一步"
# Big5 是繁体专用字符集，不含「档」这类简体专用字（繁体作「檔」），
# 所以不能拿 TEXT 去编 Big5——会 UnicodeEncodeError。得用一段纯繁体字。
BIG5_TEXT = "繁體中文測試"

# (标签, 输入字节, 期望输出)
CASES: list[tuple[str, bytes, str | None]] = [
    ("UTF-8 无 BOM", TEXT.encode("utf-8"), "utf-8-sig"),
    ("UTF-8 有 BOM", TEXT.encode("utf-8-sig"), "utf-8-sig"),
    ("GB18030", TEXT.encode("gb18030"), "gb18030"),
    # 0xFF/0xFE 不在任何候选的合法首字节区间内（GB18030 首字节为 0x81~0xFE）
    ("四候选全失败", b"\xff\xfe\xff", None),
    ("空字节串", b"", "utf-8-sig"),
]

# 已知局限：gb18030 的首字节区间覆盖 Big5，所以繁体文件会被判成 gb18030（乱码而非报错）。
# 写成断言是为了让「调整候选顺序」必须显式发生，而不是悄悄改掉。
# 构造失败就跳过这一条——字符集可用性不该让整个脚本崩掉。
try:
    CASES.insert(3, ("Big5", BIG5_TEXT.encode("big5"), "gb18030"))
except (UnicodeEncodeError, LookupError) as exc:
    print(f"[skip] Big5 用例无法构造：{exc}")

failures: list[str] = []

print("被测：_resolve_text_encoding(path: Path) -> str | None")
print(f"候选顺序：{TEXT_ENCODINGS}\n")

with tempfile.TemporaryDirectory(prefix="rag-encoding-check-") as tmp:
    workdir = Path(tmp)

    print("[1] 入参（文件字节）→ 输出（编码名）")
    for label, raw, expected in CASES:
        path = workdir / f"{label}.txt"
        path.write_bytes(raw)
        actual = _resolve_text_encoding(path)
        if actual == expected:
            print(f"  [ok]   {label:<12} {raw[:12]!r:<20} -> {actual!r}")
        else:
            print(f"  [FAIL] {label:<12} {raw[:12]!r:<20} -> 期望 {expected!r}，实际 {actual!r}")
            failures.append(label)

# ... existing code ...