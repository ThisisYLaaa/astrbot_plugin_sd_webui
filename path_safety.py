"""路径安全工具：确保拼接结果始终落在指定根目录内。

本插件的历史实现把请求体 / LLM 工具参数里的 ``category``、``filename`` 直接拼进
``lora_dir``：``"../../.."``（相对穿越）或绝对路径 / 盘符（Windows 上
``Path(root) / "C:/x"`` 会整体丢弃 root）都能让写盘、读取、删除、重命名逃出
``lora_dir``，从而操作宿主上任意文件。

所有对外暴露的路径拼接一律改走 :func:`safe_join`。
"""

from __future__ import annotations

from pathlib import Path


def safe_join(base: Path | str, *parts: str | Path) -> Path | None:
    """把 ``parts`` 依次拼到 ``base`` 下，并保证结果不逃出 ``base``。

    允许相对路径与多级子目录（如 ``"character/xxx.json"``），拒绝：
    空段、绝对路径、盘符 / UNC 前缀，以及任何解析后落在 ``base`` 之外的路径。

    Args:
        base: 允许写入 / 读取的根目录。
        *parts: 依次拼接的路径段。

    Returns:
        已解析（resolve）的安全绝对路径；任一段不合法时返回 ``None``。
    """
    root = Path(base).resolve()
    for part in parts:
        text = str(part or "").replace("\\", "/").strip()
        if not text:
            return None
        # 绝对路径 / 盘符 / UNC：这些在 Windows 上会覆盖掉 root
        head = text.split("/", 1)[0]
        if text.startswith("/") or ":" in head:
            return None
        candidate = (root / text).resolve()
        # 必须严格位于当前 root 之内：既不许逃出，也不许等于 root 本身
        # （等于 root 意味着调用方可能作用到根目录，如 rename 掉整个 lora 目录）
        if candidate == root or root not in candidate.parents:
            return None
        root = candidate
    return root
