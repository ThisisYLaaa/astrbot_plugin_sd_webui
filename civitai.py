"""Civitai API 模块（复用 AutoCivitai/civ_shared.py 统一契约）。

提供模型搜索、详情获取、下载与格式化功能；底层线程池与 Civitai 调用统一对齐
`civ_shared`，与 `astrbot_plugin_civitai_master` 使用同一套命名与行为契约。
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from astrbot.api import logger


def resolve_autocivitai_dir() -> Path:
    """外部 AutoCivitai 目录（找不到就返回最可能的位置，不保证存在）。"""
    if os.environ.get("AUTOCIVITAI_DIR", "").strip():
        return Path(os.environ["AUTOCIVITAI_DIR"].strip())
    candidates: list[Path] = []
    try:
        from astrbot.core.utils.astrbot_path import get_astrbot_data_path

        data_path = Path(get_astrbot_data_path())
        candidates.append(data_path / "AutoCivitai")
        # AstrBot 环境根目录下的 AutoCivitai：<env_root>/AutoCivitai
        candidates.append(data_path.parent / "AutoCivitai")
        candidates.append(data_path.parent.parent / "AutoCivitai")
    except Exception:
        pass
    candidates.append(Path.home() / "AutoCivitai")
    candidates.append(Path.home() / "AstrBot" / "AutoCivitai")
    for c in candidates:
        try:
            if c.is_dir():
                return c
        except Exception:
            continue
    return candidates[0] if candidates else Path(".")


def resolve_civ_shared_dir() -> Path:
    """`civ_shared.py` / `civitai_api.py` 所在目录。

    外部 AutoCivitai（`AUTOCIVITAI_DIR` 或自动探测）里确实有这个模块时优先用它，
    否则退回插件自带的 `vendor/` 快照 —— 这样单独装插件也能加载。
    """
    ext = resolve_autocivitai_dir()
    try:
        if (ext / "civ_shared.py").is_file():
            return ext
    except Exception:
        pass
    vendored = Path(__file__).resolve().parent / "vendor"
    if (vendored / "civ_shared.py").is_file():
        return vendored
    return ext


_CIV_SHARED_DIR = resolve_civ_shared_dir()
if str(_CIV_SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(_CIV_SHARED_DIR))

try:
    import importlib

    import civ_shared as _shared
    # AutoCivitai/ 位于 AstrBot 插件热重载边界之外：插件 reload 只清理
    # data.plugins.*，civ_shared 仍留在 sys.modules 里跑旧代码。这里强制
    # 刷新一次，改完 civ_shared.py 后 reload 插件即可生效（无需重启 AstrBot）。
    _shared = importlib.reload(_shared)
    civitai_api = _shared.ensure_civitai_api()
    _HAS_CIVITAI = True
    _IMPORT_ERROR = ""
except Exception as e:
    _shared = None
    civitai_api = None
    _HAS_CIVITAI = False
    _IMPORT_ERROR = str(e)
    logger.warning(f"[Civitai] 无法加载 civ_shared / civitai_api 模块: {e}")


def ensure_civitai_api():
    if not _HAS_CIVITAI or _shared is None:
        raise RuntimeError(f"civitai_api 模块不可用: {_IMPORT_ERROR}")
    return _shared.ensure_civitai_api()


# ============ 统一标准接口（与 civitai_master 对齐） ============

pool_run = _shared.pool_run if _shared else None
pool_stats = _shared.pool_stats if _shared else (lambda: {})
compute_sha256 = _shared.compute_sha256 if _shared else None
compute_sha256_async = _shared.compute_sha256_async if _shared else None
fetch_version_by_hash = _shared.fetch_version_by_hash if _shared else None
get_model_compact = _shared.get_model_compact if _shared else None
download_model_file = _shared.download_model_file if _shared else None
download_model_file_async = _shared.download_model_file_async if _shared else None
parse_model_url = _shared.parse_model_url if _shared else (lambda url: (None, None))


async def search_models(
    query: str = "",
    types: str | list[str] | None = None,
    base_models: str | list[str] | None = None,
    sort: str = "Most Downloaded",
    period: str = "AllTime",
    limit: int = 20,
    cursor: int | None = None,
    nsfw: bool | None = None,
) -> dict:
    """异步搜索模型，返回 {items, metadata}（失败抛异常供调用方展示）。"""
    ensure_civitai_api()
    return await _shared.search_models(
        query=query,
        types=types,
        base_models=base_models,
        sort=sort,
        period=period,
        limit=limit,
        cursor=cursor,
        nsfw=nsfw,
        raise_on_error=True,
    )


async def fetch_model_detail(model_id: int, timeout: float = 30.0) -> dict:
    """拉取模型详情（失败抛异常供调用方展示）。"""
    ensure_civitai_api()
    return await _shared.fetch_model_detail(
        int(model_id), timeout=timeout, raise_on_error=True
    )


# 旧名兼容别名
_resolve_autocivitai_dir = resolve_autocivitai_dir
_ensure_available = ensure_civitai_api
start_civ_thread = pool_run
run_civ = pool_run
search_models_async = search_models
get_model_detail_async = fetch_model_detail
get_model_compact_async = get_model_compact
download_with_progress = download_model_file


async def stream_download_async(
    download_url: str,
    save_path: Path | str,
    timeout: int = 3600,
    chunk_size: int = 1 << 20,
) -> tuple[bool, str]:
    ensure_civitai_api()
    return await _shared.download_model_file_async(
        download_url, save_path, timeout=timeout, chunk_size=chunk_size
    )


# ============ 格式化函数 ============

def format_search_for_forward(items: list[dict]) -> list[str]:
    """将搜索结果格式化为合并消息节点列表。"""
    nodes: list[str] = []
    for idx, item in enumerate(items, 1):
        stats = item.get("stats", {})
        download_count = stats.get("downloadCount", 0)
        thumbs_up = stats.get("thumbsUpCount", 0)
        thumbs_down = stats.get("thumbsDownCount", 0)
        comment_count = stats.get("commentCount", 0)
        tipped_amount = stats.get("tippedAmountCount", 0)

        base_models = item.get("baseModels") or []
        model_type = item.get("type", "")
        model_name = item.get("name", "")
        model_id = item.get("id", "")
        nsfw = item.get("nsfw", False)

        versions = item.get("modelVersions") or []
        version_names = [v.get("name", "") for v in versions if v.get("name")]

        lines = [
            f"📌 #{idx} {model_name}",
            f"UID: {model_id}",
            f"Type: {model_type}",
            f"Base Model: {', '.join(base_models) if base_models else 'N/A'}",
            f"Stats: 下载 {download_count} | 👍 {thumbs_up} | 评论 {comment_count}",
        ]
        if thumbs_down:
            lines.append(f"👎 {thumbs_down}")
        if tipped_amount:
            lines.append(f"Tipped: {tipped_amount}")
        if nsfw:
            lines.append("⚠️ NSFW")
        if version_names:
            lines.append(f"版本 ({len(version_names)}):")
            for vn in version_names:
                lines.append(f"  • {vn}")
        else:
            lines.append("版本: 无")

        nodes.append("\n".join(lines))

    return nodes


def format_detail_for_forward(detail: dict) -> list[str]:
    """将模型详情格式化为合并消息节点列表。"""
    nodes: list[str] = []

    model_id = detail.get("id", "")
    model_name = detail.get("name", "")
    model_type = detail.get("type", "")
    nsfw = detail.get("nsfw", False)
    description = _html_to_text(detail.get("description") or "")
    base_models = detail.get("baseModels") or []
    tags = detail.get("tags") or []
    creator = detail.get("creator", {})
    creator_name = creator.get("username", "") if isinstance(creator, dict) else ""

    stats = detail.get("stats", {})
    download_count = stats.get("downloadCount", 0)
    thumbs_up = stats.get("thumbsUpCount", 0)
    thumbs_down = stats.get("thumbsDownCount", 0)
    comment_count = stats.get("commentCount", 0)
    tipped_amount = stats.get("tippedAmountCount", 0)

    info_lines = [
        f"📌 {model_name}",
        f"UID: {model_id}",
        f"Type: {model_type}",
        f"Base Model: {', '.join(base_models) if base_models else 'N/A'}",
        f"NSFW: {'是' if nsfw else '否'}",
        f"Creator: {creator_name}",
        f"Tags: {', '.join(tags[:15]) if tags else 'N/A'}",
        "",
        "📊 Stats:",
        f"  下载: {download_count}",
        f"  👍 赞: {thumbs_up}",
        f"  评论: {comment_count}",
    ]
    if thumbs_down:
        info_lines.append(f"  👎 踩: {thumbs_down}")
    if tipped_amount:
        info_lines.append(f"  打赏: {tipped_amount}")
    nodes.append("\n".join(info_lines))

    if description:
        desc_text = description[:1500]
        if len(description) > 1500:
            desc_text += "\n... (已截断)"
        nodes.append(f"📝 描述:\n{desc_text}")

    versions = detail.get("modelVersions") or []
    for v in versions:
        v_id = v.get("id", "")
        v_name = v.get("name", "")
        v_base = v.get("baseModel", "")
        v_status = v.get("status", "")
        v_trained = v.get("trainedWords") or []
        v_files = v.get("files") or []

        v_lines = [
            f"🔄 版本: {v_name}",
            f"  ID: {v_id}",
            f"  Base Model: {v_base}",
            f"  状态: {v_status}",
        ]
        if v_trained:
            v_lines.append(f"  触发词: {', '.join(v_trained)}")

        for fi, f in enumerate(v_files):
            f_name = f.get("name", "")
            f_size = f.get("sizeKB", 0)
            f_size_mb = f_size / 1024 if f_size else 0
            f_primary = " (主文件)" if f.get("primary") else ""
            f_format = (f.get("metadata") or {}).get("format", "")
            v_lines.append(f"  文件{fi+1}: {f_name} ({f_size_mb:.1f} MB){f_primary}")
            if f_format:
                v_lines.append(f"    格式: {f_format}")

        nodes.append("\n".join(v_lines))

    return nodes


def _html_to_text(html: str) -> str:
    if not html:
        return ""
    import html as _html
    text = re.sub(r"<br\s*/?>", "\n", html)
    text = re.sub(r"</(p|div|h\d|li|ul|ol)>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = _html.unescape(text)
    lines = [ln.strip() for ln in text.splitlines()]
    text = "\n".join([ln for ln in lines if ln])
    return text[:5000]
