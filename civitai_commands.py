"""Civitai 指令处理模块。

提供三个指令：
1. /sd civ search <关键词> [页码] — 搜索模型，返回合并消息
2. /sd civ info <uid> — 获取模型详情，返回合并消息
3. /sd civ download <uid> [版本ID] — 下载模型并自动调用 AI 配置
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import requests
from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain, MessageEventResult
from astrbot.api.message_components import Node, Nodes, Plain

from . import civitai
from .path_safety import safe_join


class _BoundedCache(dict):
    """以 session_id 为键的搜索结果分页缓存，超过上限时淘汰最早插入的项。

    原实现是模块级裸 dict、只增不删（每个条目还持有整页 cursor 列表），
    用子类同时拦截 __setitem__ 与 setdefault，写入点无需改动。
    """

    MAX_ENTRIES = 32

    def _trim(self) -> None:
        while len(self) > self.MAX_ENTRIES:
            self.pop(next(iter(self)), None)

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self._trim()

    def setdefault(self, key, default=None):
        value = super().setdefault(key, default)
        self._trim()
        return value


# 搜索结果分页缓存：session_id → {cursor_list, query, params}
_search_cache: dict[str, dict] = _BoundedCache()


async def handle_civitai_command(plugin, event: AstrMessageEvent, sub_text: str) -> MessageEventResult | None:
    """处理 /sd civ 子命令组。

    Args:
        plugin: SdWebuiPlugin 实例
        event: 消息事件
        sub_text: "civ" 后面的完整文本

    Returns:
        MessageEventResult 或 None（未匹配到子命令时）
    """
    parts = sub_text.strip().split(maxsplit=1)
    if not parts:
        return event.plain_result(
            "🔍 Civitai 模型工具\n\n"
            "/sd civ search <关键词> [页码] [--sfw] — 搜索模型（默认含 NSFW）\n"
            "/sd civ info <UID> — 获取模型详情"
        )

    action = parts[0].lower()
    args = parts[1].strip() if len(parts) > 1 else ""

    if action == "search":
        return await _cmd_search(plugin, event, args)
    elif action == "info":
        return await _cmd_info(plugin, event, args)
    elif action == "download":
        # 该子命令及其「AI 自动配置」链路已移除：原实现自建了 50 轮
        # function-calling 循环（含手写 TOOL_DEFS、外部 ai_settings.json、
        # 明文 HTTP 端点），属于重复核心 provider / 子代理编排能力。
        return event.plain_result(
            "❌ /sd civ download 已移除\n\n"
            "请手动下载模型文件放入 lora_model_dir / sd_model_dir，"
            "再刷新模型列表。\n"
            "仍可用的子命令:\n"
            "/sd civ search <关键词> [页码] [--sfw]\\n"
            "/sd civ info <UID>"
        )

    return event.plain_result(
        "❌ 未知 civ 子命令\n\n"
        "用法:\n"
        "/sd civ search <关键词> [页码] [--sfw]\\n"
        "/sd civ info <UID>"
    )


# ============ 搜索 ============

async def _cmd_search(plugin, event: AstrMessageEvent, args: str) -> MessageEventResult:
    """搜索模型，返回合并消息。"""
    parts = args.split()
    if not parts:
        return event.plain_result("请提供搜索关键词，例如: /sd civ search anime girl [--sfw]")

    # NSFW 开关：默认跟随插件配置 search_nsfw（默认开）；
    # 加 --sfw 只搜 SFW，加 --nsfw 强制包含（Civitai 需显式请求才返回成人模型）
    nsfw = bool(plugin.config.get("search_nsfw", True))
    if "--sfw" in parts:
        nsfw = False
        parts.remove("--sfw")
    if "--nsfw" in parts:
        nsfw = True
        parts.remove("--nsfw")
    if not parts:
        return event.plain_result("请提供搜索关键词，例如: /sd civ search anime girl [--sfw]")

    # 解析页码（最后一个纯数字为页码）
    page = 1
    query_parts = list(parts)
    if len(parts) > 1 and parts[-1].isdigit():
        page = int(parts[-1])
        query_parts = parts[:-1]
    query = " ".join(query_parts)

    session_id = event.unified_msg_origin or "default"
    limit = 20

    # 计算偏移
    cursor = None
    if page > 1:
        cache = _search_cache.get(session_id)
        if cache and cache.get("query") == query and page <= len(cache.get("cursor_list", [])):
            cursor = cache["cursor_list"][page - 1]
        else:
            return event.plain_result(f"❌ 页码超出范围，请先搜索第 1 页\n当前缓存最大页码: {len(cache.get('cursor_list', [])) if cache else 0}")

    try:
        result = await civitai.search_models(
            query=query,
            limit=limit,
            cursor=cursor,
            nsfw=nsfw,
        )
    except Exception as e:
        return event.plain_result(f"❌ 搜索失败: {e}")

    items = result.get("items", [])
    metadata = result.get("metadata", {})

    if not items:
        return event.plain_result(f"未找到与 '{query}' 相关的模型")

    # 缓存分页信息
    next_cursor = metadata.get("nextCursor")
    cache = _search_cache.setdefault(session_id, {"query": query, "cursor_list": [None]})
    if cache.get("query") != query:
        # 新搜索，重置缓存
        cache["query"] = query
        cache["cursor_list"] = [None]
    # 确保当前页在缓存中
    while len(cache["cursor_list"]) < page:
        cache["cursor_list"].append(None)
    if next_cursor and (page >= len(cache["cursor_list"]) or cache["cursor_list"][page] is None):
        if page >= len(cache["cursor_list"]):
            cache["cursor_list"].append(next_cursor)
        else:
            cache["cursor_list"][page] = next_cursor

    # 格式化为合并消息节点
    node_texts = civitai.format_search_for_forward(items)

    # 添加页码信息节点
    total_pages_hint = ""
    if next_cursor:
        total_pages_hint = f" | 输入 /sd civ search {query} {page+1} 查看下一页"
    header = f"🔍 搜索 '{query}' — 第 {page} 页（{len(items)} 个结果）{total_pages_hint}"

    # 构建合并消息
    nodes = [Node(uin=0, name="Civitai", content=[Plain(header)])]
    for text in node_texts:
        nodes.append(Node(uin=0, name="Civitai", content=[Plain(text)]))

    return MessageEventResult(chain=[Nodes(nodes=nodes)])


# ============ 详情 ============

async def _cmd_info(plugin, event: AstrMessageEvent, args: str) -> MessageEventResult:
    """获取模型详情，返回合并消息。"""
    parts = args.split()
    if not parts:
        return event.plain_result("请提供模型 UID，例如: /sd civ info 2496808")

    # 解析 UID 或 URL
    arg = parts[0]
    model_id = _parse_uid(arg)
    if model_id is None:
        return event.plain_result("❌ 无效的 UID 或 URL，请输入数字 ID 或 civitai 模型链接")

    try:
        detail = await civitai.fetch_model_detail(model_id)
    except Exception as e:
        return event.plain_result(f"❌ 获取详情失败: {e}")

    if not detail:
        return event.plain_result(f"❌ 未找到 UID 为 {model_id} 的模型")

    # 格式化为合并消息节点
    node_texts = civitai.format_detail_for_forward(detail)

    nodes = []
    for text in node_texts:
        nodes.append(Node(uin=0, name="Civitai", content=[Plain(text)]))

    return MessageEventResult(chain=[Nodes(nodes=nodes)])


# ============ 下载 ============


# ============ 辅助函数 ============

def _parse_uid(arg: str) -> int | None:
    """解析 UID 或 URL。"""
    # 纯数字
    if arg.isdigit():
        return int(arg)

    # URL
    model_id, _ = civitai.parse_model_url(arg)
    return model_id


_MODEL_FILE_SUFFIXES = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".sft", ".cpkt", ".onnx", ".zip")




