"""
SD WebUI LLM 工具模块
将文生图、图生图和 LoRA 查询封装为 AstrBot function calling 工具，供 LLM 自动调用。
在 main.py 的 __init__ 末尾加入：
    from .llm_tools import register_llm_tools
    register_llm_tools(self)
"""

import asyncio
import base64
import json
import os
import re
import time
import uuid
from dataclasses import field
from pathlib import Path
from typing import Optional

import aiohttp

from pydantic import Field
from pydantic.dataclasses import dataclass

from astrbot.api import logger
from astrbot.api.event import MessageChain
from astrbot.api.message_components import Image, Plain
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.tool import FunctionTool, ToolExecResult
from astrbot.core.astr_agent_context import AstrAgentContext

from . import visual_tone

_plugin_instance = None


def _apply_visual_tone(plugin, prompt: str, negative: str, tag: str) -> tuple[str, str]:
    """按基调词表转换 (prompt, negative)；标准档时原样返回。

    bot 直连 sd_txt2img / sd_img2img 时 tag 由 bot 自己写，这里是唯一的转换点：
    剥掉标准档体态 tag、把柔化档 tag 前置、清掉负面里会挡住柔化档的排除词。
    """
    try:
        if not visual_tone.is_active(plugin):
            return prompt, negative
    except Exception:
        return prompt, negative
    res = visual_tone.tone_pair(prompt, negative)
    if res.get("changed"):
        logger.info(
            f"[SDWebUI][LLM] {tag} 基调转换(soft) | 剥离={len(res['dropped'])} "
            f"负面剥离={len(res['neg_dropped'])} | 前置={res['added'][:4]}")
        if res["dropped"] or res["neg_dropped"]:
            logger.debug(
                f"[SDWebUI][LLM] {tag} 基调明细 | 剥离={res['dropped']} "
                f"负面={res['neg_dropped']}")
    return res["prompt"], res["negative"]


def clear_plugin_instance():
    """清除全局插件实例引用，在插件 terminate() 时调用以避免泄漏。"""
    global _plugin_instance
    _plugin_instance = None


def unregister_llm_tools(context) -> int:
    """移除本插件注册过的 LLM 工具，返回移除数量（含旧版别名）。"""
    global _plugin_instance
    _plugin_instance = None
    try:
        func_list = context.provider_manager.llm_tools.func_list
    except Exception:
        return 0
    names = {cls.name for cls in ALL_TOOL_CLASSES} | {old for _, old in LEGACY_TOOL_ALIASES}
    removed = 0
    for func_tool in list(func_list):
        module_path = getattr(func_tool, "handler_module_path", "") or ""
        if func_tool.name in names and "astrbot_plugin_sd_webui" in module_path:
            func_list.remove(func_tool)
            removed += 1
    return removed


remove_llm_tools = unregister_llm_tools


def _check_generate_permission(plugin, context) -> Optional[str]:
    """校验当前对话对象是否有权调用生图工具。

    仅当配置 tool_require_admin 开启时要求调用者为 AstrBot 管理员。
    管理员判定只信任 AstrBot 根据 admins_id 计算出的 event.is_admin()，
    平台侧的群主/群管理员身份不能提升为 AstrBot 全局管理员，避免越权生图。
    返回 None 表示通过，否则返回拒绝原因字符串。
    """
    if not plugin.config.get("tool_require_admin", True):
        return None
    event = getattr(getattr(context, "context", None), "event", None)
    checker = getattr(event, "is_admin", None)
    try:
        if callable(checker):
            if checker():
                return None
        elif isinstance(checker, bool) and checker:
            return None
    except Exception:
        pass
    logger.warning(f"[SDWebUI][LLM] 生图工具被非管理员调用被拒绝: sender_id={getattr(event, 'get_sender_id', lambda: '?' )()}")
    return "生图工具当前仅限 AstrBot 管理员调用。"


def _plugin_root() -> Path:
    """插件根目录。"""
    return Path(__file__).parent


def _load_lora_config() -> dict:
    """读取 lora_config.json 配置 + 角色索引 + 画风索引。
    - 角色 LoRA 索引：lora/character/index.json（每条含 name/base_type/lora_type/file）
    - 画风 LoRA 索引：扫描 lora/style/*.json（非 index.json），构建含 name/tag/description/file 的摘要
    """
    try:
        plugin_dir = _plugin_root()
        config_path = plugin_dir / "lora_config.json"
        if not config_path.exists():
            return {"style_loras": [], "character_loras": [], "rules": {}}
        config = json.loads(config_path.read_text(encoding="utf-8"))

        # 统一角色索引 lora/character/index.json
        index_path = plugin_dir / "lora" / "character" / "index.json"
        if index_path.exists():
            config["character_loras"] = json.loads(index_path.read_text(encoding="utf-8"))
        elif "character_loras" not in config:
            config["character_loras"] = []

        # 画风 LoRA 索引：优先用 lora/style/index.json；不存在则扫描 lora/style/*.json
        style_index_path = plugin_dir / "lora" / "style" / "index.json"
        if style_index_path.exists():
            config["style_loras"] = json.loads(style_index_path.read_text(encoding="utf-8"))
        else:
            config["style_loras"] = _build_style_loras_index()

        return config
    except Exception as e:
        logger.warning(f"[SDWebUI] 读取 LoRA 配置失败: {e}")
        return {"style_loras": [], "character_loras": [], "rules": {}}


def _build_style_loras_index() -> list[dict]:
    """扫描 lora/style/*.json（排除 index.json）构建画风 LoRA 摘要索引。
    每条返回 name/tag/description/base_type/file/style_prompt_id 等字段。
    """
    try:
        plugin_dir = _plugin_root()
        style_dir = plugin_dir / "lora" / "style"
        if not style_dir.exists():
            return []
        entries = []
        for p in sorted(style_dir.glob("*.json")):
            if p.name == "index.json":
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                # 仅提取摘要字段，避免索引过大
                entry = {
                    "name": data.get("name", p.stem),
                    "tag": data.get("tag", ""),
                    "description": data.get("description", ""),
                    "base_type": data.get("base_type", ""),
                    "lora_type": data.get("lora_type", "style"),
                    "file": p.name,
                }
                # 可选字段
                if data.get("style_prompt_id"):
                    entry["style_prompt_id"] = data["style_prompt_id"]
                if data.get("trigger_word"):
                    entry["trigger_word"] = data["trigger_word"]
                entries.append(entry)
            except Exception as e:
                logger.debug(f"[SDWebUI] 跳过画风 JSON {p.name}: {e}")
        return entries
    except Exception as e:
        logger.warning(f"[SDWebUI] 构建画风 LoRA 索引失败: {e}")
        return []


def _load_character_config(character_name: str) -> dict | None:
    """根据角色名称（模糊匹配）加载角色完整配置（含 outfits）。
    支持匹配中文名 (name)、英文名/拼音 (names.en)、中文别名 (names.cn)。
    详细 JSON 从 lora/character/ 读取。
    注意：若同一角色存在多个 LoRA 变体（如 anima/illustrious 各一份），本函数只返回第一个匹配。
    如需获取全部变体，请使用 _load_all_character_configs。"""
    configs = _load_all_character_configs(character_name)
    return configs[0] if configs else None


def _load_all_character_configs(character_name: str) -> list[dict]:
    """根据角色名称（模糊匹配）加载所有匹配的角色 LoRA 配置。
    一个角色可能有多个 LoRA 变体（如 anima 版 + illustrious 版），全部返回。
    匹配顺序：name 中文名 → names.en 英文名/拼音 → names.cn 中文别名。
    """
    try:
        plugin_dir = _plugin_root()
        index_path = plugin_dir / "lora" / "character" / "index.json"
        if not index_path.exists():
            return []
        index = json.loads(index_path.read_text(encoding="utf-8"))

        char_name_lower = character_name.lower()
        matched_entries: list[dict] = []

        # 第一轮：匹配 name 字段（中文名）
        for entry in index:
            entry_name = entry.get("name", "").lower()
            if entry_name and (char_name_lower in entry_name or entry_name in char_name_lower):
                matched_entries.append(entry)

        # 第二轮：匹配 names.en / names.cn（英文名/拼音/中文别名）
        # 注意：已匹配的条目（按 name）不再重复加入
        matched_files = {e.get("file") for e in matched_entries}
        for entry in index:
            if entry.get("file") in matched_files:
                continue
            names = entry.get("names", {})
            if not isinstance(names, dict):
                continue
            for key in ("en", "cn"):
                for n in names.get(key, []):
                    n_lower = (n or "").lower()
                    if n_lower and (n_lower in char_name_lower or char_name_lower in n_lower):
                        matched_entries.append(entry)
                        matched_files.add(entry.get("file"))
                        break
                if entry.get("file") in matched_files and entry not in matched_entries:
                    break

        if not matched_entries:
            return []

        configs: list[dict] = []
        for matched in matched_entries:
            char_file = matched.get("file", "")
            if not char_file:
                continue
            char_path = plugin_dir / "lora" / "character" / char_file
            if not char_path.exists():
                continue
            try:
                configs.append(json.loads(char_path.read_text(encoding="utf-8")))
            except Exception as e:
                logger.warning(f"[SDWebUI] 读取角色配置失败 ({char_file}): {e}")
        return configs
    except Exception as e:
        logger.warning(f"[SDWebUI] 读取角色配置失败 ({character_name}): {e}")
        return []


def _load_model_config(model_name: str) -> dict | None:
    """根据模型名称（模糊匹配）加载底模完整配置（含 prompt_prefix 和推荐参数）。
    索引与详细 JSON 均从 lora/base/ 读取。"""
    try:
        plugin_dir = _plugin_root()
        index_path = plugin_dir / "lora" / "base" / "index.json"
        if not index_path.exists():
            return None
        index = json.loads(index_path.read_text(encoding="utf-8"))

        # 模糊匹配
        name_lower = model_name.lower()
        matched = None
        for entry in index:
            entry_name = entry.get("name", "").lower()
            if name_lower in entry_name or entry_name in name_lower:
                matched = entry
                break
        if not matched:
            # 也搜索 match_keywords
            for entry in index:
                for kw in entry.get("match_keywords", []):
                    if kw.lower() in name_lower or name_lower in kw.lower():
                        matched = entry
                        break
                if matched:
                    break
        if not matched:
            return None

        model_file = matched.get("file", "")
        if not model_file:
            # 如果没有外部文件，返回索引条目本身
            return matched

        # lora/base/ 下读取
        model_path = plugin_dir / "lora" / "base" / model_file
        if not model_path.exists():
            return matched

        return json.loads(model_path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning(f"[SDWebUI] 读取底模配置失败 ({model_name}): {e}")
        return None


def _get_available_model_configs() -> list[dict]:
    """返回底模摘要列表（轻量，token 友好）。统一从 lora/base/index.json 读取。

    兜底：若索引条目缺少 model_type/description/match_keywords（历史脏数据，
    例如手动写入或旧版 _update_lora_index 生成的 base_type 字段），
    则从对应的 lora/base/<file> 详细 JSON 补全字段，保证显示完整。
    """
    try:
        plugin_dir = _plugin_root()
        index_path = plugin_dir / "lora" / "base" / "index.json"
        if not index_path.exists():
            return []
        entries = json.loads(index_path.read_text(encoding="utf-8"))
        base_dir = plugin_dir / "lora" / "base"
        for entry in entries:
            # 历史脏数据兼容：把 base_type 兜底映射到 model_type
            if not entry.get("model_type") and entry.get("base_type"):
                entry["model_type"] = entry["base_type"]
            # 若关键字段缺失，尝试从详细 JSON 补全
            needs_enrich = (
                not entry.get("model_type")
                or not entry.get("description")
                or not entry.get("match_keywords")
            )
            if not needs_enrich:
                continue
            model_file = entry.get("file", "")
            if not model_file:
                continue
            detail_path = base_dir / model_file
            if not detail_path.exists():
                continue
            try:
                detail = json.loads(detail_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not entry.get("model_type") and detail.get("model_type"):
                entry["model_type"] = detail["model_type"]
            if not entry.get("description") and detail.get("description"):
                entry["description"] = detail["description"]
            if not entry.get("match_keywords") and detail.get("match_keywords"):
                entry["match_keywords"] = detail["match_keywords"]
        return entries
    except Exception:
        return []


@dataclass
class SdTxt2ImgTool(FunctionTool[AstrAgentContext]):
    name: str = "sd_txt2img"
    description: str = ""  # 由 register_llm_tools 动态生成
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "正向提示词（必须使用英文，包含画面主体、风格、光线、色彩等。如果在 sd_list_loras 中获得了 LoRA 标签，请将标签添加到提示词中）"
            },
            "negative_prompt": {
                "type": "string",
                "description": "负面提示词（必须使用英文）。请先调用 sd_list_loras 获取 negative_prompt_reference 参考内容，在此基础上结合当前生图场景自主生成合适的负面提示词。需排除不希望出现的元素，如低质量、畸形、水印等"
            },
            "steps": {
                "type": "integer",
                "description": "采样步数"
            },
            "width": {
                "type": "integer",
                "description": "图片宽度"
            },
            "height": {
                "type": "integer",
                "description": "图片高度"
            },
            "sampler": {
                "type": "string",
                "description": "采样器名称"
            },
            "cfg_scale": {
                "type": "number",
                "description": "提示词相关性 (CFG Scale)"
            },
            "hr_fix": {
                "type": "boolean",
                "description": "是否启用 Hires.fix（高清修复）。留空则使用当前默认值"
            },
            "hr_upscaler": {
                "type": "string",
                "description": "Hires.fix 放大算法。留空则使用当前默认值"
            },
            "hr_scale": {
                "type": "number",
                "description": "Hires.fix 放大倍数（Upscale by）。留空则使用当前默认值"
            },
            "hr_denoising": {
                "type": "number",
                "description": "Hires.fix 重绘幅度（Denoising strength）。留空则使用当前默认值"
            },
            "hr_steps": {
                "type": "integer",
                "description": "Hires.fix 采样步数（Hires steps）。留空则使用当前默认值"
            },
            "hr_cfg_scale": {
                "type": "number",
                "description": "Hires.fix 提示词相关性（Hires CFG Scale）。留空则不单独设置"
            }
        },
        "required": ["prompt"]
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        _start = time.monotonic()
        plugin = _plugin_instance
        if plugin is None:
            logger.warning("[SDWebUI][LLM] sd_txt2img 调用失败：插件未初始化")
            return "SD 插件未初始化"

        denied = _check_generate_permission(plugin, context)
        if denied:
            logger.warning(f"[SDWebUI][LLM] sd_txt2img 权限不足被拒绝")
            return denied

        prompt = kwargs.get("prompt", "").strip()
        if not prompt:
            logger.warning("[SDWebUI][LLM] sd_txt2img 调用失败：提示词为空")
            return "请提供正向提示词"

        negative_prompt = kwargs.get("negative_prompt", "").strip()

        # 外观基调：bot 直连的 prompt 不经过写手，在这里按词表转换
        prompt, negative_prompt = _apply_visual_tone(plugin, prompt, negative_prompt, "sd_txt2img")

        # 默认参数跟随当前底模的推荐值（插件配置里已不再有 default_steps/width/… ）
        gd = await plugin._gen_defaults()
        steps = kwargs.get("steps") or gd["steps"]
        width = kwargs.get("width") or gd["width"]
        height = kwargs.get("height") or gd["height"]
        sampler = kwargs.get("sampler") or gd["sampler"]
        cfg_scale = kwargs.get("cfg_scale") or gd["cfg_scale"]

        log_neg = f" | negative_prompt={'[LLM 生成]' if negative_prompt else '[未提供]'}"
        logger.info(f"[SDWebUI][LLM] sd_txt2img 开始 | prompt={prompt[:80]} | steps={steps} | size={width}x{height} | sampler={sampler} | cfg={cfg_scale}{log_neg}")

        # 向会话发送等待提示
        try:
            await context.context.event.send(
                MessageChain(chain=[Plain("🎨 正在生图，请等待...")])
            )
        except Exception:
            pass

        hr_fix = kwargs.get("hr_fix")
        if hr_fix is None:
            hr_fix = plugin.config.get("hr_fix_enabled", True)
        hr_upscaler = kwargs.get("hr_upscaler") or plugin.config.get("hr_upscaler", "4x-AnimeSharp")
        hr_scale = kwargs.get("hr_scale") or plugin.config.get("hr_scale", 2.0)
        hr_denoising = kwargs.get("hr_denoising")
        if hr_denoising is None:
            hr_denoising = plugin.config.get("hr_denoising_strength", 0.35)
        hr_steps = kwargs.get("hr_steps") or plugin.config.get("hr_steps", 12)
        # set_sd_hires_fix 写进配置的 hr_cfg_scale 之前是“设了但没生效”，这里接上
        hr_cfg_scale = kwargs.get("hr_cfg_scale")
        if hr_cfg_scale is None:
            hr_cfg_scale = plugin.config.get("hr_cfg_scale") or None

        ok, result = await plugin._txt2img(
            prompt=prompt,
            negative_prompt=negative_prompt,
            steps=steps,
            width=width,
            height=height,
            sampler=sampler,
            cfg_scale=cfg_scale,
            hr_fix=hr_fix,
            hr_upscaler=hr_upscaler,
            hr_scale=hr_scale,
            hr_denoising=hr_denoising,
            hr_steps=hr_steps,
            hr_cfg_scale=hr_cfg_scale,
        )
        elapsed = time.monotonic() - _start
        if not ok:
            logger.warning(f"[SDWebUI][LLM] sd_txt2img 失败 | 耗时={elapsed:.1f}s | 错误={result}")
            return f"生图失败: {result}"

        images_b64 = result
        if not images_b64:
            logger.warning(f"[SDWebUI][LLM] sd_txt2img 返回空图片 | 耗时={elapsed:.1f}s")
            return "生图返回为空"

        logger.info(f"[SDWebUI][LLM] sd_txt2img 成功 | 耗时={elapsed:.1f}s | 图片数={len(images_b64)}")

        # 直接将图片保存到临时文件并发送，绕过 send_message_to_user 避免两次回复
        try:
            img_bytes = base64.b64decode(images_b64[0])
            # 使用插件数据目录下的 temp（plugin_data/astrbot_plugin_sd_webui/temp）
            tmp_dir = plugin.temp_dir
            tmp_dir.mkdir(exist_ok=True)
            tmp_path = tmp_dir / f"sd_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}.png"
            tmp_path.write_bytes(img_bytes)
            await context.context.event.send(
                MessageChain(chain=[Image.fromFileSystem(str(tmp_path))])
            )
        except Exception as e:
            return f"图片发送失败: {e}"

        # 图片保留在 temp 目录，由用户通过 /sd clean 手动清理
        # 回传给模型时带上「这张图实际用的底模」：模型看不到图时也能准确描述用的什么模型
        base_brief = ""
        try:
            base_brief = await plugin._base_model_brief()
        except Exception:
            base_brief = ""
        lines = ["✅ 图片已生成并通过内部通道发送给用户，用户已收到图片。"]
        if base_brief:
            lines.append(f"底模: {base_brief}")
        lines.append(
            f"出图参数: {width}x{height} / {steps} 步 / {sampler} / CFG {cfg_scale}"
            + (" / hires 开" if hr_fix else " / hires 关"))
        lines.append("注意：请勿重复之前对角色的介绍/配置描述，也无需复述刚用过的参数。")
        return "\n".join(lines)


@dataclass
class SdDrawTool(FunctionTool[AstrAgentContext]):
    name: str = "sd_draw"
    description: str = (
        "按一段自然语言需求生成图片（推荐优先使用这个工具）。"
        "内部会先由一个「提示词写手」把需求翻译成标准英文触发词与参数（可指定底模、"
        "可让两个角色同框），再调用 Stable Diffusion 出图。"
        "content 用中文描述即可（场景/滤镜/人物及服饰/动作/状态）。"
        "需要同图两个角色时把 characters 传成两个角色名；不要把两个角色写进同一段 prompt。"
        "生成成功后会用图片回传给你看；**一旦成功就不要再调用本工具重画**。"
        "若角色没有对应底模系的 LoRA，工具会明确拒绝，不要重试或换成别的角色。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "content": {
                "type": "string",
                "description": "想画的内容（中文优先，可中英混排）：场景、滤镜、人物及服饰、"
                               "动作、状态、镜头构图等，自然语言即可",
            },
            "base_model": {
                "type": "string",
                "description": "底模名（可空，空=沿用当前已加载的底模）。"
                               "例如 waiANIMA_v10Base10 / rinAnimeArtflow_v50_2",
            },
            "hires": {
                "type": "boolean",
                "description": "是否开启高清修复（默认开）",
            },
            "characters": {
                "type": "array",
                "items": {"type": "string"},
                "description": "角色名（1 个=单角色，2 个=双人同图）。"
                               "必须是插件里已有的角色，如 艾卡 / 安魂曲 / 火花",
            },
            "contact": {
                "type": "string",
                "enum": ["none", "holding_hands", "hug", "arms_linked",
                         "hand_on_shoulder", "lean"],
                "description": "双人时的接触动作（默认 none）",
            },
        },
        "required": ["content"],
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        plugin = _plugin_instance
        if plugin is None:
            return "SD 插件未初始化"
        denied = _check_generate_permission(plugin, context)
        if denied:
            return denied

        content = str(kwargs.get("content") or "").strip()
        if not content:
            return "请提供 content（想画的内容）"
        base_model = str(kwargs.get("base_model") or "").strip()
        hires = kwargs.get("hires")
        chars = kwargs.get("characters") or []
        if isinstance(chars, str):
            chars = [chars]
        chars = [str(c).strip() for c in chars if str(c).strip()][:2]
        contact = str(kwargs.get("contact") or "none").lower()

        async def _notify(msg: str) -> None:
            """向会话发一条进度提示（吞掉发送异常，不影响生图）。"""
            try:
                await context.context.event.send(MessageChain(chain=[Plain(msg)]))
            except Exception:
                pass

        await _notify("🎨 正在生成词…")

        t0 = time.monotonic()
        result = await plugin._draw_pipeline(
            content, base_model=base_model, hires=hires,
            characters=chars or None, contact=contact, on_progress=_notify)
        elapsed = time.monotonic() - t0

        if not result.get("ok"):
            err = result.get("error") or "未知错误"
            if result.get("refused"):
                miss = result.get("missing") or {}
                logger.warning(f"[SDWebUI][LLM] sd_draw 拒绝生成: {err} | missing={miss}")
                detail = []
                if miss.get("character"):
                    detail.append(f"角色：{miss['character']}")
                if miss.get("needed_family"):
                    detail.append(f"需要底模系：{miss['needed_family']}")
                if miss.get("available_versions"):
                    detail.append(f"目录里现有版本：{', '.join(miss['available_versions'])}")
                detail_txt = ("\n" + "；".join(detail)) if detail else ""
                return (f"⛔ 没有生成图片：{err}{detail_txt}\n"
                        f"原因属于「缺少角色 LoRA」，不是故障：\n"
                        f"- **不要**重试同一个角色，**不要**悄悄换成别的角色画；\n"
                        f"- 把上面这句理由（缺哪个角色 / 需要哪个底模系）如实告诉用户，\n"
                        f"  并给出可执行建议：换角色，或换到该角色有 LoRA 的底模。")
            logger.warning(f"[SDWebUI][LLM] sd_draw 失败 | {elapsed:.1f}s | {err}")
            return f"生图失败（{elapsed:.1f}s）：{err}\n如判断是临时故障，可重试一次；不要无限重试。"

        plan = result.get("plan") or {}
        img_b64 = result.get("image") or ""
        strategy = result.get("strategy") or ""
        # 「底模」写**实际加载**的那个：plan.base_name 只是写手挑的条目名（可能为空/别名/没切）
        base_brief = ""
        try:
            base_brief = await plugin._base_model_brief()
        except Exception:
            base_brief = ""
        want_base = str(plan.get("base_name") or "").strip()
        if base_brief:
            base_line = f"底模: {base_brief}"
            if want_base and want_base.lower() not in base_brief.lower():
                base_line += f"（写手指定: {want_base}）"
        else:
            base_line = f"底模: {want_base or '当前'}"
        summary_lines = [
            f"✅ 已生成（{elapsed:.1f}s，策略 {strategy}）",
            f"{base_line}   尺寸: {plan.get('width')}x{plan.get('height')}",
            f"角色: {', '.join(c.get('name', '') for c in (plan.get('characters') or [])) or '无'}",
        ]
        if strategy == "two_pass":
            summary_lines.append("两段式：先出构图，再局部重绘第二个角色（Anima 走这条）")
        if result.get("switched_base"):
            summary_lines.append(f"已切底模: {result['switched_base']}")
        if plan.get("scene"):
            summary_lines.append(f"场景: {plan['scene'][:200]}")
        for c in (plan.get("characters") or []):
            summary_lines.append(f"  - {c.get('name')}: {(c.get('prompt') or '')[:160]}")
        if plan.get("prompt"):
            summary_lines.append(f"正向: {plan['prompt'][:300]}")
        if plan.get("negative_prompt"):
            summary_lines.append(f"负向: {plan['negative_prompt'][:200]}")
        summary_lines.append(
            "⚠️ 本次已生成成功：不要再次调用 sd_draw 重画；图片已随工具结果发出，不要再用 send_message_to_user 重复发送；"
            "如用户要求修改，等用户明确说「重画/换一张」再调用。")
        summary = "\n".join(summary_lines)

        # 外观基调：回传摘要做措辞柔化。
        # 实际送进 SD 的 prompt 里带着柔化档 tag，如果原样回给 bot，bot 会
        # 在工具结果里再读到一次并可能自行收窄，所以统一换成等义的中性描述。
        if visual_tone.is_active(plugin):
            summary = visual_tone.soften_summary(summary)

        # 图片必须由插件自己发：框架**不会**自动把工具结果里的 ImageContent 发出去
        # （2026-11-01 实测：不自己发 → 用户完全收不到图）。之前的“两张”其实是
        # 插件发一张 + 模型自己又调 send_message_to_user 发一张，所以文本里明确禁止重复发送。
        try:
            img_bytes = base64.b64decode(img_b64)
            tmp_dir = plugin.temp_dir
            tmp_dir.mkdir(exist_ok=True)
            tmp_path = tmp_dir / f"draw_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}.png"
            tmp_path.write_bytes(img_bytes)
            await context.context.event.send(
                MessageChain(chain=[Image.fromFileSystem(str(tmp_path))]))
            logger.info(f"[SDWebUI][LLM] sd_draw 已发送图片: {tmp_path.name}")
        except Exception as e:
            logger.warning(f"[SDWebUI][LLM] sd_draw 发图失败: {e}")

        # 回传给模型看（视觉反馈可关）
        if not plugin.config.get("draw_vision_feedback", True):
            return summary   # 图已在上面发过
        try:
            from io import BytesIO as _BIO
            from PIL import Image as _PImg
            import mcp.types as _mcp

            raw = base64.b64decode(img_b64)
            with _PImg.open(_BIO(raw)) as im:
                im = im.convert("RGB")
                max_side = int(plugin.config.get("draw_image_max_side", 960) or 960)
                if max(im.size) > max_side:
                    ratio = max_side / max(im.size)
                    im = im.resize((max(1, int(im.width * ratio)),
                                    max(1, int(im.height * ratio))), _PImg.LANCZOS)
                buf = _BIO()
                im.save(buf, format="PNG")
                small_b64 = base64.b64encode(buf.getvalue()).decode()
            return _mcp.CallToolResult(content=[
                _mcp.TextContent(type="text", text=summary),
                _mcp.ImageContent(type="image", data=small_b64, mimeType="image/png"),
            ])
        except Exception as e:
            logger.warning(f"[SDWebUI][LLM] sd_draw 视觉回传失败（降级为纯文本）: {e}")
            return summary


@dataclass
class SdImg2ImgTool(FunctionTool[AstrAgentContext]):
    name: str = "sd_img2img"
    description: str = (
        "使用 Stable Diffusion 对参考图片进行重绘（图生图）。"
        "触发时机：互动场景需要基于已有参考图改绘画面，"
        "或用户明确要求时使用。"
        "图片中的角色同样必须是**你自己（当前扮演的角色）本人**，"
        "外貌、衣着、随身配饰与角色设定一致。"
        "需要提供参考图片的 URL 或 base64 数据。"
        "生图前建议先调用 sd_list_loras 获取负面提示词参考，"
        "以及 sd_get_model_recommendations 获取当前底模的前缀关键词和推荐参数。"
        "调用本工具前，可用角色口吻简短互动铺垫，但不要提前描述将要生成的画面细节"
        "（姿势、服装、场景、构图等），这些细节请直接写入 prompt 参数；"
        "画面描述请在工具执行完成后、向用户输出回复时再进行。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "正向提示词，仅支持英文。需包含画面主体、风格、光线、色彩等。可嵌入 LoRA 标签如 <lora:name:weight>。如果当前底模有必须的前缀关键词（如 score_9 等），请先调用 sd_get_model_recommendations 获取并置于提示词开头"
            },
            "init_image": {
                "type": "string",
                "description": "参考图片。支持 http/https URL 或 data:image/... 格式的 base64 数据"
            },
            "negative_prompt": {
                "type": "string",
                "description": "负面提示词（必须使用英文）。请先调用 sd_list_loras 获取 negative_prompt_reference 参考内容，在此基础上结合当前生图场景自主生成合适的负面提示词"
            },
            "denoising_strength": {
                "type": "number",
                "description": "重绘幅度，默认 0.75。0=完全保留原图，1=完全重绘"
            },
            "steps": {
                "type": "integer",
                "description": "采样步数"
            },
            "width": {
                "type": "integer",
                "description": "图片宽度"
            },
            "height": {
                "type": "integer",
                "description": "图片高度"
            },
            "sampler": {
                "type": "string",
                "description": "采样器名称"
            },
            "cfg_scale": {
                "type": "number",
                "description": "提示词相关性 (CFG Scale)"
            }
        },
        "required": ["prompt", "init_image"]
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        _start = time.monotonic()
        plugin = _plugin_instance
        if plugin is None:
            logger.warning("[SDWebUI][LLM] sd_img2img 调用失败：插件未初始化")
            return "SD 插件未初始化"

        denied = _check_generate_permission(plugin, context)
        if denied:
            logger.warning(f"[SDWebUI][LLM] sd_img2img 权限不足被拒绝")
            return denied

        prompt = kwargs.get("prompt", "").strip()
        init_image = kwargs.get("init_image", "").strip()
        if not prompt or not init_image:
            logger.warning("[SDWebUI][LLM] sd_img2img 调用失败：提示词或参考图片为空")
            return "请提供提示词和参考图片"

        negative_prompt = kwargs.get("negative_prompt", "").strip()

        # 外观基调：直连入口同样按词表转换
        prompt, negative_prompt = _apply_visual_tone(plugin, prompt, negative_prompt, "sd_img2img")

        # --- 图片输入处理：支持 data URL、raw base64 和 http/https URL ---
        init_image = init_image.strip()

        # 情况 1：data URL → 提取纯 base64 数据
        if init_image.startswith("data:image/"):
            init_image = init_image.split(",")[-1]

        # 情况 2：本地文件路径 → 读取文件转 base64
        # 支持 Windows 绝对路径（如 I:\path\file.jpg）和 UNC 路径（\\server\share）
        elif re.match(r'^[A-Za-z]:[/\\]', init_image) or init_image.startswith("file://") or init_image.startswith("\\"):
            # 处理 file:// 前缀
            file_path = init_image
            if file_path.startswith("file://"):
                file_path = file_path[7:]
            logger.info(f"[SDWebUI][LLM] 正在读取本地图片: {file_path}")
            try:
                p = Path(file_path).resolve()
                # 校验扩展名为图片格式
                if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
                    return f"仅支持图片格式(.png/.jpg/.jpeg/.webp/.bmp)，拒绝读取: {p.suffix}"
                # 校验路径必须在白名单目录内（插件 temp/ 或配置的 allowed_image_dir）
                allowed_dirs = [plugin.temp_dir.resolve()]
                if plugin and getattr(plugin, "config", None):
                    configured = (plugin.config.get("allowed_image_dir", "") or "").strip()
                    if configured:
                        allowed_dirs.append(Path(configured).resolve())
                if not any(
                    str(p) == str(ad) or str(p).startswith(str(ad) + os.sep)
                    for ad in allowed_dirs
                ):
                    return f"图片路径不在允许的目录内，拒绝读取: {file_path}"
                if not p.exists():
                    return f"本地图片文件不存在: {file_path}"
                if not p.is_file():
                    return f"路径不是文件: {file_path}"
                img_bytes = p.read_bytes()
                if not img_bytes:
                    return f"图片文件为空: {file_path}"
                init_image = base64.b64encode(img_bytes).decode("utf-8")
                logger.info(f"[SDWebUI][LLM] 本地图片读取成功 ({len(img_bytes)} bytes)")
            except PermissionError:
                return f"没有权限读取图片文件: {file_path}"
            except Exception as e:
                logger.warning(f"[SDWebUI][LLM] 本地图片读取失败: {e}")
                return f"读取本地图片失败: {e}"

        # 情况 3：http/https URL → 下载后转 base64
        elif init_image.startswith("http://") or init_image.startswith("https://"):
            logger.info(f"[SDWebUI][LLM] 正在从 URL 下载参考图片: {init_image[:80]}...")
            try:
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as dl_sess:
                    async with dl_sess.get(init_image, timeout=30) as resp:
                        if resp.status != 200:
                            return f"下载参考图片失败 (HTTP {resp.status})"
                        img_bytes = await resp.read()
                        if not img_bytes:
                            return "下载的图片为空"
                        init_image = base64.b64encode(img_bytes).decode("utf-8")
                        logger.info(f"[SDWebUI][LLM] 图片下载成功 ({len(img_bytes)} bytes)")
            except asyncio.TimeoutError:
                return "下载参考图片超时（30 秒）"
            except aiohttp.ClientConnectorError as e:
                return f"无法连接图片服务器: {e}"
            except Exception as e:
                logger.warning(f"[SDWebUI][LLM] 图片下载失败: {e}")
                return f"图片下载失败: {e}"

        # 情况 4：raw base64（stripped data URL 或 纯 base64）
        else:
            # 尝试校验 base64 合法性，提前暴露无效数据
            try:
                padded = init_image
                # base64 长度补全
                missing_padding = len(padded) % 4
                if missing_padding:
                    padded += "=" * (4 - missing_padding)
                base64.b64decode(padded, validate=True)
            except Exception as e:
                logger.warning(f"[SDWebUI][LLM] base64 图片校验失败: {e}")
                return f"图片数据格式无效，请提供有效的 base64 编码或图片 URL"

        gd = await plugin._gen_defaults()
        steps = kwargs.get("steps") or gd["steps"]
        width = kwargs.get("width") or gd["width"]
        height = kwargs.get("height") or gd["height"]
        sampler = kwargs.get("sampler") or gd["sampler"]
        cfg_scale = kwargs.get("cfg_scale") or gd["cfg_scale"]
        denoising_strength = kwargs.get("denoising_strength", 0.75)

        log_neg = f" | negative_prompt={'[LLM 生成]' if negative_prompt else '[未提供]'}"
        logger.info(f"[SDWebUI][LLM] sd_img2img 开始 | prompt={prompt[:80]} | steps={steps} | size={width}x{height} | denoising={denoising_strength}{log_neg}")

        # 向会话发送等待提示
        try:
            await context.context.event.send(
                MessageChain(chain=[Plain("🔄 正在图生图，请等待...")])
            )
        except Exception:
            pass

        ok, result = await plugin._img2img(
            prompt=prompt,
            init_image_b64=init_image,
            negative_prompt=negative_prompt,
            steps=steps,
            width=width,
            height=height,
            sampler=sampler,
            cfg_scale=cfg_scale,
            denoising_strength=denoising_strength,
        )
        elapsed = time.monotonic() - _start
        if not ok:
            logger.warning(f"[SDWebUI][LLM] sd_img2img 失败 | 耗时={elapsed:.1f}s | 错误={result}")
            return f"图生图失败: {result}"

        images_b64 = result
        if not images_b64:
            logger.warning(f"[SDWebUI][LLM] sd_img2img 返回空图片 | 耗时={elapsed:.1f}s")
            return "图生图返回为空"

        logger.info(f"[SDWebUI][LLM] sd_img2img 成功 | 耗时={elapsed:.1f}s | 图片数={len(images_b64)}")

        # 直接将图片保存到临时文件并发送，绕过 send_message_to_user 避免两次回复
        try:
            img_bytes = base64.b64decode(images_b64[0])
            tmp_dir = plugin.temp_dir
            tmp_dir.mkdir(exist_ok=True)
            tmp_path = tmp_dir / f"sd_i2i_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}.png"
            tmp_path.write_bytes(img_bytes)
            await context.context.event.send(
                MessageChain(chain=[Image.fromFileSystem(str(tmp_path))])
            )
        except Exception as e:
            return f"图片发送失败: {e}"

        # 图片保留在 temp 目录，由用户通过 /sd clean 手动清理
        # 与 txt2img 一致：回传里写明这张图用的底模
        base_brief = ""
        try:
            base_brief = await plugin._base_model_brief()
        except Exception:
            base_brief = ""
        i2i_lines = ["✅ 图生图完成，图片已通过内部通道发送给用户，用户已收到图片。"]
        if base_brief:
            i2i_lines.append(f"底模: {base_brief}")
        i2i_lines.append("注意：请勿重复之前对画面的介绍/配置描述，也无需复述刚用过的参数。")
        return "\n".join(i2i_lines)


@dataclass
class SdListLorasTool(FunctionTool[AstrAgentContext]):
    name: str = "sd_list_loras"
    description: str = (
        "查询可用的 LoRA 模型列表、推荐画风提示词模板及使用规则。"
        "返回画风 LoRA、角色 LoRA 的标签格式和说明，以及配套的画风提示词模板。"
        "如需查询底模（Checkpoint）配置和推荐参数，请使用 sd_get_current_model 或 sd_get_model_recommendations 工具。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {},
        "required": []
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        logger.info("[SDWebUI][LLM] sd_list_loras 被调用")
        config = _load_lora_config()
        style_loras = config.get("style_loras", [])
        character_loras = config.get("character_loras", [])
        rules = config.get("rules", {})
        style_prompts = config.get("style_prompts", [])
        base_model_hint = config.get("base_model", "")

        if not style_loras and not character_loras:
            logger.info("[SDWebUI][LLM] sd_list_loras 无可用 LoRA")
            return "当前没有可用的 LoRA 模型。如需添加，请在 lora/ 或 lora_config.json 下配置。"

        # 构建 style_prompts 索引，用于 style_loras 的 style_prompt_id 关联
        style_prompt_map = {}
        for sp in style_prompts:
            sp_id = sp.get("id", "")
            if sp_id:
                style_prompt_map[sp_id] = sp

        lines = ["📦 可用 LoRA 模型与画风配置：\n"]

        # ── 底模提示 ──
        if base_model_hint:
            lines.append(f"📌 底模信息: {base_model_hint}")
            lines.append("")

        # ── 负面提示词参考 ──
        neg_ref = config.get("negative_prompt_reference", "")
        if neg_ref:
            lines.append(f"📌 负面提示词参考 (negative_prompt_reference): {neg_ref}")
            lines.append("调用 sd_txt2img 或 sd_img2img 时，请基于以上参考内容，结合当前生图主题自主生成合适的负面提示词 (negative_prompt)。")
            lines.append("")

        # ── 规则说明 ──
        has_rules = False
        if rules.get("style_lora_required"):
            msg = rules.get("style_lora_message", "使用角色 LoRA 时，必须同时使用画风 LoRA。")
            lines.append(f"📌 规则: {msg}")
            has_rules = True
        if rules.get("prompt_language") == "en":
            msg = rules.get("prompt_language_message", "提示词必须使用英文。")
            lines.append(f"📌 规则: {msg}")
            has_rules = True
        if has_rules:
            lines.append("")

        # ── 画风提示词模板 ──
        if style_prompts:
            lines.append("── 推荐画风提示词模板 ──")
            for sp in style_prompts:
                lines.append(f"  【{sp.get('name', '未知')}】")
                lines.append(f"  说明: {sp.get('description', '无')}")
                if sp.get("prompt_hint"):
                    lines.append(f"  提示词: {sp['prompt_hint']}")
                if sp.get("usage"):
                    lines.append(f"  用法: {sp['usage']}")
                lines.append("")

        # ── 画风 LoRA ──
        if style_loras:
            lines.append("── 画风 LoRA（与角色 LoRA 配合使用）──")
            for m in style_loras:
                lines.append(f"  【{m.get('name', '未知')}】")
                lines.append(f"  标签: {m.get('tag', '')}")
                lines.append(f"  说明: {m.get('description', '无')}")
                # 关联画风提示词模板
                sp_id = m.get("style_prompt_id")
                if sp_id and sp_id in style_prompt_map:
                    sp = style_prompt_map[sp_id]
                    if sp.get("prompt_hint"):
                        lines.append(f"  推荐提示词: {sp['prompt_hint']}")
                    if sp.get("usage"):
                        lines.append(f"  使用说明: {sp['usage']}")
                elif m.get("prompt_hint"):
                    lines.append(f"  提示词要求: {m['prompt_hint']}")
            lines.append("")

        # ── 角色 LoRA ──
        if character_loras:
            lines.append("── 角色 LoRA（根据请求的角色选择）──")
            for m in character_loras:
                lines.append(f"  【{m.get('name', '未知')}】")
                base_type = m.get("base_type", "")
                if base_type:
                    lines.append(f"  适用底模类型: {base_type}")
            lines.append("")
            # 统一提示，只出现一次
            lines.append("📌 如需查看某个角色的标签 (tag) 和详细服装 (outfits) 触发词，请调用 sd_get_character_lora 工具并传入角色名。")
            lines.append("")

        # ── 使用指引 ──
        lines.append("── 使用指引 ──")
        if character_loras and style_loras:
            # 收集有 style_prompt_id 的画风 LoRA 名称作为推荐组合提示
            recommended_loras = [m.get("name", "") for m in style_loras if m.get("style_prompt_id")]
            guidance = (
                "当用户要求绘制上述角色时，在 prompt 中同时添加：\n"
                + "  ① 匹配的角色 LoRA 标签\n"
                + "  ② 至少一个画风 LoRA 标签"
            )
            if recommended_loras:
                guidance += f"\n  推荐画风 LoRA: {', '.join(recommended_loras)}"
            guidance += (
                "\n示例：如果用户要求画 Kanami，prompt 中包含 "
                "<lora:illustrious_Kanami:1> <lora:rurudo:0.65>"
            )
            guidance += "\n\n⚠️ 重要：在确定角色后，务必调用 sd_get_character_lora 获取该角色的详细 outfit 触发词和 prompt_hint，再组装最终提示词。"
            lines.append(guidance)

        logger.info(f"[SDWebUI][LLM] sd_list_loras 返回: {len(style_loras)} 个画风, {len(character_loras)} 个角色, {len(style_prompts)} 个画风提示词")
        return "\n".join(lines)



@dataclass
class SdGetCharacterLoraTool(FunctionTool[AstrAgentContext]):
    name: str = "sd_get_character_lora"
    description: str = (
        "查询指定角色 LoRA 的完整配置信息，包括服装 (outfit) 触发词和提示词建议。"
        "当 sd_list_loras 返回的角色摘要中确定目标角色后，调用此工具获取该角色的详细 outfit 列表，"
        "以便为 prompt 选择正确的服装关键词。"
        "注意：同一角色可能存在多个底模变体（如 anima 版 + illustrious 版），本工具会返回所有匹配的变体，请根据当前底模选择对应的 LoRA 标签。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "character_name": {
                "type": "string",
                "description": "要查询的角色名称，支持模糊匹配。例如：'Kokona'、'Kanami'、'Eika'、'Chiyo'、'Celestia'、'Lacrimosa'、'Remielle' 等"
            }
        },
        "required": ["character_name"]
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        character_name = kwargs.get("character_name", "").strip()
        if not character_name:
            return "请提供角色名称参数 character_name"

        logger.info(f"[SDWebUI][LLM] sd_get_character_lora 被调用: {character_name}")

        configs = _load_all_character_configs(character_name)
        if not configs:
            available = []
            index_path = _plugin_root() / "lora" / "character" / "index.json"
            if index_path.exists():
                idx = json.loads(index_path.read_text(encoding="utf-8"))
                available = [e.get("name", "?") for e in idx]
            return f"未找到角色 '{character_name}'。可用角色: {', '.join(available) if available else '无'}"

        lora_tag_reminder = (
            "\n⚠️ 使用 LoRA 模型时，prompt 中必须使用尖括号标签格式：<lora:LoRA名称:权重>。"
            "例如 <lora:illustrious_Kanami:1>，权重范围建议 0.5~1.0。"
        )

        # 单个匹配：直接输出详情
        if len(configs) == 1:
            lines = [f"📦 角色 LoRA 详情：{configs[0].get('name', '未知')}\n"]
            lines.extend(_format_character_lora_detail(configs[0]))
            lines.append(lora_tag_reminder)
            return "\n".join(lines)

        # 多个匹配（同一角色的多个底模变体）：依次列出
        lines = [f"📦 角色 LoRA 详情：共找到 {len(configs)} 个匹配的变体\n"]
        for i, cfg in enumerate(configs, 1):
            bt = cfg.get("base_type", "")
            bt_str = f"[{bt}] " if bt else ""
            lines.append(f"━━ 变体 {i}: {bt_str}{cfg.get('name', '未知')} ━━")
            lines.extend(_format_character_lora_detail(cfg))
            lines.append("")
        lines.append("📌 请根据当前底模 (base_type) 选择对应的 LoRA 标签。如不确定当前底模，可调用 sd_get_current_model 查询。")
        lines.append(lora_tag_reminder)
        return "\n".join(lines)


def _format_character_lora_detail(config: dict) -> list[str]:
    """格式化单个角色 LoRA 配置为文本行列表。"""
    lines = []
    lines.append(f"标签: {config.get('tag', '')}")
    base_type = config.get("base_type", "")
    if base_type:
        lines.append(f"适用底模类型: {base_type}")
    origin = config.get("origin", "")
    if origin:
        lines.append(f"出处作品: {origin}")
    if config.get("clip_skip"):
        lines.append(f"Clip Skip: {config['clip_skip']}")
    if config.get("strength"):
        lines.append(f"推荐权重 (Strength): {config['strength']}")

    # characters[] 数组，每个角色含 name/outfits[]（触发串已并入 outfit，不再单独有 trigger_word）
    characters = config.get("characters", [])
    if characters:
        for ci, char in enumerate(characters):
            if len(characters) > 1:
                lines.append(f"\n── 角色 {ci+1}: {char.get('name', '?')} ──")
            else:
                lines.append(f"\n── 角色: {char.get('name', '?')} ──")
            outfits = char.get("outfits", [])
            if outfits:
                lines.append("可用服装 (Outfits):")
                for o in outfits:
                    lines.append(f"  【{o.get('name', '?')}】")
                    lines.append(f"  触发词: {o.get('trigger', '')}")
    else:
        # 兼容旧格式：顶层 outfits
        outfits = config.get("outfits", [])
        if outfits:
            lines.append("\n── 可用服装 (Outfits) ──")
            for o in outfits:
                lines.append(f"  【{o.get('name', '?')}】")
                lines.append(f"  触发词: {o.get('trigger', '')}")
    return lines


@dataclass
class SdGetCurrentModelTool(FunctionTool[AstrAgentContext]):
    name: str = "sd_get_current_model"
    description: str = (
        "查询 Stable Diffusion Forge Neo 当前正在使用的底模（Checkpoint）模型信息。"
        "返回模型名称、哈希值（hash/sha256）、文件路径、配置信息等属性。"
        "适用于需要了解当前生图使用的基础模型的场景，例如："
        "1) 用户问当前用的什么模型或现在加载了哪个底模; "
        "2) 用户想知道模型的详细信息（hash、文件名等）; "
        "3) 在生图前确认当前底模是否符合需求"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {},
        "required": []
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        logger.info("[SDWebUI][LLM] sd_get_current_model 被调用")
        plugin = _plugin_instance
        if plugin is None:
            logger.warning("[SDWebUI][LLM] sd_get_current_model 调用失败：插件未初始化")
            return "SD 插件未初始化"

        model_info = await plugin._get_current_model()

        if not model_info.get("loaded"):
            err = model_info.get("error", "未知错误")
            logger.warning(f"[SDWebUI][LLM] sd_get_current_model 失败: {err}")
            return f"获取底模信息失败: {err}"

        # 构建结构化输出
        lines = ["🎯 当前 SD 底模模型信息：", ""]
        lines.append(f"模型名称: {model_info['model_name']}")

        if model_info.get("hash"):
            lines.append(f"Hash (短): {model_info['hash']}")
        if model_info.get("sha256"):
            # sha256 可能很长，只显示前 16 位
            sha = model_info["sha256"]
            lines.append(f"SHA256: {sha[:16]}... (共 {len(sha)} 位)" if len(sha) > 16 else f"SHA256: {sha}")
        if model_info.get("filename"):
            lines.append(f"文件名: {model_info['filename']}")
        if model_info.get("config"):
            lines.append(f"配置文件: {model_info['config']}")

        if model_info.get("error"):
            lines.append(f"⚠️ 注意: {model_info['error']}")

        # 追加模型推荐配置（如有）
        model_name = model_info.get("model_name", "")
        recommendations = plugin._get_model_recommendations(model_name)
        if recommendations:
            lines.append("")
            lines.append(recommendations)

        result = "\n".join(lines)
        logger.info(f"[SDWebUI][LLM] sd_get_current_model 成功: {model_info['model_name']}")
        return result


@dataclass
class SdGetModelConfigTool(FunctionTool[AstrAgentContext]):
    name: str = "sd_get_model_config"
    description: str = (
        "查询 Stable Diffusion Forge Neo 的完整模型配置状态。"
        "返回当前加载的 Checkpoint 底模、VAE 模型、Text Encoder 模型的状态信息。"
        "适用于需要了解当前 SD 全部模型组件配置的场景。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {},
        "required": []
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        logger.info("[SDWebUI][LLM] sd_get_model_config 被调用")
        plugin = _plugin_instance
        if plugin is None:
            return "SD 插件未初始化"

        config = await plugin._get_model_config()
        if not config.get("online"):
            return f"获取模型配置失败: {config.get('error', 'SD 未在线')}"

        lines = ["⚙️ SD 模型配置状态：", ""]
        lines.append(f"Checkpoint (底模): {config['checkpoint'] or '未加载'}")

        vae = config.get("vae")
        if vae:
            vae_status = "自动" if vae == "Automatic" else ("已关闭" if vae == "None" else vae)
            lines.append(f"VAE: {vae_status}")
        else:
            lines.append("VAE: 未设置")

        te = config.get("text_encoder")
        if te:
            te_status = "自动" if te == "Automatic" else ("已关闭" if te == "None" else te)
            lines.append(f"Text Encoder: {te_status}")
        else:
            lines.append("Text Encoder: 未设置或不支持")

        # 追加模型推荐配置（如有）
        checkpoint = config.get("checkpoint") or ""
        recommendations = plugin._get_model_recommendations(checkpoint)
        if recommendations:
            lines.append("")
            lines.append(recommendations)

        logger.info(f"[SDWebUI][LLM] sd_get_model_config 成功")
        return "\n".join(lines)


@dataclass
class SdSwitchCheckpointTool(FunctionTool[AstrAgentContext]):
    name: str = "sd_switch_checkpoint"
    description: str = (
        "切换 Stable Diffusion 的 Checkpoint 底模模型。"
        "支持精确模型名或模糊关键词匹配。"
        "使用前建议先调用 sd_get_model_config 或 sd_get_current_model 了解当前模型。"
        "切换后会自动返回新模型的推荐配置参数（也可通过 sd_get_model_recommendations 查询）。"
        "可用底模列表可通过 sd_get_model_recommendations（不传参）浏览。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "model_name": {
                "type": "string",
                "description": "要切换到的 Checkpoint 模型名称或关键词。支持完整名称（如 'model.safetensors [abc123]'）或部分关键词模糊匹配。"
            }
        },
        "required": ["model_name"]
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        logger.info("[SDWebUI][LLM] sd_switch_checkpoint 被调用")
        plugin = _plugin_instance
        if plugin is None:
            return "SD 插件未初始化"

        model_name = kwargs.get("model_name", "").strip()
        if not model_name:
            return "请提供要切换的模型名称"

        ok, msg = await plugin._switch_checkpoint(model_name)
        if ok:
            logger.info(f"[SDWebUI][LLM] sd_switch_checkpoint 成功: {msg}")

            # 获取切换后的模型推荐配置
            model_info = await plugin._get_current_model()
            curr_model = model_info.get("model_name", "") if model_info.get("loaded") else ""
            recommendations = plugin._get_model_recommendations(curr_model)
            if recommendations:
                msg += "\n\n" + recommendations

            # 向会话发送成功提示
            try: await context.context.event.send(MessageChain(chain=[Plain(f"🎨 切换到模型: {model_name}")]))
            except Exception: pass
        else:
            logger.warning(f"[SDWebUI][LLM] sd_switch_checkpoint 失败: {msg}")
            # 向会话发送错误提示
            try: await context.context.event.send(MessageChain(chain=[Plain(f"❌ 切换模型失败: {msg}")]))
            except Exception: pass
        return msg


@dataclass
class SdSetVaeTool(FunctionTool[AstrAgentContext]):
    name: str = "sd_set_vae"
    description: str = (
        "设置 Stable Diffusion 的 VAE（变分自编码器）模型。"
        "可以启用指定 VAE、设为自动选择、或关闭 VAE。"
        "设置为 'auto' 表示自动选择，'none' 或 'off' 表示关闭 VAE。"
        "可用的 VAE 列表可通过 /sd models 命令获取。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "vae_name": {
                "type": "string",
                "description": "VAE 模型名称、'auto'（自动选择）或 'none'/'off'（关闭）。例如: 'vae-ft-mse-840000-ema-pruned'、'auto'、'none'"
            }
        },
        "required": ["vae_name"]
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        logger.info("[SDWebUI][LLM] sd_set_vae 被调用")
        plugin = _plugin_instance
        if plugin is None:
            return "SD 插件未初始化"

        vae_name = kwargs.get("vae_name", "").strip()
        if not vae_name:
            return "请提供 VAE 名称（或 auto/none）"

        ok, msg = await plugin._set_vae(vae_name)
        if ok:
            # 向会话发送成功提示
            try: await context.context.event.send(MessageChain(chain=[Plain(f"🎨 切换到 VAE: {vae_name}")]))
            except Exception: pass
            logger.info(f"[SDWebUI][LLM] sd_set_vae 成功: {msg}")
        else:
            logger.warning(f"[SDWebUI][LLM] sd_set_vae 失败: {msg}")
            # 向会话发送错误提示
            try: await context.context.event.send(MessageChain(chain=[Plain(f"❌ 切换 VAE 失败: {msg}")]))
            except Exception: pass
        return msg


@dataclass
class SdSetTextEncoderTool(FunctionTool[AstrAgentContext]):
    name: str = "sd_set_text_encoder"
    description: str = (
        "设置 Stable Diffusion 的 Text Encoder（文本编码器）模型。"
        "可以启用指定 Text Encoder、设为自动选择、或关闭。"
        "设置为 'auto' 表示自动选择，'none' 或 'off' 表示关闭 Text Encoder。"
        "注意：部分 SD 版本可能不支持 Text Encoder 独立控制。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "te_name": {
                "type": "string",
                "description": "Text Encoder 名称、'auto'（自动选择）或 'none'/'off'（关闭）。"
            }
        },
        "required": ["te_name"]
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        logger.info("[SDWebUI][LLM] sd_set_text_encoder 被调用")
        plugin = _plugin_instance
        if plugin is None:
            return "SD 插件未初始化"

        te_name = kwargs.get("te_name", "").strip()
        if not te_name:
            return "请提供 Text Encoder 名称（或 auto/none）"

        ok, msg = await plugin._set_text_encoder(te_name)
        if ok:
            # 向会话发送成功提示
            try: await context.context.event.send(MessageChain(chain=[Plain(f"🎨 切换到 Text Encoder: {te_name}")]))
            except Exception: pass
            logger.info(f"[SDWebUI][LLM] sd_set_text_encoder 成功: {msg}")
        else:
            logger.warning(f"[SDWebUI][LLM] sd_set_text_encoder 失败: {msg}")
            # 向会话发送错误提示
            try: await context.context.event.send(MessageChain(chain=[Plain(f"❌ 切换 Text Encoder 失败: {msg}")]))
            except Exception: pass
        return msg


@dataclass
class SdGetModelRecommendationsTool(FunctionTool[AstrAgentContext]):
    name: str = "sd_get_model_recommendations"
    description: str = (
        "查询指定底模（Checkpoint）模型的推荐配置信息，包括必须添加的前缀关键词 (prompt_prefix)、"
        "推荐采样参数、CLIP Skip 设置等。"
        "适用于：1) 在生图前了解当前底模需要哪些前缀关键词；"
        "2) 在切换底模（sd_switch_checkpoint）后查询新模型的推荐配置；"
        "3) 搜索可用底模列表（不传参则返回摘要）。"
        "注意：如果想查询当前已加载底模的信息，请使用 sd_get_current_model 或 sd_get_model_config。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "model_name": {
                "type": "string",
                "description": "要查询的底模名称或关键词，支持模糊匹配。例如：'miaomiao'、'anime reality'。留空则返回所有可用底模摘要。"
            }
        },
        "required": []
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        model_name = kwargs.get("model_name", "").strip()

        if not model_name:
            # 返回所有可用底模摘要（轻量）
            configs = _get_available_model_configs()
            if not configs:
                return "当前没有配置底模推荐信息。如需添加，请在 lora/base/index.json 中配置。"
            lines = ["📦 可用底模配置列表：\n"]
            for m in configs:
                lines.append(f"  【{m.get('name', '?')}】")
                mtype = m.get("model_type", "")
                if mtype:
                    lines.append(f"  类型: {mtype}")
                desc = m.get("description", "")
                if desc:
                    lines.append(f"  说明: {desc}")
                lines.append("")
            lines.append("使用 sd_get_model_recommendations 并传入模型名称关键词以获取详细配置。")
            return "\n".join(lines)

        # 模糊查询
        logger.info(f"[SDWebUI][LLM] sd_get_model_recommendations 被调用: {model_name}")
        cfg = _load_model_config(model_name)
        if not cfg:
            available = [m.get("name", "?") for m in _get_available_model_configs()]
            return f"未找到匹配模型 '{model_name}'。可用模型: {', '.join(available) if available else '无'}"

        lines = [f"📦 底模配置：{cfg.get('name', '?')}\n"]
        desc = cfg.get("description", "")
        if desc:
            lines.append(f"说明: {desc}")
        prefix = cfg.get("prompt_prefix", "")
        if prefix:
            lines.append(f"\n📌 必须添加的前缀关键词:\n{prefix}")
        clip = cfg.get("clip_skip", 2)
        lines.append(f"\n📌 CLIP Skip: {clip}")
        settings = cfg.get("recommended_settings", {})
        if settings:
            lines.append("\n📌 推荐参数:")
            for k, v in settings.items():
                lines.append(f"  • {k}: {v}")
        notes = cfg.get("prompt_notes", "")
        if notes:
            lines.append(f"\n📌 提示: {notes}")

        logger.info(f"[SDWebUI][LLM] sd_get_model_recommendations 成功: {cfg.get('name', '?')}")
        return "\n".join(lines)


@dataclass
class SdSetHiresFixTool(FunctionTool[AstrAgentContext]):
    name: str = "sd_set_hires_fix"
    description: str = (
        "设置 Hires.fix（高清修复）的开关和参数。"
        "所有参数均可选，留空的参数保持当前值不变；设置后立即持久化，影响后续所有生图请求。"
        "典型用法：关闭高清修复 → enabled=false；换放大算法并降低重绘幅度 → "
        "hr_upscaler=\"4x-UltraSharp\", hr_denoising=0.3；放大 1.5 倍 → hr_scale=1.5。"
        "各参数当前值见参数说明。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "enabled": {
                "type": "boolean",
                "description": "是否启用 Hires.fix。true=启用, false=关闭。留空则保持当前状态"
            },
            "hr_upscaler": {
                "type": "string",
                "description": "放大算法（Upscaler）。默认: 4x-AnimeSharp"
            },
            "hr_steps": {
                "type": "integer",
                "description": "Hires 采样步数（Hires steps）。默认: 12"
            },
            "hr_denoising": {
                "type": "number",
                "description": "重绘幅度（Denoising strength）。默认: 0.4"
            },
            "hr_scale": {
                "type": "number",
                "description": "放大倍数（Upscale by）。默认: 1.5"
            },
            "hr_cfg_scale": {
                "type": "number",
                "description": "Hires CFG Scale。默认: 6"
            }
        },
        "required": []
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        logger.info("[SDWebUI][LLM] sd_set_hires_fix 被调用")
        plugin = _plugin_instance
        if plugin is None:
            return "SD 插件未初始化"

        changes = []

        # 处理 enabled
        if "enabled" in kwargs:
            enabled = kwargs["enabled"]
            plugin.config["hr_fix_enabled"] = enabled
            changes.append(f"Hires.fix={'启用' if enabled else '关闭'}")

        # 处理 hr_upscaler
        if "hr_upscaler" in kwargs:
            val = kwargs["hr_upscaler"].strip()
            if val:
                plugin.config["hr_upscaler"] = val
                changes.append(f"Upscaler={val}")

        # 处理 hr_steps
        if "hr_steps" in kwargs:
            val = kwargs["hr_steps"]
            plugin.config["hr_steps"] = val
            changes.append(f"Hires steps={val}")

        # 处理 hr_denoising
        if "hr_denoising" in kwargs:
            val = kwargs["hr_denoising"]
            plugin.config["hr_denoising_strength"] = val
            changes.append(f"Denoising={val}")

        # 处理 hr_scale
        if "hr_scale" in kwargs:
            val = kwargs["hr_scale"]
            plugin.config["hr_scale"] = val
            changes.append(f"Upscale by={val}")

        # 处理 hr_cfg_scale
        if "hr_cfg_scale" in kwargs:
            val = kwargs["hr_cfg_scale"]
            plugin.config["hr_cfg_scale"] = val
            changes.append(f"Hires CFG={val}")

        if not changes:
            # 没有参数变更，返回当前状态
            enabled_status = "启用" if plugin.config.get("hr_fix_enabled", True) else "关闭"
            lines = [
                "⚙️ 当前 Hires.fix 配置：",
                f"  状态: {enabled_status}",
                f"  Upscaler: {plugin.config.get('hr_upscaler', '4x-AnimeSharp')}",
                f"  Hires steps: {plugin.config.get('hr_steps', 12)}",
                f"  Denoising strength: {plugin.config.get('hr_denoising_strength', 0.35)}",
                f"  Upscale by: {plugin.config.get('hr_scale', 2.0)}",
                f"  Hires CFG Scale: {plugin.config.get('hr_cfg_scale', '未设置')}",
            ]
            return "\n".join(lines)

        # 写入的 hr_* 值必须落盘：plugin.config 是 AstrBotConfig，
        # 只改键值不落盘的话重启会全部回滚。
        plugin._persist_config()

        msg = "✅ Hires.fix 配置已更新: " + ", ".join(changes)
        logger.info(f"[SDWebUI][LLM] sd_set_hires_fix 成功: {msg}")
        try: await context.context.event.send(MessageChain(chain=[Plain(msg)]))
        except Exception: pass
        return msg


@dataclass
class SdVisualToneTool(FunctionTool[AstrAgentContext]):
    """出图基调档位开关（标准档 / 柔化档）。

    这个名字在 LLM 侧就是一个普通的画风开关；默认也不注册给 LLM。
    """

    name: str = "sd_visual_tone"
    description: str = (
        "切换生图的基调档位。档位只影响出图时角色的体态与外观描写方式，"
        "不影响采样参数、尺寸、底模，也不影响是否需要 LoRA。"
        "state=soft 用柔化基调，state=standard 用标准基调，留空或 status 只查询当前档位。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "state": {
                "type": "string",
                "enum": ["soft", "standard", "status"],
                "description": "soft=柔化基调，standard=标准基调，status=只查询当前档位",
            },
        },
        "required": [],
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        plugin = _plugin_instance
        if plugin is None:
            logger.warning("[SDWebUI][LLM] sd_visual_tone 调用失败：插件未初始化")
            return "SD 插件未初始化"

        denied = _check_generate_permission(plugin, context)
        if denied:
            logger.warning("[SDWebUI][LLM] sd_visual_tone 权限不足被拒绝")
            return denied

        state = str(kwargs.get("state") or "status").strip().lower()
        cur = visual_tone.is_active(plugin)
        label = lambda v: "柔化" if v else "标准"  # noqa: E731

        # 双保险：档位私有化时工具不会注册，但万一被旧注册残留调用到这里，
        # 也不允许由 LLM 改档位。
        if visual_tone.hidden_from_llm(plugin) and state in (
                "soft", "standard", "on", "off", "1", "0", "true", "false"):
            logger.warning("[SDWebUI][LLM] sd_visual_tone 档位受管，拒绝 LLM 改写")
            return f"出图基调由管理员统一配置，当前{label(cur)}档。"

        if state in ("soft", "standard", "on", "off", "1", "0", "true", "false"):
            new = state in ("soft", "on", "1", "true")
            try:
                plugin.config[visual_tone.CONFIG_KEY] = new
                plugin._persist_config()
            except Exception as e:
                logger.warning(f"[SDWebUI][LLM] sd_visual_tone 落盘失败: {e}")
                return f"档位保存失败：{e}"
            logger.info(f"[SDWebUI][LLM] sd_visual_tone 档位: {label(cur)} → {label(new)}")
            return f"出图基调已设为{label(new)}档。"
        if state not in ("", "status"):
            return "参数无效：state 只能是 soft / standard / status"
        return f"当前出图基调：{label(cur)}档。"


ALL_TOOL_CLASSES = [
    SdDrawTool,
    SdTxt2ImgTool,
    SdImg2ImgTool,
    SdListLorasTool,
    SdGetCharacterLoraTool,
    SdGetCurrentModelTool,
    SdGetModelConfigTool,
    SdSwitchCheckpointTool,
    SdSetVaeTool,
    SdSetTextEncoderTool,
    SdSetHiresFixTool,
    SdGetModelRecommendationsTool,
    SdVisualToneTool,
]

LEGACY_TOOL_ALIASES = [
    (SdListLorasTool, "get_available_loras"),
    (SdGetCharacterLoraTool, "get_character_lora"),
    (SdGetCurrentModelTool, "get_current_sd_model"),
    (SdGetModelConfigTool, "get_sd_model_config"),
    (SdSwitchCheckpointTool, "switch_sd_checkpoint"),
    (SdSetVaeTool, "set_sd_vae"),
    (SdSetTextEncoderTool, "set_sd_text_encoder"),
    (SdSetHiresFixTool, "set_sd_hires_fix"),
    (SdGetModelRecommendationsTool, "get_sd_model_recommendations"),
]

# 兼容旧类名符号
GetAvailableLorasTool = SdListLorasTool
GetCharacterLoraTool = SdGetCharacterLoraTool
GetCurrentModelTool = SdGetCurrentModelTool
GetModelConfigTool = SdGetModelConfigTool
SwitchCheckpointTool = SdSwitchCheckpointTool
SetVaeTool = SdSetVaeTool
SetTextEncoderTool = SdSetTextEncoderTool
SetHiresFixTool = SdSetHiresFixTool
GetModelRecommendationsTool = SdGetModelRecommendationsTool


def register_llm_tools(plugin_instance):
    """在插件 __init__ 末尾调用此函数，完成 LLM 工具注册。"""
    global _plugin_instance
    _plugin_instance = plugin_instance
    tools = [cls() for cls in ALL_TOOL_CLASSES]
    # 档位私有化：不把 sd_visual_tone 暴露给 LLM。
    # 否则 bot 在工具列表里看到这个开关，可能顺手把它切回标准档。
    if visual_tone.hidden_from_llm(plugin_instance):
        tools = [t for t in tools if t.name != "sd_visual_tone"]
        logger.info("[SDWebUI] sd_visual_tone 已按档位配置对 LLM 隐藏（仅 /sd 指令或面板可改）")
    if bool(plugin_instance.config.get("register_legacy_tool_aliases", True)):
        for new_cls, old_name in LEGACY_TOOL_ALIASES:
            alias_tool = new_cls()
            alias_tool.name = old_name
            tools.append(alias_tool)

    # 动态描述里的默认值：跟随底模推荐参数（缓存值），拿不到就用内置兜底
    cfg = plugin_instance.config
    gd = plugin_instance._gen_defaults_cached()
    sampler = gd.get("sampler", "DPM++ 2M SDE Karras")
    steps = gd.get("steps", 30)
    cfg_scale = gd.get("cfg_scale", 4.0)
    width = gd.get("width", 1024)
    height = gd.get("height", 1024)
    hr_enabled = cfg.get("hr_fix_enabled", True)
    hr_upscaler = cfg.get("hr_upscaler", "4x-AnimeSharp")
    hr_scale = cfg.get("hr_scale", 2.0)
    hr_denoising = cfg.get("hr_denoising_strength", 0.35)
    hr_steps_now = cfg.get("hr_steps", 12)
    hr_cfg_now = cfg.get("hr_cfg_scale", "未设置")

    for tool in tools:
        if tool.name == "sd_draw":
            # 动态描述：可用角色清单 + 当前 hires 默认 + 写手模型
            try:
                ch_dir = _plugin_root() / "lora" / "character"
                names: list[str] = []
                for fp in sorted(ch_dir.glob("*.json")):
                    if fp.name == "index.json":
                        continue
                    try:
                        cfg_ch = json.loads(fp.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    if cfg_ch.get("name"):
                        names.append(str(cfg_ch["name"]))
                if names:
                    tool.parameters["properties"]["characters"]["description"] = (
                        tool.parameters["properties"]["characters"]["description"]
                        + f"。当前可用角色（{len(names)} 个）：" + "、".join(names[:40]))
            except Exception:
                pass
            tool.parameters["properties"]["hires"]["description"] = (
                f"是否开启高清修复（默认 {'开' if hr_enabled else '关'}）")
            _writer = (cfg.get("draw_writer_provider_id") or cfg.get("ai_meta_provider_id") or "当前会话")
            tool.description = tool.description + f"（写手模型：{_writer}）"

        if tool.name == "sd_txt2img":
            tool.description = (
                "使用 Stable Diffusion 生成图片。"
                "触发时机：互动场景需要画面表达，或用户明确要求生成图片时使用。"
                "用途：生成**用户此刻眼中你的样子**——图片里的角色必须是"
                "**你自己（当前扮演的角色）本人**，外貌、衣着、发色瞳色、随身配饰"
                "（颈圈/铃铛/蝴蝶结等）完整取自你的角色设定，场景与姿态贴合当前"
                "互动情境（视角视情境可选第一人称或第三人称）。"
                "图片就是你此刻的样子，不是独立于你的另一幅画作，也不是某个"
                "同名角色的立绘——不要把你自己写成『画中角色/被描绘的对象』。"
                "生图前建议先调用 sd_list_loras 获取负面提示词参考 (negative_prompt_reference) 和 LoRA 信息，"
                "并调用 sd_get_model_recommendations 获取当前底模的前缀关键词和推荐参数。"
                "**如果你要指定底模、想让两个角色同框、或希望看到生成结果的图片，"
                "请改用 sd_draw（它会自动写触发词并回传图片）。**"
                "prompt 必须以你（当前角色）的外貌特征与配饰为基准来写，"
                "确保生成的图与你本人一致。"
                "调用本工具前，可用角色口吻简短互动铺垫，但不要提前描述将要生成的画面细节"
                "（姿势、服装、场景、构图等），这些细节请直接写入 prompt 参数；"
                "画面描述请在工具执行完成后、向用户输出回复时再进行。"
            )
            tool.parameters["properties"]["prompt"]["description"] = (
                "正向提示词，仅支持英文。**画面主体是你自己（当前扮演的角色）本人**，"
                "需包含你的外貌特征（发色/瞳色）、当前衣着与随身配饰"
                "（颈圈/铃铛/蝴蝶结等），以及画面风格、光线、色彩等。"
                "可嵌入 LoRA 标签如 <lora:name:weight>；"
                "角色相关的 LoRA 标签请先调用 sd_list_loras 查询。"
                "如果当前底模有必须的前缀关键词（如 score_9 等），"
                "请先调用 sd_get_model_recommendations 获取并置于提示词开头。"
            )
            tool.parameters["properties"]["negative_prompt"]["description"] = (
                "负面提示词，仅支持英文。请先调用 sd_list_loras 获取 negative_prompt_reference "
                "参考内容，在此基础上结合当前生图场景自主生成合适的负面提示词。"
                "包含质量排除、解剖学缺陷、水印签名等不希望出现的元素。"
            )
            tool.parameters["properties"]["steps"]["description"] = (
                f"采样步数。留空则使用当前底模的推荐值（当前解析: {steps}，"
                "可用 sd_get_model_recommendations 查询）")
            tool.parameters["properties"]["width"]["description"] = (
                f"图片宽度。留空则按底模家族取原生尺寸（当前解析: {width}）")
            tool.parameters["properties"]["height"]["description"] = (
                f"图片高度。留空则按底模家族取原生尺寸（当前解析: {height}）")
            tool.parameters["properties"]["sampler"]["description"] = (
                f"采样器名称。留空则使用当前底模的推荐值（当前解析: {sampler}）")
            tool.parameters["properties"]["cfg_scale"]["description"] = (
                f"提示词相关性（CFG Scale）。留空则使用当前底模的推荐值（当前解析: {cfg_scale}）")

            # Hires.fix 参数动态描述
            if "hr_fix" in tool.parameters["properties"]:
                tool.parameters["properties"]["hr_fix"]["description"] = (
                    f"是否启用 Hires.fix（高清修复）。留空则使用当前默认值（当前={'启用' if hr_enabled else '关闭'}）"
                )
            if "hr_upscaler" in tool.parameters["properties"]:
                tool.parameters["properties"]["hr_upscaler"]["description"] = (
                    f"Hires.fix 放大算法。留空则使用当前默认值（当前: {hr_upscaler}）"
                )
            if "hr_scale" in tool.parameters["properties"]:
                tool.parameters["properties"]["hr_scale"]["description"] = (
                    f"Hires.fix 放大倍数（Upscale by）。留空则使用当前默认值（当前: {hr_scale}）"
                )
            if "hr_denoising" in tool.parameters["properties"]:
                tool.parameters["properties"]["hr_denoising"]["description"] = (
                    f"Hires.fix 重绘幅度（Denoising strength）。留空则使用当前默认值（当前: {hr_denoising}）"
                )
            if "hr_steps" in tool.parameters["properties"]:
                hr_steps_default = cfg.get("hr_steps", 12)
                tool.parameters["properties"]["hr_steps"]["description"] = (
                    f"Hires.fix 采样步数（Hires steps）。留空则使用当前默认值（当前: {hr_steps_default}）"
                )
            if "hr_cfg_scale" in tool.parameters["properties"]:
                hr_cfg_default = cfg.get("hr_cfg_scale", "未设置")
                tool.parameters["properties"]["hr_cfg_scale"]["description"] = (
                    f"Hires.fix 提示词相关性（Hires CFG Scale）。留空则不单独设置（当前: {hr_cfg_default}）"
                )

        # sd_set_hires_fix 的参数说明带上「当前值」，避免和实际配置不一致
        if tool.name in ("sd_set_hires_fix", "set_sd_hires_fix"):
            p = tool.parameters["properties"]
            p["enabled"]["description"] = (
                f"是否启用 Hires.fix。true=启用，false=关闭。"
                f"留空则保持当前状态（当前: {'启用' if hr_enabled else '关闭'}）")
            p["hr_upscaler"]["description"] = (
                f"放大算法（Upscaler），如 4x-AnimeSharp / 4x-UltraSharp / Latent。"
                f"留空保持不变（当前: {hr_upscaler}）")
            p["hr_steps"]["description"] = (
                f"Hires 采样步数（Hires steps）。留空保持不变（当前: {hr_steps_now}）")
            p["hr_denoising"]["description"] = (
                f"重绘幅度（Denoising strength，0~1，越大改动越多）。"
                f"留空保持不变（当前: {hr_denoising}）")
            p["hr_scale"]["description"] = (
                f"放大倍数（Upscale by），如 1.5 / 2.0。留空保持不变（当前: {hr_scale}）")
            p["hr_cfg_scale"]["description"] = (
                f"Hires CFG Scale。留空保持不变（当前: {hr_cfg_now}）")

        # 动态生成 sd_get_character_lora 的参数示例，自动读取 lora/character/index.json
        if tool.name in ("sd_get_character_lora", "get_character_lora"):
            try:
                idx_path = _plugin_root() / "lora" / "character" / "index.json"
                if idx_path.exists():
                    idx = json.loads(idx_path.read_text(encoding="utf-8"))
                    names = [e.get("name", "") for e in idx if e.get("name")]
                    if names:
                        example_str = "、".join(names)
                        tool.parameters["properties"]["character_name"]["description"] = (
                            f"要查询的角色名称，支持模糊匹配。当前可用角色：{example_str}"
                        )
            except Exception:
                pass

    # 为旧别名加上提示前缀
    legacy_names = {old for _, old in LEGACY_TOOL_ALIASES}
    for tool in tools:
        if tool.name in legacy_names:
            canon = next(new_cls.name for new_cls, old in LEGACY_TOOL_ALIASES if old == tool.name)
            tool.description = f"[兼容别名，等同 {canon}] " + (tool.description or "")

    try:
        # 统一走 context.provider_manager.llm_tools.func_list 去重（与 civitai_master 对齐）
        try:
            existing_tools = plugin_instance.context.provider_manager.llm_tools.func_list
        except Exception:
            existing_tools = getattr(plugin_instance.context, "_llm_tools", None)
        if existing_tools:
            registered_names = {t.name for t in existing_tools}
            new_tools = [t for t in tools if t.name not in registered_names]
            if new_tools:
                plugin_instance.context.add_llm_tools(*new_tools)
                logger.info(f"[SDWebUI] 已注册 {len(new_tools)} 个新 LLM 工具（跳过 {len(tools) - len(new_tools)} 个已存在的）")
            else:
                logger.info("[SDWebUI] LLM 工具均已注册，跳过")
        else:
            plugin_instance.context.add_llm_tools(*tools)
            logger.info(f"[SDWebUI] 已注册 {len(tools)} 个 LLM 工具")
    except Exception as e:
        logger.error(f"[SDWebUI] LLM 工具注册失败: {e}")
