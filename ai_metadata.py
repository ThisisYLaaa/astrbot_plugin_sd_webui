"""AI 元信息编写模块（从 AutoCivitai 的 ai_task.py 移植）。

能力：把「模型 → JSON 元信息」的规格化工作交给外部 LLM 完成。
LLM 只负责理解模型语义，文件名规范化、tag 拼接、JSON 结构与 index 维护
全部由本模块的确定性代码完成（与原实现一致）。

与原实现的差异（适配 astrbot 插件形态）：
- 去掉 5 个 page_* 浏览器工具（依赖 AutoCivitai 的 Playwright 持久上下文）
- 模块级目录常量改为插件注入（bind(plugin)）
- 同步 requests 循环整段丢 asyncio.to_thread，事件用 queue.Queue 搬回事件循环
- 路径白名单从 4 个固定目录改为 safe_join + plugin._model_dir_for()

依赖：requests（AstrBot 已装）、标准库。
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

import requests

from astrbot.api import logger

# ============ 派生常量与工具函数（原样移植自 ai_task.py:204-291） ============

_MODEL_SUFFIXES = (".safetensors", ".ckpt", ".pt", ".pth", ".bin")

_DEFAULT_CLIP_SKIP = 2
_DEFAULT_STRENGTH = 1.0

_DEFAULT_RECOMMENDED = {
    "sampler": "DPM++ 2M SDE Karras",
    "steps": 30,
    "cfg_scale": 4.0,
    "clip_skip": 2,
    "schedule_type": "Karras",
}


def _slugify(text: str, default: str = "model") -> str:
    """把角色名 / 模型名转成安全的文件名片段（小写、下划线分隔）。"""
    s = (text or "").strip()
    s = re.sub(r'[\\/:*?"<>|\r\n\t]+', "", s)
    s = re.sub(r"[\s\-\.·、,，()（）\[\]{}]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_ ")
    return (s or default).lower()


def _split_name(name: str) -> tuple[str, str]:
    """拆分文件名 -> (stem, suffix)。"""
    p = Path(name or "")
    return p.stem, p.suffix


def _with_model_suffix(stem: str, source_name: str = "") -> str:
    """给 stem 补上扩展名：源文件有已知模型扩展名则沿用，否则 .safetensors。"""
    _, suffix = _split_name(source_name)
    if suffix.lower() not in _MODEL_SUFFIXES:
        suffix = ".safetensors"
    return f"{stem}{suffix}"


def _clean_outfits(raw: Any) -> list[dict]:
    """规范化 outfits：每项需含 name 与 trigger。"""
    if not isinstance(raw, list):
        return []
    out = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        oname = str(item.get("name") or "").strip()
        otrigger = str(item.get("trigger") or "").strip()
        if not oname and not otrigger:
            continue
        out.append({"name": oname, "trigger": otrigger})
    return out


# ============ 插件绑定 ============

class _Ctx:
    """运行期注入的目录上下文。"""

    plugin = None
    lora_json_dir: Path | None = None
    trigger_dir: Path | None = None   # 存放下载时提取的 .trigger.txt


def bind(plugin) -> None:
    """绑定宿主插件，解析目录常量。"""
    _Ctx.plugin = plugin
    _Ctx.lora_json_dir = Path(plugin.lora_dir).resolve()
    _Ctx.trigger_dir = Path(plugin.lora_dir).parent / "html_cache"
    try:
        _Ctx.trigger_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        _Ctx.trigger_dir = None


def _json_dir_for(category: str) -> Path:
    """JSON 描述目录：character / base / style。"""
    base = _Ctx.lora_json_dir or Path(".")
    return (base / category).resolve()


def _upsert_index_entry(category: str, entry: dict, keys: tuple[str, ...]) -> tuple[str, str]:
    """把条目合并进 category/index.json，按 keys 顺序尝试去重。

    返回 (动作, 位置描述)。index.json 损坏或非数组时重建为空列表。
    """
    index_dir = _json_dir_for(category)
    index_dir.mkdir(parents=True, exist_ok=True)
    index_file = index_dir / "index.json"

    try:
        data = json.loads(index_file.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            data = []
    except Exception:
        data = []

    updated = False
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            continue
        for k in keys:
            if entry.get(k) and item.get(k) == entry.get(k):
                data[i] = {**item, **entry}
                updated = True
                break
        if updated:
            break
    if not updated:
        data.append(entry)

    index_file.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return ("更新" if updated else "新增"), f"{category}/index.json（共 {len(data)} 条）"


# ============ 工具实现 ============

def _model_dir(scope: str) -> Path | None:
    """scope: lora → character 目录, sd → base 目录, lora_json → JSON 目录。"""
    p = _Ctx.plugin
    if p is None:
        return None
    if scope == "sd":
        return p._model_dir_for("base")
    if scope == "lora":
        return p._model_dir_for("character")
    if scope == "lora_json":
        return _Ctx.lora_json_dir
    if scope == "trigger":
        return _Ctx.trigger_dir
    return None


def tool_list_dir(args: dict) -> str:
    """列出指定目录下的文件/子目录。"""
    base = _model_dir(args.get("scope", "lora"))
    if base is None:
        return "错误：无法定位目录（请检查 sd_path / lora_model_dir 配置）"
    target = str(args.get("path", "") or "").strip()
    d = base if not target else (base / target)
    try:
        d = d.resolve()
    except Exception:
        return f"错误：非法路径 {d}"
    if not d.is_dir():
        return f"错误：目录不存在 {d}"
    items = []
    try:
        for p in sorted(d.iterdir()):
            items.append(f"{'[DIR] ' if p.is_dir() else '      '}{p.name}")
    except Exception as e:
        return f"读取失败：{e}"
    return "\n".join(items) or "(空目录)"


def tool_read_file(args: dict) -> str:
    """读取目录内单个文件内容（仅限 lora_json / trigger 目录的小文件）。"""
    scope = args.get("scope", "lora_json")
    base = _model_dir(scope)
    if base is None:
        return "错误：无法定位目录"
    name = str(args.get("filename", "") or "").strip()
    if not name:
        return "错误：需提供 filename"
    if ".." in name or "/" in name or "\\" in name:
        return "错误：filename 仅允许文件名"
    path = (base / name).resolve()
    try:
        path.relative_to(base)
    except ValueError:
        return "错误：路径越界"
    if not path.exists() or not path.is_file():
        return f"错误：文件不存在 {name}"
    try:
        return path.read_text(encoding="utf-8", errors="ignore")[:8000]
    except Exception as e:
        return f"读取失败：{e}"


def tool_rename_file(args: dict) -> str:
    """重命名模型文件（目录内）。"""
    base = _model_dir(args.get("scope", "lora"))
    if base is None:
        return "错误：无法定位目录"
    old_name = str(args.get("old_name", "") or "").strip()
    new_name = str(args.get("new_name", "") or "").strip()
    if not old_name or not new_name:
        return "错误：需提供 old_name 和 new_name"
    for n in (old_name, new_name):
        if ".." in n or "/" in n or "\\" in n:
            return "错误：文件名不允许含路径分隔符"
    old_path = (base / old_name).resolve()
    new_path = (base / new_name).resolve()
    try:
        old_path.relative_to(base)
        new_path.relative_to(base)
    except ValueError:
        return "错误：路径越界"
    if not old_path.exists():
        return f"错误：源文件不存在 {old_name}"
    if new_path.exists() and new_path != old_path:
        return f"错误：目标已存在 {new_name}"
    try:
        old_path.rename(new_path)
        return f"已重命名：{old_name} → {new_name}"
    except Exception as e:
        return f"重命名失败：{e}"


def tool_write_json(args: dict) -> str:
    """【低级工具】写 JSON 文件到 lora_json 的指定子目录。"""
    filename = str(args.get("filename", "") or "").strip()
    content = args.get("content", "")
    category = str(args.get("category", "character") or "character").strip()
    if category not in ("character", "base", "style"):
        return f"错误：category 仅允许 character/base/style，收到 {category}"
    if not filename:
        return "错误：需提供 filename"
    if not filename.endswith(".json"):
        filename += ".json"
    if "/" in filename or "\\" in filename or ".." in filename:
        return "错误：filename 仅允许文件名，不能含路径分隔符"
    target_dir = _json_dir_for(category)
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / filename
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as e:
            return f"错误：content 不是合法 JSON：{e}"
        text = json.dumps(parsed, ensure_ascii=False, indent=2)
    else:
        text = json.dumps(content, ensure_ascii=False, indent=2)
    try:
        path.write_text(text, encoding="utf-8")
    except Exception as e:
        return f"写入失败：{e}"
    return f"已写入 {category}/{filename}"


def tool_update_lora_index(args: dict) -> str:
    """【低级工具】更新指定 category 的 index.json。"""
    entry = args.get("entry")
    if not isinstance(entry, dict):
        return "错误：entry 需为对象"
    category = str(args.get("category", "character") or "character").strip()
    if category not in ("character", "base", "style"):
        return f"错误：category 仅允许 character/base/style，收到 {category}"
    action, where = _upsert_index_entry(category, entry, ("file", "filename", "name"))
    return f"已{action}到 {where}"


def tool_save_character_lora(args: dict) -> str:
    """一步完成角色 LoRA 规格化（原样移植自 ai_task.py:294-421）。"""
    source = str(args.get("source_file") or "").strip()
    name = str(args.get("name") or "").strip()
    name_cn = str(args.get("name_cn") or "").strip() or name
    name_en = str(args.get("name_en") or "").strip() or name
    origin = str(args.get("origin") or "").strip()
    base_type = str(args.get("base_type") or "").strip()

    if not source:
        return "错误：需提供 source_file（LoRA 目录中当前的模型文件名）"
    if not name:
        return "错误：需提供 name（角色英文名或拼音，用于命名文件）"
    if not base_type:
        return "错误：需提供 base_type（底模类型，如 illustrious / anima / sdxl）"

    lora_dir = _model_dir("lora")
    if lora_dir is None:
        return "错误：无法定位 LoRA 模型目录（请检查 sd_path / lora_model_dir 配置）"

    # 分类护栏：文件其实在底模目录 → 这是 Checkpoint，应走 save_base_model
    sd_dir_check = _model_dir("sd")
    if source and sd_dir_check is not None:
        in_sd = (sd_dir_check / source).is_file()
        in_lora = (lora_dir / source).is_file()
        if in_sd and not in_lora:
            return (f"错误：{source} 位于底模目录，不是 LoRA。"
                    "请改用 save_base_model 写入 base/ 分类（本工具只处理 LoRA）。")

    slug = _slugify(name)
    base_slug = _slugify(base_type)
    new_stem = f"{base_slug}_{slug}"
    new_name = _with_model_suffix(new_stem, source)

    rename_note = "文件名已符合规范，无需重命名"
    if source != new_name:
        src_path = (lora_dir / source).resolve()
        dst_path = (lora_dir / new_name).resolve()
        try:
            src_path.relative_to(lora_dir)
            dst_path.relative_to(lora_dir)
        except ValueError:
            return "错误：路径越界"
        if not src_path.exists():
            return f"错误：模型文件不存在 {source}（LoRA 目录下）"
        if dst_path.exists() and dst_path != src_path:
            return (
                f"错误：目标文件名 {new_name} 已存在，角色「{name}」可能已规格化过。"
                f"若是重复模型请换一个 name；若确为同一模型，请改用 "
                f"source_file=\"{new_name}\" 调用以更新描述。（已中止，未写入任何 JSON）"
            )
        try:
            src_path.rename(dst_path)
            rename_note = f"已重命名：{source} → {new_name}"
            # 同步共享收藏里的本地文件名，否则下次 AI 重写会拿到过期文件名
            try:
                _sync = getattr(_Ctx.plugin, "_sync_local_model_name", None)
                if _sync:
                    _sync(source, new_name)
            except Exception:
                pass
        except Exception as e:
            return f"重命名失败：{e}（已中止，未写入任何 JSON）"

    tag = str(args.get("tag") or "").strip() or f"<lora:{new_stem}:1>"
    description = str(args.get("description") or "").strip()
    json_file = f"{new_stem}.json"
    outfits = _clean_outfits(args.get("outfits"))

    # trigger 已并入 outfits（2026-10-31 用户要求）：不再单独存 trigger_word，
    # 只保证每套服装的触发串里都带上角色基础 token。
    base_token = str(args.get("trigger_word") or "").strip()
    if not base_token:
        tw_raw = str(args.get("trigger_words") or "").strip()
        base_token = tw_raw.split(",")[0].strip() if tw_raw else name_en
    if not outfits:
        outfits = [{"name": "Default", "trigger": base_token}]
    else:
        _fixed = []
        for _o in outfits:
            _trig = str(_o.get("trigger") or "").strip()
            if base_token and base_token.lower() not in _trig.lower():
                _trig = f"{base_token}, {_trig}" if _trig else base_token
            _fixed.append({"name": _o.get("name") or "Default", "trigger": _trig})
        outfits = _fixed

    try:
        clip_skip = int(args.get("clip_skip") or _DEFAULT_CLIP_SKIP)
        strength = float(args.get("strength") or _DEFAULT_STRENGTH)
    except (TypeError, ValueError):
        return "错误：clip_skip 需为整数，strength 需为数字"

    detail: dict = {
        "name": name_cn,
        "names": {"cn": [name_cn], "en": [name_en]},
    }
    if origin:
        detail["origin"] = origin
    detail.update({
        "base_type": base_slug,
        "lora_type": "character",
        "filename": new_name,
        "tag": tag,
        "clip_skip": clip_skip,
        "strength": strength,
        "characters": [
            {
                "name": name_en,
                "outfits": outfits,
            }
        ],
    })
    if description:
        detail["description"] = description

    target_dir = _json_dir_for("character")
    target_dir.mkdir(parents=True, exist_ok=True)
    detail_path = target_dir / json_file
    try:
        detail_path.write_text(
            json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        return f"写入详情 JSON 失败：{e}"

    entry = {
        "name": name_cn,
        "base_type": base_slug,
        "lora_type": "character",
        "file": json_file,
        "names": {"cn": [name_cn], "en": [name_en]},
    }
    action, where = _upsert_index_entry("character", entry, ("file",))

    return "\n".join([
        f"✓ 角色 LoRA「{name_cn}」({name_en}) 规格化完成",
        f"  {rename_note}",
        f"  tag     : {tag}",
        f"  详情     : character/{json_file}",
        f"  索引     : 已{action}到 {where}",
    ])


def tool_save_base_model(args: dict) -> str:
    """一步完成 Checkpoint / 底模规格化（原样移植自 ai_task.py:424-512）。"""
    source = str(args.get("source_file") or "").strip()
    name = str(args.get("name") or "").strip() or _split_name(source)[0]
    model_type = str(args.get("model_type") or "").strip()

    if not source and not name:
        return "错误：需提供 source_file（底模目录中的模型文件名）或 name"
    if not model_type:
        return "错误：需提供 model_type（如 Illustrious SDXL / Anima / SDXL）"

    sd_dir = _model_dir("sd")
    if sd_dir is None:
        return "错误：无法定位底模目录（请检查 sd_path / sd_model_dir 配置）"

    # 分类护栏：文件其实在 LoRA 目录 → 这不是底模，拒绝写入 base/（2026-10-23 事故）
    lora_dir = _model_dir("lora")
    if source and lora_dir is not None:
        in_lora = (lora_dir / source).is_file()
        in_sd = (sd_dir / source).is_file()
        if in_lora and not in_sd:
            return (f"错误：{source} 位于 LoRA 目录，不是底模。"
                    "请改用 save_character_lora 写入 character/ 分类（本工具只处理 Checkpoint）。")

    slug = _slugify(name)
    json_file = f"{slug}.json"

    new_name = source
    rename_note = "未重命名（底模默认保留原文件名）"
    rename_to = str(args.get("rename_to") or "").strip()
    if rename_to:
        new_name = _with_model_suffix(_slugify(rename_to), source)
        if source and new_name != source:
            src_path = (sd_dir / source).resolve()
            dst_path = (sd_dir / new_name).resolve()
            try:
                src_path.relative_to(sd_dir)
                dst_path.relative_to(sd_dir)
            except ValueError:
                return "错误：路径越界"
            if not src_path.exists():
                return f"错误：模型文件不存在 {source}（底模目录下）"
            if dst_path.exists():
                new_name = source
                rename_note = f"目标已存在，保留原文件名 {source}"
            else:
                try:
                    src_path.rename(dst_path)
                    rename_note = f"已重命名：{source} → {new_name}"
                except Exception as e:
                    return f"重命名失败：{e}（已中止，未写入任何 JSON）"

    keywords: list[str] = []
    raw_kw = args.get("match_keywords")
    if isinstance(raw_kw, list):
        keywords = [str(k).strip().lower() for k in raw_kw if str(k).strip()]
    elif isinstance(raw_kw, str) and raw_kw.strip():
        keywords = [s.strip().lower() for s in re.split(r"[,，\n]", raw_kw) if s.strip()]
    if not keywords:
        keywords = [s for s in {slug, model_type.lower(), _split_name(new_name)[0].lower()} if s]

    recommended = dict(_DEFAULT_RECOMMENDED)
    given = args.get("recommended_settings")
    if isinstance(given, dict):
        recommended.update({k: v for k, v in given.items() if v not in (None, "")})

    detail = {
        "name": name,
        "match_keywords": keywords,
        "model_type": model_type,
        "description": str(args.get("description") or "").strip(),
        "recommended_settings": recommended,
        "file": json_file,
    }
    if new_name:
        detail["filename"] = new_name

    target_dir = _json_dir_for("base")
    target_dir.mkdir(parents=True, exist_ok=True)
    detail_path = target_dir / json_file
    try:
        detail_path.write_text(
            json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        return f"写入详情 JSON 失败：{e}"

    action, where = _upsert_index_entry("base", detail, ("name", "filename"))

    return "\n".join([
        f"✓ 底模「{name}」规格化完成",
        f"  {rename_note}",
        f"  model_type : {model_type}",
        f"  关键词     : {', '.join(keywords)}",
        f"  详情       : base/{json_file}",
        f"  索引       : 已{action}到 {where}",
    ])


def tool_read_trigger(args: dict) -> str:
    """读取下载时自动提取的 Trigger Words 文件（.trigger.txt）。"""
    base = _model_dir("trigger")
    if base is None:
        return "错误：无法定位 Trigger 缓存目录"
    filename = str(args.get("filename", "") or "").strip()
    if not filename:
        return "错误：需提供 filename（.trigger.txt 文件名）"
    if ".." in filename or "/" in filename or "\\" in filename:
        return "错误：filename 仅允许文件名"
    path = (base / filename).resolve()
    try:
        path.relative_to(base)
    except ValueError:
        return "错误：路径越界"
    if not path.exists():
        return f"未找到：文件 {filename} 不存在（该模型可能无 Trigger Words）"
    try:
        return path.read_text(encoding="utf-8", errors="ignore")[:8000]
    except Exception as e:
        return f"读取失败：{e}"


TOOL_DEFS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "列出指定目录下的文件和子目录。用于查看 LoRA/底模/JSON 目录内容。",
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {"type": "string",
                              "enum": ["lora", "sd", "lora_json", "trigger"],
                              "description": "目录范围：lora=LoRA模型目录, sd=底模目录, "
                                             "lora_json=JSON描述目录, trigger=Trigger缓存"},
                    "path": {"type": "string", "description": "相对于 scope 的子路径，可选"},
                },
                "required": ["scope"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rename_file",
            "description": "重命名文件。规格化 LoRA 文件名时使用，格式 {底模类型}_{角色名}.safetensors。",
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {"type": "string", "enum": ["lora", "sd"]},
                    "old_name": {"type": "string", "description": "原文件名（相对 scope）"},
                    "new_name": {"type": "string", "description": "新文件名（相对 scope）"},
                },
                "required": ["scope", "old_name", "new_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_json",
            "description": "【低级工具】写 JSON 文件到 lora_json 的指定子目录。"
                           "仅在 save_character_lora / save_base_model 无法满足时才使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "文件名（不含路径分隔符），自动补 .json"},
                    "content": {"type": "object", "description": "JSON 对象内容"},
                    "category": {"type": "string", "enum": ["character", "base", "style"],
                                 "description": "写入子目录：character=角色LoRA, base=底模, style=风格"},
                },
                "required": ["filename", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取目录内小文件内容（JSON 描述 / Trigger 缓存）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {"type": "string", "enum": ["lora_json", "trigger"]},
                    "filename": {"type": "string", "description": "文件名（相对 scope）"},
                },
                "required": ["scope", "filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_lora_index",
            "description": "【低级工具】更新指定 category 的 index.json。"
                           "正常情况下用 save_character_lora / save_base_model。",
            "parameters": {
                "type": "object",
                "properties": {
                    "entry": {"type": "object", "description": "LoRA 条目"},
                    "category": {"type": "string", "enum": ["character", "base", "style"]},
                },
                "required": ["entry"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_character_lora",
            "description": (
                "【首选】一步完成角色 LoRA 规格化。你只需提供语义信息，工具自动完成："
                "模型文件重命名为 {base_type}_{英文名}.safetensors、生成 <lora:文件stem:1> 形式的 tag、"
                "写入 character/{base_type}_{英文名}.json 详情、并把精简条目（含中文名与 names）"
                "合并进 character/index.json。不要再用 write_json + update_lora_index 手工拼装详情和索引。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source_file": {"type": "string",
                                    "description": "LoRA 目录中当前的模型文件名（含扩展名）"},
                    "name": {"type": "string",
                             "description": "角色英文名或拼音（用于命名文件），如 Nora"},
                    "name_cn": {"type": "string",
                                "description": "角色中文名，如 诺诺。下游按中文名匹配角色，务必填写"},
                    "name_en": {"type": "string",
                                "description": "角色英文名，如 Nora（与 name 相同即可）"},
                    "origin": {"type": "string",
                               "description": "角色出处作品，如 卡拉彼丘 / 崩坏：星穹铁道"},
                    "base_type": {"type": "string",
                                  "description": "底模类型：illustrious / anima / sdxl 等，决定文件名前缀"},
                    "description": {"type": "string",
                                    "description": "中文说明，如「当用户要求生成 xxx 角色时使用此 LoRA」"},
                    "outfits": {
                        "type": "array",
                        "description": "服装列表，每项含 name（中文名）与 trigger（英文触发词）",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "description": "服装中文名"},
                                "trigger": {"type": "string", "description": "该服装对应的英文触发词"},
                            },
                            "required": ["name", "trigger"],
                        },
                    },
                    "trigger_word": {"type": "string",
                                     "description": "角色主触发词（Civitai 英文触发词），如 nora (strinova)"},
                    "clip_skip": {"type": "integer", "description": "默认 2"},
                    "strength": {"type": "number", "description": "默认 1.0"},
                    "tag": {"type": "string", "description": "可选；默认自动生成，不要手填"},
                },
                "required": ["source_file", "name", "name_cn", "base_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_base_model",
            "description": (
                "【首选】一步完成 Checkpoint / 底模规格化。你只需提供语义信息，工具自动："
                "补全 match_keywords 与 recommended_settings 默认值、"
                "写入 base/<模型名>.json 详情、并把条目合并进 base/index.json。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source_file": {"type": "string",
                                    "description": "底模目录中当前的模型文件名（含扩展名）"},
                    "name": {"type": "string",
                             "description": "模型名；不填则取 source_file 的文件名 stem"},
                    "model_type": {"type": "string",
                                   "description": '底模类型，如 "Illustrious SDXL" / "Anima" / "SDXL"'},
                    "description": {"type": "string", "description": "英文描述"},
                    "match_keywords": {
                        "type": "array", "items": {"type": "string"},
                        "description": "小写关键词数组，用于匹配；不填则由名称与 model_type 自动派生",
                    },
                    "recommended_settings": {
                        "type": "object",
                        "description": "推荐参数，未给出的字段用默认值兜底",
                        "properties": {
                            "sampler": {"type": "string"},
                            "steps": {"type": "integer"},
                            "cfg_scale": {"type": "number"},
                            "clip_skip": {"type": "integer"},
                            "schedule_type": {"type": "string"},
                        },
                    },
                    "rename_to": {"type": "string",
                                  "description": "可选；底模默认不重命名，给出才会重命名"},
                },
                "required": ["model_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_trigger",
            "description": "读取下载时自动提取的 Trigger Words 文件（.trigger.txt）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": ".trigger.txt 文件名（Trigger 缓存目录内）"},
                },
                "required": ["filename"],
            },
        },
    },
]

TOOL_EXECUTORS: dict[str, Callable[[dict], str]] = {
    "list_dir": tool_list_dir,
    "rename_file": tool_rename_file,
    "write_json": tool_write_json,
    "read_file": tool_read_file,
    "update_lora_index": tool_update_lora_index,
    "save_character_lora": tool_save_character_lora,
    "save_base_model": tool_save_base_model,
    "read_trigger": tool_read_trigger,
}


# ============ AI 设置（4 层优先级：插件配置 > 本地文件 > AutoCivitai 只读兜底） ============

PROMPT_VERSION = 3

_SETTINGS_FILENAME = "ai_metadata_settings.json"

_AUTOCIVITAI_DIR_CANDIDATES = [
    os.environ.get("AUTOCIVITAI_DIR", ""),
    str(Path.home() / "AutoCivitai"),
]

DEFAULT_AI_SETTINGS: dict = {
    "provider": "openai",
    "base_url": "",
    "api_key": "",
    "model": "",
    "max_tokens": 8192,
    "prompt_version": PROMPT_VERSION,
    "system_prompt": (
        "你是 Civitai 模型规格化助手，负责处理下载完成的 LoRA 和 Checkpoint/底模模型。\n"
        "每个会话的 user 提示词开头会标注任务类型（【LoRA 规格化任务】或【底模规格化任务】），"
        "请按对应任务执行。\n\n"
        "核心原则：你只负责「理解这个模型是什么」，文件名、tag、JSON 结构一律交给工具生成。\n\n"
        "【角色 LoRA】对每个模型调用一次 save_character_lora，需要你判断并填写的只有：\n"
        "- source_file：任务里给出的当前文件名\n"
        "- name / name_en：角色英文名或拼音，用于命名文件，如 Nora\n"
        "- name_cn：角色中文名，如 诺诺。下游按中文名匹配角色，必须填对\n"
        "- origin：角色出处作品，如 卡拉彼丘 / 崩坏：星穹铁道\n"
        "- base_type：底模类型 illustrious / anima / sdxl\n"
        "- description：中文说明，如「当用户要求生成 xxx 角色时使用此 LoRA」\n"
        "- outfits：服装列表，每项含 name（中文名）与 trigger（英文触发词）\n"
        "- clip_skip / strength：可选（触发串全部写进 outfits，不要再单独传 trigger_word）\n"
        "工具会自动完成：重命名为 {base_type}_{英文名}.safetensors、生成 <lora:stem:1> 形式的 tag、"
        "写 character/{base_type}_{英文名}.json、更新 character/index.json（含中文名与 names）。\n"
        "不要自己拼 tag，不要自己想 JSON 文件名，不要写两份 JSON。\n\n"
        "【底模】对每个模型调用一次 save_base_model，需要你判断并填写的只有：\n"
        "- source_file：任务里给出的当前文件名\n"
        "- model_type：如 Illustrious SDXL / Anima / SDXL\n"
        "- description：英文描述\n"
        "- match_keywords / recommended_settings：可选，不填工具会用默认值兜底\n"
        "工具会自动写 base/<模型名>.json 并更新 base/index.json。\n\n"
        "Trigger Words：先用 read_trigger 读取下载时提取的 .trigger.txt；"
        "若返回「未找到」或内容不完整，请基于你自身的知识填写常见触发词。\n\n"
        "重要规则：\n"
        "- 优先使用 save_character_lora / save_base_model；write_json 与 update_lora_index 是低级工具，"
        "只有高层工具确实无法满足时才用。\n"
        "- 文件操作仅在指定 scope 内，禁止访问其他路径。\n"
        "- 每个模型判断完就立即调用工具，不要攒到最后；全部完成后输出简短总结。"
    ),
}

_OVERRIDE_KEYS = (
    "base_url",
    "api_key",
    "model",
    "max_tokens",
    "system_prompt",
)


def _settings_path() -> Path:
    return (Path(_Ctx.lora_json_dir or ".").parent / _SETTINGS_FILENAME).resolve()


def _autocivitai_settings() -> dict:
    """只读兜底：从 AutoCivitai 目录读取 ai_settings.json。"""
    for cand in _AUTOCIVITAI_DIR_CANDIDATES:
        if not cand:
            continue
        p = Path(cand) / "ai_settings.json"
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
    return {}


def _plugin_config_overrides() -> dict:
    p = _Ctx.plugin
    cfg = getattr(p, "config", None) or {}
    overrides = {}
    for key in _OVERRIDE_KEYS:
        ck = f"ai_meta_{key}"
        if ck in cfg and cfg[ck] not in (None, ""):
            overrides[key] = cfg[ck]
    return overrides


def _provider_overrides() -> dict:
    """从 AstrBot Provider 解析 OpenAI 兼容的连接信息（base_url / api_key / model）。

    插件配置里 AI 模型改成了 `select_provider` 下拉（ai_meta_provider_id），不再手填
    url/key/model：这里按 Provider 的 provider_config 取出实际端点与模型，喂给原有的
    OpenAI 兼容循环（该循环依赖 requests + /chat/completions，因此仅支持
    `openai_chat_completion` 类型的 Provider）。

    Returns:
        {"base_url", "api_key", "model"} 或空 dict（取不到时）。
    """
    p = _Ctx.plugin
    ctx = getattr(p, "context", None)
    if ctx is None:
        return {}
    pid = ""
    try:
        pid = str((getattr(p, "config", None) or {}).get("ai_meta_provider_id") or "").strip()
    except Exception:
        pid = ""
    prov = None
    try:
        prov = ctx.get_provider_by_id(pid) if pid else None
        if prov is None:
            prov = ctx.get_using_provider()
    except Exception as e:
        logger.warning(f"[ai_metadata] 取 Provider 失败：{e}")
        return {}
    if prov is None:
        logger.warning("[ai_metadata] 没有可用的 Provider，请在插件配置里选「AI 元信息模型」")
        return {}
    pc = dict(getattr(prov, "provider_config", None) or {})
    ptype = str(pc.get("type") or "")
    base = str(pc.get("api_base") or "").rstrip("/")
    key = (pc.get("key") or [""])
    if isinstance(key, list):
        key = key[0] if key else ""
    key = str(key or "")
    try:
        model = str(prov.get_model() or "")
    except Exception:
        model = str(pc.get("model") or "")
    if ptype not in ("openai_chat_completion",):
        logger.warning(f"[ai_metadata] Provider 类型 {ptype or '?'} 不是 OpenAI 兼容，AI 元信息暂不支持"
                       "（请选一个 OpenAI 兼容的提供商）")
        return {}
    if not (base and key and model):
        logger.warning(f"[ai_metadata] Provider {pid or '(默认)'} 缺少 api_base / key / model")
        return {}
    return {"base_url": base, "api_key": key, "model": model}


def load_ai_settings() -> dict:
    """优先级：插件配置 > ai_metadata_settings.json > AutoCivitai 只读兜底 > 内置默认。

    prompt_version 只写 ai_metadata_settings.json；若版本落后则回退默认 system_prompt。
    """
    cfg = dict(DEFAULT_AI_SETTINGS)
    sp = _settings_path()
    stored_version = None
    if sp.is_file():
        try:
            raw = json.loads(sp.read_text(encoding="utf-8"))
            stored_version = raw.get("prompt_version")
            cfg.update(raw)
        except Exception:
            logger.warning("[ai_metadata] ai_metadata_settings.json 解析失败，使用默认值")
    else:
        ac = _autocivitai_settings()
        if ac:
            cfg.update({k: v for k, v in ac.items() if v not in (None, "")})
            stored_version = ac.get("prompt_version")

    cfg.update(_plugin_config_overrides())
    # Provider 优先：AI 模型的连接信息由 AstrBot 的 Provider 下拉决定
    cfg.update(_provider_overrides())

    try:
        sv = int(stored_version)
    except (TypeError, ValueError):
        sv = 0
    if sv < PROMPT_VERSION:
        cfg["system_prompt"] = DEFAULT_AI_SETTINGS["system_prompt"]
        cfg["prompt_version"] = PROMPT_VERSION
        try:
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(
                json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            logger.warning(f"[ai_metadata] 写回 settings 失败：{e}")
    return cfg


def save_ai_settings(cfg: dict) -> dict:
    sp = _settings_path()
    sp.parent.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in cfg.items() if k != "api_key"}
    sp.write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return cfg


# ============ 任务运行（同步循环 → to_thread → 异步门面） ============

_RUN_STATE = {
    "running": False,
    "started_at": 0.0,
    "label": "",
    "log": [],
}
_RUN_LOCK = threading.Lock()
_STOP_EVENT = threading.Event()

_JOB_LOG_MAX = 500


def _log_append(text: str) -> None:
    with _RUN_LOCK:
        _RUN_STATE["log"].append(text)
        if len(_RUN_STATE["log"]) > _JOB_LOG_MAX:
            _RUN_STATE["log"] = _RUN_STATE["log"][-_JOB_LOG_MAX:]


def _run_stop_check() -> bool:
    return _STOP_EVENT.is_set()


def run_ai_task_sync(
    prompt: str,
    label: str = "AI 元信息任务",
    on_event: Callable[[str, dict], None] | None = None,
) -> dict:
    """同步执行 AI 循环。与原实现等价的 max_rounds=200 循环。"""
    def emit(kind: str, data: dict) -> None:
        line = data.get("message") or data.get("content") or ""
        if kind == "tool_call":
            line = f"→ 调用工具 {data.get('name')}: {json.dumps(data.get('args', {}), ensure_ascii=False)[:200]}"
        elif kind == "tool_result":
            line = f"← {data.get('name')}: {str(data.get('result', ''))[:200]}"
        elif kind == "error":
            line = f"✗ {data.get('message', '')}"
        if line:
            _log_append(line)
        if on_event:
            try:
                on_event(kind, data)
            except Exception:
                pass

    with _RUN_LOCK:
        if _RUN_STATE["running"]:
            return {"ok": False, "error": "已有任务在执行中"}
        _RUN_STATE["running"] = True
        _RUN_STATE["started_at"] = time.time()
        _RUN_STATE["label"] = label
        _RUN_STATE["log"] = []
    _STOP_EVENT.clear()

    try:
        cfg = load_ai_settings()
        if not cfg.get("api_key") or not cfg.get("base_url") or not cfg.get("model"):
            emit("error", {"message": "AI 未配置完整（api_key / base_url / model）"})
            return {"ok": False, "error": "AI 配置不完整"}

        emit("text", {"content": f"开始：{label}（模型 {cfg['model']}）"})

        messages = [
            {"role": "system", "content": cfg.get("system_prompt", "")},
            {"role": "user", "content": prompt},
        ]
        url = f"{cfg['base_url'].rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg['api_key']}",
        }
        max_rounds = 200

        for _ in range(max_rounds):
            if _run_stop_check():
                emit("error", {"message": "任务已停止"})
                return {"ok": False, "stopped": True}
            payload = {
                "model": cfg["model"],
                "messages": messages,
                "max_tokens": int(cfg.get("max_tokens") or 8192),
                "tools": TOOL_DEFS,
                "tool_choice": "auto",
            }
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=300.0)
                if resp.status_code >= 400:
                    emit("error", {"message": f"API 错误 {resp.status_code}: {resp.text[:500]}"})
                    return {"ok": False, "error": f"API {resp.status_code}"}
                data = resp.json()
            except Exception as e:
                emit("error", {"message": f"请求失败：{e}"})
                return {"ok": False, "error": f"请求失败：{e}"}

            choice = data.get("choices", [{}])[0]
            msg = choice.get("message", {})
            content = msg.get("content") or ""
            if content:
                emit("text", {"content": content})

            tool_calls = msg.get("tool_calls")
            if not tool_calls:
                emit("done", {"message": "任务完成"})
                return {"ok": True}

            messages.append(msg)
            for tc in tool_calls:
                if _run_stop_check():
                    emit("error", {"message": "任务已停止"})
                    return {"ok": False, "stopped": True}
                fn = tc.get("function", {})
                name = fn.get("name", "")
                raw_args = fn.get("arguments", "{}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    args = {}
                emit("tool_call", {"name": name, "args": args})
                executor = TOOL_EXECUTORS.get(name)
                if executor is None:
                    result = f"未知工具：{name}"
                else:
                    try:
                        result = executor(args)
                    except Exception as e:
                        result = f"工具执行出错：{e}"
                emit("tool_result", {"name": name, "result": result[:2000]})
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", ""),
                    "content": result,
                })
        emit("error", {"message": "超过最大轮次 200"})
        return {"ok": False, "error": "超过最大轮次"}
    finally:
        with _RUN_LOCK:
            _RUN_STATE["running"] = False


async def run_ai_task_async(
    prompt: str, label: str = "AI 元信息任务"
) -> dict:
    """异步门面：把同步循环丢线程，不阻塞事件循环。"""
    q: "queue.Queue[tuple[str, dict]]" = queue.Queue()
    loop = asyncio.get_running_loop()

    def on_event(kind: str, data: dict) -> None:
        try:
            loop.call_soon_threadsafe(q.put_nowait, (kind, data))
        except Exception:
            pass

    def worker() -> None:
        try:
            run_ai_task_sync(prompt, label, on_event=on_event)
        finally:
            try:
                loop.call_soon_threadsafe(q.put_nowait, ("__done__", {}))
            except Exception:
                pass

    t = threading.Thread(target=worker, daemon=True, name="ai_meta_task")
    t.start()

    while True:
        try:
            kind, data = await asyncio.wait_for(loop.run_in_executor(None, q.get), 0.5)
        except asyncio.TimeoutError:
            continue
        if kind == "__done__":
            break
        yield kind, data


def job_status() -> dict:
    with _RUN_LOCK:
        running = _RUN_STATE["running"]
        return {
            "running": running,
            "label": _RUN_STATE["label"],
            "started_at": _RUN_STATE["started_at"],
            "elapsed": round(time.time() - _RUN_STATE["started_at"], 1) if running else 0.0,
            "log": list(_RUN_STATE["log"][-80:]),
        }


def request_stop() -> None:
    _STOP_EVENT.set()


async def shutdown() -> None:
    request_stop()


def build_prompt_base_models(filenames: list[str]) -> str:
    """构造底模规格化任务的用户提示词。"""
    return (
        "【底模规格化任务】\n"
        "请对以下本地底模文件逐一调用 save_base_model：\n"
        + "\n".join(f"- {f}" for f in filenames)
        + "\n\n模型目录 scope=sd。完成后输出简短总结。"
    )


def build_prompt_character_loras(filenames: list[str]) -> str:
    return (
        "【LoRA 规格化任务】\n"
        "请对以下本地 LoRA 文件逐一调用 save_character_lora：\n"
        + "\n".join(f"- {f}" for f in filenames)
        + "\n\n模型目录 scope=lora。完成后输出简短总结。"
    )


def build_prompt_model_update(model_name: str, info: dict,
                             local_file: str = "") -> str:
    """基于 Civitai 版本更新信息让 AI 重写**底模**元信息。

    仅用于 Checkpoint；LoRA 请用 build_prompt_lora_update（2026-10-23 事故：
    LoRA 走了这条提示词，被写成 base/xxx.json 的「底模」条目）。

    local_file：本次要写元数据的那一个本地底模文件名。同系列常并存多个版本
    （如 animaLH3D10 / 11 / 12），必须指名，否则 AI 会挑错文件去写。
    """
    target = ""
    if local_file:
        target = (f"\n本次目标文件（调用 save_base_model 时 source_file 原样用这个）："
                  f"{local_file}\n同系列其它版本的文件不要动、不要改名、不要写新 JSON。\n")
    return (
        "【底模更新重写任务】\n"
        f"模型：{model_name}\n"
        "新版本信息如下，请据此更新本地 JSON 元信息（调用 save_base_model）：\n"
        f"{json.dumps(info, ensure_ascii=False, indent=2)}\n"
        + target
        + "注意：若 list_dir(scope=sd) 里找不到这个文件，说明它其实是 LoRA，"
        "此时应改用 save_character_lora 并写 character/ 分类。\n"
        "只更新元信息，不要重命名模型文件。完成后输出简短总结。"
    )


def build_prompt_lora_update(model_name: str, info: dict, local_file: str = "",
                            existing: dict | None = None) -> str:
    """基于 Civitai 版本信息让 AI 重写**角色 LoRA** 的元信息。

    LoRA 与底模的产物完全不同（character/*.json + character/index.json），
    所以必须单独一条提示词，并明确禁止 save_base_model。

    existing：本地原有元数据。给了就要求「保留已有服装条目、只做补充/修正」，
    否则 AI 会从零重写（2026-10-24 实测：原有 11 套服装被写成 5 套，信息丢失）。
    """
    file_hint = (f"\n本地模型文件名（调用工具时 source_file 原样用这个）：{local_file}"
                 if local_file else
                 "\n本地模型文件名未提供，请先 list_dir(scope=lora) 找到对应的 LoRA 文件。")

    keep_block = ""
    if isinstance(existing, dict) and existing:
        slim = []
        for c in (existing.get("characters") or []):
            if not isinstance(c, dict):
                continue
            slim.append({
                "name": c.get("name"),
                "base_trigger": (str((c.get("outfits") or [{}])[0].get("trigger") or "").split(",")[0].strip()
                                            if (c.get("outfits") or []) else ""),
                "outfits": [
                    {"name": o.get("name"), "trigger": str(o.get("trigger") or "")[:400]}
                    for o in (c.get("outfits") or []) if isinstance(o, dict)
                ],
            })
        keep_block = (
            "\n【本地已有元数据（务必保留，不要删减）】\n"
            + json.dumps({
                "name": existing.get("name"),
                "names": existing.get("names"),
                "origin": existing.get("origin"),
                "description": existing.get("description"),
                "characters": slim,
            }, ensure_ascii=False, indent=2)[:6000]
            + "\n处理要求：以上已有服装条目必须全部保留（名称与触发词原样带上），"
              "只允许在其上「补充新版新增的服装」或「修正明显错误」，条数不得少于原有条数。\n"
        )

    return (
        "【LoRA 元信息重写任务】（这是 LoRA，不是底模，不要动底模分类）\n"
        f"模型：{model_name}{file_hint}\n"
        "Civitai 新版本信息如下：\n"
        f"{json.dumps(info, ensure_ascii=False, indent=2)}\n"
        f"{keep_block}\n"
        "请调用 save_character_lora，写入 character/ 分类下的角色元数据：\n"
        "- source_file：上面给出的本地 LoRA 文件名（含扩展名）\n"
        "- name / name_en：角色英文名（用于命名文件，如 Si；必须与已有文件名风格一致）\n"
        "- name_cn：角色中文名（下游按中文名匹配角色，务必写官方译名，不要音译）\n"
        "- origin：角色出处作品（如 明日方舟：终末地）\n"
        "- base_type：依据 base_model 判断 illustrious / anima / sdxl\n"
        "- description：一句中文说明（如「《明日方舟：终末地》角色祀（Si）的角色 LoRA」）\n"
        "- outfits：服装列表，每项 {name: 中文名, trigger: 英文触发词}；"
        "触发词取自上面的 trained_words 与已有条目，尽量写完整、不要截断\n"
        "- **若上面 Civitai 描述里已列出「服装名 + 一长串触发词」清单（合集型 LoRA 常见），"
        "请逐条整理进 outfits：一套服装一个对象，name 用清单里的名字，"
        "trigger 原样保留该条完整触发词串；不要只挑前几条、不要截断、不要合并多条**\n"
        "- clip_skip / strength：可选（strength 建议 1.0）；触发串一律写进 outfits 的 trigger 里\n\n"
        "禁止调用 save_base_model —— 那会把 LoRA 误写成「底模」条目。"
        "完成后输出简短总结。"
    )
