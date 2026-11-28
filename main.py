"""
SD WebUI 生图插件
功能：调用本地 Stable Diffusion WebUI API 生成图片，提供指令工具和 LLM 工具。
"""

import asyncio
import base64
import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

import aiohttp
from astrbot.api import logger
from astrbot.api.event import filter, AstrMessageEvent, MessageEventResult
from astrbot.api.message_components import Node, Plain
from astrbot.api.star import Context, Star, StarTools, register

from . import visual_tone
from . import ai_metadata
from . import civitai as civ
from .civitai_shared import (
    compute_sha256,
    compute_sha256_async,
    normalize_base_family,
    normalize_ecosystem,
    normalize_model_type,
    pool_run,
)
from .local_models import (
    LocalStore,
    mark_missing,
    seed_into_store,
    upsert_from_scan,
)
from .path_safety import safe_join

# 收藏夹 / 版本检查用到的常量
_MODEL_SUFFIXES = (".safetensors", ".ckpt", ".pt", ".pth", ".bin")
_base_family = normalize_base_family


# ============ 生图默认值（不再走插件配置，跟随当前底模的推荐参数）============
# 2026-10-24：default_steps / default_width / default_height / default_sampler / cfg_scale
# 已从 _conf_schema.json 删除 —— 每个底模的 base/*.json 里有 recommended_settings，
# 用那套才是对的；这里只留“完全没有元数据时”的兜底。
_GEN_FALLBACK = {
    "steps": 30,
    "sampler": "DPM++ 2M SDE Karras",
    "cfg_scale": 4.0,
    "width": 1024,
    "height": 1024,
    "clip_skip": 2,
}
# 底模家族 → 原生出图尺寸（元数据里没写 width/height 时按这个走）
_SIZE_BY_FAMILY = {
    "sd1": (512, 512),
    "sd15": (512, 512),
    "sdxl": (1024, 1024),
    "illustrious": (1024, 1024),
    "noobai": (1024, 1024),
    "pony": (1024, 1024),
    "anima": (1024, 1024),
    "flux": (1024, 1024),
    "qwen": (1328, 1328),
}


def _eco_from_type(model_type: str | None, base_model: str | None) -> str:
    """由 Civitai 的 modelType / baseModel 推断 ecosystem（统一走 normalize_ecosystem）。"""
    return normalize_ecosystem(base_model, default="sdxl" if normalize_model_type(model_type) != "other" else "other")


_sha256_of = compute_sha256


async def _by_hash_remote_async(sha256_hex: str) -> dict | None:
    return await civ.fetch_version_by_hash(sha256_hex)

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    logger.warning("[SDWebUI] PIL 不可用，图生图时将使用配置默认尺寸")


# ============ 版本“同内容”判定辅助（收藏夹版本检查/下载共用）============

_VER_TAIL_RE = re.compile(
    r"(?:[_\-\s.]*(?:v|ver|version)?[_\-\s]*\d+(?:[._]\d+)*)$", re.I)


def _norm_stem(name: str) -> str:
    """把文件名/版本名归一化成内容 stem：去扩展名、去尾部版本号、只留字母数字。"""
    s = (name or "").lower()
    s = re.sub(r"\.(safetensors|ckpt|sft|pt|pth|bin|onnx)$", "", s)
    for _ in range(4):
        s2 = _VER_TAIL_RE.sub("", s)
        if s2 == s:
            break
        s = s2
    return re.sub(r"[^a-z0-9]+", "", s)


def _plain_name(name: str) -> str:
    """去掉扩展名、保留原始形态的小写文件名（用于“同一文件”精确比对）。"""
    return re.sub(r"\.(safetensors|ckpt|sft|pt|pth|bin|onnx)$", "",
                  (name or "").lower().strip())


def _norm_base(bm: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (bm or "").lower())


def _primary_file_name(v: dict) -> str:
    for f in (v.get("files") or []):
        if f.get("primary") or f.get("type") == "Model":
            return f.get("name") or ""
    return ""


def _tw_tokens(tw) -> set:
    """触发词（trainedWords）拆成小写短语集合。"""
    out = set()
    for t in (tw or []):
        for part in str(t).split(","):
            p = part.strip().lower()
            if p:
                out.add(p)
    return out


def _norm_stem_loose(name: str) -> str:
    """更宽松的 stem：在 _norm_stem 基础上再删掉所有数字。

    版本升级常只改文件名里的数字（`..._11_Outfits_...` → `..._13_Outfits_...`），
    严格比较会误判成“不同内容”，导致旧版本文件不被替换。
    """
    return re.sub(r"\d+", "", _norm_stem(name))


def _name_family_match(a: str, b: str) -> bool:
    """归一化 stem 的“同族”判定：公共前缀足够长即认为同一份内容。"""
    if not a or not b:
        return False
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n >= 6 and n / min(len(a), len(b)) >= 0.6


def _same_content(cur: dict, cand: dict) -> bool:
    """判断两个 modelVersion 是否“同一份内容”。

    不是同一个 model 下的所有版本都互为迭代：
      - 多角色合集：每个版本是不同角色 → 触发词不同；
      - 多底模适配：同一角色对 Krea2 / Illustrious / Anima 各出一版 → 底模不同。
    这里先看触发词（有则按重叠度），没有触发词的底模用文件名同族判定。
    """
    ctw, vtw = _tw_tokens(cur.get("trainedWords")), _tw_tokens(cand.get("trainedWords"))
    if ctw and vtw:
        return len(ctw & vtw) / min(len(ctw), len(vtw)) >= 0.6
    return _name_family_match(
        _norm_stem(_primary_file_name(cur) or cur.get("name") or ""),
        _norm_stem(_primary_file_name(cand) or cand.get("name") or ""),
    )


def _content_key(v: dict):
    """内容分组键：有触发词用触发词集合，否则用文件名 stem。"""
    tw = _tw_tokens(v.get("trainedWords"))
    if tw:
        return tuple(sorted(tw))
    return ("__stem__", _norm_stem(_primary_file_name(v) or v.get("name") or ""))


def _resolve_current_version(versions: list, entry: dict) -> dict | None:
    """定位“本地文件”对应的版本。

    收藏条目里的 version_id 可能过时或错位（例如本地还是 v5.0，条目却记着 v6.0），
    所以优先按本地文件名精确比对各版本的文件名，再回退到 version_id。
    """
    local_full = _plain_name(Path(str(entry.get("local_name") or "")).name)
    local_stem = _norm_stem(Path(str(entry.get("local_name") or "")).name)
    vid = str(entry.get("version_id") or "")
    by_id = next((v for v in versions if str(v.get("id")) == vid), None)

    if local_full:
        # ① 精确文件名（忽略扩展名/大小写）
        hit = next((v for v in versions
                    if any(_plain_name(f.get("name") or "") == local_full
                           for f in (v.get("files") or []) if f.get("name"))), None)
        if hit is not None:
            return hit
    if by_id is not None:
        return by_id
    if local_stem:
        # ② 文件被改名过 → 用 stem 兜底
        hit = next((v for v in versions
                    if any(_norm_stem(f.get("name") or "") == local_stem
                           for f in (v.get("files") or []) if f.get("name"))), None)
        if hit is not None:
            return hit
    return None


def _retire_file(p: Path, keep_backup: bool) -> str:
    """退役旧模型文件：默认删除，keep_backup 时改名备份。返回处理方式描述。"""
    if not p.exists():
        return "missing"
    if keep_backup:
        stamp = time.strftime("%Y%m%d%H%M%S")
        dst = p.with_name(f"{p.name}.bak_{stamp}")
        p.rename(dst)
        return f"backup:{dst.name}"
    p.unlink()
    return "removed"


@register("astrbot_plugin_sd_webui", "AstrBot User", "调用本地 SD WebUI Forge-Neo 生成图片", "2.0.0")
class SdWebuiPlugin(Star):
    #: 首启种子只做一次（避免每次取 store 都尝试读 CM）
    _local_store_seeded = False

    def __init__(self, context: Context, config: dict = None):
        super().__init__(context)
        self.config = config or {}
        self.session: aiohttp.ClientSession | None = None
        self._sd_process: asyncio.subprocess.Process | None = None
        # 并发控制锁，防止多个生图请求同时发送到 SD API（P5）
        self._generate_lock = asyncio.Lock()
        # 下载任务（后台执行 + 进度轮询，2026-10-17 用户需求）
        self._dl_job: dict | None = None
        self._dl_jobs: list[dict] = []
        self._dl_cancel = False

        # 插件数据目录下的 temp（data/plugin_data/astrbot_plugin_sd_webui/temp）
        self.temp_dir: Path = StarTools.get_data_dir("astrbot_plugin_sd_webui") / "temp"
        self.temp_dir.mkdir(parents=True, exist_ok=True)

        # LoRA 配置目录（插件目录下的 lora/）
        self.lora_dir: Path = Path(__file__).parent / "lora"

        # 运行时操作日志环形缓冲（WebUI 日志窗口读取）
        self._op_log: list[dict] = []
        self._op_log_max = 500

        # AI 元信息模块绑定（目录常量由插件注入）
        try:
            ai_metadata.bind(self)
        except Exception as e:
            logger.error(f"[SDWebUI] ai_metadata 绑定失败: {e}")

        # 注册 LLM function calling 工具
        try:
            from .llm_tools import register_llm_tools
            register_llm_tools(self)
        except Exception as e:
            logger.error(f"[SDWebUI] LLM 工具注册失败: {e}")

        # 清理已废弃的生成默认值配置键（生图默认值改为跟随底模推荐参数）
        try:
            self._drop_obsolete_config_keys()
        except Exception as e:
            logger.debug(f"[SDWebUI] 清理废弃配置项失败: {e}")

    def _persist_config(self) -> bool:
        """把内存中的插件配置写回 astrbot 配置文件。

        self.config 是 AstrBotConfig；直接改键值只动内存，不会落盘，
        所以面板/命令里改过的值重启后会全部回滚。所有写入点改完都要调这里。
        """
        saver = getattr(self.config, "save_config", None)
        if saver is None:
            return False
        try:
            saver()
            return True
        except Exception as e:
            logger.warning(f"[SDWebUI] 配置保存失败: {e}")
            return False

    async def initialize(self):
        """插件激活时注册 Web API。"""
        try:
            self._register_web_api()
            _sd_routes = [
                r[0] for r in self.context.registered_web_apis
                if r[0].startswith("/astrbot_plugin_sd_webui")
            ]
            logger.info(
                "[SDWebUI] Web API 注册完成: 全局 %d 个路由, 本插件 %d 条",
                len(self.context.registered_web_apis),
                len(_sd_routes),
            )
        except Exception:
            logger.error("[SDWebUI] _register_web_api 异常:\n%s", traceback.format_exc())
            raise

    def _register_web_api(self):
        """注册 WebUI 管理 API。"""
        from astrbot.api.web import request, json_response, error_response
        try:
            from astrbot.api.web import html_response
        except ImportError:
            from fastapi.responses import HTMLResponse as _HTMLResponse

            def html_response(content, content_type="text/html"):
                return _HTMLResponse(content=content, media_type=content_type)

        async def api_lora_list():
            """获取所有 LoRA 配置列表。"""
            try:
                data = self._build_lora_overview()
                return json_response(data)
            except Exception as e:
                return error_response(str(e))

        async def api_lora_detail(category: str, filename: str):
            """获取单个 LoRA 配置详情。"""
            try:
                file_path = safe_join(self.lora_dir, category, filename)
                if file_path is None:
                    return error_response("非法的 category / filename", status_code=400)
                if not file_path.exists():
                    return error_response(f"文件不存在: {filename}", status_code=404)
                data = json.loads(file_path.read_text(encoding="utf-8"))
                return json_response(data)
            except Exception as e:
                return error_response(str(e))

        async def api_lora_save():
            """保存 LoRA 配置。"""
            try:
                body = await request.json()
                category = body.get("category", "style")
                filename = body.get("filename", "")
                content = body.get("content", {})

                if not filename:
                    return error_response("缺少 filename")

                file_path = safe_join(self.lora_dir, category, filename)
                if file_path is None:
                    return error_response("非法的 category / filename", status_code=400)
                save_dir = file_path.parent
                save_dir.mkdir(parents=True, exist_ok=True)

                file_path.write_text(
                    json.dumps(content, ensure_ascii=False, indent=2),
                    encoding="utf-8"
                )

                # 更新索引
                self._update_lora_index(category, filename, content)

                return json_response({"ok": True, "path": str(file_path)})
            except Exception as e:
                return error_response(str(e))

        async def api_lora_delete():
            """删除 LoRA 配置。

            body:
              category / filename：必填，定位 lora/<category>/<filename>.json
              delete_model：是否连磁盘上的模型文件一起删（默认 False，只删配置）
            """
            try:
                body = await request.json()
                category = body.get("category", "style")
                filename = body.get("filename", "")
                delete_model = bool(body.get("delete_model"))

                if not filename:
                    return error_response("缺少 filename")

                # 读取配置 JSON 获取对应的模型文件名（如 xxx.safetensors）
                model_name = None
                file_path = safe_join(self.lora_dir, category, filename)
                if file_path is None:
                    return error_response("非法的 category / filename", status_code=400)
                if file_path.exists():
                    try:
                        cfg = json.loads(file_path.read_text(encoding="utf-8"))
                        model_name = cfg.get("file") or cfg.get("filename")
                    except Exception:
                        model_name = None
                    file_path.unlink()

                # 从索引中移除
                self._remove_from_lora_index(category, filename)

                # 按需删除对应的模型文件（默认保留，避免误删几十 GB 模型）
                deleted_models = []
                if delete_model:
                    deleted_models = self._delete_model_file(category, filename, model_name)

                return json_response({
                    "ok": True,
                    "deleted_models": deleted_models,
                    "model_name": model_name or "",
                    "model_kept": not delete_model,
                })
            except Exception as e:
                return error_response(str(e))

        async def api_lora_create():
            """新建 LoRA 配置。"""
            try:
                body = await request.json()
                category = body.get("category", "style")
                content = body.get("content", {})
                filename = body.get("filename", "")

                if not filename:
                    return error_response("缺少 filename")

                file_path = safe_join(self.lora_dir, category, filename)
                if file_path is None:
                    return error_response("非法的 category / filename", status_code=400)
                save_dir = file_path.parent
                save_dir.mkdir(parents=True, exist_ok=True)

                if file_path.exists():
                    return error_response(f"文件已存在: {filename}")

                file_path.write_text(
                    json.dumps(content, ensure_ascii=False, indent=2),
                    encoding="utf-8"
                )

                # 更新索引
                self._update_lora_index(category, filename, content)

                return json_response({"ok": True, "path": str(file_path)})
            except Exception as e:
                return error_response(str(e))

        async def api_lora_config():
            """获取 lora_config.json 全局配置。"""
            config_path = Path(__file__).parent / "lora_config.json"
            if config_path.exists():
                data = json.loads(config_path.read_text(encoding="utf-8"))
                return json_response(data)
            return json_response({})

        async def api_lora_config_save():
            """保存 lora_config.json 全局配置。"""
            try:
                body = await request.json()
                config_path = Path(__file__).parent / "lora_config.json"
                config_path.write_text(
                    json.dumps(body, ensure_ascii=False, indent=2),
                    encoding="utf-8"
                )
                return json_response({"ok": True})
            except Exception as e:
                return error_response(str(e))

        async def api_lora_style_meta():
            """画风配方编辑参考：底模 / 画风 LoRA / 角色 LoRA 的完整元数据。

            /lora/list 里画风条目只有 name/tag/description，缺 trigger_word、
            strength、clip_skip —— 而那几项正是编辑配方时要抄的东西，所以单开一条。
            """
            try:
                def _read_json(p):
                    try:
                        return json.loads(p.read_text(encoding="utf-8"))
                    except Exception:
                        return None

                base_models, style_loras, character_loras = [], [], []
                cfg_path = Path(__file__).parent / "lora_config.json"
                cfg = _read_json(cfg_path) if cfg_path.exists() else {}
                cfg = cfg if isinstance(cfg, dict) else {}

                base_dir = self.lora_dir / "base"
                base_idx = _read_json(base_dir / "index.json")
                if isinstance(base_idx, list):
                    for e in base_idx:
                        if not isinstance(e, dict):
                            continue
                        rel = e.get("file") or e.get("filename") or ""
                        detail = _read_json(base_dir / Path(str(rel)).name) if rel else None
                        detail = detail if isinstance(detail, dict) else {}
                        base_models.append({
                            "name": detail.get("name") or e.get("name", ""),
                            "filename": detail.get("filename") or e.get("filename", ""),
                            "base_type": detail.get("base_type") or e.get("base_type", ""),
                            "description": detail.get("description") or e.get("description", ""),
                            "recommended": detail.get("recommended") or detail.get("params") or {},
                        })

                style_dir = self.lora_dir / "style"
                if style_dir.exists():
                    for f in sorted(style_dir.glob("*.json")):
                        if f.name == "index.json":
                            continue
                        d = _read_json(f)
                        if not isinstance(d, dict):
                            continue
                        style_loras.append({
                            "name": d.get("name", ""),
                            "file": f.name,
                            "filename": d.get("filename", "") or f.stem,
                            "tag": d.get("tag", ""),
                            "trigger_word": d.get("trigger_word", ""),
                            "strength": d.get("strength", None),
                            "clip_skip": d.get("clip_skip", None),
                            "base_type": d.get("base_type", ""),
                            "description": d.get("description", ""),
                        })

                char_dir = self.lora_dir / "character"
                char_idx = _read_json(char_dir / "index.json")
                if isinstance(char_idx, list):
                    for e in char_idx:
                        if not isinstance(e, dict):
                            continue
                        character_loras.append({
                            "name": e.get("name", ""),
                            "file": e.get("file", ""),
                            "base_type": e.get("base_type", ""),
                            "tag": e.get("tag", ""),
                        })

                return json_response({
                    "base_models": base_models,
                    "style_loras": style_loras,
                    "character_loras": character_loras,
                    "config": {
                        "description": cfg.get("description", ""),
                        "base_model": cfg.get("base_model", ""),
                        "negative_prompt_reference": cfg.get("negative_prompt_reference", ""),
                        "rules": cfg.get("rules", {}),
                    },
                })
            except Exception as e:
                return error_response(str(e))

        async def api_style_prompts_save():
            """只替换 lora_config.json 的 style_prompts。

            顶层另有 description / rules / negative_prompt_reference / base_model，
            整体覆盖会丢权重，所以这里读旧文件、只换一个键、先备份再原子写。
            """
            try:
                body = await request.json()
                items = None
                if isinstance(body, list):
                    items = body
                elif isinstance(body, dict):
                    for k in ("items", "style_prompts", "content"):
                        if isinstance(body.get(k), list):
                            items = body.get(k)
                            break
                if not isinstance(items, list):
                    return error_response("缺少 style_prompts 数组", status_code=400)

                clean, seen = [], set()
                for i, it in enumerate(items):
                    if not isinstance(it, dict):
                        return error_response(f"第 {i + 1} 条不是对象", status_code=400)
                    sid = str(it.get("id") or "").strip()
                    if not sid:
                        return error_response(f"第 {i + 1} 条缺少 id", status_code=400)
                    if sid in seen:
                        return error_response(f"id 重复: {sid}", status_code=400)
                    seen.add(sid)
                    clean.append({
                        "id": sid,
                        "name": str(it.get("name") or "").strip(),
                        "description": str(it.get("description") or ""),
                        "prompt_hint": str(it.get("prompt_hint") or ""),
                        "usage": str(it.get("usage") or ""),
                    })

                cfg_path = Path(__file__).parent / "lora_config.json"
                cfg = {}
                if cfg_path.exists():
                    try:
                        loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
                        cfg = loaded if isinstance(loaded, dict) else {}
                    except Exception:
                        cfg = {}
                    try:
                        bak = cfg_path.with_name(
                            f"lora_config.json.bak_{datetime.now():%Y%m%d_%H%M%S}"
                        )
                        bak.write_bytes(cfg_path.read_bytes())
                    except Exception as _e:
                        logger.warning(f"[SDWebUI] 备份 lora_config.json 失败: {_e}")

                cfg["style_prompts"] = clean
                tmp = cfg_path.with_name("lora_config.json.tmp")
                tmp.write_text(
                    json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                tmp.replace(cfg_path)
                logger.info(f"[SDWebUI] style_prompts 已保存: {len(clean)} 条")
                return json_response({"ok": True, "count": len(clean)})
            except Exception as e:
                return error_response(str(e))

        async def api_civitai_search():
            """Civitai 模型搜索（精简返回 + 本地标记 + 预览图/统计）。"""
            try:
                from . import civitai as civ
                query = request.query.get("q") or request.query.get("query", "")
                cursor = request.query.get("cursor", None, type=int)
                limit = request.query.get("limit", 20, type=int)
                # NSFW：Civitai 只有请求里显式带 nsfw=true 才会返回 NSFW 模型
                # （2026-10-24 实测：不带该参数时结果里 nsfw 标记数为 0）。
                # 优先级：显式 query 参数 > 插件配置 search_nsfw > 默认 True
                _nsfw_raw = (request.query.get("nsfw") or "").strip().lower()
                if _nsfw_raw in ("1", "true", "yes", "on"):
                    nsfw = True
                elif _nsfw_raw in ("0", "false", "no", "off"):
                    nsfw = False
                else:
                    nsfw = bool(self.config.get("search_nsfw", True))
                result = await civ.search_models(
                    query=query, limit=limit, cursor=cursor, nsfw=nsfw
                )
                items = (result or {}).get("items") or []
                # 本地收藏索引（model_id -> entry）
                local_map: dict = {}
                try:
                    store = self._local_store_obj()
                    if store is not None:
                        for e in (store.data.get("models") or {}).values():
                            mid = e.get("model_id")
                            if mid:
                                local_map[str(mid)] = e
                except Exception as _e:
                    logger.debug(f"[SDWebUI] 搜索本地标记失败: {_e}")
                slim = []
                for it in items:
                    v0 = (it.get("modelVersions") or [{}])[0]
                    imgs = v0.get("images") or []
                    files = v0.get("files") or []
                    main_file = next(
                        (f for f in files if (f.get("type") or "") == "Model"),
                        files[0] if files else {},
                    )
                    loc = local_map.get(str(it.get("id")))
                    slim.append({
                        "id": it.get("id"),
                        "name": it.get("name"),
                        "type": it.get("type"),
                        "baseModels": it.get("baseModels") or [],
                        "nsfw": it.get("nsfw"),
                        "stats": it.get("stats") or {},
                        "version_id": v0.get("id"),
                        "version_name": v0.get("name"),
                        "baseModel": v0.get("baseModel"),
                        "trained_words": (v0.get("trainedWords") or [])[:10],
                        "images": [
                            {"url": im.get("url"), "nsfwLevel": im.get("nsfwLevel"),
                             "width": im.get("width"), "height": im.get("height")}
                            for im in imgs[:4]
                        ],
                        "size_kb": main_file.get("sizeKB"),
                        "local": bool(loc),
                        "local_label": (loc or {}).get("local_name") or "",
                        "local_version": (loc or {}).get("version_id"),
                    })
                return json_response({"items": slim,
                                      "metadata": (result or {}).get("metadata"),
                                      "nsfw": nsfw})
            except Exception as e:
                return error_response(str(e))

        async def api_civitai_detail(model_id: str):
            """Civitai 模型详情（精简：版本/图片/统计/触发词/文件大小）。"""
            try:
                from . import civitai as civ
                detail = await civ.fetch_model_detail(int(model_id))
                versions = []
                for v in detail.get("modelVersions") or []:
                    files = v.get("files") or []
                    main_file = next(
                        (f for f in files if (f.get("type") or "") == "Model"),
                        files[0] if files else {},
                    )
                    versions.append({
                        "id": v.get("id"),
                        "name": v.get("name"),
                        "baseModel": v.get("baseModel"),
                        "trainedWords": (v.get("trainedWords") or [])[:15],
                        "size_kb": main_file.get("sizeKB"),
                        "publishedAt": v.get("publishedAt"),
                        "images": [
                            {"url": im.get("url"), "nsfwLevel": im.get("nsfwLevel")}
                            for im in (v.get("images") or [])[:8]
                        ],
                    })
                creator = detail.get("creator")
                return json_response({
                    "id": detail.get("id"),
                    "name": detail.get("name"),
                    "type": detail.get("type"),
                    "baseModels": detail.get("baseModels") or [],
                    "nsfw": detail.get("nsfw"),
                    "description": detail.get("description") or "",
                    "stats": detail.get("stats") or {},
                    "creator": creator.get("username") if isinstance(creator, dict) else "",
                    "modelVersions": versions,
                })
            except Exception as e:
                return error_response(str(e))

        # ==================== 收藏夹联动 / 版本检查 / AI 元信息 ====================

        async def api_favicon():
            return html_response(
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
                '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
                '<stop offset="0" stop-color="#4f8ef7"/><stop offset="1" stop-color="#7c5cff"/>'
                "</linearGradient></defs>"
                '<rect width="32" height="32" rx="8" fill="url(#g)"/>'
                '<path d="M9 20.5c3-1.2 5-4 5-8" stroke="#fff" stroke-width="2.4" '
                'stroke-linecap="round" fill="none" opacity=".9"/>'
                '<circle cx="21" cy="12" r="2.4" fill="#fff"/></svg>',
                content_type="image/svg+xml")

        async def api_gen_defaults():
            """返回当前底模解析出的生图默认参数（供 WebUI 展示 / 排查）。

            这些值不再来自插件配置，而是「底模 recommended_settings > 家族尺寸 > 内置兜底」。
            """
            try:
                refresh = (request.query.get("refresh") or "") == "1"
                data = await self._gen_defaults(refresh=refresh)
                cache = getattr(self, "_gen_default_cache", {}) or {}
                return json_response({
                    "ok": True,
                    "defaults": data,
                    "checkpoint": cache.get("checkpoint") or "",
                    "matched_meta": cache.get("meta_name") or "",
                    "source": "model_meta" if cache.get("meta_name") else "fallback",
                    "base_brief": await self._base_model_brief(),
                })
            except Exception as e:
                return error_response(str(e))

        async def api_couple_characters():
            """双人测试页：列出所有角色及其服装（供下拉选择）。"""
            try:
                items = []
                char_dir = self.lora_dir / "character"
                files = sorted(char_dir.glob("*.json")) if char_dir.exists() else []
                for fp in files:
                    if fp.name == "index.json":
                        continue
                    try:
                        cfg = json.loads(fp.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    if not isinstance(cfg, dict):
                        continue
                    chars = cfg.get("characters") or []
                    ch = chars[0] if chars and isinstance(chars[0], dict) else {}
                    fname = str(cfg.get("filename") or "")
                    stem = fname.rsplit(".", 1)[0] if fname else ""
                    weight = cfg.get("strength") or 1.0
                    items.append({
                        "name": cfg.get("name") or fp.stem,
                        "filename": fname,
                        "base_type": cfg.get("base_type") or "",
                        "lora": f"<lora:{stem}:{weight}>" if stem else "",
                        # 新格式：trigger 已并入 outfits，这里给出首个 outfit 触发串的首段做展示
                        "trigger_word": self._character_base_trigger(cfg),
                        "outfits": [str(o.get("name")) for o in (ch.get("outfits") or [])
                                    if isinstance(o, dict) and o.get("name")],
                        # Civitai 溯源信息（新格式），供 UI 跳转原页面
                        "civitai": cfg.get("civitai") or {},
                    })
                cur_family = await self._current_base_family()
                return json_response({
                    "ok": True, "items": items, "count": len(items),
                    "forge_couple": await self._has_forge_couple(),
                    "current_family": cur_family,
                })
            except Exception as e:
                return error_response(str(e))

        async def api_couple_test():
            """双人测试：用两个角色出一张图（自动在分区/两段式之间选择）。"""
            _cp_t0 = time.monotonic()
            try:
                try:
                    body = await request.json()
                except Exception:
                    body = {}
                name_a = str((body or {}).get("a_filename") or (body or {}).get("a") or "").strip()
                name_b = str((body or {}).get("b_filename") or (body or {}).get("b") or "").strip()
                # 同名角色可能跨底模有多份：传 filename 时天然唯一；
                # 只传名字时用「当前加载底模」的家族做偏好，避免拿错家族的 LoRA。
                prefer = await self._current_base_family()
                meta_a = self._character_meta(name_a, prefer)
                meta_b = self._character_meta(name_b, prefer)
                if not meta_a or not meta_b:
                    return error_response(
                        f"角色没找到：{[n for n, m in ((name_a, meta_a), (name_b, meta_b)) if not m]}")

                contact = str((body or {}).get("contact") or "none").lower()
                strategy = str((body or {}).get("strategy") or "auto").lower()
                scene = str((body or {}).get("scene") or "").strip()
                w = int((body or {}).get("width") or 1216)
                h = int((body or {}).get("height") or 832)
                den = (body or {}).get("denoise")
                den = float(den) if den not in (None, "") else None
                outfit_a = str((body or {}).get("outfit_a") or "").strip()
                outfit_b = str((body or {}).get("outfit_b") or "").strip()

                # 场景里含中文时先交给写手翻成英文 tag（SD 只认英文，中文会被忽略）
                if re.search(r"[\u4e00-\u9fff]", scene):
                    try:
                        from . import prompt_writer
                        _w = await prompt_writer.write_prompt(
                            self,
                            "把下面的场景描述改写成英文 Stable Diffusion 提示词，"
                            "只写场景/光线/构图/互动，不要写角色名与角色外观：\n" + scene,
                            characters=[meta_a.get("name"), meta_b.get("name")],
                            contact=contact)
                        if _w.get("ok") and (_w.get("scene") or "").strip():
                            scene = _w["scene"].strip()
                            self._oplog(f"双人测试：场景已由写手译为英文 → {scene[:80]}")
                    except Exception as e:
                        logger.debug(f"[SDWebUI] 场景翻译失败（沿用原文）: {e}")

                # 两个角色的底模家族必须一致，且与当前加载的底模一致。
                # 不做自动切底模：库里混有 v-pred 变体（如 noobaiXL_vPred），
                # 按家族盲切会切到不兼容的模型，出图偏色（2026-10-31 实测踩过）。
                fam_a = _base_family(meta_a.get("base_type") or "")
                fam_b = _base_family(meta_b.get("base_type") or "")
                if fam_a and fam_b and fam_a != fam_b:
                    return error_response(
                        f"两个角色的底模不一致（{fam_a} / {fam_b}），请选同一底模的角色")
                want_fam = fam_a or fam_b
                if want_fam and prefer and want_fam != prefer:
                    return error_response(
                        f"当前底模是 {prefer}，而这两个角色属于 {want_fam}；"
                        f"请改选 {prefer} 底模的角色，或先把底模切到 {want_fam}")

                gd = await self._gen_defaults()
                steps = int(gd.get("steps") or 26)
                sampler = str(gd.get("sampler") or "DPM++ 2M SDE Karras")
                cfg = float(gd.get("cfg_scale") or 4.0)

                fam = _base_family(meta_a.get("base_type") or meta_b.get("base_type") or "")
                can_reg = False
                if strategy != "two_pass" and fam in ("", "sdxl"):
                    can_reg = await self._has_forge_couple()
                if strategy == "regional":
                    can_reg = can_reg or await self._has_forge_couple()

                contact_txt = {
                    "holding_hands": "holding hands, hand in hand",
                    "hug": "hugging, bodies touching",
                    "arms_linked": "arms linked",
                    "hand_on_shoulder": "one hand on the other's shoulder",
                    "lean": "leaning on each other",
                }.get(contact, "")
                used, pass1_b64, final_b64, prompts = "", None, "", {}

                if can_reg:
                    used = "regional"
                    pa = self._character_lora_prompt(meta_a, outfit_a)
                    pb = self._character_lora_prompt(meta_b, outfit_b)
                    line_a = ", ".join(x for x in (scene, "2girls", contact_txt, pa) if x)
                    line_b = ", ".join(x for x in (scene, "2girls", contact_txt, pb) if x)
                    prompts = {"a": line_a, "b": line_b}
                    ok, res = await self._txt2img_regional(
                        "", [{"prompt": line_a}, {"prompt": line_b}],
                        direction="Horizontal", background="None",
                        steps=steps, width=w, height=h, sampler=sampler,
                        cfg_scale=cfg, hr_fix=False)
                    if ok and isinstance(res, list) and res:
                        final_b64 = res[0]
                    else:
                        used, can_reg = "", False

                if used != "regional":
                    used = "two_pass"
                    ok, data = await self._two_pass_characters(
                        scene,
                        {"meta": meta_a, "outfit": outfit_a},
                        {"meta": meta_b, "outfit": outfit_b},
                        contact=contact, denoise=den, width=w, height=h,
                        steps=steps, sampler=sampler, cfg_scale=cfg)
                    if not ok:
                        return error_response(str(data))
                    pass1_b64 = data.get("pass1")
                    final_b64 = data.get("final") or ""
                    prompts = {"a": data.get("prompt_a"), "b": data.get("prompt_b")}

                def _data_url(b: str | None) -> str | None:
                    return f"data:image/png;base64,{b}" if b else None

                return json_response({
                    "ok": True, "strategy_used": used,
                    "elapsed": round(time.monotonic() - _cp_t0, 1),
                    "prompt_a": prompts.get("a"), "prompt_b": prompts.get("b"),
                    "pass1": _data_url(pass1_b64), "final": _data_url(final_b64),
                })
            except Exception as e:
                logger.error(f"[SDWebUI] 双人测试失败: {e}")
                return error_response(str(e))

        async def api_debug_send_image():
            """调试：把本地图片补发到指定会话（umo）。用于漏发补救。"""
            try:
                try:
                    body = await request.json()
                except Exception:
                    body = {}
                umo = str((body or {}).get("umo") or "").strip()
                fpath = str((body or {}).get("path") or "").strip()
                if not umo or not fpath:
                    return error_response("需要 umo 与 path")
                fp = Path(fpath)
                if not fp.is_file():
                    return error_response(f"文件不存在: {fpath}")
                from astrbot.api.event import MessageChain as _MC
                from astrbot.api.message_components import Image as _Img
                sent = await self.context.send_message(umo, _MC(chain=[_Img.fromFileSystem(str(fp))]))
                self._oplog(f"调试补发图片 → {umo}: {fp.name} (ok={bool(sent)})")
                return json_response({"ok": True, "sent": bool(sent), "umo": umo, "file": fp.name})
            except Exception as e:
                logger.error(f"[SDWebUI] debug/send_image 失败: {e}")
                return error_response(str(e))

        async def api_draw_test():
            """调试入口：直接跑一次「写手 → 生图」链路（WebUI/自测用，等同 sd_draw）。"""
            try:
                try:
                    body = await request.json()
                except Exception:
                    body = {}
                content = str((body or {}).get("content") or "").strip()
                if not content:
                    return error_response("需要 content")
                res = await self._draw_pipeline(
                    content,
                    base_model=str((body or {}).get("base_model") or ""),
                    hires=(body or {}).get("hires"),
                    characters=(body or {}).get("characters") or None,
                    contact=str((body or {}).get("contact") or "none"),
                    strategy=str((body or {}).get("strategy") or ""),
                    denoise=(body or {}).get("denoise"),
                )
                if not res.get("ok"):
                    if res.get("refused"):
                        # 缺 LoRA：把结构化理由一并返回，便于 UI/调试看“缺哪个”
                        return json_response({"ok": False, "refused": True,
                                              "error": res.get("error") or "缺少角色 LoRA",
                                              "missing": res.get("missing") or {}})
                    return error_response(res.get("error") or "生成失败")
                img = res.get("image") or ""
                pass1 = res.get("pass1")
                return json_response({
                    "ok": True, "strategy": res.get("strategy"),
                    "elapsed": res.get("elapsed"), "cached": res.get("cached"),
                    "plan": res.get("plan"),
                    "final": f"data:image/png;base64,{img}" if img else None,
                    "pass1": f"data:image/png;base64,{pass1}" if pass1 else None,
                })
            except Exception as e:
                logger.error(f"[SDWebUI] draw/test 失败: {e}")
                return error_response(str(e))

        async def api_ui_prefs():
            """WebUI 界面偏好（存插件配置里，因为插件页在沙箱 iframe 内写不了 localStorage）。

            三个页签各自的 卡片/列表 视图：
              lora_view    → ui_lora_view    （默认 card）
              updates_view → ui_updates_view （默认 list）
            """
            view_keys = {
                "lora_view": ("ui_lora_view", "card"),
                "updates_view": ("ui_updates_view", "list"),
            }
            try:
                if request.method == "POST":
                    try:
                        body = await request.json()
                    except Exception:
                        body = {}
                    changed = False
                    for qk, (ck, _default) in view_keys.items():
                        v = str((body or {}).get(qk) or "").strip().lower()
                        if v in ("card", "list"):
                            self.config[ck] = v
                            changed = True
                    if changed:
                        self._persist_config()
                out = {"ok": True}
                for qk, (ck, default) in view_keys.items():
                    v = str(self.config.get(ck) or default)
                    out[qk] = v if v in ("card", "list") else default
                return json_response(out)
            except Exception as e:
                return error_response(str(e))

        async def api_logs():
            """返回插件运行操作日志（供 WebUI 日志窗口轮询）。"""
            since = float(request.query.get("since") or 0)
            lines = [r for r in self._op_log if r["ts"] > since]
            return json_response({
                "ok": True,
                "logs": lines,
                "now": time.time(),
                "total": len(self._op_log),
            })


        async def api_favorites_versions():
            """检查收藏模型是否有新版本（薄壳：参数解析 + 响应包装，逻辑在 _check_updates_core）。"""
            only = request.query.get("model_id")
            force = (request.query.get("force") or "") == "1"
            try:
                res = await self._check_updates_core(only=only, force=force)
            except Exception as e:
                return error_response(str(e))
            if isinstance(res, dict) and res.get("error"):
                return error_response(str(res["error"]))
            return json_response(res)

        async def api_favorites_download_version():
            """下载收藏模型的新版本并落盘；按配置替换旧模型文件。

            2026-10-17 改造：本端点只负责「建任务 + 立即返回」，实际的
              查询模型信息 → 下载（带进度）→ 替换旧文件 → 回写收藏 →（可选）AI 重写
            全部在后台任务里做，前端轮询 /favorites/download_status 看进度。

            旧文件处理（用户 2026-10-17 需求）：
              - replace_old_model=true（默认）：下载成功后删掉同一收藏条目的旧模型文件；
              - keep_old_backup=true：改为改名备份 <name>.bak_<时间戳>；
              - 多条收藏无法判定同族时不动任何旧文件（避免误删）。
            """
            try:
                body = await request.json()
                model_id = str(body.get("model_id") or "")
                version_id = str(body.get("version_id") or "")
                if not model_id or not version_id:
                    return error_response("缺少 model_id / version_id")
                _cur = getattr(self, "_dl_job", None)
                if _cur and str(_cur.get("status")) in ("queued", "preparing",
                                                        "downloading", "cancelling"):
                    return error_response(
                        f"已有下载任务在进行中（{_cur.get('filename') or _cur.get('stage')}），"
                        "请等它结束或先在进度面板取消")

                _job_id = f"{int(time.time() * 1000)}-{version_id}"
                job = {
                    "id": _job_id,
                    "status": "queued",
                    "stage": "排队中",
                    "model_id": model_id,
                    "version_id": version_id,
                    "key": str(body.get("key") or ""),
                    "target_dir": (body.get("target_dir") or "").strip(),
                    "force": bool(body.get("force")),
                    "then_ai": (bool(body.get("then_ai")) if "then_ai" in body
                                else bool(self.config.get("ai_rewrite_after_download", True))),
                    "replace_old": (bool(body.get("replace_old"))
                                    if "replace_old" in body
                                    else bool(self.config.get("replace_old_model", True))),
                    "keep_backup": bool(self.config.get("keep_old_backup", False)),
                    # 下面这些由 _prepare_download_job 补齐
                    "civitai_name": "", "version_name": "", "trained_words": [],
                    "filename": "", "url": "", "save_path": "", "category": "",
                    "is_checkpoint": False, "size_kb": None, "ambiguous": False,
                    "entry_key": "", "old_paths": [], "mdir": "",
                    "total": 0, "done": 0, "speed": 0.0, "eta": 0.0, "elapsed": 0.0,
                    "created_at": time.time(), "started_at": 0.0, "finished_at": 0.0,
                    "error": "", "message": "", "replaced": [],
                    "same_name_retired": "", "path": "", "log": [],
                }
                self._dl_cancel = False
                self._dl_job = job
                self._dl_jobs.append(job)
                self._dl_jobs = self._dl_jobs[-20:]
                asyncio.ensure_future(self._run_download_job(job))
                self._oplog(f"下载任务已排队：model {model_id} / version {version_id}"
                            + ("（完成后自动 AI 重写）" if job["then_ai"] else ""))
                return json_response({
                    "ok": True, "queued": True, "job_id": _job_id,
                    "then_ai": job["then_ai"],
                    "message": "已开始处理，下方进度面板可见实时进度",
                })
            except Exception as e:
                return error_response(str(e))

        async def api_favorites_download_status():
            """下载任务进度（前端 1s 轮询）。"""
            try:
                snap = self._dl_job_snapshot(getattr(self, "_dl_job", None))
                hist = [self._dl_job_snapshot(j)
                        for j in (getattr(self, "_dl_jobs", []) or [])][-8:]
                return json_response({"ok": True, "job": snap, "history": hist})
            except Exception as e:
                return error_response(str(e))

        async def api_favorites_download_cancel():
            """请求取消当前下载（下一个分块生效，临时文件会被清理）。"""
            try:
                if getattr(self, "_dl_job", None) is None:
                    return json_response({"ok": True, "message": "当前没有下载任务"})
                self._dl_cancel = True
                _j = getattr(self, "_dl_job", None)
                if _j and str(_j.get("status")) in ("queued", "preparing", "downloading"):
                    _j["status"] = "cancelling"
                    _j["stage"] = "正在取消…"
                self._oplog("已请求取消下载任务（数秒内生效）", "warn")
                return json_response({"ok": True})
            except Exception as e:
                return error_response(str(e))


        async def api_favorites_scan_local():
            """扫描本地模型并写入索引（薄壳：入库 + 响应）。"""
            try:
                items = await self._scan_local_models()
                store = self._local_store_obj()
                written = upsert_from_scan(store, items)
                mark_missing(store)
                before = {kk for kk, vv in (store.models() or {}).items() if isinstance(vv, dict)}
                store.save()          # 必须落盘：upsert/mark_missing 只改内存
                written = len(store.models() or {})
                matched = sum(1 for r in items if r.get("match") == "hash")
                return json_response({"ok": True, "total": len(items), "matched": matched,
                                      "written": written, "items": items})
            except Exception as e:
                return error_response(str(e))

        async def api_ai_meta_status():
            try:
                return json_response({"ok": True, **ai_metadata.job_status()})
            except Exception as e:
                return error_response(str(e))

        async def api_ai_meta_run():
            try:
                body = await request.json()
                kind = body.get("kind", "base")
                files = body.get("files") or []
                model_id = body.get("model_id")
                if kind == "model_update" and model_id:
                    from . import civitai as civ
                    detail = await civ.fetch_model_detail(int(model_id))
                    versions = detail.get("modelVersions") or [{}]
                    # 允许显式指定版本（一个模型可有多个版本，如 Anima 1.0/1.1/1.2）；
                    # 不指定时才回退到最新版
                    want_vid = str(body.get("version_id") or "").strip()
                    ver = None
                    if want_vid:
                        ver = next((v for v in versions
                                    if str(v.get("id")) == want_vid), None)
                    if ver is None:
                        ver = versions[0]
                    info = {
                        "model_id": model_id,
                        "version_id": str(ver.get("id") or ""),
                        "version_name": ver.get("name") or "",
                        "base_model": ver.get("baseModel") or "",
                        "trained_words": (ver.get("trainedWords") or [])[:20],
                        "description": (detail.get("description") or "")[:12000],
                    }
                    _pf = next((f for f in (ver.get("files") or [])
                                if isinstance(f, dict)), {})
                    if _pf.get("name"):
                        info["file_name"] = _pf.get("name")
                    # 按 Civitai 模型类型分流：LoRA 必须走角色元数据，不能写进 base/
                    if self._is_lora_model_type(detail.get("type")):
                        local_file = self._find_local_model_name(model_id, ver.get("id"))
                        existing = self._find_existing_lora_meta(
                            local_file, detail.get("name") or "")
                        prompt = ai_metadata.build_prompt_lora_update(
                            detail.get("name") or f"Model {model_id}", info, local_file, existing)
                        label = f"更新 LoRA 元信息：{detail.get('name')}"
                    else:
                        prompt = ai_metadata.build_prompt_model_update(
                            detail.get("name") or f"Model {model_id}", info,
                            local_file=str(body.get("local_file") or "").strip())
                        label = f"更新元信息：{detail.get('name')}"
                elif kind == "character":
                    if not files:
                        return error_response("需要 files 列表")
                    prompt = ai_metadata.build_prompt_character_loras(files)
                    label = f"LoRA 规格化（{len(files)} 个）"
                else:
                    if not files:
                        d = self._model_dir_for("base")
                        if d.exists():
                            files = [f.name for f in sorted(d.iterdir())
                                     if f.suffix.lower() in _MODEL_SUFFIXES]
                    if not files:
                        return error_response("底模目录为空或未提供 files")
                    prompt = ai_metadata.build_prompt_base_models(files)
                    label = f"底模规格化（{len(files)} 个）"

                if ai_metadata.job_status().get("running"):
                    return error_response("已有 AI 任务在执行中")

                self._oplog(f"AI 元信息任务启动：{label}")

                async def _run():
                    async for _ in ai_metadata.run_ai_task_async(prompt, label):
                        pass
                    st = ai_metadata.job_status()
                    self._oplog(
                        f"AI 任务结束：{label}"
                        + (f"，错误：{st.get('error')}" if st.get("error") else "，完成"),
                        "warn" if st.get("error") else "info")
                asyncio.create_task(_run())
                return json_response({"ok": True, "message": "任务已启动", "label": label})
            except Exception as e:
                return error_response(str(e))

        async def api_ai_meta_stop():
            try:
                ai_metadata.request_stop()
                return json_response({"ok": True})
            except Exception as e:
                return error_response(str(e))

        async def api_ai_meta_settings():
            try:
                if request.method == "POST":
                    body = await request.json()
                    body.pop("api_key", None)
                    current = ai_metadata.load_ai_settings()
                    current.update(body)
                    current["prompt_version"] = ai_metadata.PROMPT_VERSION
                    ai_metadata.save_ai_settings(current)
                    return json_response({"ok": True})
                cfg = ai_metadata.load_ai_settings()
                cfg.pop("api_key", None)
                return json_response({"ok": True, "settings": cfg})
            except Exception as e:
                return error_response(str(e))

        # 注册路由（route 需带插件名前缀，bridge 转发时也会拼接插件名前缀）
        _P = "/astrbot_plugin_sd_webui"
        self.context.register_web_api(
            route=f"{_P}/lora/list",
            view_handler=api_lora_list,
            methods=["GET"],
            desc="获取 LoRA 配置列表"
        )
        self.context.register_web_api(
            route=f"{_P}/lora/detail/<category>/<filename>",
            view_handler=api_lora_detail,
            methods=["GET"],
            desc="获取 LoRA 配置详情"
        )
        self.context.register_web_api(
            route=f"{_P}/lora/save",
            view_handler=api_lora_save,
            methods=["POST"],
            desc="保存 LoRA 配置"
        )
        self.context.register_web_api(
            route=f"{_P}/lora/delete",
            view_handler=api_lora_delete,
            methods=["POST"],
            desc="删除 LoRA 配置"
        )
        self.context.register_web_api(
            route=f"{_P}/lora/create",
            view_handler=api_lora_create,
            methods=["POST"],
            desc="新建 LoRA 配置"
        )
        self.context.register_web_api(
            route=f"{_P}/lora/config",
            view_handler=api_lora_config,
            methods=["GET"],
            desc="获取 LoRA 全局配置"
        )
        self.context.register_web_api(
            route=f"{_P}/lora/config/save",
            view_handler=api_lora_config_save,
            methods=["POST"],
            desc="保存 LoRA 全局配置"
        )
        self.context.register_web_api(
            route=f"{_P}/lora/style_meta",
            view_handler=api_lora_style_meta,
            methods=["GET"],
            desc="画风配方编辑参考元数据"
        )
        self.context.register_web_api(
            route=f"{_P}/lora/style_prompts/save",
            view_handler=api_style_prompts_save,
            methods=["POST"],
            desc="保存画风配方（style_prompts）"
        )
        self.context.register_web_api(
            route=f"{_P}/civitai/search",
            view_handler=api_civitai_search,
            methods=["GET"],
            desc="Civitai 模型搜索"
        )
        self.context.register_web_api(
            route=f"{_P}/civitai/detail/<model_id>",
            view_handler=api_civitai_detail,
            methods=["GET"],
            desc="Civitai 模型详情"
        )
        self.context.register_web_api(
            route=f"{_P}/favorites/versions",
            view_handler=api_favorites_versions,
            methods=["GET"],
            desc="检查收藏模型版本更新"
        )
        self.context.register_web_api(
            route=f"{_P}/favorites/download_version",
            view_handler=api_favorites_download_version,
            methods=["POST"],
            desc="下载指定模型新版本"
        )
        self.context.register_web_api(
            route=f"{_P}/favorites/download_status",
            view_handler=api_favorites_download_status,
            methods=["GET"],
            desc="下载任务进度"
        )
        self.context.register_web_api(
            route=f"{_P}/favorites/download_cancel",
            view_handler=api_favorites_download_cancel,
            methods=["POST"],
            desc="取消当前下载"
        )
        self.context.register_web_api(
            route=f"{_P}/favorites/scan_local",
            view_handler=api_favorites_scan_local,
            methods=["GET"],
            desc="扫描本地模型并反查 Civitai 收藏夹"
        )
        self.context.register_web_api(
            route=f"{_P}/ai_meta/status",
            view_handler=api_ai_meta_status,
            methods=["GET"],
            desc="AI 元信息任务状态"
        )
        self.context.register_web_api(
            route=f"{_P}/ai_meta/run",
            view_handler=api_ai_meta_run,
            methods=["POST"],
            desc="启动 AI 元信息任务"
        )
        self.context.register_web_api(
            route=f"{_P}/ai_meta/stop",
            view_handler=api_ai_meta_stop,
            methods=["POST"],
            desc="停止 AI 元信息任务"
        )
        self.context.register_web_api(
            route=f"{_P}/ai_meta/settings",
            view_handler=api_ai_meta_settings,
            methods=["GET", "POST"],
            desc="读取/保存 AI 元信息设置"
        )
        self.context.register_web_api(
            route=f"{_P}/favicon.svg",
            view_handler=api_favicon,
            methods=["GET"],
            desc="WebUI 图标"
        )
        self.context.register_web_api(
            route=f"{_P}/op_logs",
            view_handler=api_logs,
            methods=["GET"],
            desc="操作日志（环形缓冲）"
        )
        self.context.register_web_api(
            route=f"{_P}/gen_defaults",
            view_handler=api_gen_defaults,
            methods=["GET"],
            desc="当前底模推荐出的生图默认参数"
        )
        self.context.register_web_api(
            route=f"{_P}/ui_prefs",
            view_handler=api_ui_prefs,
            methods=["GET", "POST"],
            desc="WebUI 界面偏好（卡片/列表视图等，存插件配置）"
        )
        self.context.register_web_api(
            route=f"{_P}/couple/characters",
            view_handler=api_couple_characters,
            methods=["GET"],
            desc="双人测试：角色与服装列表"
        )
        self.context.register_web_api(
            route=f"{_P}/couple/test",
            view_handler=api_couple_test,
            methods=["POST"],
            desc="双人测试：两角色出一张图"
        )
        self.context.register_web_api(
            route=f"{_P}/debug/send_image",
            view_handler=api_debug_send_image,
            methods=["POST"],
            desc="调试：把本地图片补发到指定会话"
        )
        self.context.register_web_api(
            route=f"{_P}/draw/test",
            view_handler=api_draw_test,
            methods=["POST"],
            desc="调试：写手 + 生图完整链路（等同 sd_draw）"
        )

    def _oplog(self, msg: str, level: str = "info"):
        """写入一条操作日志到环形缓冲 + AstrBot logger。"""
        from datetime import datetime as _dt
        rec = {"ts": time.time(), "level": level, "msg": msg}
        self._op_log.append(rec)
        if len(self._op_log) > self._op_log_max:
            self._op_log = self._op_log[-self._op_log_max:]
        if level == "error":
            logger.error(f"[SDWebUI] {msg}")
        elif level == "warn":
            logger.warning(f"[SDWebUI] {msg}")
        else:
            logger.info(f"[SDWebUI] {msg}")

    def _build_lora_overview(self) -> dict:
        """构建 LoRA 概览数据。

        index.json 只存精简条目（name/base_type/file/names），强度、触发词、
        服装等关键信息在各自详情 JSON 里；这里合并进来供前端展示，
        否则前端拿到的只会是空壳（如 characters 显示 [object Object]）。
        """
        result = {"character": [], "style": [], "base": []}

        def _merge_detail(category: str, entry: dict) -> dict:
            detail = None
            for key in ("file", "filename"):
                rel = entry.get(key)
                if not rel:
                    continue
                p = self.lora_dir / category / Path(str(rel)).name
                if p.exists():
                    try:
                        loaded = json.loads(p.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            detail = loaded
                    except Exception:
                        detail = None
                    break
            if not detail:
                return entry
            merged = {**entry}
            # index 里的 file/filename 指向 JSON 名，详情里的 filename 才是模型文件
            for k, v in detail.items():
                if k in ("file",):
                    continue
                if v in (None, "", [], {}) and k in merged:
                    continue
                merged[k] = v
            merged["_detail_json"] = str(p.relative_to(self.lora_dir)).replace("\\", "/")
            return merged

        # 角色 LoRA
        char_index_path = self.lora_dir / "character" / "index.json"
        if char_index_path.exists():
            try:
                char_entries = json.loads(char_index_path.read_text(encoding="utf-8"))
                if isinstance(char_entries, list):
                    result["character"] = [
                        _merge_detail("character", e) for e in char_entries
                        if isinstance(e, dict)
                    ]
            except Exception:
                result["character"] = []

        # 画风 LoRA（扫描 style/ 目录）
        style_dir = self.lora_dir / "style"
        if style_dir.exists():
            for f in sorted(style_dir.glob("*.json")):
                try:
                    data = json.loads(f.read_text(encoding="utf-8"))
                    if f.name == "index.json":
                        continue
                    result["style"].append({
                        "name": data.get("name", ""),
                        "filename": data.get("filename", ""),
                        "file": f.name,
                        "lora_type": "style",
                        "tag": data.get("tag", ""),
                        "description": data.get("description", ""),
                    })
                except Exception:
                    continue

        # 底模
        base_index_path = self.lora_dir / "base" / "index.json"
        if base_index_path.exists():
            try:
                base_entries = json.loads(base_index_path.read_text(encoding="utf-8"))
                if isinstance(base_entries, list):
                    result["base"] = [
                        _merge_detail("base", e) for e in base_entries
                        if isinstance(e, dict)
                    ]
            except Exception:
                result["base"] = []

        return result

    def _update_lora_index(self, category: str, filename: str, content: dict):
        """更新 LoRA 索引文件。"""
        try:
            if category == "character":
                index_path = self.lora_dir / "character" / "index.json"
                entries = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else []
                # 去重更新
                entries = [e for e in entries if e.get("file") != filename]
                entries.append({
                    "name": content.get("name", ""),
                    "base_type": content.get("base_type", ""),
                    "lora_type": "character",
                    "file": filename,
                    "names": content.get("names", {"cn": [], "en": []}),
                })
                index_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")

            elif category == "base":
                index_path = self.lora_dir / "base" / "index.json"
                entries = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else []
                entries = [e for e in entries if e.get("file") != filename]
                entries.append({
                    "name": content.get("name", ""),
                    "match_keywords": content.get("match_keywords", []),
                    "model_type": content.get("model_type", ""),
                    "description": content.get("description", ""),
                    "file": filename,
                })
                index_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
            # style 无索引文件，运行时扫描
        except Exception as e:
            logger.warning(f"[SDWebUI] 更新 LoRA 索引失败: {e}")

    def _remove_from_lora_index(self, category: str, filename: str):
        """从索引中移除条目。"""
        try:
            if category == "character":
                index_path = self.lora_dir / "character" / "index.json"
                if index_path.exists():
                    entries = json.loads(index_path.read_text(encoding="utf-8"))
                    entries = [e for e in entries if e.get("file") != filename]
                    index_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
            elif category == "base":
                index_path = self.lora_dir / "base" / "index.json"
                if index_path.exists():
                    entries = json.loads(index_path.read_text(encoding="utf-8"))
                    entries = [e for e in entries if e.get("file") != filename]
                    index_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            logger.warning(f"[SDWebUI] 移除 LoRA 索引条目失败: {e}")

    def _rename_in_lora_index(self, category: str, old_name: str, new_name: str) -> None:
        """模型文件被替换/改名后，同步 lora/{category}/index.json 里的 file 字段。"""
        try:
            idx_path = self.lora_dir / category / "index.json"
            if not idx_path.exists():
                return
            entries = json.loads(idx_path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.debug(f"[SDWebUI] 读取索引失败 {category}: {e}")
            return
        if not isinstance(entries, list):
            return
        changed = False
        for ent in entries:
            if not isinstance(ent, dict):
                continue
            for key in ("file", "filename"):
                if str(ent.get(key) or "").lower() == old_name.lower():
                    ent[key] = new_name
                    changed = True
        if changed:
            try:
                idx_path.write_text(
                    json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
                logger.info(f"[SDWebUI] 索引已同步：{old_name} → {new_name}（{category}）")
            except Exception as e:
                logger.warning(f"[SDWebUI] 写索引失败 {category}: {e}")

    def _prune_lora_index(self, category: str) -> list[str]:
        """摘掉指向「已不存在的模型文件」的索引条目，返回被清理的条目名。

        只在下载替换这类明知会删掉旧模型文件的流程里调用，避免把手工维护的
        条目误删（判定条件是模型文件真的不在磁盘上）。
        """
        idx_path = self.lora_dir / category / "index.json"
        mdir = self._model_dir_for(category)
        if not idx_path.exists() or mdir is None or not mdir.exists():
            return []
        try:
            entries = json.loads(idx_path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.debug(f"[SDWebUI] 读取索引失败 {category}: {e}")
            return []
        if not isinstance(entries, list):
            return []

        names = {p.name.lower() for p in mdir.iterdir() if p.is_file()}
        keep, dropped = [], []
        for ent in entries:
            if not isinstance(ent, dict):
                keep.append(ent)
                continue
            fn = str(ent.get("filename") or "")
            if fn and fn.lower() not in names:
                dropped.append(str(ent.get("name") or fn))
                continue
            keep.append(ent)

        if not dropped:
            return []
        try:
            idx_path.write_text(json.dumps(keep, ensure_ascii=False, indent=2),
                                encoding="utf-8")
            logger.info(f"[SDWebUI] 索引已清理 {len(dropped)} 条失效条目（{category}）: "
                        + ", ".join(dropped))
        except Exception as e:
            logger.warning(f"[SDWebUI] 写索引失败 {category}: {e}")
            return []
        return dropped


    # ============ 下载任务：后台执行 + 进度 ============
    def _dl_job_snapshot(self, job: "dict | None") -> "dict | None":
        """把内部 job 字典转成前端可读快照。"""
        if not job:
            return None
        keys = ("id", "status", "stage", "model_id", "version_id", "civitai_name",
                "version_name", "filename", "path", "target_dir", "size_kb",
                "total", "done", "speed", "eta", "elapsed", "created_at",
                "started_at", "finished_at", "error", "message", "key",
                "replaced", "same_name_retired", "then_ai", "log")
        snap = {k: job.get(k) for k in keys}
        snap["log"] = list(job.get("log") or [])[-80:]
        return snap

    @staticmethod
    def _is_lora_model_type(mtype) -> bool:
        """判断 Civitai 的 model type 是否属于 LoRA 家族。"""
        t = str(mtype or "").upper()
        return any(k in t for k in ("LORA", "LOCON", "LYCORIS", "DORA"))

    async def _scan_local_models(self) -> list[dict]:
        """扫描本地模型目录并做 hash 反查（走隔离线程池，不阻塞事件循环）。返回 items。"""
        results = []
        for category, scope_label in (("base", "底模"), ("character", "角色 LoRA")):
            d = self._model_dir_for(category)
            if not d.exists():
                continue
            for p in sorted(d.rglob("*.safetensors")) + sorted(d.rglob("*.ckpt")):
                st0 = p.stat()
                info = {"scope": category, "scope_label": scope_label,
                        "filename": p.name, "size_mb": round(st0.st_size / 1048576, 1),
                        "local_path": str(p), "file_mtime": st0.st_mtime, "file_size": st0.st_size,
                        "file_hash": "", "base_model": "", "trained_words": []}
                # 1) hash 反查（走插件隔离线程池，不阻塞事件循环）
                try:
                    h = await compute_sha256_async(p)
                    if h:
                        info["file_hash"] = h
                        v = await civ.fetch_version_by_hash(h)
                        if v:
                            info.update({
                                "match": "hash",
                                "model_id": str(v.get("modelId") or ""),
                                "version_id": str(v.get("id") or ""),
                                "civitai_name": v.get("model", {}).get("name"),
                                "base_model": str(v.get("baseModel") or ""),
                                "trained_words": list(v.get("trainedWords") or []),
                            })
                except Exception:
                    pass
                results.append(info)
        return results

    def _ver_cache_path(self) -> Path:
        """版本检查结果缓存文件路径（放在插件 data 目录下）。"""
        try:
            from astrbot.api.star import StarTools
            d = StarTools.get_data_dir("astrbot_plugin_sd_webui")
            d.mkdir(parents=True, exist_ok=True)
            return d / "version_check_cache.json"
        except Exception:
            from pathlib import Path
            p = Path(__file__).parent / "data" / "version_check_cache.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            return p

    def _read_ver_cache(self):
        import json as _json
        p = self._ver_cache_path()
        if not p.exists():
            return None
        try:
            return _json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _write_ver_cache(self, updates, checked, ea_skipped=None, variants=None):
        import json as _json
        import time as _t
        p = self._ver_cache_path()
        payload = {
            "schema": 3,
            "checked_at": _t.time(),
            "checked": checked,
            "updates": updates,
            "ea_skipped": ea_skipped or [],
            "variants": variants or [],
        }
        try:
            tmp = p.with_suffix(".tmp")
            tmp.write_text(_json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(p)
        except Exception as e:
            logger.debug(f"[SDWebUI] 写版本缓存失败: {e}")

    def _fmt_updates(self, res: dict) -> str:
        """把版本检查结果格式化成聊天文本（纯格式化，不碰 IO）。"""
        updates = res.get("updates") or []
        if not updates:
            return "✅ 全部已是最新版本"
        lines = [f"🔔 发现 {len(updates)} 个可更新模型", ""]
        for u in updates:
            lines.append(f"• {u.get('name') or u.get('model_id')}"
                         f"（{u.get('old_version')} → {u.get('new_version')}"
                         f" {u.get('new_version_name') or ''}）")
            if u.get("base"):
                lines.append(f"   底模 {u['base']}")
            if u.get("url"):
                lines.append(f"   {u['url']}")
        return "\n".join(lines)

    def _fmt_scan(self, items: list[dict], written: int) -> str:
        """把本地扫描结果格式化成聊天文本。"""
        m = sum(1 for r in items if r.get("match") == "hash")
        lines = [f"🔍 共 {len(items)} 个本地模型，hash 命中 {m}，写入索引 {written} 条", ""]
        for it in items[:40]:
            tag = "✅" if it.get("match") == "hash" else "•"
            lines.append(f"{tag} [{it.get('scope_label') or it.get('scope')}] "
                         f"{it.get('filename')}（{it.get('size_mb')} MB）")
            if it.get("match") == "hash" and it.get("civitai_name"):
                lines.append(f"   ↳ {it['civitai_name']}")
        if len(items) > 40:
            lines.append(f"… 其余 {len(items) - 40} 个略")
        return "\n".join(lines)

    async def _check_updates_core(self, only=None, force=False) -> dict:
        """检查收藏模型是否有新版本。

        规则（2026-10-17 重写，修“合集型 model 误报”问题）：
          1. 「当前版本」优先按本地文件名定位（收藏条目里的 version_id 可能过时/错位）；
          2. 只有“同一份内容”的更新版本才算数：底模一致 + 触发词一致
             （没有触发词的底模改用文件名同族判定）；
          3. 同一 model 下的多角色合集 / 多底模适配不再误报为更新，
             改为 variants 列表单独提示（前端另开面板）；
          4. Early Access（付费抢先体验）版本跳过，落到下一个公开版本。

        带持久化缓存：只有全量检查写缓存，force=1 强制走网络。
        """
        try:
            store = self._local_store_obj()
            data = store.data
            # force=1 时跳过缓存
            if not force and not only:
                cached = self._read_ver_cache()
                if (cached and cached.get("schema") == 3
                        and isinstance(cached.get("updates"), list)):
                    return {
                        "ok": True,
                        "updates": cached["updates"],
                        "ea_skipped": cached.get("ea_skipped") or [],
                        "variants": cached.get("variants") or [],
                        "checked": cached.get("checked") or "all",
                        "cached": True,
                        "checked_at": cached.get("checked_at", 0),
                    }

            def _is_ea(v: dict) -> bool:
                """判断某个 modelVersion 是否处于 Early Access（付费抢先体验）状态。

                Civitai 的字段组合：earlyAccessDeadline 有值 + paidAccess 有值
                （如 3402714 = {'permanent': False, 'endsAt': ...}）+ earlyAccessConfig。
                `availability` 仍然是 Public，因此不能单看 availability。
                """
                if not v.get("earlyAccessDeadline"):
                    return False
                pa = v.get("paidAccess") or {}
                if pa.get("permanent"):
                    return False
                if pa.get("endsAt") or v.get("earlyAccessDeadline"):
                    return True
                return bool(v.get("earlyAccessConfig"))

            updates = []
            ea_skipped = []
            variants = []
            ea_names = []
            seen_variants = set()
            for k, e in data.get("models", {}).items():
                if only and str(e.get("model_id")) != str(only):
                    continue
                mid = e.get("model_id")
                try:
                    detail = await civ.fetch_model_detail(int(mid))
                except Exception as err:
                    logger.debug(f"[SDWebUI] 版本查询失败 {mid}: {err}")
                    continue
                versions = detail.get("modelVersions") or []
                if not versions:
                    continue
                name = (e.get("note") or e.get("civitai_name")
                        or detail.get("name") or f"Model {mid}")
                cur = _resolve_current_version(versions, e)
                if cur is None:
                    continue
                cur_id = str(cur.get("id"))
                cbase = _norm_base(cur.get("baseModel"))

                # 只比较“比当前版本更新”的项（Civitai 列表按发布时间 新→旧）
                hit = None
                ea_hit = None
                for v in versions:
                    if str(v.get("id")) == cur_id:
                        break
                    if _norm_base(v.get("baseModel")) != cbase:
                        continue          # 不同底模 = 平行适配，不是更新
                    if not _same_content(cur, v):
                        continue          # 不同角色/不同内容，不是更新
                    if _is_ea(v):
                        if ea_hit is None:
                            ea_hit = v
                        continue
                    hit = v
                    break

                if hit is None and ea_hit is not None:
                    ea_skipped.append({
                        "model_id": mid,
                        "name": name,
                        "local_name": e.get("local_name") or "",
                        "ea_version_id": str(ea_hit.get("id")),
                        "ea_version_name": ea_hit.get("name") or "",
                        "ea_deadline": ea_hit.get("earlyAccessDeadline") or "",
                        "url": (f"https://civitai.red/models/{mid}"
                                f"?modelVersionId={ea_hit.get('id')}"),
                    })
                    ea_names.append(f"{name} → {ea_hit.get('name','')}")
                    continue

                if hit is None:
                    # 没有可推的更新：模型若是“一个 model 多份内容”的合集就单独提示
                    if len(versions) > 1 and str(mid) not in seen_variants:
                        groups = {_content_key(v) for v in versions}
                        if len(groups) > 1:
                            seen_variants.add(str(mid))
                            variants.append({
                                "model_id": mid,
                                "key": k,
                                "name": name,
                                "local_name": e.get("local_name") or "",
                                "cur_version_id": cur_id,
                                "cur_version_name": cur.get("name") or "",
                                "url": (f"https://civitai.red/models/{mid}"
                                        f"?modelVersionId={cur_id}"),
                                "versions": len(versions),
                                "groups": len(groups),
                                "bases": sorted({v.get("baseModel") or "" for v in versions}),
                                "version_names": [(v.get("name") or "") for v in versions[:15]],
                            })
                    continue

                files = []
                for f in (hit.get("files") or []):
                    if f.get("type") == "Model" or f.get("primary"):
                        files.append({
                            "name": f.get("name"),
                            "size_kb": f.get("sizeKB"),
                            "download_url": f.get("downloadUrl"),
                            "primary": f.get("primary", False),
                            "sha256": (f.get("hashes") or {}).get("SHA256", ""),
                        })
                updates.append({
                    "key": k,
                    "model_id": mid,
                    "name": name,
                    "local_name": e.get("local_name") or "",
                    "url": (f"https://civitai.red/models/{mid}"
                            f"?modelVersionId={hit.get('id')}"),
                    "old_version": cur_id,
                    "old_version_name": cur.get("name") or "",
                    "new_version": str(hit.get("id")),
                    "new_version_name": hit.get("name") or "",
                    "base": hit.get("baseModel") or "",
                    "trained_words": (hit.get("trainedWords") or [])[:20],
                    "files": files,
                    "nsfw": bool(hit.get("nsfw")),
                    "published": hit.get("publishedAt") or "",
                })

            # 只有全量检查时写缓存（单模型检查不覆盖全量结果）
            if not only:
                self._write_ver_cache(updates, only or "all", ea_skipped, variants)
            self._oplog(
                f"版本检查完成：{len(updates)} 个真更新"
                + (f"，{len(variants)} 个多内容模型（多角色/多底模适配，不推送）" if variants else "")
                + (f"，跳过 {len(ea_skipped)} 个 Early Access（{'; '.join(ea_names)}）" if ea_skipped else ""))
            return {
                "ok": True,
                "updates": updates,
                "ea_skipped": ea_skipped,
                "variants": variants,
                "checked": only or "all",
                "cached": False,
            }
        except Exception as e:
            return {"error": str(e)}


    def _sync_local_model_name(self, old_name: str, new_name: str) -> int:
        """AI 重命名模型文件后，同步共享收藏里的 local_name / local_path。

        不同步的话，下次 AI 重写拿到的 source_file 会指向不存在的文件（2026-10-24 实测）。
        """
        try:
            mdir = self._local_store_path()
            d = SdWebuiPlugin._local_store_read(mdir) or {}
            models = d.get("models") or {}
            n = 0
            for v in models.values():
                if not isinstance(v, dict):
                    continue
                if Path(str(v.get("local_name") or "")).name == old_name:
                    v["local_name"] = new_name
                    lp = Path(str(v.get("local_path") or ""))
                    if lp.name == old_name:
                        v["local_path"] = str(lp.with_name(new_name))
                    n += 1
            if n:
                SdWebuiPlugin._local_store_write(mdir, d)
                logger.info(f"[SDWebUI] 收藏本地文件名已同步: {old_name} → {new_name}（{n} 条）")
            return n
        except Exception as e:
            logger.debug(f"[SDWebUI] 同步收藏文件名失败: {e}")
            return 0

    def _find_existing_lora_meta(self, local_file: str, model_name: str = "") -> dict | None:
        """按本地模型文件名找已有的 character/*.json。

        AI 重写 LoRA 元信息时把这份旧数据一起喂过去，要求「保留已有服装、只补充」，
        避免从零重写把原有条目丢掉（2026-10-24 实测 11 套服装被写成 5 套）。
        """
        char_dir = self.lora_dir / "character"
        if not char_dir.exists():
            return None
        want = Path(str(local_file or "")).name.lower()
        want_key = self._clean_checkpoint_key(want)
        fallback = None
        for fp in sorted(char_dir.glob("*.json")):
            if fp.name == "index.json":
                continue
            try:
                cfg = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(cfg, dict):
                continue
            fn = Path(str(cfg.get("filename") or "")).name.lower()
            if want and fn == want:
                return cfg
            if want_key and fn and self._clean_checkpoint_key(fn) == want_key:
                fallback = fallback or cfg
            elif want_key and self._clean_checkpoint_key(fp.stem) == want_key:
                fallback = fallback or cfg
            elif model_name and str(cfg.get("name") or "") and str(cfg.get("name")) in str(model_name):
                fallback = fallback or cfg
        return fallback

    def _find_local_model_name(self, model_id, version_id=None) -> str:
        """从共享收藏里找这个 model 的本地文件名（AI 重写 LoRA 元信息时传给 AI）。"""
        try:
            mdir = self._local_store_path()
            data = SdWebuiPlugin._local_store_read(mdir) or {}
            cands = [v for v in (data.get("models") or {}).values()
                     if isinstance(v, dict) and str(v.get("model_id")) == str(model_id)]
            if not cands:
                return ""
            if version_id is not None:
                hit = next((v for v in cands
                            if str(v.get("version_id")) == str(version_id)), None)
                if hit:
                    name = str(hit.get("local_name") or "")
                    if self._local_model_exists(name):
                        return name
            for v in cands:
                name = str(v.get("local_name") or "")
                if self._local_model_exists(name):
                    return name
            # 记下的文件名已经不存在（可能被 AI 改名）→ 让 AI 自己 list_dir 找
            return ""
        except Exception:
            return ""

    def _local_model_exists(self, name: str) -> bool:
        """收藏里记的本地文件名，在 LoRA / 底模目录下是否真实存在。"""
        n = Path(str(name or "")).name
        if not n:
            return False
        for cat in ("character", "base"):
            d = self._model_dir_for(cat)
            try:
                if d is not None and (d / n).exists():
                    return True
            except Exception:
                continue
        return False

    def _start_ai_model_update(self, model_id: str, local_file: str = "") -> str:
        """接力启动一次「更新元信息」AI 任务；返回错误说明（成功则空串）。

        local_file：刚下载落盘的模型文件名，LoRA 场景直接传给 AI 当 source_file。
        """
        st = ai_metadata.job_status()
        if st.get("running"):
            return f"已有 AI 任务在运行：{st.get('label')}，本次未重复启动"

        async def _prepare_and_run():
            try:
                from . import civitai as civ
                detail = await civ.fetch_model_detail(int(model_id))
            except Exception as e:
                self._oplog(f"AI 更新元信息失败：拉取模型详情出错 {e}", "warn")
                return
            # 优先按本地文件名反查所属版本（同系列并存 1.0/1.1/1.2 时不会写错版本）
            versions = detail.get("modelVersions") or [{}]
            ver = None
            if local_file:
                ver = next((v for v in versions
                            if any(str((f or {}).get("name") or "") == local_file
                                   for f in (v.get("files") or []))), None)
            if ver is None:
                ver = versions[0]
            info = {
                "model_id": model_id,
                "version_id": str(ver.get("id") or ""),
                "version_name": ver.get("name") or "",
                "base_model": ver.get("baseModel") or "",
                "trained_words": (ver.get("trainedWords") or [])[:20],
                "description": (detail.get("description") or "")[:12000],
            }
            _pf = next((f for f in (ver.get("files") or [])
                        if isinstance(f, dict)), {})
            if _pf.get("name"):
                info["file_name"] = _pf.get("name")
            if self._is_lora_model_type(detail.get("type")):
                name = detail.get("name") or f"Model {model_id}"
                _lf = local_file or self._find_local_model_name(model_id, ver.get("id"))
                existing = self._find_existing_lora_meta(_lf, name)
                prompt = ai_metadata.build_prompt_lora_update(name, info, _lf, existing)
                label = f"更新 LoRA 元信息：{name}"
            else:
                prompt = ai_metadata.build_prompt_model_update(
                    detail.get("name") or f"Model {model_id}", info, local_file)
                label = f"更新元信息：{detail.get('name')}"
            self._oplog(f"AI 元信息任务启动：{label}")
            try:
                async for _ in ai_metadata.run_ai_task_async(prompt, label):
                    pass
            except Exception as e:
                self._oplog(f"AI 任务异常：{label} {e}", "error")
                return
            st2 = ai_metadata.job_status()
            self._oplog(
                f"AI 任务结束：{label}"
                + (f"，错误：{st2.get('error')}" if st2.get("error") else "，完成"),
                "warn" if st2.get("error") else "info")

        asyncio.ensure_future(_prepare_and_run())
        return ""

    async def _prepare_download_job(self, job: dict) -> str:
        """下载前准备：查模型信息 → 定目标路径 → 定旧文件候选。

        返回 "" 继续下载；返回 "SKIP" 表示本条已是最新；其他字符串为错误文案
        （此时 job 已被置为 error/skipped）。
        """
        from . import civitai as civ

        def _jlog(msg: str, level: str = "info") -> None:
            jl = job.setdefault("log", [])
            jl.append(time.strftime("%H:%M:%S ") + msg)
            if len(jl) > 300:
                del jl[:-300]
            self._oplog(msg, level)

        job["_jlog"] = _jlog
        job["status"] = "preparing"
        job["stage"] = "查询模型信息"
        _jlog(f"查询 Civitai 模型信息：model {job.get('model_id')}"
              "（正常几秒，遇到限流可能要 1~2 分钟）")
        _t0 = time.time()
        _task = asyncio.ensure_future(
            civ.fetch_model_detail(int(job["model_id"])))
        while True:
            try:
                detail = await asyncio.wait_for(asyncio.shield(_task), timeout=1.0)
                break
            except asyncio.TimeoutError:
                if self._dl_cancel:
                    _task.cancel()
                    msg = "已取消"
                    job.update(status="cancelled", stage="已取消", error=msg,
                               message=msg, finished_at=time.time())
                    _jlog("已在「查询模型信息」阶段取消", "warn")
                    return "CANCELLED"
                if time.time() - _t0 > 300:
                    _task.cancel()
                    msg = "查询 Civitai 模型信息超时（300 秒），请稍后重试"
                    job.update(status="error", stage="失败", error=msg,
                               finished_at=time.time())
                    _jlog(msg, "error")
                    return msg
            except Exception as e:
                msg = f"查询 Civitai 模型信息失败：{e}"
                job.update(status="error", stage="失败", error=msg,
                           finished_at=time.time())
                _jlog(msg, "error")
                return msg

        version_id = str(job.get("version_id") or "")
        ver = next((v for v in (detail.get("modelVersions") or [])
                    if str(v.get("id")) == version_id), None)
        if ver is None:
            msg = f"版本 {version_id} 不存在（该 model 的版本列表里没有）"
            job.update(status="error", stage="失败", error=msg, finished_at=time.time())
            _jlog(msg, "error")
            return msg
        files = [f for f in (ver.get("files") or [])
                 if f.get("type") == "Model" or f.get("primary")]
        if not files:
            msg = "该版本没有可下载的模型文件"
            job.update(status="error", stage="失败", error=msg, finished_at=time.time())
            _jlog(msg, "error")
            return msg
        f0 = files[0]
        fname = f0.get("name") or f"model_{job.get('model_id')}_{version_id}.safetensors"

        # 目标目录：Checkpoint → base，其余 → lora/character
        mtype = (detail.get("type") or "").lower()
        is_checkpoint = "checkpoint" in mtype
        category = "base" if is_checkpoint else "character"
        target_dir = str(job.get("target_dir") or "").strip()
        if not target_dir:
            target_dir = str(self._model_dir_for(category))
        td = Path(target_dir)
        td.mkdir(parents=True, exist_ok=True)
        save_path = td / fname

        # 收藏条目定位（决定“哪个旧文件可以被替换”）：
        #   ① 前端传来的 key 精确命中；② 该 model 只有一条收藏 → 直接用；
        #   ③ 多条收藏（多角色/多底模合集）→ 只有文件名同族的才动手，否则不动任何旧文件。
        mdir = self._local_store_path()
        fav_data = SdWebuiPlugin._local_store_read(mdir) if mdir is not None else None
        entry_key, entry, ambiguous = None, None, False
        if fav_data:
            _m = fav_data.get("models") or {}
            _want_key = str(job.get("key") or "")
            if _want_key and _want_key in _m:
                entry_key, entry = _want_key, _m[_want_key]
            else:
                _cands = [(kk, vv) for kk, vv in _m.items()
                          if str(vv.get("model_id")) == str(job.get("model_id"))]
                if len(_cands) == 1:
                    entry_key, entry = _cands[0]
                elif len(_cands) > 1:
                    _new_stem = _norm_stem(fname)
                    _same = [(kk, vv) for kk, vv in _cands
                             if _name_family_match(
                                 _norm_stem(str(vv.get("local_name") or "")),
                                 _new_stem)]
                    if len(_same) == 1:
                        entry_key, entry = _same[0]
                    else:
                        ambiguous = True
                else:
                    _hit = next(((kk, vv) for kk, vv in _m.items()
                                 if str(vv.get("version_id")) == version_id), None)
                    if _hit:
                        entry_key, entry = _hit

        # 已是最新：条目的 version 就是目标版本、且本地文件还在 → 直接跳过
        if entry and not job.get("force"):
            if str(entry.get("version_id") or "") == version_id:
                _lp = Path(str(entry.get("local_path") or ""))
                _lp_name = Path(str(entry.get("local_name") or _lp.name)).name
                # 条目里的版本号可能和本地文件的实际版本对不上（历史写回/改名/手动放置），
                # 所以必须“版本号 + 文件名”同时匹配才算已是最新。
                if str(_lp) and _lp.exists() and _lp_name == fname:
                    job.update(status="skipped", stage="已是最新版本", path=str(_lp),
                               message="已是最新版本（本地文件仍在）",
                               finished_at=time.time())
                    _jlog(f"跳过下载：已是最新版本 {_lp}")
                    return "SKIP"
                if _lp.exists() and _lp_name != fname:
                    _jlog(f"条目记录已是目标版本，但本地文件名不同"
                          f"（{_lp_name} ≠ {fname}），继续下载", "warn")
        if (save_path.exists()
                and str((entry or {}).get("version_id") or "") == version_id
                and Path(str((entry or {}).get("local_name") or "")).name == fname):
            job.update(status="skipped", stage="已是最新版本", path=str(save_path),
                       message="已是最新版本", finished_at=time.time())
            _jlog(f"跳过下载：已是最新版本 {save_path}")
            return "SKIP"

        # 旧文件候选：条目记录的路径 + local_name 在本目录的同名文件。
        # 只有「同一份内容」（同名或文件名同族）才允许被替换：
        # 同一个 model 的不同底模/不同角色版本是平行文件，删掉就是丢模型（2026-10-23 事故）。
        old_paths: list = []
        kept_old: list = []
        _new_stem = _norm_stem(fname)
        _new_loose = _norm_stem_loose(fname)
        _new_fam = _base_family(ver.get("baseModel"))
        _explicit_key = bool(str(job.get("key") or ""))
        _entry_fam = _base_family((entry or {}).get("ecosystem") or (entry or {}).get("base_type"))
        _same_base = bool(_new_fam) and _new_fam == _entry_fam
        if entry:
            cands = []
            if entry.get("local_path"):
                cands.append(Path(str(entry["local_path"])))
            lname = Path(str(entry.get("local_name") or "")).name
            if lname:
                cands.append(td / lname)
            for p in cands:
                try:
                    if not (p.exists() and p.resolve() != save_path.resolve()
                            and p.name != fname and p not in old_paths):
                        continue
                    same_content = (
                        p.name == lname
                        or _name_family_match(_norm_stem(p.name), _new_stem)
                        # 文件名只差数字（版本号/服装数）也算同族
                        or _name_family_match(_norm_stem_loose(p.name), _new_loose)
                        # 用户点了具体某一条的「下载」→ 意图就是升级这条；
                        # 再要求底模同族，避免把平行改编版（同 model 不同底模）删掉
                        or (_explicit_key and _same_base)
                    )
                    if same_content:
                        old_paths.append(p)
                    elif p not in kept_old:
                        kept_old.append(p)
                except Exception:
                    continue

        job.update({
            "civitai_name": detail.get("name") or "",
            "version_name": ver.get("name") or "",
            "trained_words": (ver.get("trainedWords") or [])[:20],
            "filename": fname,
            "url": f0.get("downloadUrl") or "",
            "save_path": str(save_path),
            "category": category,
            "is_checkpoint": is_checkpoint,
            "size_kb": f0.get("sizeKB"),
            "ambiguous": ambiguous,
            "entry_key": entry_key or "",
            "old_paths": [str(p) for p in old_paths],
            "kept_old": [str(p) for p in kept_old],
            "mdir": str(mdir) if mdir is not None else "",
            "total": int(float(f0.get("sizeKB") or 0) * 1024),
            "stage": "准备下载",
        })
        _sz = job.get("size_kb")
        _jlog(f"目标文件：{save_path}"
              + (f"（约 {float(_sz) / 1024 / 1024:.2f} GB）" if _sz else ""))
        if not job.get("url"):
            msg = "该版本没有下载链接"
            job.update(status="error", stage="失败", error=msg, finished_at=time.time())
            _jlog(msg, "error")
            return msg
        return ""

    async def _run_download_job(self, job: dict) -> None:
        """后台执行：查询信息 → 下载（带进度）→ 替换旧文件 → 回写收藏 →（可选）AI 重写。"""
        from . import civitai as civ

        def _jlog_fallback(msg: str, level: str = "info") -> None:
            jl = job.setdefault("log", [])
            jl.append(time.strftime("%H:%M:%S ") + msg)
            self._oplog(msg, level)

        try:
            rc = await self._prepare_download_job(job)
            _jlog = job.get("_jlog") or _jlog_fallback
            if rc:
                return
            if self._dl_cancel:
                job.update(status="cancelled", stage="已取消", error="已取消",
                           message="已取消", finished_at=time.time())
                _jlog("任务在开始下载前被取消", "warn")
                return
            save_path = Path(str(job.get("save_path") or ""))
            fname = str(job.get("filename") or save_path.name)
            url = str(job.get("url") or "")
            sz_kb = job.get("size_kb")
            sz_s = f"（约 {float(sz_kb) / 1024 / 1024:.2f} GB）" if sz_kb else ""

            job["status"] = "downloading"
            job["stage"] = "下载中"
            job["started_at"] = time.time()
            _jlog(f"开始下载：{fname} → {save_path.parent}{sz_s}")
            # 备份模式：同名旧文件先改名，否则会被新文件覆盖
            if job.get("keep_backup") and save_path.exists():
                try:
                    job["same_name_retired"] = _retire_file(save_path, True)
                except Exception as ex:
                    logger.warning(f"[SDWebUI] 同名旧文件退役失败: {ex}")
            try:
                _p = save_path.with_name(save_path.name + ".part")
                if _p.exists():
                    _p.unlink()
            except Exception:
                pass

            ok, err = await civ.download_model_file_async(
                url, str(save_path), job,
                lambda: bool(self._dl_cancel),
                int(self.config.get("timeout", 3600)))
            if not ok:
                _cancelled = (err == "已取消")
                job.update(status="cancelled" if _cancelled else "error",
                           stage="已取消" if _cancelled else "失败",
                           error=err, message=err, finished_at=time.time())
                _jlog(f"{'已取消' if _cancelled else '下载失败'} {fname}：{err}",
                      "warn" if _cancelled else "error")
                return
            job["path"] = str(save_path)
            job["stage"] = "替换旧文件中"
            try:
                st = save_path.stat()
            except Exception:
                st = None
            _jlog(f"已下载保存至 {save_path}{sz_s}")

            # ── 旧版本文件：默认直接替换，keep_old_backup=true 则改名备份 ──
            retired: list = []
            old_paths = [Path(p) for p in (job.get("old_paths") or [])]
            if job.get("ambiguous"):
                _jlog("该 model 有多条收藏条目且无法判定同族，已跳过旧文件处理（避免误删）",
                      "warn")
            elif job.get("replace_old"):
                for p in old_paths:
                    try:
                        # 安全护栏：只替换与本次下载同目录的旧文件，
                        # 避免「换目录下载」时误删原目录里正在用的模型。
                        if p.parent.resolve() != save_path.parent.resolve():
                            _jlog(f"旧文件 {p.name} 不在本次下载目录（{p.parent}），"
                                  f"已跳过替换以免误删", "warn")
                            continue
                        how = _retire_file(p, bool(job.get("keep_backup")))
                        retired.append(p.name)
                        _jlog(f"旧模型文件已{'备份' if job.get('keep_backup') else '替换'}："
                              f"{p.name}（{how}）")
                    except Exception as ex:
                        _jlog(f"旧模型文件处理失败 {p.name}: {ex}", "warn")
                if not old_paths:
                    _jlog("未发现需要替换的旧模型文件"
                          "（条目没有本地路径记录，或旧文件已不在）", "warn")
            elif old_paths:
                _jlog("保留旧模型文件（replace_old_model=false）："
                      + "; ".join(p.name for p in old_paths), "warn")
            job["replaced"] = retired

            # 内容不同的旧文件一律保留，并在日志里说清楚，避免「模型莫名消失」
            if job.get("kept_old"):
                _jlog("以下旧文件与新版不是同一份内容（不同底模 / 不同角色），已保留："
                      + "、".join(Path(str(p)).name for p in job["kept_old"]), "warn")

            # ── 索引同步（文件名变了才需要）──
            for old_full in retired:
                if old_full != fname:
                    try:
                        self._rename_in_lora_index(str(job.get("category")),
                                                   old_full, fname)
                    except Exception as ex:
                        logger.warning(f"[SDWebUI] 索引同步失败: {ex}")

            # ── 索引清理：摘掉指向已被替换掉的旧模型文件的条目 ──
            if retired:
                try:
                    dropped = self._prune_lora_index(str(job.get("category")))
                    if dropped:
                        _jlog("索引已清理 %d 条失效条目：%s" % (len(dropped), "、".join(dropped)))
                except Exception as ex:
                    logger.warning(f"[SDWebUI] 索引清理失败: {ex}")

            # ── 回写本地模型索引（重新读取 + LocalStore 原子写入）──
            mdir_s = str(job.get("mdir") or "")
            if mdir_s:
                mdir = Path(mdir_s)
                store = LocalStore(mdir / "local_models.json")
                mid_i = int(job.get("model_id"))
                vid_i = int(job.get("version_id"))

                def _apply_dl(d: dict):
                    _m = d.setdefault("models", {})
                    entry_key = str(job.get("entry_key") or "")
                    entry = _m.get(entry_key) if entry_key else None
                    if entry is None:
                        _cands = [(kk, vv) for kk, vv in _m.items()
                                  if str(vv.get("model_id")) == str(mid_i)]
                        if len(_cands) == 1:
                            entry_key, entry = _cands[0]
                    if entry is None:
                        entry_key = f"{mid_i}@{vid_i}"
                        entry = _m.setdefault(entry_key, {
                            "model_id": mid_i,
                            "civitai_name": job.get("civitai_name"),
                            "name": job.get("civitai_name"),
                        })
                    entry["model_id"] = mid_i
                    entry["version_id"] = vid_i
                    entry["version_name"] = job.get("version_name") or ""
                    entry["local_name"] = fname
                    entry["local_path"] = str(save_path)
                    entry["type"] = "checkpoint" if job.get("is_checkpoint") else "lora"
                    entry["trigger_words"] = list(job.get("trained_words") or [])[:20]
                    entry["file_hash"] = ""
                    if st is not None:
                        entry["file_mtime"] = st.st_mtime
                        entry["file_size"] = st.st_size
                    # ecosystem 只吃 baseModel 原值（喂已归一化的值会被反查写坏）；空则保旧值、再退 unknown
                    _eco = normalize_ecosystem(job.get("base_model") or "") or ""
                    entry["ecosystem"] = _eco or str(entry.get("ecosystem") or "") or "unknown"
                    # 删掉 normalize_favorite_entry 之后要自己补默认值，否则字段裸奔
                    entry.setdefault("civitai_name", str(job.get("civitai_name") or ""))
                    entry.setdefault("trigger_words", list(job.get("trained_words") or [])[:20])
                    entry.setdefault("note", "")
                    entry.setdefault("added_at", int(time.time()))
                    entry.setdefault("use_count", 0)
                    entry.setdefault("nsfw", None)
                    entry["source"] = "download"
                    entry["missing"] = False
                    entry["last_checked_at"] = int(time.time())
                    new_key = f"{entry['model_id']}@{entry['version_id']}"
                    if entry_key and entry_key != new_key:
                        _m.pop(entry_key, None)
                    _m[new_key] = entry

                store.mutate(_apply_dl)

                _sp, _mdir = str(save_path), mdir

                def _bg_hash():
                    try:
                        h = compute_sha256(Path(_sp))
                        s2 = LocalStore(_mdir / "local_models.json")

                        def _set_hash(dd: dict):
                            for vv in (dd.get("models") or {}).values():
                                if str(vv.get("local_path") or "") == _sp:
                                    vv["file_hash"] = h
                        s2.mutate(_set_hash)
                        logger.info(f"[SDWebUI] 新模型 hash 已回写: {Path(_sp).name}")
                    except Exception as _e:
                        logger.debug(f"[SDWebUI] 后台计算 hash 失败: {_e}")

                try:
                    asyncio.ensure_future(pool_run(_bg_hash))
                except Exception as _e:
                    logger.debug(f"[SDWebUI] 调度 hash 任务失败: {_e}")


            # ── 版本检查缓存失效：把本条从缓存里摘掉，面板不再显示“可更新” ──
            try:
                import json as _json
                try:
                    from astrbot.api.star import StarTools as _ST
                    _cp = _ST.get_data_dir("astrbot_plugin_sd_webui") / "version_check_cache.json"
                except Exception:
                    _cp = Path(__file__).parent / "data" / "version_check_cache.json"
                if _cp.exists():
                    _cd = _json.loads(_cp.read_text(encoding="utf-8"))
                    _ups = _cd.get("updates") or []
                    _keep = [u for u in _ups
                             if str(u.get("model_id")) != str(job.get("model_id"))]
                    if len(_keep) != len(_ups):
                        _cd["updates"] = _keep
                        _cp.write_text(_json.dumps(_cd, ensure_ascii=False),
                                       encoding="utf-8")
                        _jlog(f"版本检查缓存已更新（移除 {len(_ups) - len(_keep)} 条已下载项）")
            except Exception as _e:
                logger.debug(f"[SDWebUI] 版本缓存失效失败: {_e}")

            # ── 可选：接力 AI 元信息重写 ──
            if job.get("then_ai"):
                job["stage"] = "AI 重写元信息"
                msg = self._start_ai_model_update(str(job.get("model_id")), fname)
                if msg:
                    _jlog(msg, "warn")
                else:
                    _jlog("AI 元信息任务已接力启动（进度见「AI 元信息」页）")

            job["status"] = "done"
            job["stage"] = "完成"
            job["finished_at"] = time.time()
            job["elapsed"] = job["finished_at"] - (job.get("started_at") or job["finished_at"])
            if job.get("total"):
                job["done"] = max(job.get("done") or 0, job["total"])
            job["speed"] = 0.0
            job["eta"] = 0.0
            job["message"] = "完成"
            _jlog(f"任务完成：{fname}"
                  + (f"，已替换 {len(retired)} 个旧文件" if retired else ""))
        except Exception as e:
            job.update(status="error", stage="异常", error=str(e),
                       finished_at=time.time())
            logger.exception("[SDWebUI] 下载任务异常")
            self._oplog(f"下载任务异常：{e}", "error")
        finally:
            self._dl_cancel = False

    _MODEL_SUFFIXES = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".sft", ".cpkt", ".onnx")

    def _model_dir_for(self, category: str) -> Path | None:
        """根据分类返回模型文件所在目录（character/style→Lora，base→Stable-diffusion）。

        优先用 os.path.realpath 解析到真实目录（配置里的 sd_path 可能是 mklink/junction 链接，
        指向真实目录；用真实路径才能确保删除模型文件生效）。
        """
        sd_path = (self.config.get("sd_path") or "").strip()
        if category == "base":
            custom = (self.config.get("sd_model_dir") or "").strip()
            base = Path(custom) if custom else (Path(sd_path) / "models" / "Stable-diffusion" if sd_path else None)
        else:  # character / style → LoRA 目录
            custom = (self.config.get("lora_model_dir") or "").strip()
            base = Path(custom) if custom else (Path(sd_path) / "models" / "Lora" if sd_path else None)

        if base is None:
            return None
        try:
            # 解析 mklink/junction 链接到真实目录
            return Path(os.path.realpath(base))
        except Exception:
            return base

    def _delete_model_file(self, category: str, json_filename: str, model_name: str | None) -> list[str]:
        """删除与 LoRA 配置关联的模型文件（.safetensors 等）。

        模型文件名优先取 JSON 里的 file/filename 字段；否则用 JSON 文件名去匹配同名模型。
        返回实际删除的文件路径列表。
        """
        deleted: list[str] = []
        model_dir = self._model_dir_for(category)
        if not model_dir or not model_dir.exists():
            return deleted

        candidates: list[Path] = []
        if model_name:
            # 若 JSON 里 file/filename 带了子路径，只取文件名部分
            m_name = Path(model_name).name
            candidates.append(model_dir / m_name)
        else:
            # 没有显式字段时，用 JSON 文件名（去 .json）去匹配常见模型后缀
            stem = json_filename[:-5] if json_filename.lower().endswith(".json") else json_filename
            for suffix in self._MODEL_SUFFIXES:
                candidates.append(model_dir / f"{stem}{suffix}")

        for p in candidates:
            if p.exists() and p.is_file():
                try:
                    p.unlink()
                    deleted.append(str(p))
                    logger.info(f"[SDWebUI] 已删除模型文件: {p}")
                except Exception as e:
                    logger.warning(f"[SDWebUI] 删除模型文件失败 {p}: {e}")
        return deleted

    def _forward_msg(self, text: str) -> MessageEventResult:
        """将文本包装为 QQ 合并转发消息"""
        return MessageEventResult(chain=[Node(uin=0, name="AstrBot", content=[Plain(text)])])

    async def _get_session(self) -> aiohttp.ClientSession:
        if self.session is None or self.session.closed:
            timeout = aiohttp.ClientTimeout(total=self._get_timeout())
            self.session = aiohttp.ClientSession(timeout=timeout)
        return self.session

    def _get_timeout(self) -> int:
        """获取生图请求超时时间（秒），最小 30 秒。"""
        try:
            val = int(self.config.get("timeout", 180))
        except (TypeError, ValueError):
            val = 180
        return max(val, 30)

    # ── 工具方法 ─────────────────────────────────────────────────────

    def _sd_api_url(self) -> str:
        return self.config.get("sd_url", "http://127.0.0.1:7860").rstrip("/")

    def _auth(self) -> aiohttp.BasicAuth | None:
        raw = (self.config.get("api_auth") or "").strip()
        if ":" in raw:
            user, _, pwd = raw.partition(":")
            return aiohttp.BasicAuth(user, pwd)
        return None

    async def _check_sd_online(self) -> tuple[bool, str]:
        """检查 SD WebUI 是否在线，返回 (是否在线, 消息)。"""
        try:
            sess = await self._get_session()
            async with sess.get(f"{self._sd_api_url()}/sdapi/v1/sd-models", auth=self._auth(), timeout=5) as resp:
                if resp.status == 401:
                    return False, "SD WebUI API 认证失败，请检查 api_auth 配置的用户名和密码是否正确"
                if resp.status == 403:
                    return False, "SD WebUI API 权限不足，请检查 api_auth 配置"
                if resp.status != 200:
                    return False, f"SD WebUI 返回异常状态码 HTTP {resp.status}"
                return True, f"SD WebUI 运行正常 (HTTP {resp.status})"
        except asyncio.TimeoutError:
            return False, "连接超时，请确认 SD WebUI 已启动"
        except aiohttp.ClientConnectorError as e:
            return False, f"无法连接 SD WebUI: {e}"
        except Exception as e:
            return False, f"检查失败: {e}"

    async def _check_sd_version(self) -> str:
        """探测 SD WebUI API 版本信息。"""
        sess = await self._get_session()
        try:
            # 尝试获取启动信息
            async with sess.get(
                f"{self._sd_api_url()}/sdapi/v1/cmd-flags",
                auth=self._auth(),
                timeout=5,
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    # 部分版本返回的是字典，取键值
                    version_info = data if isinstance(data, dict) else {}
                    # 尝试提取可能包含版本信息的字段
                    for key in ("version", "generation_time", "sd_version", "sd_model_hash"):
                        if key in version_info:
                            return f"SD WebUI 版本信息: {key}={version_info[key]}"
                    return "SD WebUI 已连接（cmd-flags 端点可用）"
                return f"SD WebUI 已连接（cmd-flags 返回 HTTP {resp.status}）"
        except Exception as e:
            logger.debug(f"[SDWebUI] 版本信息探测失败: {e}")
            return "SD WebUI 已连接（版本信息不可用）"

    def _detect_image_size(self, image_bytes: bytes) -> tuple[int, int] | None:
        """检测图片的原始尺寸。"""
        if not HAS_PIL:
            return None
        try:
            img = Image.open(io.BytesIO(image_bytes))
            return img.size
        except Exception as e:
            logger.warning(f"[SDWebUI] 图片尺寸检测失败: {e}")
            return None

    def _save_to_temp(self, img_bytes: bytes, prefix: str = "sd") -> Path:
        """将图片字节写入 temp 目录，返回文件路径。图片保留至用户手动清理。"""
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        path = self.temp_dir / f"{prefix}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}.png"
        try:
            path.write_bytes(img_bytes)
        except Exception as e:
            logger.warning(f"[SDWebUI] 写入 temp 失败: {e}")
        return path

    async def _txt2img(self, prompt: str, negative_prompt: str = "",
                        steps: int = 30, width: int = 768, height: int = 768,
                        sampler: str = "DPM++ 2M SDE Karras", cfg_scale: float = 4.0,
                        batch_size: int = 1,
                        hr_fix: bool = True, hr_upscaler: str = "4x-AnimeSharp",
                        hr_scale: float = 2.0, hr_denoising: float = 0.35,
                        hr_steps: int = 12, hr_cfg_scale: float | None = None,
                        alwayson_scripts: dict | None = None,
                        seed: int | None = None,
                        scheduler: str | None = None) -> tuple[bool, list[str] | str]:
        """调用 SD API 文生图，返回 (成功?, base64图片列表 或 错误信息)。

        Args:
            alwayson_scripts: 透传给 SD API 的 alwayson 脚本参数（如 Forge Couple 分区）。
            seed: 固定种子；None 表示随机。
            scheduler: 采样调度器（如 "karras" / "beta"）；None 用 SD 当前设置。
        """
        _start = time.monotonic()
        if not negative_prompt:
            # LLM 未提供负面提示词时，使用 lora_models.json 中的参考作为兜底
            try:
                from .llm_tools import _load_lora_config
                lora_cfg = _load_lora_config()
                negative_prompt = lora_cfg.get("negative_prompt_reference", "") or ""
            except Exception:
                negative_prompt = ""
            if not negative_prompt:
                logger.warning("[SDWebUI] 未提供负面提示词，且 lora_models.json 中无 negative_prompt_reference")
        logger.info(f"[SDWebUI] txt2img negative_prompt长度={len(negative_prompt)}")

        payload = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "steps": steps,
            "width": width,
            "height": height,
            "sampler_name": sampler,
            "cfg_scale": cfg_scale,
            "batch_size": batch_size,
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if scheduler:
            payload["scheduler"] = scheduler
        if alwayson_scripts:
            payload["alwayson_scripts"] = alwayson_scripts

        # P18: 仅在启用 Hires.fix 时发送相关参数
        if hr_fix:
            payload["enable_hr"] = True
            payload["hr_upscaler"] = hr_upscaler
            payload["hr_scale"] = hr_scale
            payload["denoising_strength"] = hr_denoising
            payload["hr_second_pass_steps"] = hr_steps
            if hr_cfg_scale is not None:
                payload["hr_cfg_scale"] = hr_cfg_scale

        # Forge-Neo: 当底模为 Anima 类时，确保 forge_additional_modules 已正确设置。
        # 通过 API 的 set_config 设置 forge_additional_modules 时，Forge 会调用
        # modules_change → refresh_model_loading_parameters，更新 forge_loading_parameters
        # 并设置 need_global_unload=True。下次生图时 forge_model_reload 会比较
        # forge_hash 与 str(forge_loading_parameters)，若不同则重载模型（带新 modules）。
        #
        # 注意：不能在 modules 已正确时"先清空再设回"——这会导致 forge_loading_parameters
        # 先变空再变回原值，最终 forge_hash == current_hash（不重载，just_reloaded=False），
        # 但 need_global_unload=True，于是 manage_model_and_prompt_cache 会 unload 所有模型
        # 却不重载，导致 p.sd_model 指向已卸载的模型 → 输出黑图。
        # 因此，modules 已正确时直接跳过，仅在值不符时才设置。
        anima_modules = await self._get_anima_modules()
        if anima_modules:
            ok_opt, opt_data = await self._call_sd_api_get("/sdapi/v1/options")
            if ok_opt and isinstance(opt_data, dict):
                current_m: list = opt_data.get("forge_additional_modules") or []
                current_basenames = {
                    os.path.basename(m) if ("\\" in m or "/" in m) else m
                    for m in current_m if isinstance(m, str)
                }
                needed_basenames = set(anima_modules)
                if current_basenames != needed_basenames:
                    # 模块列表不符 → 设置为目标值，触发 modules_change → 模型重载
                    logger.info(f"[SDWebUI] 设置 Anima 模块: {anima_modules}")
                    await self._call_sd_api_post(
                        "/sdapi/v1/options", {"forge_additional_modules": anima_modules}
                    )
                    logger.info(f"[SDWebUI] Anima 模块准备完成: {anima_modules}")
                else:
                    # 模块已正确，无需操作。模型若已带此 modules 加载则直接复用；
                    # 若未带此 modules 加载（forge_hash 不匹配），生图时会自动重载。
                    logger.info(f"[SDWebUI] Anima 模块已正确设置，跳过: {anima_modules}")

        sess = await self._get_session()
        timeout_val = self._get_timeout()
        try:
            async with self._generate_lock:  # P5: 并发控制
                async with sess.post(
                    f"{self._sd_api_url()}/sdapi/v1/txt2img",
                    json=payload,
                    auth=self._auth(),
                    timeout=timeout_val,
                ) as resp:
                    elapsed = time.monotonic() - _start
                    if resp.status != 200:
                        body = await resp.text()
                        logger.error(f"[SDWebUI] txt2img 失败 | HTTP {resp.status} | 耗时={elapsed:.1f}s | 响应体={body}")  # P16: 完整日志
                        # P19: 认证错误检测
                        if resp.status == 401:
                            return False, "API 认证失败，请检查 api_auth 配置"
                        if resp.status == 403:
                            return False, "API 权限不足"
                        return False, f"SD 返回错误 (HTTP {resp.status}): {body[:300]}"
                    data = await resp.json()
                    images = data.get("images", [])
                    if not images:
                        logger.warning(f"[SDWebUI] txt2img 返回空图片列表 | 耗时={elapsed:.1f}s")
                        return False, "SD 未返回图片数据"
                    hr_info = f" | hr_fix={'Y' if hr_fix else 'N'}"
                    if hr_fix:
                        hr_info += f" | hr_up={hr_upscaler} | hr_scale={hr_scale}x | hr_denoise={hr_denoising} | hr_steps={hr_steps}"
                        if hr_cfg_scale is not None:
                            hr_info += f" | hr_cfg={hr_cfg_scale}"
                    logger.info(f"[SDWebUI] txt2img 成功 | size={width}x{height} | steps={steps} | sampler={sampler}{hr_info} | 耗时={elapsed:.1f}s")
                    return True, images
        except asyncio.TimeoutError:
            logger.error(f"[SDWebUI] txt2img 超时（{timeout_val} 秒）")
            return False, f"生图超时（{timeout_val} 秒），请尝试减少步数或降低图片尺寸，或使用 /sd timeout 增加超时时间"
        except aiohttp.ClientConnectorError as e:
            logger.error(f"[SDWebUI] txt2img 连接失败: {e}")
            return False, f"无法连接 SD: {e}"
        except Exception as e:
            logger.error(f"[SDWebUI] txt2img 异常: {e}")
            return False, f"生图异常: {e}"

    async def _img2img(self, prompt: str, init_image_b64: str,
                        negative_prompt: str = "",
                        steps: int = 30, width: int | None = None, height: int | None = None,
                        sampler: str = "DPM++ 2M SDE Karras", cfg_scale: float = 4.0,
                        denoising_strength: float = 0.75,
                        mask_b64: str | None = None,
                        inpaint_full_res: bool = True,
                        inpaint_padding: int = 32,
                        mask_blur: int = 8,
                        inpainting_fill: int = 1,
                        inpaint_invert: bool = False,
                        resize_mode: int = 0,
                        include_init_images: bool = False,
                        alwayson_scripts: dict | None = None,
                        seed: int | None = None,
                        scheduler: str | None = None) -> tuple[bool, list[str] | str]:
        """调用 SD API 图生图（支持 mask 局部重绘）。

        Args:
            width/height: None 时自动跟随 init 图尺寸（旧实现固定发 768×768 会把大图缩小）。
            mask_b64: 白色为重绘区域的 PNG base64；给了就进入 inpaint 模式。
            inpaint_full_res: True=只重绘 mask 的 bbox（细节更好，换人更彻底）。
            inpaint_padding: bbox 外扩像素；字段名必须是 inpaint_full_res_padding。
            inpainting_fill: 0=fill 1=original 2=latent noise 3=latent nothing。
        """
        _start = time.monotonic()
        if not negative_prompt:
            try:
                from .llm_tools import _load_lora_config
                lora_cfg = _load_lora_config()
                negative_prompt = lora_cfg.get("negative_prompt_reference", "") or ""
            except Exception:
                negative_prompt = ""
            if not negative_prompt:
                logger.warning("[SDWebUI] 未提供负面提示词，且 lora_models.json 中无 negative_prompt_reference")
        logger.info(f"[SDWebUI] img2img negative_prompt长度={len(negative_prompt)}")

        payload = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "init_images": [init_image_b64],
            "steps": steps,
            "sampler_name": sampler,
            "cfg_scale": cfg_scale,
            "denoising_strength": denoising_strength,
        }
        # 尺寸：显式给了就用，否则跟随 init 图（否则大图会被缩成 768×768）
        _w, _h = width, height
        if not _w or not _h:
            try:
                import base64 as _b64
                from io import BytesIO as _BIO
                from PIL import Image as _Img
                _raw = _b64.b64decode(init_image_b64.split(",")[-1])
                with _Img.open(_BIO(_raw)) as _im:
                    _w, _h = _im.size
            except Exception as e:
                logger.debug(f"[SDWebUI] 读取 init 尺寸失败，回落 768×768: {e}")
                _w, _h = (_w or 768), (_h or 768)
        payload["width"], payload["height"] = int(_w), int(_h)

        if mask_b64:
            payload["mask"] = mask_b64
            payload["inpaint_full_res"] = bool(inpaint_full_res)
            payload["inpaint_full_res_padding"] = int(inpaint_padding)
            payload["mask_blur"] = int(mask_blur)
            payload["inpainting_fill"] = int(inpainting_fill)
            payload["inpainting_mask_invert"] = 1 if inpaint_invert else 0
            payload["resize_mode"] = int(resize_mode)
            payload["include_init_images"] = bool(include_init_images)
        if seed is not None:
            payload["seed"] = int(seed)
        if scheduler:
            payload["scheduler"] = scheduler
        if alwayson_scripts:
            payload["alwayson_scripts"] = alwayson_scripts

        sess = await self._get_session()
        timeout_val = self._get_timeout()
        try:
            async with self._generate_lock:  # P5: 并发控制
                async with sess.post(
                    f"{self._sd_api_url()}/sdapi/v1/img2img",
                    json=payload,
                    auth=self._auth(),
                    timeout=timeout_val,
                ) as resp:
                    elapsed = time.monotonic() - _start
                    if resp.status != 200:
                        body = await resp.text()
                        logger.error(f"[SDWebUI] img2img 失败 | HTTP {resp.status} | 耗时={elapsed:.1f}s | 响应体={body}")  # P16: 完整日志
                        if resp.status == 401:
                            return False, "API 认证失败，请检查 api_auth 配置"
                        if resp.status == 403:
                            return False, "API 权限不足"
                        return False, f"SD 返回错误 (HTTP {resp.status}): {body[:300]}"
                    data = await resp.json()
                    images = data.get("images", [])
                    if not images:
                        logger.warning(f"[SDWebUI] img2img 返回空图片列表 | 耗时={elapsed:.1f}s")
                        return False, "SD 未返回图片数据"
                    logger.info(f"[SDWebUI] img2img 成功 | size={width}x{height} | steps={steps} | sampler={sampler} | denoising={denoising_strength} | 耗时={elapsed:.1f}s")
                    return True, images
        except asyncio.TimeoutError:
            logger.error(f"[SDWebUI] img2img 超时（{timeout_val} 秒）")
            return False, f"图生图超时（{timeout_val} 秒），或使用 /sd timeout 增加超时时间"
        except aiohttp.ClientConnectorError as e:
            logger.error(f"[SDWebUI] img2img 连接失败: {e}")
            return False, f"无法连接 SD: {e}"
        except Exception as e:
            logger.error(f"[SDWebUI] img2img 异常: {e}")
            return False, f"生图异常: {e}"

    # ── 双角色同图（Forge Couple 分区 / 两段式重绘）────────────────────

    async def _sd_scripts(self, refresh: bool = False) -> dict:
        """读取 SD 的可用 alwayson 脚本清单（缓存 5 分钟）。"""
        now = time.time()
        cache = getattr(self, "_sd_scripts_cache", None)
        if not refresh and cache and now - cache.get("ts", 0) < 300:
            return cache.get("data") or {}
        try:
            ok, data = await self._call_sd_api_get("/sdapi/v1/scripts")
        except Exception:
            ok, data = False, None
        out = data if (ok and isinstance(data, dict)) else {}
        self._sd_scripts_cache = {"ts": now, "data": out}
        return out

    async def _has_forge_couple(self) -> bool:
        """SD 是否加载了 Forge Couple 分区扩展（脚本注册名是小写 'forge couple'）。"""
        data = await self._sd_scripts()
        names = [str(n).lower() for n in (data.get("txt2img") or [])]
        return any("forge couple" in n for n in names)

    def _character_meta(self, name: str, prefer_family: str = "") -> dict | None:
        """按角色名 / 文件名找元数据。

        Args:
            name: 角色名，或 ``character/xxx.json`` / ``illustrious_eika.safetensors`` 这类文件名。
            prefer_family: 同名角色可能同时有 anima 与 illustrious 两份，优先取该家族的那份。

        Returns:
            角色元数据 dict；找不到返回 None。
        """
        char_dir = self.lora_dir / "character"
        if not char_dir.exists():
            return None
        key = str(name or "").strip()
        if not key:
            return None
        low = key.lower()
        entries: list[dict] = []
        for fp in sorted(char_dir.glob("*.json")):
            if fp.name == "index.json":
                continue
            try:
                cfg = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(cfg, dict):
                cfg["_json"] = fp.name
                entries.append(cfg)
        if not entries:
            return None
        # ① 文件名精确命中（唯一键，彻底避开重名歧义）
        for cfg in entries:
            fname = str(cfg.get("filename") or "").lower()
            if low in (fname, str(cfg.get("_json") or "").lower(), fname.rsplit(".", 1)[0]):
                return cfg
        # ② 名字匹配：收齐所有候选，按家族偏好 / 有无该家族版本排序
        want = str(prefer_family or "").lower()
        cands = []
        for cfg in entries:
            names = [str(cfg.get("name") or ""), str(cfg.get("_json") or "").rsplit(".", 1)[0]]
            names += [str(x) for x in ((cfg.get("names") or {}).get("cn") or [])]
            names += [str(x) for x in ((cfg.get("names") or {}).get("en") or [])]
            lows = [n.lower() for n in names if n]
            if low in lows:
                cands.append(cfg)
            elif any(low in n or n in low for n in lows):
                cands.append(cfg)
        if not cands:
            return None
        if want:
            for cfg in cands:
                if _base_family(cfg.get("base_type") or "") == want:
                    return cfg
            logger.warning(f"[SDWebUI] 角色 {name} 没有 {want} 版 LoRA，已跳过（避免跨底模错配）"
                           f" 现有={[c.get('base_type') for c in cands]}")
            return None
        return cands[0]

    @staticmethod
    def _character_base_trigger(cfg: dict) -> str:
        """取角色的基础触发 token（只用于展示/兜底）。

        新格式下 `trigger_word` 已并入 outfits：以第一个 outfit 触发串的首段为准；
        旧数据（还有 trigger_word 字段）作为最后兜底。
        """
        ch = (cfg.get("characters") or [{}])[0] if cfg.get("characters") else {}
        if not isinstance(ch, dict):
            ch = {}
        for o in (ch.get("outfits") or []):
            if isinstance(o, dict):
                t = str(o.get("trigger") or "").strip()
                if t:
                    return t.split(",")[0].strip()
        return str(ch.get("trigger_word") or "").strip()

    @staticmethod
    def _character_lora_prompt(cfg: dict, outfit: str | None = None) -> str:
        """角色元数据 → 区域提示词：`<lora:stem:weight>, 服装触发串`。

        不指定服装时**必须用第一个 outfit 的完整触发串**（默认服装），
        不能只给裸 token —— 后者往往没有服装描述，会画错衣服
        （2026-10-31 实测：安魂曲被画成蓝卫衣）。
        """
        fname = str(cfg.get("filename") or "")
        stem = fname.rsplit(".", 1)[0] if fname else ""
        weight = cfg.get("strength") or 1.0
        head = f"<lora:{stem}:{weight}>" if stem else ""
        chars = cfg.get("characters") or [{}]
        ch = chars[0] if chars and isinstance(chars[0], dict) else {}
        outs = [o for o in (ch.get("outfits") or []) if isinstance(o, dict)]
        picked = None
        if outfit:
            o_low = str(outfit).lower()
            for it in outs:
                nm = str(it.get("name") or "").lower()
                if nm and (o_low in nm or nm in o_low):
                    picked = it
                    break
        if picked is None and outs:
            picked = outs[0]
        body = str((picked or {}).get("trigger") or "") or SdWebuiPlugin._character_base_trigger(cfg)
        # 裸括号会被 SD 当成权重语法吃掉（如 typhoeus (arknights) → 权重 1.05 的 typhoeus），
        # 但作者自己的权重写法 `(garter_straps:1.1)` 必须保留原样 —— 所以只转义
        # 「不含 :数字」的裸括号；已经转义过的（\(...\)）也不重复处理。
        body = re.sub(r"(?<!\\)\((?![^()]*:\s*\d)", r"\\(", body)
        body = re.sub(r"(?<!\\)\)", r"\\)", body)
        return ", ".join(x for x in (head, body) if x)

    @staticmethod
    def _side_mask_b64(w: int, h: int, side: str = "left", frac: float = 0.46) -> str:
        """生成一侧矩形 mask（白=重绘）并返回 base64 PNG。

        Args:
            w: 画布宽；h: 画布高。
            side: left/right/top/bottom —— 要重绘的那一侧。
            frac: 覆盖比例（0.46 表示该侧 46% 宽度）。
        """
        import base64 as _b64
        from io import BytesIO as _BIO
        from PIL import Image as _Img, ImageDraw as _Draw
        img = _Img.new("L", (int(w), int(h)), 0)
        d = _Draw.Draw(img)
        f = max(0.05, min(0.95, float(frac)))
        s = (side or "left").lower()
        if s == "right":
            d.rectangle([int(w * (1 - f)), 0, w, h], fill=255)
        elif s == "top":
            d.rectangle([0, 0, w, int(h * f)], fill=255)
        elif s == "bottom":
            d.rectangle([0, int(h * (1 - f)), w, h], fill=255)
        else:
            d.rectangle([0, 0, int(w * f), h], fill=255)
        buf = _BIO()
        img.save(buf, format="PNG")
        return _b64.b64encode(buf.getvalue()).decode()

    async def _txt2img_regional(self, scene_prompt: str, regions: list[dict],
                                direction: str = "Horizontal",
                                background: str = "First Line",
                                background_weight: float = 0.5,
                                **txt2img_kwargs) -> tuple[bool, list[str] | str]:
        """用 Forge Couple 分区提示一次生成多角色图（仅 Illustrious/SDXL 系实测有效）。

        Args:
            scene_prompt: 全局场景（作为第 1 行；background='First Line' 时不计入分区）。
            regions: [{"prompt": "该角色独有提示词"}]，每个元素一个分区。
            direction: Horizontal / Vertical。
            background: 'First Line' / 'Last Line' / 'None'。

        Returns:
            (成功?, base64 图列表 或 错误信息)
        """
        if not regions:
            return False, "分区模式至少需要一个区域"
        # background='First Line' → 第 1 行是全局场景，之后每行一个分区；
        # background='None'      → 每一行就是一个分区（场景需要各自写进行内）。
        region_lines = [str(r.get("prompt") or "").strip() for r in regions]
        if (background or "First Line") != "None" and str(scene_prompt or "").strip():
            lines = [str(scene_prompt).strip()] + region_lines
        else:
            lines = region_lines
        prompt = "\n".join(x for x in lines)
        # 关键：Forge 只有在 prompt 含 extra network 时才会调用 extra_networks.activate()，
        # 而 Forge Couple 的解析钩子挂在那条链上 —— 没有 LoRA 标签时整个扩展静默失效。
        if "<lora:" not in prompt.lower():
            logger.warning("[SDWebUI] 分区模式 prompt 没有 LoRA 标签，Forge Couple 将不会生效")
        args = [
            True, False, "Basic", "\\n", direction or "Horizontal",
            background or "First Line", float(background_weight), None, "{ }", False, True,
            None, None, None, None, None, None,
        ]
        return await self._txt2img(prompt=prompt,
                                   alwayson_scripts={"forge couple": {"args": args}},
                                   **txt2img_kwargs)

    async def _two_pass_characters(self, scene_prompt: str,
                                   char_a: dict, char_b: dict,
                                   contact: str = "none",
                                   denoise: float | None = None,
                                   width: int = 1216, height: int = 832,
                                   steps: int = 26, sampler: str | None = None,
                                   scheduler: str | None = None,
                                   cfg_scale: float = 4.0,
                                   negative_prompt: str = "",
                                   seed: int | None = None) -> tuple[bool, dict | str]:
        """两段式：txt2img 出双人构图 → mask 重绘一侧换成第二个角色（架构无关，Anima 也可用）。

        Args:
            char_a: {"meta": 角色元数据, "outfit": 服装名或 None, "prompt": 额外描述}
            char_b: 同上；默认画在右侧、被第二段重绘。
            contact: none / holding_hands / hug / arms_linked / hand_on_shoulder / lean
                —— 决定 mask 边界（接触点尽量留在不重绘侧）与重绘幅度。

        Returns:
            (成功?, {"pass1", "final", "prompt_a", "prompt_b", "elapsed", ...} 或错误串)
        """
        policy = {
            "none": (0.46, 0.75),
            "holding_hands": (0.54, 0.75),
            "hug": (0.54, 0.65),
            "arms_linked": (0.54, 0.65),
            "hand_on_shoulder": (0.54, 0.70),
            "lean": (0.54, 0.70),
        }
        frac, dflt_den = policy.get(str(contact or "none").lower(), policy["none"])
        den = float(denoise if denoise is not None else dflt_den)
        contact_txt = {
            "none": "",
            "holding_hands": "holding hands, hands clasped together, hand in hand",
            "hug": "hugging, arms around each other, bodies touching",
            "arms_linked": "arms linked, arm in arm",
            "hand_on_shoulder": "one hand on the other's shoulder",
            "lean": "leaning on each other, shoulder to shoulder",
        }.get(str(contact or "none").lower(), "")

        meta_a = char_a.get("meta") or {}
        meta_b = char_b.get("meta") or {}
        pa = self._character_lora_prompt(meta_a, char_a.get("outfit"))
        pb = self._character_lora_prompt(meta_b, char_b.get("outfit"))
        if not sampler:
            gd = await self._gen_defaults()
            sampler = str(gd.get("sampler") or "DPM++ 2M SDE Karras")

        scene = str(scene_prompt or "").strip() or "plain white studio background, full body, wide shot, headroom"
        p1 = ", ".join(x for x in (
            "masterpiece, best quality, 2girls, two girls standing side by side facing viewer",
            contact_txt, scene, pa, str(char_a.get("prompt") or "").strip(),
            "the girl on the right looks different from the girl on the left",
        ) if x)
        p2 = ", ".join(x for x in (
            "masterpiece, best quality, 1girl", pb, str(char_b.get("prompt") or "").strip(),
            (contact_txt + " with the girl on her left") if contact_txt else "", scene,
        ) if x)

        t0 = time.monotonic()
        ok1, res1 = await self._txt2img(
            prompt=p1, negative_prompt=negative_prompt, steps=steps,
            width=width, height=height, sampler=sampler, cfg_scale=cfg_scale,
            hr_fix=False, seed=seed, scheduler=scheduler)
        if not ok1:
            return False, f"第一段失败：{res1}"
        pass1 = res1[0] if isinstance(res1, list) and res1 else ""
        if not pass1:
            return False, "第一段没有返回图片"

        mask = self._side_mask_b64(width, height, side="right", frac=frac)
        ok2, res2 = await self._img2img(
            prompt=p2, init_image_b64=pass1, negative_prompt=negative_prompt,
            steps=steps, width=width, height=height, sampler=sampler, cfg_scale=cfg_scale,
            denoising_strength=den, mask_b64=mask, inpaint_full_res=True,
            inpaint_padding=32, mask_blur=8, inpainting_fill=1, seed=seed,
            scheduler=scheduler,
            alwayson_scripts=({"soft inpainting": {"args": [True, 1.0, 1.0, 32.0, 0.1, 1.0, 0.5]}}
                              if den <= 0.70 else None))
        if not ok2:
            return False, f"第二段失败：{res2}"
        final = res2[0] if isinstance(res2, list) and res2 else ""
        return True, {
            "pass1": pass1, "final": final, "prompt_a": p1, "prompt_b": p2,
            "elapsed": round(time.monotonic() - t0, 1), "denoise": den,
            "mask_frac": frac, "strategy": "two_pass",
        }

    async def _current_base_family(self) -> str:
        """判断当前加载底模的家族。

        不能只看文件名：如 ``miaomiaoAnimeReality_ani11`` 里没有 "anima" 字样。
        先按文件名去 base 索引/详情 JSON 里匹配 ``model_type``，匹配不到才退回文件名推断。

        Returns:
            归一后的家族名（sdxl / anima / sd1 / flux …），取不到时返回空串。
        """
        cur = ""
        try:
            ok, opt = await self._call_sd_api_get("/sdapi/v1/options")
            cur = str((opt or {}).get("sd_model_checkpoint") or "") if ok else ""
        except Exception:
            cur = ""
        if not cur:
            return ""
        key = self._clean_checkpoint_key(cur)
        base_dir = self.lora_dir / "base"
        try:
            idx = json.loads((base_dir / "index.json").read_text(encoding="utf-8"))
        except Exception:
            idx = []
        for ent in idx if isinstance(idx, list) else []:
            if not isinstance(ent, dict):
                continue
            fname = str(ent.get("filename") or "")
            if fname and self._clean_checkpoint_key(fname) == key:
                return _base_family(ent.get("model_type") or ent.get("base_type") or "")
        if base_dir.exists():
            for fp in sorted(base_dir.glob("*.json")):
                if fp.name == "index.json":
                    continue
                try:
                    cfg = json.loads(fp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(cfg, dict):
                    continue
                if self._clean_checkpoint_key(str(cfg.get("filename") or "")) == key:
                    return _base_family(cfg.get("model_type") or "")
        return _base_family(cur)

    async def _apply_vae_for_family(self, family: str) -> str:
        """切底模后按家族设置 VAE（Anima 必须 qwen_image_vae；SDXL 用 Automatic）。

        不同家族的 VAE 不通用，切底模不换 VAE 会出偏色/糊图（2026-10-31 实测遗留 bug）。

        Args:
            family: _base_family() 归一后的家族名（sdxl / anima / sd1 / flux …）。

        Returns:
            实际设置的 VAE 名（空串代表 Automatic）。
        """
        want = "qwen_image_vae.safetensors" if family == "anima" else ""
        try:
            ok, cur = await self._call_sd_api_get("/sdapi/v1/options")
            cur_vae = str((cur or {}).get("sd_vae") or "") if ok else ""
            if cur_vae == want:
                return want
            ok2, msg = await self._call_sd_api_post("/sdapi/v1/options", {"sd_vae": want})
            if ok2:
                self._oplog(f"VAE 已按底模家族切换：{cur_vae or 'Automatic'} → {want or 'Automatic'}")
            else:
                logger.warning(f"[SDWebUI] 设置 VAE 失败: {msg}")
            return want
        except Exception as e:
            logger.debug(f"[SDWebUI] 设置 VAE 异常: {e}")
            return ""

    async def _draw_pipeline(self, content: str, base_model: str = "",
                             hires: bool | None = None, characters=None,
                             contact: str = "none", strategy: str = "",
                             denoise: float | None = None,
                             on_progress=None) -> dict:
        """写手 → 生图 的完整链路（sd_draw 工具与 WebUI 双人测试共用）。

        流程：写手 agent 出结构化参数 → 必要时切底模 → 单角色走 txt2img /
        双角色走分区（Forge Couple）或两段式 → 返回图片与元信息。

        Args:
            content: 自然语言需求。
            base_model: 指定底模（空=沿用当前）。
            hires: 是否开 hires；None 读配置 draw_default_hires。
            characters: 指定角色（1 个=单角色，2 个=双人同图）。
            contact: 接触动作（双人有效）。
            strategy: auto/regional/two_pass，空则读配置 draw_two_shot_mode。
            denoise: 两段式第二段重绘幅度（None=按 contact 策略）。

        Returns:
            {"ok": bool, "image": b64, "pass1": b64|None, "plan": dict,
             "elapsed": float, "cached": bool, "error": str|None}
        """
        from . import prompt_writer

        hires_flag = bool(self.config.get("draw_default_hires", True)) if hires is None else bool(hires)
        chars_in = characters
        if isinstance(chars_in, str):
            chars_in = [chars_in]

        # ── 防重画：相同需求在冷却期内直接复用上次结果 ──
        sig = json.dumps([str(content or "")[:400], str(base_model or ""), hires_flag,
                          chars_in or [], str(contact or "none"), str(strategy or "")],
                         ensure_ascii=False, sort_keys=True)
        cooldown = int(self.config.get("draw_cooldown_s", 20) or 20)
        last = getattr(self, "_draw_last", None)
        if last and last.get("sig") == sig and time.time() - last.get("ts", 0) < cooldown:
            out = dict(last.get("result") or {})
            out["cached"] = True
            logger.info("[SDWebUI] sd_draw 命中冷却缓存，直接返回上次结果")
            return out

        t0 = time.monotonic()
        # 把“当前正在用的底模”一并告诉写手：它据此挑同族 LoRA（用户指定底模时不改底模）
        _cur_base = ""
        try:
            ok_opt0, opt0 = await self._call_sd_api_get("/sdapi/v1/options")
            _cur_base = str((opt0 or {}).get("sd_model_checkpoint") or "") if ok_opt0 else ""
        except Exception:
            _cur_base = ""
        _target_base = str(base_model or _cur_base).strip()
        logger.info(f"[SDWebUI] 写手底模上下文: 当前={_cur_base or '?'} | 目标={_target_base or '?'}")
        _cur_fam = await self._current_base_family()
        plan = await prompt_writer.write_prompt(
            self, content, base_model=base_model, hires=hires_flag,
            characters=chars_in, contact=contact, current_base=_target_base,
            current_family=_cur_fam)
        if not plan.get("ok"):
            return {"ok": False, "refused": bool(plan.get("refused")),
                    "error": plan.get("error") or "写手失败",
                    "missing": plan.get("missing") or {}, "plan": plan}

        # ── 切底模（写手给的与当前不同才切）──
        # 用户没指定底模 → 沿用 sfn 当前加载的（不调用切换 API）；
        # 写手即使在 plan 里给了 base_model 也不采纳（2026-11-01 用户口径）。
        want_base = str(plan.get("base_model") or "") if str(base_model or "").strip() else ""
        if plan.get("base_model") and not want_base:
            logger.info(f"[SDWebUI] 未指定底模，忽略写手建议的 {plan.get('base_model')!r}（沿用当前）")
        switched = ""
        if want_base:
            try:
                ok_opt, opt = await self._call_sd_api_get("/sdapi/v1/options")
                cur = str((opt or {}).get("sd_model_checkpoint") or "") if ok_opt else ""
                if Path(want_base).stem.lower() not in cur.lower():
                    ok_sw, msg_sw = await self._switch_checkpoint(want_base)
                    switched = msg_sw[:120]
                    if ok_sw:
                        # 家族变了必须同步 VAE（Anima↔SDXL 的 VAE 不通用）
                        await self._apply_vae_for_family(str(plan.get("base_family") or ""))
                    else:
                        self._oplog(f"底模切换失败（沿用当前）：{msg_sw}", "warn")
            except Exception as e:
                logger.debug(f"[SDWebUI] 切底模失败: {e}")

        # 写手已完成，接下来向 sfn 请求生图 —— 通知调用方（sd_draw 用它发进度消息）
        if on_progress:
            try:
                await on_progress("🎨 正在生图…")
            except Exception:
                pass

        chars = plan.get("characters") or []
        w, h = int(plan.get("width") or 1216), int(plan.get("height") or 832)
        negative = plan.get("negative_prompt") or ""
        scene = plan.get("scene") or ""
        contact_v = str(plan.get("contact") or contact or "none")

        # 采样参数：跟随当前底模推荐值
        gd = await self._gen_defaults()
        steps = int(gd.get("steps") or 26)
        sampler = str(gd.get("sampler") or "DPM++ 2M SDE Karras")
        cfg = float(gd.get("cfg_scale") or 4.0)

        mode = (strategy or str(self.config.get("draw_two_shot_mode") or "auto")).lower()
        img_b64, pass1_b64, used = "", None, ""

        if len(chars) >= 2:
            a, b = chars[0], chars[1]
            fam = str(plan.get("base_family") or "")
            can_regional = False
            if mode != "two_pass" and fam in ("", "sdxl"):
                can_regional = await self._has_forge_couple()
            if mode == "regional":
                can_regional = can_regional or await self._has_forge_couple()

            if can_regional:
                used = "regional"
                _pf = str(plan.get("base_family") or "") or await self._current_base_family()
                meta_a = self._character_meta(a.get("filename") or a.get("name"), _pf) or {}
                meta_b = self._character_meta(b.get("filename") or b.get("name"), _pf) or {}
                contact_txt = {
                    "holding_hands": "holding hands, hand in hand",
                    "hug": "hugging, bodies touching",
                    "arms_linked": "arms linked",
                    "hand_on_shoulder": "one hand on the other's shoulder",
                    "lean": "leaning on each other",
                }.get(contact_v, "")
                line_a = ", ".join(x for x in (
                    scene, "2girls", contact_txt,
                    self._character_lora_prompt(meta_a, a.get("outfit")), a.get("prompt")) if x)
                line_b = ", ".join(x for x in (
                    scene, "2girls", contact_txt,
                    self._character_lora_prompt(meta_b, b.get("outfit")), b.get("prompt")) if x)
                logger.info(f"[SDWebUI] 分区 LoRA: A={line_a[:60]!r} B={line_b[:60]!r}")
                ok, res = await self._txt2img_regional(
                    "", [{"prompt": line_a}, {"prompt": line_b}],
                    direction="Horizontal", background="None",
                    negative_prompt=negative, steps=steps, width=w, height=h,
                    sampler=sampler, cfg_scale=cfg, hr_fix=hires_flag)
                if not ok:
                    logger.warning(f"[SDWebUI] 分区模式失败，回退两段式：{res}")
                    used = ""
                else:
                    img_b64 = res[0] if isinstance(res, list) and res else ""
            if used != "regional":
                used = "two_pass"
                ok, data = await self._two_pass_characters(
                    scene,
                    {"meta": self._character_meta(a.get("filename") or a.get("name"),
                                                  str(plan.get("base_family") or "")) or {},
                     "outfit": a.get("outfit"), "prompt": a.get("prompt")},
                    {"meta": self._character_meta(b.get("filename") or b.get("name"),
                                                  str(plan.get("base_family") or "")) or {},
                     "outfit": b.get("outfit"), "prompt": b.get("prompt")},
                    contact=contact_v, denoise=denoise, width=w, height=h,
                    steps=steps, sampler=sampler, cfg_scale=cfg,
                    negative_prompt=negative)
                if not ok:
                    return {"ok": False, "error": str(data), "plan": plan,
                            "elapsed": round(time.monotonic() - t0, 1)}
                img_b64 = data.get("final") or ""
                pass1_b64 = data.get("pass1")
        else:
            used = "txt2img"
            tag = ""
            _prefer = str(plan.get("base_family") or "") or await self._current_base_family()
            if chars:
                tag = self._character_lora_prompt(
                    self._character_meta(chars[0].get("filename") or chars[0].get("name"),
                                         _prefer) or {},
                    chars[0].get("outfit"))
            logger.info(f"[SDWebUI] 单角色 LoRA 段: {tag[:140] or '(无)'} | prefer={_prefer or '?'}")
            prompt = ", ".join(x for x in (
                plan.get("prompt") or "", plan.get("scene") or "", tag) if x)
            ok, res = await self._txt2img(
                prompt=prompt, negative_prompt=negative, steps=steps,
                width=max(512, min(1536, w if len(chars) < 2 else w)),
                height=max(512, min(1536, h)),
                sampler=sampler, cfg_scale=cfg, hr_fix=hires_flag)
            if not ok:
                return {"ok": False, "error": str(res), "plan": plan,
                        "elapsed": round(time.monotonic() - t0, 1)}
            img_b64 = res[0] if isinstance(res, list) and res else ""

        if not img_b64:
            return {"ok": False, "error": "没有拿到图片数据", "plan": plan,
                    "elapsed": round(time.monotonic() - t0, 1)}

        out = {
            "ok": True, "image": img_b64, "pass1": pass1_b64,
            "strategy": used, "plan": plan, "switched_base": switched,
            "elapsed": round(time.monotonic() - t0, 1), "cached": False, "error": None,
        }
        self._draw_last = {"ts": time.time(), "sig": sig, "result": out}
        self._oplog(f"sd_draw 完成：策略={used} 底模={plan.get('base_name') or '当前'} "
                    f"角色={[c.get('name') for c in chars]} 耗时={out['elapsed']}s")
        return out

    # ── SD 进程管理 ──────────────────────────────────────────────────

    async def _start_sd_process(self, on_status=None) -> str:
        """启动 SD WebUI 作为子进程（API-only 模式）。
        支持三种版本：Forge-Neo、旧版 Forge、原版 SD。
        on_status: 可选的回调函数，用于报告进度消息。
        """
        stderr_task = None
        sd_path = (self.config.get("sd_path") or "").strip()
        if not sd_path:
            return "未配置 sd_path，无法自动启动 SD WebUI"
        sd_dir = Path(sd_path)
        if not sd_dir.exists():
            return f"SD 路径不存在: {sd_path}"
        if self._sd_process and self._sd_process.returncode is None:
            return "SD WebUI 已在运行中"

        # ── 版本检测 ──────────────────────────────────────────────
        # 检测顺序：Forge-Neo → 旧版 Forge → 原版 SD
        is_forge_neo = (sd_dir / "backend" / "diffusion_engine" / "base.py").exists()
        is_old_forge = (sd_dir / "system" / "python" / "python.exe").exists()

        if is_forge_neo:
            variant = "Forge-Neo"
            launch_py = sd_dir / "launch.py"
            model_dirs = [
                sd_dir / "models" / "Stable-diffusion",
                sd_dir / "models" / "Stable-diffusion" / "checkpoints",
            ]
            conda_env = (self.config.get("sd_conda_env") or "").strip()
            cwd = str(sd_dir)
        elif is_old_forge:
            variant = "Forge"
            launch_py = sd_dir / "webui" / "launch.py"
            model_dirs = [sd_dir / "webui" / "models" / "Stable-diffusion"]
            cwd = str(sd_dir / "webui")
        else:
            variant = "原版 SD"
            launch_py = sd_dir / "launch.py"
            model_dirs = [sd_dir / "models" / "Stable-diffusion"]
            cwd = str(sd_dir)

        # 检查是否有模型文件（仅警告，不阻塞启动）
        has_model = False
        for md in model_dirs:
            if md.exists() and (list(md.glob("*.safetensors")) + list(md.glob("*.ckpt"))):
                has_model = True
                break
        if not has_model:
            logger.warning(
                f"[SDWebUI] 未找到模型文件！请将 .safetensors 或 .ckpt 模型放入 "
                f"{' 或 '.join(str(d) for d in model_dirs)}"
            )

        # ── 构建启动命令 ──────────────────────────────────────────
        env = None
        cmd_args = []

        if is_forge_neo:
            # Forge-Neo：使用 Conda 环境或系统 Python
            if conda_env:
                # 解析 conda 可执行文件全路径，参数列表直接传递避免 shell 注入；
                # miniconda 下 conda 为 .bat，需经 cmd /c 调用
                conda_exe = shutil.which("conda")
                if not conda_exe:
                    return "未找到 conda 可执行文件，请检查 PATH 或清空 sd_conda_env 配置改用系统 Python"
                if conda_exe.lower().endswith(".bat"):
                    cmd_args = ["cmd", "/c", conda_exe, "run", "-n", conda_env, "python",
                                str(launch_py), "--nowebui", "--api", "--port", "7860"]
                else:
                    cmd_args = [conda_exe, "run", "-n", conda_env, "python",
                                str(launch_py), "--nowebui", "--api", "--port", "7860"]
            else:
                python_exe = sys.executable
                cmd_args = [python_exe, str(launch_py),
                            "--nowebui", "--api", "--port", "7860"]
        elif is_old_forge:
            # 旧版 Forge：使用自带 Python
            forge_python = sd_dir / "system" / "python" / "python.exe"
            forge_system_dir = sd_dir / "system"
            python_dir = forge_system_dir / "python"
            python_bin_dir = python_dir / "Scripts"
            git_bin_dir = forge_system_dir / "git" / "bin"
            certifi_path = python_dir / "Lib" / "site-packages" / "certifi" / "cacert.pem"
            env = os.environ.copy()
            env["PATH"] = f"{python_dir};{python_bin_dir};{git_bin_dir};{env.get('PATH', '')}"
            env["SKIP_VENV"] = "1"
            env["PYTHON"] = str(forge_python)
            env["TRANSFORMERS_CACHE"] = str(forge_system_dir / "transformers-cache")
            if certifi_path.exists():
                env["SSL_CERT_FILE"] = str(certifi_path)
                env["REQUESTS_CA_BUNDLE"] = str(certifi_path)
            cmd_args = [str(forge_python), str(launch_py),
                        "--nowebui", "--api", "--port", "7860"]
        else:
            # 原版 SD：尝试 venv 或系统 Python
            venv_python = sd_dir / "venv" / "Scripts" / "python.exe"
            python_exe = str(venv_python) if venv_python.exists() else sys.executable
            cmd_args = [python_exe, str(launch_py),
                        "--nowebui", "--api", "--port", "7860"]

        # ── 启动进程 ──────────────────────────────────────────────
        try:
            if on_status:
                await on_status(f"正在启动 {variant} 进程...")
            self._sd_process = await asyncio.create_subprocess_exec(
                *cmd_args,
                cwd=cwd,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            # 后台收集 stderr
            stderr_collected = []

            async def _collect_stderr():
                try:
                    data = await asyncio.wait_for(self._sd_process.stderr.read(), timeout=120)
                    stderr_collected.append(data.decode("utf-8", errors="replace"))
                except asyncio.TimeoutError:
                    pass

            stderr_task = asyncio.create_task(_collect_stderr())

            if on_status:
                await on_status(f"{variant} 进程已启动 (PID: {self._sd_process.pid})，正在等待 API 就绪...")

            # 循环等待：每 3 秒检查一次，最长等 60 秒（forge-neo 首次启动需要安装依赖）
            for i in range(20):
                await asyncio.sleep(3)
                if self._sd_process.returncode is not None:
                    stderr = stderr_collected[0] if stderr_collected else ""
                    if not stderr and hasattr(self._sd_process, 'stderr') and self._sd_process.stderr:
                        try:
                            remaining = await self._sd_process.stderr.read()
                            stderr = remaining.decode("utf-8", errors="replace")
                        except Exception:
                            pass
                    return (
                        f"{variant} 进程启动后异常退出 (PID: {self._sd_process.pid}, 退出码: {self._sd_process.returncode})\n"
                        f"错误信息: {stderr or '无错误输出'}"
                    )
                ok, _ = await self._check_sd_online()
                if ok:
                    version_info = await self._check_sd_version()
                    logger.info(f"[SDWebUI] {version_info}")
                    if on_status:
                        await on_status(f"{variant} API 已就绪 ✓")
                    return f"SD WebUI 进程已启动 (PID: {self._sd_process.pid})，API 就绪"

            return f"SD WebUI 进程可能仍在启动中 (PID: {self._sd_process.pid})，请稍后使用 /sd status 检查"
        except Exception as e:
            return f"启动 SD 进程失败: {e}"
        finally:
            if stderr_task is not None and not stderr_task.done():
                stderr_task.cancel()
                try:
                    await asyncio.wait_for(stderr_task, timeout=2)
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    pass

    async def _stop_sd_process(self) -> str:
        """停止 SD WebUI 子进程。"""
        if self._sd_process and self._sd_process.returncode is None:
            self._sd_process.terminate()
            try:
                await asyncio.wait_for(self._sd_process.wait(), timeout=10)
            except asyncio.TimeoutError:
                self._sd_process.kill()
            # P11: 关闭 stderr 管道
            if hasattr(self._sd_process, 'stderr') and self._sd_process.stderr and not self._sd_process.stderr.closed:
                try:
                    self._sd_process.stderr.close()
                except Exception:
                    pass
            self._sd_process = None
            return "SD WebUI 已停止"
        return "SD WebUI 未在运行"

    async def _call_sd_api_get(self, endpoint: str) -> tuple[bool, any]:
        """通用 GET 请求 SD API。"""
        sess = await self._get_session()
        try:
            async with sess.get(
                f"{self._sd_api_url()}{endpoint}",
                auth=self._auth(),
                timeout=10,
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    logger.error(f"[SDWebUI] GET {endpoint} 失败 | HTTP {resp.status} | 响应体={body}")
                    return False, f"HTTP {resp.status}: {body[:200]}"
                data = await resp.json()
                return True, data
        except Exception as e:
            return False, str(e)

    async def _call_sd_api_post(self, endpoint: str, payload: dict) -> tuple[bool, any]:
        """通用 POST 请求 SD API。"""
        sess = await self._get_session()
        try:
            async with sess.post(
                f"{self._sd_api_url()}{endpoint}",
                json=payload,
                auth=self._auth(),
                timeout=15,
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    logger.error(f"[SDWebUI] POST {endpoint} 失败 | HTTP {resp.status} | 响应体={body}")
                    return False, f"HTTP {resp.status}: {body[:200]}"
                try:
                    data = await resp.json()
                    return True, data
                except Exception:
                    return False, "响应非 JSON"
        except Exception as e:
            return False, str(e)

    def _get_loras_list(self) -> list[dict]:
        """从 lora_models.json 读取 LoRA 列表。"""
        try:
            from .llm_tools import _load_lora_config
            config = _load_lora_config()
            style_loras = config.get("style_loras", [])
            character_loras = config.get("character_loras", [])
            return style_loras + character_loras
        except Exception as e:
            logger.warning(f"[SDWebUI] 读取 LoRA 列表失败: {e}")
            return []

    # ── 指令工具 ─────────────────────────────────────────────────────

    async def _show_models(self) -> str:
        """获取模型、LoRA、VAE 列表文本"""
        parts = []

        ok, data = await self._call_sd_api_get("/sdapi/v1/sd-models")
        if ok:
            lines = ["📦 Checkpoint 模型："]
            for m in sorted(data, key=lambda x: (x.get("title", x.get("model_name", "")) or "").lower()):
                title = m.get("title", m.get("model_name", "unknown"))
                lines.append(f"  - {title}")
            parts.append("\n".join(lines[:20]))
            if len(data) > 20:
                parts[-1] += f"\n  ...还有 {len(data) - 20} 个"
        else:
            ok2, data2 = await self._call_sd_api_get("/sdapi/v1/options")
            if ok2 and isinstance(data2, dict):
                current = data2.get("sd_model_checkpoint") or "未知"
                parts.append(f"📦 当前模型: {current}")
            else:
                parts.append(f"❌ 获取模型列表失败: {data}")

        loras = self._get_loras_list()
        if loras:
            vl = ["📎 LoRA 模型："]
            for m in sorted(loras, key=lambda x: ((x.get("tag") or x.get("name") or "")).lower()):
                name = m.get("name", "")
                tag = m.get("tag", "")
                desc = m.get("description", "")
                base_type = m.get("base_type", "")
                lora_type = m.get("lora_type", "")
                # 画风 LoRA（有 tag）：显示 tag — description
                if tag:
                    vl.append(f"  {tag} — {desc or name}")
                # 角色 LoRA（索引中无 tag）：显示中文名 [base_type]
                else:
                    bt_str = f" [{base_type}]" if base_type else ""
                    names = m.get("names", {})
                    cn_names = names.get("cn") or []
                    display_name = cn_names[0] if cn_names else name
                    vl.append(f"  {display_name}{bt_str}")
            parts.append("\n".join(vl))

        ok3, module_data = await self._call_sd_api_get("/sdapi/v1/sd-modules")
        if ok3 and module_data:
            vaes = [m for m in module_data if 'vae' in m.get('model_name', '').lower() or 'vae' in m.get('filename', '').lower()]
            if vaes:
                vl2 = ["🧩 VAE 列表："]
                for m in sorted(vaes, key=lambda x: (x.get('model_name', '') or '').lower())[:10]:
                    vl2.append(f"  - {m.get('model_name', 'unknown')}")
                parts.append("\n".join(vl2))
            text_encoders = [m for m in module_data if 'text_encoder' in m.get('model_name', '').lower() or 'text_encoder' in m.get('filename', '').lower()]
            if text_encoders:
                vl3 = ["📝 Text Encoder 列表："]
                for m in sorted(text_encoders, key=lambda x: (x.get('model_name', '') or '').lower())[:5]:
                    vl3.append(f"  - {m.get('model_name', 'unknown')}")
                parts.append("\n".join(vl3))

        return "\n\n".join(parts)

    # ============ 生图默认值解析（跟随当前底模的推荐参数）============

    @staticmethod
    def _clean_checkpoint_key(name: str) -> str:
        """底模标题归一化：去 [hash]、去扩展名、小写、只留字母数字。"""
        s = str(name or "").strip()
        s = re.sub(r"\s*\[[0-9a-fA-F]{6,}\]\s*$", "", s)      # 去掉 Forge 加的 [9d5a1e1393]
        s = re.sub(r"\.(safetensors|ckpt|pt|pth|bin)$", "", s, flags=re.I)
        return re.sub(r"[^a-z0-9]", "", s.lower())

    def _base_meta_for_checkpoint(self, checkpoint: str) -> dict | None:
        """按当前底模名找 lora/base 下的详细 JSON（含 recommended_settings）。"""
        key = self._clean_checkpoint_key(checkpoint)
        if not key:
            return None
        base_dir = self.lora_dir / "base"
        if not base_dir.exists():
            return None
        best: tuple[int, dict] | None = None
        for fp in sorted(base_dir.glob("*.json")):
            if fp.name == "index.json":
                continue
            try:
                cfg = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(cfg, dict):
                continue
            for cand in (cfg.get("filename"), cfg.get("name"), fp.stem):
                ck = self._clean_checkpoint_key(cand or "")
                if not ck:
                    continue
                if ck == key:
                    return cfg
                if len(ck) >= 6 and (ck in key or key in ck):
                    if best is None or len(ck) > best[0]:
                        best = (len(ck), cfg)
        return best[1] if best else None

    def _gen_defaults_cached(self) -> dict:
        """同步版默认值（注册 LLM 工具描述时用）；没解析过就给内置兜底。"""
        cache = getattr(self, "_gen_default_cache", None)
        if isinstance(cache, dict) and isinstance(cache.get("data"), dict):
            return dict(cache["data"])
        return dict(_GEN_FALLBACK)

    async def _gen_defaults(self, refresh: bool = False) -> dict:
        """算出生图默认参数：当前底模 recommended_settings > 家族尺寸 > 内置兜底。

        2026-10-24 起插件配置不再提供 default_steps/width/height/sampler/cfg_scale，
        因为每个底模的 base/*.json 里都有自己的一套推荐值，硬编码只会互相打架。
        """
        cache = getattr(self, "_gen_default_cache", None)
        if not refresh and isinstance(cache, dict) \
                and time.time() - cache.get("ts", 0) < 60:
            return dict(cache["data"])

        out = dict(_GEN_FALLBACK)

        checkpoint = ""
        try:
            ok, opt = await self._call_sd_api_get("/sdapi/v1/options")
            if ok and isinstance(opt, dict):
                checkpoint = str(opt.get("sd_model_checkpoint") or "").strip()
        except Exception as e:
            logger.debug(f"[SDWebUI] 取当前底模失败（按兜底参数继续）: {e}")

        meta = self._base_meta_for_checkpoint(checkpoint) if checkpoint else None
        if meta:
            settings = meta.get("recommended_settings") or {}
            if isinstance(settings, dict):
                for k in ("steps", "sampler", "cfg_scale", "width", "height", "clip_skip"):
                    v = settings.get(k)
                    if v not in (None, "", 0):
                        out[k] = v
            if out.get("clip_skip") in (None, ""):
                v = meta.get("clip_skip")
                if v not in (None, ""):
                    out["clip_skip"] = v
            # 家族尺寸：元数据没给宽高时按 model_type 猜
            family_key = self._clean_checkpoint_key(meta.get("model_type") or "")
            fam = next((k for k in _SIZE_BY_FAMILY if k and k in family_key), None)
            if fam:
                fw, fh = _SIZE_BY_FAMILY[fam]
                if not (meta.get("recommended_settings") or {}).get("width"):
                    out["width"] = fw
                if not (meta.get("recommended_settings") or {}).get("height"):
                    out["height"] = fh
        elif checkpoint:
            # 没有元数据：至少按文件名猜个家族尺寸
            ck = self._clean_checkpoint_key(checkpoint)
            fam = next((k for k in _SIZE_BY_FAMILY if k in ck), None)
            if fam:
                out["width"], out["height"] = _SIZE_BY_FAMILY[fam]

        self._gen_default_cache = {"ts": time.time(), "data": dict(out),
                                  "checkpoint": checkpoint,
                                  "meta_name": (meta or {}).get("name", "")}
        logger.info(f"[SDWebUI] 生图默认参数: {out}（底模={checkpoint or '未知'}，"
                    f"元数据={'命中 ' + str((meta or {}).get('name')) if meta else '无'}）")
        return out

    _OBSOLETE_GEN_KEYS = ("default_steps", "default_width", "default_height",
                          "default_sampler", "cfg_scale",
                          # 写手/AI 元信息模型改用 AstrBot Provider 下拉后，旧的 url/key/model 三键废弃
                          "draw_writer_base_url", "draw_writer_api_key", "draw_writer_model",
                          "ai_meta_base_url", "ai_meta_api_key", "ai_meta_model")

    def _drop_obsolete_config_keys(self) -> None:
        """删掉已废弃的配置键（生成默认值 + 写手模型的 url/key/model）。"""
        removed = []
        for k in self._OBSOLETE_GEN_KEYS:
            try:
                if k in self.config:
                    self.config.pop(k, None)
                    removed.append(k)
            except Exception:
                continue
        if removed:
            logger.info(f"[SDWebUI] 已移除废弃配置项: {', '.join(removed)}"
                        "（生图默认值改为跟随底模推荐参数）")
            self._persist_config()

    async def _get_current_model(self) -> dict:
        """获取当前 SD Forge Neo 加载的底模模型信息。
        返回结构化字典，包含模型名称、哈希、路径等属性。
        """
        result = {
            "loaded": False,
            "model_name": None,
            "hash": None,
            "sha256": None,
            "filename": None,
            "config": None,
            "error": None,
        }

        # 1. 获取当前选中的模型名（sd_model_checkpoint option）
        ok, options_data = await self._call_sd_api_get("/sdapi/v1/options")
        if not ok:
            result["error"] = f"获取 SD 选项失败: {options_data}"
            return result

        if not isinstance(options_data, dict):
            result["error"] = "SD API 返回的选项数据格式异常"
            return result

        current_checkpoint = options_data.get("sd_model_checkpoint", "").strip()
        if not current_checkpoint:
            result["error"] = "当前没有加载任何底模模型（sd_model_checkpoint 为空）"
            return result

        result["model_name"] = current_checkpoint

        # 2. 获取模型列表，匹配当前模型以获取更多属性（hash、config 等）
        ok, models_data = await self._call_sd_api_get("/sdapi/v1/sd-models")
        if not ok:
            # 如果无法获取模型列表，至少返回模型名
            result["loaded"] = True
            result["error"] = f"已获取模型名但无法获取详细属性: {models_data}"
            return result

        if not isinstance(models_data, list):
            result["loaded"] = True
            result["error"] = "模型列表数据格式异常，仅返回模型名"
            return result

        # 匹配当前模型
        matched = None
        for m in models_data:
            title = m.get("title", m.get("model_name", ""))
            if title == current_checkpoint:
                matched = m
                break

        if matched:
            result["loaded"] = True
            result["hash"] = matched.get("hash")
            result["sha256"] = matched.get("sha256")
            result["filename"] = matched.get("filename")
            result["config"] = matched.get("config")
        else:
            # 模型名在 options 中有但模型列表中找不到（可能已被删除）
            result["loaded"] = True
            result["error"] = f"模型 '{current_checkpoint}' 在模型列表中未找到（可能已被移除）"

        return result

    async def _get_model_config(self) -> dict:
        """获取完整模型配置，包括当前 Checkpoint、VAE、Text Encoder 状态。
        返回结构化字典。
        """
        result = {
            "online": False,
            "checkpoint": None,
            "vae": None,
            "text_encoder": None,
            "error": None,
        }

        ok, options_data = await self._call_sd_api_get("/sdapi/v1/options")
        if not ok:
            result["error"] = f"获取 SD 选项失败: {options_data}"
            return result

        if not isinstance(options_data, dict):
            result["error"] = "SD API 返回的选项数据格式异常"
            return result

        result["online"] = True
        result["checkpoint"] = options_data.get("sd_model_checkpoint", "").strip() or None

        # VAE: sd_vae 选项，可能为 "Automatic"（自动）、"None"（关闭）或具体 VAE 名称
        vae_val = options_data.get("sd_vae", "")
        result["vae"] = vae_val.strip() if vae_val else None

        # Text Encoder: 尝试多个可能的选项名（Forge-Neo / 原版 SD 可能不同）
        te_val = (
            options_data.get("sd_text_encoder")
            or options_data.get("forge_text_encoder")
            or options_data.get("text_encoder")
            or ""
        )
        if te_val:
            result["text_encoder"] = te_val.strip()
        else:
            # Forge-Neo: Text Encoder 通过 forge_additional_modules 管理，
            # 从中查找路径含 "text_encoder" 的模块（与 _set_forge_module 写入逻辑对称）
            result["text_encoder"] = await self._get_forge_text_encoder(options_data)

        return result

    async def _get_forge_text_encoder(self, options_data: dict | None = None) -> str | None:
        """从 forge_additional_modules 中查找当前已启用的 Text Encoder 模块。
        返回 model_name（用于显示），未找到则返回 None。
        """
        if not options_data:
            ok, options_data = await self._call_sd_api_get("/sdapi/v1/options")
            if not ok or not isinstance(options_data, dict):
                return None
        forge_modules = options_data.get("forge_additional_modules") or []
        if not forge_modules:
            return None

        ok_m, module_data = await self._call_sd_api_get("/sdapi/v1/sd-modules")
        if ok_m and isinstance(module_data, list):
            # basename(filename) -> model_name，用于显示
            path_map: dict[str, str] = {}
            # model_name -> filename(完整路径)，用于判断模块类型
            name_map: dict[str, str] = {}
            for m in module_data:
                mn = m.get("model_name", "")
                fn = m.get("filename", "")
                if not fn:
                    continue
                bn = os.path.basename(fn)
                if bn and bn not in path_map:
                    path_map[bn] = mn or bn
                if mn and mn not in name_map:
                    name_map[mn] = fn
            for mod in forge_modules:
                if not isinstance(mod, str) or not mod:
                    continue
                basename = os.path.basename(mod) if ("\\" in mod or "/" in mod) else mod
                full_path = name_map.get(basename) or name_map.get(mod) or mod
                if "text_encoder" in full_path.lower():
                    return path_map.get(basename) or basename
            return None

        # 回退：sd-modules 不可用时，直接按模块名判断
        for mod in forge_modules:
            if isinstance(mod, str) and "text_encoder" in mod.lower():
                return os.path.basename(mod) if ("\\" in mod or "/" in mod) else mod
        return None

    @staticmethod
    def _get_model_recommendations(model_name: str) -> str | None:
        """根据底模名称返回推荐的生图配置（LLM 提示用）。
        统一从 lora/base/index.json + lora/base/*.json 读取推荐参数。
        全名精确匹配：自动去掉 [hash] 和文件扩展名后与 index.name 比较。
        """
        if not model_name:
            return None

        # 提取纯模型名：去掉 [hash] 后缀和文件扩展名
        # 例如 "miaomiao3DHarem_animaLH3D10.safetensors [abc123]" -> "miaomiao3DHarem_animaLH3D10"
        clean_name = model_name.strip()
        if "[" in clean_name:
            clean_name = clean_name.split("[", 1)[0].strip()
        for ext in (".safetensors", ".ckpt", ".pt", ".pth", ".bin"):
            if clean_name.lower().endswith(ext):
                clean_name = clean_name[: -len(ext)]
                break
        clean_name_lower = clean_name.lower()

        try:
            plugin_dir = Path(__file__).parent
            index_path = plugin_dir / "lora" / "base" / "index.json"
            if not index_path.exists():
                return None
            index = json.loads(index_path.read_text(encoding="utf-8"))

            # 全名精确匹配（大小写不敏感）
            matched = None
            for entry in index:
                entry_name = (entry.get("name", "") or "").lower()
                if entry_name and entry_name == clean_name_lower:
                    matched = entry
                    break
            if not matched:
                return None

            # 优先读取 per-model 详细 JSON（含 recommended_settings），否则用索引条目
            cfg = matched
            model_file = matched.get("file", "")
            if model_file:
                model_path = plugin_dir / "lora" / "base" / model_file
                if model_path.exists():
                    cfg = json.loads(model_path.read_text(encoding="utf-8"))

            lines = [f"📋 检测到模型: {cfg.get('name', model_name)}"]
            desc = cfg.get("description", "")
            if desc:
                lines.append(f"  说明: {desc}")
            mtype = cfg.get("model_type", "")
            if mtype:
                lines.append(f"  类型: {mtype}")
            prefix = cfg.get("prompt_prefix", "")
            if prefix:
                lines.append(f"  📌 必须添加的前缀关键词: {prefix}")
            settings = cfg.get("recommended_settings", {})
            if settings:
                lines.append("  📌 推荐参数:")
                for k, v in settings.items():
                    lines.append(f"    • {k}: {v}")
            notes = cfg.get("prompt_notes", "")
            if notes:
                lines.append(f"  📌 提示: {notes}")
            return "\n".join(lines)
        except Exception:
            return None

    @staticmethod
    def _match_anima_te(checkpoint: str, module_dict: dict[str, str]) -> str | None:
        """根据底模名称匹配配套的 Anima Text Encoder 模块。
        checkpoint: 底模完整标题（可能含 [hash] 和扩展名），如 'waiANIMA_v10Base10.safetensors [9d5a1e1393]'
        module_dict: model_name -> filename 映射
        返回匹配的 model_name，未找到返回 None。
        """
        # 提取 stem：去掉 [hash] 和扩展名
        stem = checkpoint.strip()
        if "[" in stem:
            stem = stem.split("[", 1)[0].strip()
        for ext in (".safetensors", ".ckpt", ".pt", ".pth", ".bin"):
            if stem.lower().endswith(ext):
                stem = stem[: -len(ext)]
                break
        stem_lower = stem.lower()

        # 1. 精确匹配 {stem}_txt（如 waiANIMA_v10Base10 → waiANIMA_v10Base10_txt）
        target = f"{stem_lower}_txt"
        for mod_name in module_dict:
            if mod_name.lower() == target:
                return mod_name
        # 2. 前缀匹配：以 stem 开头且含 txt
        for mod_name in module_dict:
            mn = mod_name.lower()
            if mn.startswith(stem_lower) and "txt" in mn:
                return mod_name
        # 3. 回退：含 anima + txt（兜底，多 Anima 底模时可能不准）
        for mod_name in module_dict:
            mn = mod_name.lower()
            if "anima" in mn and "txt" in mn:
                return mod_name
        # 4. 再回退：text_encoder 目录下含 txt 或 anima
        for mod_name, fn in module_dict.items():
            fn_lower = fn.lower()
            if "text_encoder" in fn_lower and ("txt" in mod_name.lower() or "anima" in mod_name.lower()):
                return mod_name
        return None

    def _classify_model_type(self, checkpoint: str) -> str | None:
        """判断底模类别：返回 'anima' / 'illustrious' / None（其他类型）。

        判定顺序（2026-11-04 修）：
          1. **详细元数据** lora/base/*.json 的 model_type（按 filename/name/stem 命中）——
             这是唯一可靠依据：`miaomiaoAnimeReality_ani11` 名字里只有 "anime" 没有 "anima"，
             当初靠子串判定会把它误判成「其他」，Anima 的 VAE/TE 就不会被挂上；
          2. lora/base/index.json 的 model_type / base_type（name 或 filename 命中）；
          3. 名称关键词兜底（仅在元数据缺失时使用）。
        """
        if not checkpoint:
            return None
        clean = checkpoint.strip()
        if "[" in clean:
            clean = clean.split("[", 1)[0].strip()
        for ext in (".safetensors", ".ckpt", ".pt", ".pth", ".bin"):
            if clean.lower().endswith(ext):
                clean = clean[: -len(ext)]
                break
        clean_lower = clean.lower()

        def _from_type(mtype: str) -> str | None:
            m = str(mtype or "").lower()
            if "anima" in m:
                return "anima"
            if any(k in m for k in ("illustrious", "sdxl", "noobai", "pony")):
                return "illustrious"
            return None

        # 1. 详细元数据（filename 精确命中优先）
        try:
            cfg = self._base_meta_for_checkpoint(clean)
            if isinstance(cfg, dict):
                got = _from_type(cfg.get("model_type") or cfg.get("base_type") or "")
                if got:
                    return got
        except Exception:
            pass

        # 2. index.json（按 name 或 filename）
        try:
            index_path = self.lora_dir / "base" / "index.json"
            if index_path.exists():
                index = json.loads(index_path.read_text(encoding="utf-8"))
                key = self._clean_checkpoint_key(clean)
                for entry in index:
                    names = {
                        str(entry.get("name") or "").lower(),
                        str(entry.get("filename") or "").lower(),
                        self._clean_checkpoint_key(entry.get("filename") or ""),
                        self._clean_checkpoint_key(entry.get("name") or ""),
                    }
                    if clean_lower in names or (key and key in names):
                        got = _from_type(
                            entry.get("model_type") or entry.get("base_type") or "")
                        if got:
                            return got
        except Exception:
            pass

        # 3. 名称关键词回退
        if "anima" in clean_lower:
            return "anima"
        if "illustrious" in clean_lower:
            return "illustrious"
        return None

    async def _base_model_brief(self) -> str:
        """当前**实际加载**的底模简述，供 LLM 工具把「这张图用的底模」回传给模型。

        返回形如 `nyanyaHarem_anima29B10.safetensors（Anima · Civitai 3003061/3406835）`；
        拿不到当前模型时返回空串（调用方自行决定要不要省略这一行）。
        """
        try:
            info = await self._get_current_model()
        except Exception:
            return ""
        raw = str((info or {}).get("model_name") or "").strip()
        if not raw:
            return ""
        clean = raw.split("[", 1)[0].strip() or raw
        parts: list[str] = []
        fam = self._classify_model_type(clean) or ""
        fam_label = {"anima": "Anima", "illustrious": "Illustrious/SDXL"}.get(fam, "")
        if fam_label:
            parts.append(fam_label)
        try:
            cfg = self._base_meta_for_checkpoint(clean) or {}
            cv = cfg.get("civitai") or {}
            if cv.get("model_id"):
                ver = str(cv.get("version_id") or "")
                parts.append(f"Civitai {cv.get('model_id')}" + (f"/{ver}" if ver else ""))
        except Exception:
            pass
        return f"{clean}（{' · '.join(parts)}）" if parts else clean

    async def _get_anima_modules(self) -> list[str] | None:
        """查询当前底模是否为 Anima 类，若是则返回需要的 forge_additional_modules 列表。"""
        # 1. 获取当前 checkpoint
        ok, options_data = await self._call_sd_api_get("/sdapi/v1/options")
        if not ok or not isinstance(options_data, dict):
            return None
        checkpoint = options_data.get("sd_model_checkpoint", "") or ""
        # 用分类器（元数据优先）判定，别用子串：ani11 这类名字里没有 "anima"
        if self._classify_model_type(checkpoint) != "anima":
            return None

        # 2. 获取模块映射
        ok, module_data = await self._call_sd_api_get("/sdapi/v1/sd-modules")
        if not ok or not isinstance(module_data, list):
            return None
        module_dict = {
            m.get("model_name", ""): m.get("filename", "")
            for m in module_data if m.get("model_name") and m.get("filename")
        }

        needed = []

        # VAE: 先按该底模元数据的 vae.filename 找，找不到再回退 qwen_image_vae
        vae = self._meta_module_name(checkpoint, "vae", module_dict)
        if vae:
            needed.append(vae)
        else:
            for mod_name in module_dict:
                if "qwen_image_vae" in mod_name.lower():
                    needed.append(mod_name)
                    break
            else:
                for mod_name, fn in module_dict.items():
                    if "vae" in fn.lower() and "qwen" in fn.lower():
                        needed.append(mod_name)
                        break

        # TE: 先按元数据 text_encoder.filename（Anima 全系共用一份），再按名称匹配
        te = (self._meta_module_name(checkpoint, "text_encoder", module_dict)
              or self._match_anima_te(checkpoint, module_dict))
        if te:
            needed.append(te)

        return needed if needed else None

    def _meta_module_name(self, checkpoint: str, kind: str,
                          module_dict: dict[str, str]) -> str | None:
        """按底模元数据里的 text_encoder / vae 文件名，在 Forge 模块表里找对应模块名。

        2026-11-04：Anima 全系共用同一个 TE（waiANIMA_v10Base10_txt.safetensors），
        所以不能再靠「底模名 + _txt」去猜；元数据 text_encoder.filename 才是准的。
        """
        try:
            cfg = self._base_meta_for_checkpoint(checkpoint) or {}
        except Exception:
            cfg = {}
        blk = cfg.get(kind) if isinstance(cfg, dict) else None
        fname = str((blk or {}).get("filename") or "") if isinstance(blk, dict) else ""
        if not fname:
            return None
        want = fname.lower()

        def _base(path_like: str) -> str:
            return str(path_like or "").replace("/", "\\").split("\\")[-1].lower()

        # 1. 文件名完全一致（module_dict 的 value 是完整路径）
        for mod_name, fn in module_dict.items():
            if _base(fn) == want or mod_name.lower() == want:
                return mod_name
        # 2. 文件名主干包含（兼容不同命名/后缀）
        stem = want.rsplit(".", 1)[0]
        if stem:
            for mod_name, fn in module_dict.items():
                if stem in _base(fn):
                    return mod_name
        return None

    async def _set_forge_module(self, module_type: str, module_name: str, options_data: dict | None = None) -> tuple[bool, str]:
        """Forge-Neo: 通过 forge_additional_modules 设置 VAE 或 Text Encoder。
        module_type: 'vae' 或 'text_encoder'
        module_name: 模块名称、"Automatic"（自动）或 "None"（关闭）
        """
        # 1. 获取当前配置中的 forge_additional_modules
        if not options_data:
            ok, options_data = await self._call_sd_api_get("/sdapi/v1/options")
            if not ok or not isinstance(options_data, dict):
                return False, f"获取 SD 配置失败"
        current_modules_raw: list = options_data.get("forge_additional_modules") or []

        # 2. 获取模块列表（建立 model_name → full_path 映射）
        ok, module_data = await self._call_sd_api_get("/sdapi/v1/sd-modules")
        if not ok or not isinstance(module_data, list):
            return False, f"获取模块列表失败: {module_data}"
        module_dict: dict[str, str] = {
            m.get("model_name", ""): m.get("filename", "")
            for m in module_data if m.get("model_name") and m.get("filename")
        }

        # 3. 按路径关键字区分 VAE 和 Text Encoder
        path_indicator = "VAE" if module_type == "vae" else "text_encoder"
        label = "VAE" if module_type == "vae" else "Text Encoder"

        # 4. 过滤掉同一类型的旧模块，保留其他类型模块
        #    current_modules_raw 中可能是完整路径也可能是 basename
        kept_modules: list[str] = []
        for mod in current_modules_raw:
            if not isinstance(mod, str) or not mod:
                continue
            basename = os.path.basename(mod) if ("\\" in mod or "/" in mod) else mod
            full_path = module_dict.get(basename) or mod
            if path_indicator not in full_path:
                kept_modules.append(mod)

        # 5. 添加新模块（除非是 None / Automatic）
        if module_name not in ("None", "Automatic"):
            matched_path = module_dict.get(module_name)
            if matched_path:
                kept_modules.append(os.path.basename(matched_path))
            else:
                kept_modules.append(module_name)

        # 6. 去重
        seen: set[str] = set()
        final_modules: list[str] = []
        for m in kept_modules:
            if m not in seen:
                seen.add(m)
                final_modules.append(m)

        logger.info(f"[SDWebUI] 设置 {label}: {final_modules}")

        # 7. POST 到 SD API。即使返回 500（因模型重载失败），
        #    forge_additional_modules 选项在 modules_change 中已提前写入 shared.opts，
        #    下一次模型重载时会使用正确的模块。
        await self._call_sd_api_post(
            "/sdapi/v1/options", {"forge_additional_modules": final_modules}
        )
        # 忽略 POST 的返回码，因为选项已写入内存

        # 8. 回读验证：确认选项实际已写入
        ok3, verify_data = await self._call_sd_api_get("/sdapi/v1/options")
        if ok3 and isinstance(verify_data, dict):
            stored = verify_data.get("forge_additional_modules") or []
            # 如果存储的是 basename，检查 basename 是否匹配
            stored_basenames = {
                os.path.basename(m) if ("\\" in m or "/" in m) else m
                for m in stored if isinstance(m, str)
            }
            expected_basenames = {
                os.path.basename(m) if ("\\" in m or "/" in m) else m
                for m in final_modules if isinstance(m, str)
            }
            if not expected_basenames.issubset(stored_basenames):
                logger.warning(
                    f"[SDWebUI] {label} 设置验证失败: "
                    f"期望包含 {expected_basenames}, 实际 {stored_basenames}"
                )
                # 不返回失败，因为模块可能正在加载中

        status = "关闭" if module_name == "None" else ("自动" if module_name == "Automatic" else f"启用: {module_name}")
        logger.info(f"[SDWebUI] {label} 设置成功 (forge_additional_modules): {module_name}")
        return True, f"{label} 已{status}"

    async def _switch_checkpoint(self, model_title: str) -> tuple[bool, str]:
        """切换 Checkpoint 底模模型。
        model_title: 完整模型标题（如 'model.safetensors [abc123]'），
                     也可以是模型名的一部分进行模糊匹配。
        返回 (成功?, 消息)。
        """
        if not model_title or not model_title.strip():
            return False, "请提供要切换的模型名称"

        model_title = model_title.strip()
        logger.info(f"[SDWebUI] 切换 Checkpoint 请求: {model_title}")

        # 获取模型列表进行精确/模糊匹配
        ok, models_data = await self._call_sd_api_get("/sdapi/v1/sd-models")
        if not ok:
            return False, f"获取模型列表失败: {models_data}"

        if not isinstance(models_data, list) or not models_data:
            return False, "SD 没有可用的 Checkpoint 模型"

        # 尝试匹配模型
        matched = None
        # 精确匹配 title
        for m in models_data:
            title = m.get("title", m.get("model_name", ""))
            if title == model_title:
                matched = title
                break

        # 模糊匹配：包含关系
        if not matched:
            candidates = []
            for m in models_data:
                title = m.get("title", m.get("model_name", ""))
                if model_title.lower() in title.lower():
                    candidates.append(title)
            if len(candidates) == 1:
                matched = candidates[0]
            elif len(candidates) > 1:
                return False, f"找到多个匹配模型，请更精确指定:\n" + "\n".join(f"  - {c}" for c in candidates[:10])
            else:
                return False, f"未找到匹配 '{model_title}' 的模型。可用模型: /sd models"

        if not matched:
            return False, f"未找到模型: {model_title}"

        # 构建 payload（仅切换 checkpoint）
        payload = {"sd_model_checkpoint": matched}

        # 判断模型类别，自动管理 VAE / Text Encoder（仅处理 anima / illustrious）
        model_class = self._classify_model_type(matched)
        module_msg = ""  # 追加到返回消息中，告知 LLM 模块状态

        if model_class == "anima":
            # Forge-Neo: 检测此模型是否需要特定模块（VAE / Text Encoder）
            # 对于 Anima 类模型，必须同时设置 qwen_image_vae 和配套 TE，
            # 否则模型加载时会因缺少 VAE state dict 而失败。
            # 将 modules 与 checkpoint 放在同一个 POST 中发送，
            # 让 set_config 一次性处理所有变更再触发模型重载。
            ok_m, module_data = await self._call_sd_api_get("/sdapi/v1/sd-modules")
            if ok_m and isinstance(module_data, list):
                module_dict = {
                    m.get("model_name", ""): m.get("filename", "")
                    for m in module_data if m.get("model_name") and m.get("filename")
                }
                needed_modules = []
                # VAE：优先用该底模元数据的 vae.filename，找不到再回退 qwen_image_vae
                vae = self._meta_module_name(matched, "vae", module_dict)
                if vae:
                    needed_modules.append(vae)
                else:
                    for mod_name in module_dict:
                        if "qwen_image_vae" in mod_name.lower():
                            needed_modules.append(mod_name)
                            break
                    else:
                        for mod_name, fn in module_dict.items():
                            fn_lower = fn.lower()
                            if "vae" in fn_lower and "qwen" in fn_lower:
                                needed_modules.append(mod_name)
                                break

                # Text Encoder：优先用元数据 text_encoder.filename（Anima 全系共用一份）
                te = (self._meta_module_name(matched, "text_encoder", module_dict)
                      or self._match_anima_te(matched, module_dict))
                if te:
                    needed_modules.append(te)

                if needed_modules:
                    payload["forge_additional_modules"] = needed_modules
                    logger.info(
                        f"[SDWebUI] Anima 模型检测，自动附加模块: {needed_modules}"
                    )
                    module_msg = f"\n检测到 Anima 类底模，对应的 VAE 和 Text Encoder 已自动开启。"
                else:
                    logger.warning(f"[SDWebUI] Anima 模型未找到配套 VAE/Text Encoder 模块")
        elif model_class == "illustrious":
            # Illustrious 类模型：关闭 VAE / Text Encoder（移除 forge_additional_modules 中
            # 的 VAE 和 text_encoder 类型模块），避免其影响生成。
            ok_o, options_data = await self._call_sd_api_get("/sdapi/v1/options")
            ok_m, module_data = await self._call_sd_api_get("/sdapi/v1/sd-modules")
            if ok_o and isinstance(options_data, dict) and ok_m and isinstance(module_data, list):
                module_dict = {
                    m.get("model_name", ""): m.get("filename", "")
                    for m in module_data if m.get("model_name") and m.get("filename")
                }
                current_modules: list = options_data.get("forge_additional_modules") or []
                keep_modules = []
                removed = []
                for mod in current_modules:
                    if not isinstance(mod, str) or not mod:
                        keep_modules.append(mod)
                        continue
                    # 归一化为完整路径再判断类型（兼容 basename 形式）
                    basename = os.path.basename(mod) if ("\\" in mod or "/" in mod) else mod
                    full_path = module_dict.get(basename) or mod
                    full_lower = full_path.lower()
                    if "vae" in full_lower or "text_encoder" in full_lower:
                        removed.append(mod)
                    else:
                        keep_modules.append(mod)
                if removed:
                    payload["forge_additional_modules"] = keep_modules
                    logger.info(
                        f"[SDWebUI] Illustrious 模型检测，关闭 VAE/Text Encoder 模块: {removed}"
                    )
                    module_msg = f"\n检测到 Illustrious 类底模，VAE 和 Text Encoder 已关闭。"

        # 执行切换（可能包含模块，一次 POST 完成）
        ok, result = await self._call_sd_api_post("/sdapi/v1/options", payload)
        if not ok:
            return False, f"切换模型失败: {result}"

        logger.info(f"[SDWebUI] Checkpoint 切换成功: {matched}")
        if model_class == "anima":
            prompt_hint = "\n注意：Anima 类模型支持自然语言描述，prompt 中可以直接用自然语言描述画面，不必拘泥于 tag 标签格式。"
        elif model_class == "illustrious":
            prompt_hint = "\n注意：Illustrious 类模型不支持自然语言描述，prompt 必须使用英文 tag 标签（逗号分隔）格式，不要使用自然语言句子。"
        else:
            prompt_hint = ""
        return True, f"Checkpoint 已切换为: {matched}{module_msg}{prompt_hint}"

    async def _set_vae(self, vae_name: str) -> tuple[bool, str]:
        """设置 VAE 模型。
        vae_name: VAE 名称、"Auto"/"Automatic"（自动选择）、"None"/"off"（关闭）。
        返回 (成功?, 消息)。
        """
        vae_name = vae_name.strip()
        logger.info(f"[SDWebUI] VAE 设置请求: {vae_name}")

        # 处理特殊值
        vae_lower = vae_name.lower()
        if vae_lower in ("auto", "automatic"):
            vae_name = "Automatic"
        elif vae_lower in ("none", "off", "disable", "disabled"):
            vae_name = "None"
        else:
            # 尝试从模块列表中匹配 VAE 名称
            ok, module_data = await self._call_sd_api_get("/sdapi/v1/sd-modules")
            if ok and module_data:
                vaes = [m for m in module_data
                        if 'vae' in m.get('model_name', '').lower()
                        or 'vae' in m.get('filename', '').lower()]
                matched = None
                for v in vaes:
                    model_name = v.get("model_name", "")
                    if vae_lower == model_name.lower():
                        matched = model_name
                        break
                if not matched:
                    # 模糊匹配
                    candidates = [v.get("model_name", "") for v in vaes
                                  if vae_lower in v.get("model_name", "").lower()]
                    if len(candidates) == 1:
                        matched = candidates[0]
                    elif not candidates:
                        logger.warning(f"[SDWebUI] VAE '{vae_name}' 未在模块列表中找到，将尝试直接设置")
                    else:
                        pass  # 使用用户输入的原值尝试
                if matched:
                    vae_name = matched

        # 检测是否 Forge-Neo（使用 forge_additional_modules）
        ok_opt, options_data = await self._call_sd_api_get("/sdapi/v1/options")
        is_forge_neo = ok_opt and isinstance(options_data, dict) and "forge_additional_modules" in options_data

        if is_forge_neo:
            # Forge-Neo: 通过 forge_additional_modules 管理 VAE 和 TE
            # 不需要手动触发模型重载，set_config 中会自动处理
            return await self._set_forge_module("vae", vae_name, options_data)

        # 标准 SD: 直接设置 sd_vae 选项
        payload = {"sd_vae": vae_name}
        ok, result = await self._call_sd_api_post("/sdapi/v1/options", payload)
        if not ok:
            return False, f"设置 VAE 失败: {result}"

        # 回读验证：确认 SD 实际存储的值与我们设置的一致
        if ok_opt and isinstance(options_data, dict):
            current_vae = options_data.get("sd_vae", "")
            if current_vae != vae_name:
                logger.warning(
                    f"[SDWebUI] VAE 设置验证失败: "
                    f"期望 '{vae_name}', 实际 '{current_vae}'"
                )
                return (
                    False,
                    f"VAE 设置验证失败: SD 返回 '{current_vae}'，期望 '{vae_name}'。"
                    f"请检查 VAE 名称是否正确，或使用 /sd vae auto 启用自动选择。"
                )

        status = "关闭" if vae_name == "None" else ("自动" if vae_name == "Automatic" else f"启用: {vae_name}")
        logger.info(f"[SDWebUI] VAE 设置成功: {vae_name}")
        return True, f"VAE 已{status}"

    async def _set_text_encoder(self, te_name: str) -> tuple[bool, str]:
        """设置 Text Encoder 模型。
        te_name: Text Encoder 名称、"Auto"/"Automatic"（自动选择）、"None"/"off"（关闭）。
        返回 (成功?, 消息)。
        """
        te_name = te_name.strip()
        logger.info(f"[SDWebUI] Text Encoder 设置请求: {te_name}")

        # 处理特殊值
        te_lower = te_name.lower()
        if te_lower in ("auto", "automatic"):
            te_name = "Automatic"
        elif te_lower in ("none", "off", "disable", "disabled"):
            te_name = "None"
        else:
            # 尝试从模块列表中匹配 TE 名称
            ok, module_data = await self._call_sd_api_get("/sdapi/v1/sd-modules")
            if ok and module_data:
                tes = [m for m in module_data
                       if 'text_encoder' in m.get('model_name', '').lower()
                       or 'text_encoder' in m.get('filename', '').lower()]
                matched = None
                for t in tes:
                    model_name = t.get("model_name", "")
                    if te_lower == model_name.lower():
                        matched = model_name
                        break
                if not matched:
                    candidates = [t.get("model_name", "") for t in tes
                                  if te_lower in t.get("model_name", "").lower()]
                    if len(candidates) == 1:
                        matched = candidates[0]
                    elif not candidates:
                        logger.warning(f"[SDWebUI] Text Encoder '{te_name}' 未在模块列表中找到，将尝试直接设置")
                if matched:
                    te_name = matched

        # 探测正确的选项键名（Forge-Neo 可能使用不同键名）
        option_key = None
        ok, options_data = await self._call_sd_api_get("/sdapi/v1/options")
        if ok and isinstance(options_data, dict):
            for key in ("sd_text_encoder", "forge_text_encoder", "text_encoder"):
                if key in options_data:
                    option_key = key
                    break

        if not option_key:
            # Forge-Neo 等后端通过 forge_additional_modules 管理 TE
            return await self._set_forge_module("text_encoder", te_name, options_data)

        # 标准 SD: 直接设置 Text Encoder 选项
        payload = {option_key: te_name}
        ok, result = await self._call_sd_api_post("/sdapi/v1/options", payload)
        if not ok:
            return False, f"设置 Text Encoder 失败: {result}"

        # 回读验证：确认 SD 实际存储的值与我们设置的一致
        ok2, options_data2 = await self._call_sd_api_get("/sdapi/v1/options")
        if ok2 and isinstance(options_data2, dict):
            current_te = options_data2.get(option_key, "")
            if current_te != te_name:
                logger.warning(
                    f"[SDWebUI] Text Encoder 设置验证失败: "
                    f"期望 '{te_name}', 实际 '{current_te}'"
                )
                return (
                    False,
                    f"Text Encoder 设置验证失败: SD 返回 '{current_te}'，期望 '{te_name}'。"
                    f"请检查名称是否正确。"
                )

        status = "关闭" if te_name == "None" else ("自动" if te_name == "Automatic" else f"启用: {te_name}")
        logger.info(f"[SDWebUI] Text Encoder 设置成功 (key={option_key}): {te_name}")

        # 触发 checkpoint 重载，使 Text Encoder 立即生效
        current_ckpt = (
            options_data2.get("sd_model_checkpoint", "")
            if ok2 and isinstance(options_data2, dict)
            else ""
        )
        if current_ckpt:
            logger.info(f"[SDWebUI] 正在重载模型以应用 Text Encoder...")
            ok3, _ = await self._call_sd_api_post(
                "/sdapi/v1/options", {"sd_model_checkpoint": current_ckpt}
            )
            if ok3:
                logger.info(f"[SDWebUI] 模型重载完成，Text Encoder 已生效")
            else:
                logger.warning(f"[SDWebUI] 模型重载失败，Text Encoder 将在下次生图时生效")

        return True, f"Text Encoder 已{status}"

    async def _clean_cache(self) -> str:
        """清理 Forge-Neo 临时缓存目录及 AstrBot tool_images 目录。"""
        sd_path = (self.config.get("sd_path") or "").strip()
        cleaned = []

        # ── 清理 AstrBot data/temp/tool_images ──
        try:
            data_dir = Path(__file__).parent.parent  # plugins -> data
            tool_images_dir = data_dir / "temp" / "tool_images"
            if tool_images_dir.exists():
                count = 0
                for f in tool_images_dir.iterdir():
                    if f.is_file():
                        f.unlink(missing_ok=True)
                        count += 1
                    elif f.is_dir():
                        shutil.rmtree(f, ignore_errors=True)
                        count += 1
                if count > 0:
                    cleaned.append(f"tool_images/ ({count} 项)")
                    logger.info(f"[SDWebUI] 清理 tool_images: {count} 项")
        except Exception as e:
            logger.warning(f"[SDWebUI] 清理 tool_images 失败: {e}")

        if not sd_path:
            if cleaned:
                return f"已清理: {', '.join(cleaned)}"
            return "没有找到可清理的缓存目录"

        sd_dir = Path(sd_path)
        if not sd_dir.exists():
            if cleaned:
                return f"已清理: {', '.join(cleaned)}\nSD 路径不存在: {sd_path}"
            return f"SD 路径不存在: {sd_path}"

        # 清理 tmp 目录
        tmp_dir = sd_dir / "tmp"
        if tmp_dir.exists():
            try:
                count = 0
                for f in tmp_dir.iterdir():
                    if f.is_file():
                        f.unlink(missing_ok=True)
                        count += 1
                    elif f.is_dir():
                        shutil.rmtree(f, ignore_errors=True)
                        count += 1
                cleaned.append(f"tmp/ ({count} 项)")
            except Exception as e:
                logger.warning(f"[SDWebUI] 清理 tmp 失败: {e}")

        # 清理 Forge-Neo 的缓存目录
        cache_dirs = [
            sd_dir / "cache",
            self.temp_dir,  # 插件临时图片目录
        ]
        for cd in cache_dirs:
            if cd.exists():
                try:
                    shutil.rmtree(cd, ignore_errors=True)
                    cd.mkdir(parents=True, exist_ok=True)
                    cleaned.append(f"{cd.name}/")
                except Exception as e:
                    logger.warning(f"[SDWebUI] 清理 {cd} 失败: {e}")

        if not cleaned:
            return "没有找到可清理的缓存目录"
        return f"已清理: {', '.join(cleaned)}"

    @filter.command("sd")
    async def sd_command(self, event: AstrMessageEvent):
        """SD 生图统一命令：/sd <子命令> [参数]"""
        event.should_call_llm(False)

        # ── 解析子命令 ──────────────────────────────────────────
        # 使用 event.message_str 解析，兼容 AstrBot 的 /command 格式
        msg_parts = event.message_str.strip().split(maxsplit=1)
        if len(msg_parts) > 1:
            sub_parts = msg_parts[1].strip().split(maxsplit=1)
            sub = sub_parts[0].strip().lower()
            sub_text = msg_parts[1].strip()
        else:
            sub = ""
            sub_text = ""

        # ── help（无参数或 help）────────────────────────────────
        if not sub or sub in ("help", "h"):
            help_text = (
                "🎨 SD 生图插件命令列表：\n\n"
                "/sd img <prompt> — 文生图\n"
                "/sd img2img <prompt> — 图生图（需附带图片）\n"
                "/sd models — 查看 Checkpoint、LoRA、VAE 列表\n"
                "/sd config — 查看当前模型配置（底模/VAE/TE）\n"
                "/sd ckpt <名称> — 切换 Checkpoint 底模\n"
                "/sd vae <名称|auto|none> — 设置 VAE 模型\n"
                "/sd te <名称|auto|none> — 设置 Text Encoder\n"
                "/sd timeout [秒数] — 查看或设置生图超时时间（默认 180）\n"
                "/sd auth [on|off] — 查看或设置 LLM 生图工具是否仅限管理员调用\n"
                "/sd tone [soft|standard] — 查看或设置出图基调档位\n"
                "/sd status — 查看运行状态\n"
                "/sd start — 启动 SD WebUI 进程\n"
                "/sd stop — 停止 SD WebUI 进程\n"
                "/sd clear — 清理临时缓存\n"
                "/sd save [n] — 将第 n 张最新图片保存到本地（默认 n=1）\n"
                "/sd civ search <关键词> [页码] — 搜索 Civitai 模型\n"
                "/sd civ info <UID> — 获取 Civitai 模型详情\n"
                "/sd models list — 列出本地已有模型\n"
                "/sd models check — 检查本地模型是否有新版本\n"
                "/sd models scan — 扫描本地模型目录并写入索引\n"
                "/sd meta status — AI 元信息任务状态\n"
                "/sd meta run [base|character] — 启动 AI 元信息规格化任务\n"
                "/sd meta stop — 停止当前任务\n"
                "/sd meta ai — 查看 AI 元信息配置\n"
                "/sd help — 显示此帮助"
            )
            yield event.plain_result(help_text)
            return

        # ── status ──────────────────────────────────────────────
        if sub in ("status", "stat"):
            online, msg = await self._check_sd_online()
            if online:
                version_info = await self._check_sd_version()
                yield event.plain_result(f"✅ {msg}\n{version_info}")
            else:
                yield event.plain_result(f"❌ {msg}")
            return

        # ── models / model ─────────────────────────────────────
        if sub in ("models", "model", "list"):
            # 二级分派：/sd models list|check|scan（sub_text 是整串 "models check"，取 [1]）
            _mparts = sub_text.split(maxsplit=1)
            _m2 = _mparts[1].strip().lower() if len(_mparts) > 1 else ""
            if sub == "models" and _m2:
                if _m2.startswith("check"):
                    res = await self._check_updates_core()
                    if isinstance(res, dict) and res.get("error"):
                        yield event.plain_result(f"❌ {res['error']}")
                    else:
                        yield self._forward_msg(self._fmt_updates(res))
                    return
                if _m2.startswith("scan"):
                    items = await self._scan_local_models()
                    store = self._local_store_obj()
                    written = upsert_from_scan(store, items)
                    mark_missing(store)
                    store.save()          # 必须落盘：upsert/mark_missing 只改内存
                    yield self._forward_msg(self._fmt_scan(items, written))
                    return
                if not _m2.startswith("list"):
                    yield event.plain_result("用法：/sd models list|check|scan")
                    return
                # _m2 == "list"：落到下面走 _show_models（以前这里直接 return，导致静默无输出）
            result = await self._show_models()
            yield self._forward_msg(result)
            return
            return

        # ── start ───────────────────────────────────────────────
        if sub == "start":
            yield event.plain_result("正在启动 SD WebUI...")
            status_msgs = []
            async def on_status(msg: str):
                status_msgs.append(msg)
            result = await self._start_sd_process(on_status=on_status)
            for msg in status_msgs:
                yield event.plain_result(msg)
            yield event.plain_result(result)
            return

        # ── stop ────────────────────────────────────────────────
        if sub == "stop":
            result = await self._stop_sd_process()
            yield event.plain_result(result)
            return

        # ── clear ───────────────────────────────────────────────
        if sub == "clear":
            result = await self._clean_cache()
            yield event.plain_result(result)
            return

        # ── save ───────────────────────────────────────────────
        if sub == "save":
            try:
                n = int(sub_text.split(maxsplit=1)[1]) if len(sub_text.split(maxsplit=1)) > 1 else 1
            except ValueError:
                yield event.plain_result("❌ 请输入有效的数字序号")
                return
            if n < 1:
                yield event.plain_result("❌ 序号必须 ≥ 1")
                return

            temp_dir = self.temp_dir
            if not temp_dir.exists():
                yield event.plain_result("❌ temp 目录不存在，还没有生成过图片")
                return

            # 按修改时间从新到旧列出图片文件
            img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
            files = sorted(
                [f for f in temp_dir.iterdir() if f.is_file() and f.suffix.lower() in img_exts],
                key=lambda f: f.stat().st_mtime,
                reverse=True,
            )
            if not files:
                yield event.plain_result("❌ temp 目录中没有图片文件")
                return
            if n > len(files):
                yield event.plain_result(f"❌ 只有 {len(files)} 张图片，序号超出范围")
                return

            src = files[n - 1]
            # 用源文件的修改时间作为文件名（YYYYMMDD_HHMMSS）
            ts = datetime.fromtimestamp(src.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
            dst_name = f"{ts}{src.suffix}"
            save_dir = (self.config.get("save_dir", "") or "").strip()
            if save_dir:
                dst_dir = Path(save_dir)
            else:
                dst_dir = self.temp_dir / "sd_saved"
                logger.warning("[SDWebUI] 未配置 save_dir，图片将保存到临时目录 temp/sd_saved/，建议在配置中设置 save_dir")
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / dst_name

            # 处理重名：加 _1 _2 后缀
            counter = 1
            while dst.exists():
                dst = dst_dir / f"{ts}_{counter}{src.suffix}"
                counter += 1

            try:
                shutil.copy2(src, dst)
            except Exception as e:
                yield event.plain_result(f"❌ 保存失败: {e}")
                return

            yield event.plain_result(f"✅ 已保存第 {n} 张图片\n{dst.name}")
            return

        # ── config ──────────────────────────────────────────────
        if sub in ("config", "cfg"):
            config = await self._get_model_config()
            if not config.get("online"):
                yield event.plain_result(f"❌ 获取配置失败: {config.get('error', 'SD 未在线')}")
                return
            lines = ["⚙️ SD 模型配置状态：", ""]
            lines.append(f"Checkpoint (底模): {config['checkpoint'] or '未加载'}")
            vae = config.get("vae")
            vae_status = "自动" if vae == "Automatic" else ("已关闭" if vae == "None" else (vae or "未设置"))
            lines.append(f"VAE: {vae_status}")
            te = config.get("text_encoder")
            te_status = "自动" if te == "Automatic" else ("已关闭" if te == "None" else (te or "未设置/不支持"))
            lines.append(f"Text Encoder: {te_status}")
            yield event.plain_result("\n".join(lines))
            return

        # ── timeout（查看/设置生图超时）──────────────────────
        if sub == "timeout":
            _parts = sub_text.split(maxsplit=1)
            arg = _parts[1].strip() if len(_parts) > 1 else ""
            if not arg:
                # 查询当前超时
                current = self._get_timeout()
                yield event.plain_result(
                    f"⏱️ 当前生图超时时间: {current} 秒\n"
                    f"使用 /sd timeout <秒数> 修改（最小 30）"
                )
                return
            # 设置超时
            try:
                new_val = int(arg)
            except ValueError:
                yield event.plain_result("❌ 请输入有效的数字秒数，例如: /sd timeout 300")
                return
            if new_val < 30:
                yield event.plain_result("❌ 超时时间不能小于 30 秒")
                return
            old_val = self._get_timeout()
            self.config["timeout"] = new_val
            self._persist_config()
            # 关闭旧 session 以便下次请求使用新超时重建
            if self.session and not self.session.closed:
                try:
                    await self.session.close()
                except Exception:
                    pass
                self.session = None
            logger.info(f"[SDWebUI] 生图超时时间: {old_val}s → {new_val}s")
            yield event.plain_result(f"✅ 生图超时时间已设置为 {new_val} 秒（原 {old_val} 秒）")
            return

        # ── auth（查看/设置 LLM 生图工具管理员鉴权）────────────
        if sub in ("auth", "perm"):
            _parts = sub_text.split(maxsplit=1)
            arg = _parts[1].strip().lower() if len(_parts) > 1 else ""
            if not arg:
                cur = bool(self.config.get("tool_require_admin", True))
                yield event.plain_result(
                    f"🔒 LLM 生图工具管理员鉴权: {'开启' if cur else '关闭'}（非管理员{'不可' if cur else '可以'}调用）\n"
                    f"使用 /sd auth on 或 /sd auth off 修改"
                )
                return
            if arg in ("1", "true", "yes", "on", "开", "开启"):
                new_val = True
            elif arg in ("0", "false", "no", "off", "关", "关闭"):
                new_val = False
            else:
                yield event.plain_result("❌ 参数无效，请输入 on 或 off，例如: /sd auth on")
                return
            old_val = bool(self.config.get("tool_require_admin", True))
            self.config["tool_require_admin"] = new_val
            self._persist_config()
            logger.info(f"[SDWebUI] LLM 生图工具管理员鉴权: {old_val} → {new_val}")
            yield event.plain_result(
                f"✅ LLM 生图工具管理员鉴权已设置为 {'开启' if new_val else '关闭'}（原 {'开启' if old_val else '关闭'}）"
            )
            return

        # ── tone（出图基调档位：标准档 / 柔化档）────────────────
        if sub in ("tone", "vt"):
            _parts = sub_text.split(maxsplit=1)
            arg = _parts[1].strip().lower() if len(_parts) > 1 else ""
            if not arg or arg in ("status", "s", "?"):
                cur = visual_tone.is_active(self)
                _vis = "对 LLM 隐藏" if visual_tone.hidden_from_llm(self) else "对 LLM 可见"
                yield event.plain_result(
                    f"🎚️ 出图基调: {'柔化' if cur else '标准'}档"
                    f"（visual_tone={'soft' if cur else 'standard'}，{_vis}）\n"
                    f"柔化档生效时的三段动作：\n"
                    f"  1) sd_txt2img / sd_img2img 直连 prompt 按词表转换\n"
                    f"  2) sd_draw 写手产出的 plan tag 按词表转换\n"
                    f"  3) 回传 bot 的摘要做措辞柔化\n"
                    f"使用 /sd tone soft 或 /sd tone standard 修改"
                )
                return
            if arg in ("soft", "1", "true", "yes", "on", "柔化", "开", "开启"):
                new_val = True
            elif arg in ("standard", "std", "0", "false", "no", "off", "标准", "关", "关闭"):
                new_val = False
            else:
                yield event.plain_result(
                    "❌ 参数无效，请输入 soft 或 standard，例如: /sd tone soft")
                return
            # 档位私有化时只允许 AstrBot 管理员改（避免群友/bot 把它切回标准档）
            if visual_tone.hidden_from_llm(self):
                _chk = getattr(event, "is_admin", None)
                try:
                    _is_admin = bool(_chk()) if callable(_chk) else bool(_chk)
                except Exception:
                    _is_admin = False
                if not _is_admin:
                    yield event.plain_result(
                        "❌ 出图基调档位已托管，仅 AstrBot 管理员可修改"
                        "（用 /sd tone 可查看当前档位）")
                    return
            old_val = visual_tone.is_active(self)
            self.config[visual_tone.CONFIG_KEY] = new_val
            self._persist_config()
            _lbl = lambda v: "柔化" if v else "标准"  # noqa: E731
            logger.info(f"[SDWebUI] 出图基调档位: {_lbl(old_val)} → {_lbl(new_val)}")
            yield event.plain_result(
                f"✅ 出图基调已设置为 {_lbl(new_val)}档（原 {_lbl(old_val)}档）"
                + ("\n词表转换 + 摘要柔化 已上线" if new_val
                   else "\n已恢复标准基调")
            )
            return

        # ── ckpt / checkpoint（切换底模）──────────────────────
        if sub in ("ckpt", "checkpoint"):
            model_name = sub_text.split(maxsplit=1)[1].strip() if len(sub_text.split(maxsplit=1)) > 1 else ""
            if not model_name:
                yield event.plain_result("请提供模型名称，例如: /sd ckpt waiANIMA")
                return
            yield event.plain_result(f"正在切换 Checkpoint: {model_name[:60]}...")
            ok, msg = await self._switch_checkpoint(model_name)
            yield event.plain_result(("✅ " if ok else "❌ ") + msg)
            return

        # ── vae（设置 VAE）────────────────────────────────────
        if sub == "vae":
            _parts = sub_text.split(maxsplit=1)
            vae_name = _parts[1].strip() if len(_parts) > 1 else ""
            if not vae_name:
                yield event.plain_result("请提供 VAE 名称，例如: /sd vae auto 或 /sd vae None")
                return
            yield event.plain_result(f"正在设置 VAE: {vae_name}...")
            ok, msg = await self._set_vae(vae_name)
            yield event.plain_result(("✅ " if ok else "❌ ") + msg)
            return

        # ── te / textencoder（设置 Text Encoder）──────────────
        if sub in ("te", "textencoder"):
            te_name = sub_text.split(maxsplit=1)[1].strip() if len(sub_text.split(maxsplit=1)) > 1 else ""
            if not te_name:
                yield event.plain_result("请提供 Text Encoder 名称，例如: /sd te auto 或 /sd te None")
                return
            yield event.plain_result(f"正在设置 Text Encoder: {te_name}...")
            ok, msg = await self._set_text_encoder(te_name)
            yield event.plain_result(("✅ " if ok else "❌ ") + msg)
            return

        # ── img（文生图）────────────────────────────────────────
        if sub == "img":
            _parts = sub_text.split(maxsplit=1)
            prompt = _parts[1].strip() if len(_parts) > 1 else ""
            if not prompt:
                yield event.plain_result("请提供提示词，例如: /sd img cat in the sun")
                return

            yield event.plain_result(f"🎨 正在生成: {prompt[:60]}...")

            gd = await self._gen_defaults()
            ok, result = await self._txt2img(
                prompt=prompt,
                steps=gd["steps"],
                width=gd["width"],
                height=gd["height"],
                sampler=gd["sampler"],
                cfg_scale=gd["cfg_scale"],
                hr_fix=self.config.get("hr_fix_enabled", True),
                hr_upscaler=self.config.get("hr_upscaler", "4x-AnimeSharp"),
                hr_scale=self.config.get("hr_scale", 2.0),
                hr_denoising=self.config.get("hr_denoising_strength", 0.35),
                hr_steps=self.config.get("hr_steps", 12),
            )
            if not ok:
                yield event.plain_result(f"❌ 生图失败: {result}")
                return

            images_b64 = result
            if images_b64:
                img_data = base64.b64decode(images_b64[0])
                self._save_to_temp(img_data, prefix="sd")
                yield event.image_result(img_data)
            else:
                yield event.plain_result("❌ 未获取到图片数据")
            return

        # ── img2img（图生图）────────────────────────────────────
        if sub == "img2img":
            _parts = sub_text.split(maxsplit=1)
            prompt = _parts[1].strip() if len(_parts) > 1 else ""

            image_comp = None
            for comp in event.get_message():
                if hasattr(comp, "type") and comp.type == "image":
                    image_comp = comp
                    break
            if not image_comp:
                yield event.plain_result("请附带一张图片，例如发送图片时输入: /sd img2img <提示词>")
                return

            yield event.plain_result("🔄 正在图生图...")

            try:
                sess = await self._get_session()
                async with sess.get(image_comp.url, timeout=30) as resp:
                    img_bytes = await resp.read()
            except Exception as e:
                yield event.plain_result(f"❌ 图片下载失败: {e}")
                return

            init_b64 = base64.b64encode(img_bytes).decode("utf-8")

            img_size = self._detect_image_size(img_bytes)
            gd = await self._gen_defaults()
            if img_size:
                img_w, img_h = img_size
                logger.info(f"[SDWebUI] img2img 参考图原始尺寸: {img_w}x{img_h}")
            else:
                img_w = gd["width"]
                img_h = gd["height"]

            ok, result = await self._img2img(
                prompt=prompt,
                init_image_b64=init_b64,
                steps=gd["steps"],
                width=img_w,
                height=img_h,
                sampler=gd["sampler"],
                cfg_scale=gd["cfg_scale"],
            )
            if not ok:
                yield event.plain_result(f"❌ 图生图失败: {result}")
                return

            images_b64 = result
            if images_b64:
                img_data = base64.b64decode(images_b64[0])
                self._save_to_temp(img_data, prefix="sd_i2i")
                yield event.image_result(img_data)
            else:
                yield event.plain_result("❌ 未获取到图片数据")
            return

        # ── civ（Civitai 模型工具）──────────────────────────────
        if sub == "civ":
            from . import civitai_commands
            # sub_text = "civ search 流萤"，需要去掉 "civ" 前缀
            civ_args = sub_text.split(maxsplit=1)
            civ_sub_text = civ_args[1].strip() if len(civ_args) > 1 else ""
            result = await civitai_commands.handle_civitai_command(self, event, civ_sub_text)
            if result is not None:
                yield result
            return

        # ── fav（收藏夹联动）───────────────────────────────────
        if sub in ("fav", "favorite", "favorites"):
            yield event.plain_result("收藏夹已移除；本地模型请用 /sd models list / check / scan")
            return

        # ── meta（AI 元信息）────────────────────────────────────
        if sub in ("meta", "aimeta"):
            async for r in self._cmd_meta(event, sub_text):
                yield r
            return

        # ── 未知子命令：提示帮助 ────────────────────────────────
        yield event.plain_result(
            f"❌ 未知子命令: /sd {sub}\n"
            f"输入 /sd help 查看可用命令列表"
        )

    # ── /sd fav：收藏夹联动命令 ───────────────────────────────────────────

    def _local_store_path(self) -> Path:
        """SD 自有的模型索引目录（不再指向 CM 插件）."""
        from astrbot.api.star import StarTools
        return StarTools.get_data_dir("astrbot_plugin_sd_webui")

    def _local_store_obj(self) -> LocalStore:
        """本地模型索引（`local_models.json`）。目录必存在，故**不会返回 None**。"""
        path = self._local_store_path() / "local_models.json"
        if not path.exists() and not SdWebuiPlugin._local_store_seeded:
            # 首次启动：只读一次 CM 收藏夹做种子（fail-soft，读不到就当空库）
            SdWebuiPlugin._local_store_seeded = True
            try:
                n = seed_into_store(LocalStore(path), self._local_store_path().parent)
                if n:
                    logger.info(f"[SDWebUI] 本地模型索引已从 CM 种子初始化 {n} 条")
            except Exception as e:
                logger.warning(f"[SDWebUI] 本地模型种子失败（忽略）: {e}")
        return LocalStore(path)

    @staticmethod
    def _local_store_read(mdir: Path) -> dict:
        return LocalStore(Path(mdir) / "local_models.json").data

    @staticmethod
    def _local_store_write(mdir: Path, data: dict) -> None:
        store = LocalStore(Path(mdir) / "local_models.json")
        store.data = data
        store.save()


    async def _cmd_meta(self, event: AstrMessageEvent, text: str):
        """处理 /sd meta <status|run|stop|ai>。"""
        raw = (text or "").strip()
        parts_top = raw.split(maxsplit=1)
        args = parts_top[1].strip() if len(parts_top) > 1 and parts_top[0].lower() in ("meta", "aimeta") else raw
        parts = args.split(maxsplit=1)
        msub = parts[0].strip().lower() if parts else "status"
        rest = parts[1].strip() if len(parts) > 1 else ""

        if msub in ("run", "start"):
            kind = "base"
            if rest in ("character", "lora", "char"):
                kind = "character"
            if ai_metadata.job_status().get("running"):
                yield event.plain_result(
                    f"⚠️ 已有任务在运行：{ai_metadata.job_status()['label']}\n"
                    f"用 /sd meta stop 停止后再启动")
                return
            files = None
            if kind == "base":
                d = self._model_dir_for("base")
                if d.exists():
                    files = [f.name for f in sorted(d.iterdir())
                             if f.suffix.lower() in _MODEL_SUFFIXES]
            else:
                d = self._model_dir_for("character")
                if d.exists():
                    files = [f.name for f in sorted(d.iterdir())
                             if f.suffix.lower() in _MODEL_SUFFIXES]
            prompt = (ai_metadata.build_prompt_base_models(files) if kind == "base"
                      else ai_metadata.build_prompt_character_loras(files))
            label = f"{'底模' if kind == 'base' else '角色 LoRA'}规格化（{len(files or [])} 个）"

            async def _run():
                async for _ in ai_metadata.run_ai_task_async(prompt, label):
                    pass
            asyncio.create_task(_run())
            yield event.plain_result(
                f"🚀 AI 元信息任务已启动：{label}\n"
                f"模型：{ai_metadata.load_ai_settings().get('model') or '未配置'}\n"
                f"进度：/sd meta status  ·  停止：/sd meta stop")
            return

        if msub in ("stop", "kill"):
            ai_metadata.request_stop()
            yield event.plain_result("🛑 已请求停止当前任务（正在处理的工具调用结束后退出）")
            return

        if msub in ("ai", "settings", "config"):
            cfg = ai_metadata.load_ai_settings()
            cfg.pop("api_key", None)
            masked = "（面板 ai_meta_api_key 或本地 settings）"
            has_key = bool(self.config.get("ai_meta_api_key")) or bool(
                cfg.get("api_key"))
            lines = [
                "🤖 AI 元信息配置：",
                f"  模型：{cfg.get('model') or '未配置'}",
                f"  Base URL：{cfg.get('base_url') or '未配置'}",
                f"  max_tokens：{cfg.get('max_tokens')}",
                f"  api_key：{'✅ 已配置' if has_key else masked}",
                f"  设置文件：{cfg.get('_path', 'ai_metadata_settings.json')}",
                "",
                "💡 在 AstrBot 配置面板 → astrbot_plugin_sd_webui 的"
                " ai_meta_base_url / ai_meta_api_key / ai_meta_model 项可直接覆盖。",
            ]
            yield event.plain_result("\n".join(lines))
            return

        st = ai_metadata.job_status()
        if st.get("running"):
            log = "\n".join(f"  {l}" for l in st.get("log", [])[-12:])
            yield event.plain_result(
                f"🔄 任务运行中：{st['label']}\n已运行 {st['elapsed']} 秒\n\n最近日志：\n{log}\n\n"
                f"停止：/sd meta stop")
        else:
            yield event.plain_result("✅ 当前无 AI 元信息任务\n启动：/sd meta run [base|character]")

    # ── 插件生命周期 ─────────────────────────────────────────────────

    async def terminate(self):
        """插件卸载时清理资源。"""
        logger.info("[SDWebUI] 正在卸载插件，清理资源...")
        await self._stop_sd_process()
        if self.session and not self.session.closed:
            await self.session.close()
        try:
            from .llm_tools import unregister_llm_tools
            unregister_llm_tools(self.context)
        except Exception:
            pass
        logger.info("[SDWebUI] 插件卸载完成")
