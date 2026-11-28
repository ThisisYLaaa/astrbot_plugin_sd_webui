"""SD 自有的本地模型索引（`local_models.json`）。

为什么不自建之前那套共享收藏夹：公共层 `AutoCivitai/civ_shared.py` 的
`normalize_favorite_entry` 是**字段白名单**，`source` / `missing` / `last_checked_at` /
`category` 会在下一次 reload 时被丢掉；而这三样正是本插件「种子来源可追溯 + 文件缺失标记 +
更新检查时间」要用的。扩白名单会外溢到 CM 侧，所以这里自带一个不做过滤的极简存储。

字段口径见方案 §2.1；键统一为 `"<model_id>@<version_id>"`。
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable

from .civitai_shared import normalize_ecosystem

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1

#: CM 插件在 plugin_data 下的目录名（种子唯一来源，只读一次）
CM_PLUGIN_DATA = "astrbot_plugin_civitai_master"
#: CM 收藏夹文件名
CM_FAVORITES_FILE = "favorites.json"

#: `source` 取值
SRC_SEED = "seed_cm"
SRC_HASH = "hash_lookup"
SRC_DOWNLOAD = "download"

#: 反查缺 baseModel 时的兜底生态，避免必需字段出现空串
ECO_UNKNOWN = "unknown"


class LocalStore:
    """SD 自有的本地模型索引。字段原样存取，不做白名单过滤。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._mem: dict[str, Any] | None = None

    # ---------- 读 ----------

    def load(self) -> dict[str, Any]:
        """文件不存在/损坏 → 返回空骨架（绝不抛给调用方）。"""
        try:
            raw = self.path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except FileNotFoundError:
            return {"schema": SCHEMA_VERSION, "updated_at": int(time.time()), "models": {}}
        except (OSError, ValueError) as e:
            logger.warning("[SDWebUI] local_models.json 读取失败，按空库处理: %s", e)
            return {"schema": SCHEMA_VERSION, "updated_at": int(time.time()), "models": {}}
        if not isinstance(data, dict):
            return {"schema": SCHEMA_VERSION, "updated_at": int(time.time()), "models": {}}
        data.setdefault("schema", SCHEMA_VERSION)
        models = data.get("models")
        if not isinstance(models, dict):
            data["models"] = {}
        return data

    # ---------- 写 ----------

    def save(self, data: dict[str, Any] | None = None) -> None:
        """原子写：同目录 `.tmp` → `os.replace`。"""
        payload = data if data is not None else (self._mem or self.load())
        if not isinstance(payload, dict):
            raise TypeError("LocalStore.save() 只接受 dict")
        payload["schema"] = SCHEMA_VERSION
        payload["updated_at"] = int(time.time())
        payload.setdefault("models", {})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
        self._mem = payload

    @property
    def data(self) -> dict[str, Any]:
        """内存副本；首次访问才读盘。"""
        if self._mem is None:
            self._mem = self.load()
        return self._mem

    @data.setter
    def data(self, v: dict[str, Any]) -> None:
        """**必须有 setter**：调用方是 `store.data = data; store.save()` 的赋值式写法。"""
        if not isinstance(v, dict):
            raise TypeError("LocalStore.data 只接受 dict")
        self._mem = v

    def mutate(self, fn: Callable[[dict[str, Any]], Any]) -> dict[str, Any]:
        """load → fn(data) → 盖 updated_at → save，返回最新 data。"""
        data = self.load()
        fn(data)
        self.save(data)
        return data

    # ---------- 便捷 ----------

    def models(self) -> dict[str, dict[str, Any]]:
        m = self.data.get("models")
        if not isinstance(m, dict):
            self.data["models"] = {}
            return self.data["models"]
        return m

    def get(self, key: str) -> dict[str, Any] | None:
        v = self.models().get(key)
        return v if isinstance(v, dict) else None


# ---------------------------------------------------------------- 键与字段


def entry_key(model_id: Any, version_id: Any) -> str:
    return f"{int(model_id)}@{int(version_id)}"


def _pick_ecosystem(base_model: Any, existing: dict[str, Any] | None = None) -> str:
    """baseModel 原值 → slug；缺 baseModel 时保留旧值，再退 `unknown`（必需字段不许空串）。"""
    bm = str(base_model or "").strip()
    if bm:
        eco = normalize_ecosystem(bm)
        if eco:
            return eco
    if existing:
        old = str(existing.get("ecosystem") or "").strip()
        if old:
            return old
    return ECO_UNKNOWN


# ---------------------------------------------------------------- 种子


def _read_cm_entries(plugin_data_root: Path) -> dict[str, dict[str, Any]]:
    """只读 CM 收藏夹，返回「文件真实存在」的条目字典（键 `mid@vid`）。fail-soft。"""
    src = Path(plugin_data_root) / CM_PLUGIN_DATA / CM_FAVORITES_FILE
    if not src.is_file():
        logger.info("[SDWebUI] 未找到 CM 收藏夹种子（%s），跳过", src)
        return {}
    try:
        raw = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        logger.warning("[SDWebUI] CM 收藏夹读取失败，跳过种子: %s", e)
        return {}

    models = raw.get("models") if isinstance(raw, dict) else None
    if not isinstance(models, dict):
        logger.warning("[SDWebUI] CM 收藏夹结构异常（无 models dict），跳过种子")
        return {}

    out: dict[str, dict[str, Any]] = {}
    now = int(time.time())
    for _k, v in models.items():
        if not isinstance(v, dict):
            continue
        mid, vid = v.get("model_id"), v.get("version_id")
        if mid is None or vid is None:
            # `local_only` 条目没有 model_id/version_id，构不成键——丢弃，等 scan 用 hash 补回
            continue
        lp = str(v.get("local_path") or "").strip()
        if not lp or not Path(lp).is_file():
            continue          # 实测 70 条里 69 条文件在盘
        try:
            key = entry_key(mid, vid)
        except (TypeError, ValueError):
            continue
        out[key] = {
            "model_id": int(mid),
            "version_id": int(vid),
            "civitai_name": str(v.get("civitai_name") or v.get("name") or ""),
            "name": str(v.get("name") or v.get("civitai_name") or ""),
            "local_name": str(v.get("local_name") or Path(lp).name),
            "local_path": lp,
            "type": str(v.get("type") or "lora"),
            "ecosystem": _pick_ecosystem(v.get("base_model") or v.get("base_model_raw"), v),
            "trigger_words": list(v.get("trigger_words") or [])[:20],
            "file_hash": str(v.get("file_hash") or ""),
            "file_mtime": v.get("file_mtime"),
            "file_size": v.get("file_size"),
            "source": SRC_SEED,
            "missing": False,
            "last_checked_at": now,
        }
    logger.info("[SDWebUI] CM 种子候选 %d 条（源共 %d 条）", len(out), len(models))
    return out


def seed_from_cm_favorites(plugin_data_root: Path) -> int:
    """只读 CM 收藏夹，返回可导入条数（不落盘；落盘用 `seed_into_store`）。"""
    return len(_read_cm_entries(plugin_data_root))


def seed_into_store(store: "LocalStore", plugin_data_root: Path) -> int:
    """首启引导：把 CM 种子并入本地索引。**只在 `local_models.json` 不存在时调用一次。**"""
    entries = _read_cm_entries(plugin_data_root)
    if not entries:
        return 0

    def _apply(d: dict[str, Any]) -> None:
        m = d.setdefault("models", {})
        if not isinstance(m, dict):
            d["models"] = m = {}
        for k, v in entries.items():
            m.setdefault(k, v)

    store.mutate(_apply)
    return len(entries)


# ---------------------------------------------------------------- 扫描合并


def upsert_from_scan(store: LocalStore, items: list[dict[str, Any]]) -> int:
    """把 `scan` 的 hash 反查结果并入索引，返回新增或刷新的条数。

    **字段是「目标键 ← 源键」映射，不是同名直传**；已存在的键只刷新文件面字段，
    不动 `source`（避免把 `seed_cm` 改写掉）与 `local_name`（种子里的名字更准）。
    """
    models = store.models()
    changed = 0
    now = int(time.time())
    for it in items or []:
        if not isinstance(it, dict) or it.get("match") != "hash":
            continue
        mid, vid = it.get("model_id"), it.get("version_id")
        if mid is None or vid is None:
            continue
        try:
            key = entry_key(mid, vid)
        except (TypeError, ValueError):
            continue

        old = models.get(key) if isinstance(models.get(key), dict) else None
        patch = {
            "local_path": str(it.get("local_path") or ""),
            "file_hash": str(it.get("file_hash") or ""),
            "file_mtime": it.get("file_mtime"),
            "file_size": it.get("file_size"),
            "missing": False,
            "last_checked_at": now,
        }
        if old is None:
            models[key] = {
                "model_id": int(mid),
                "version_id": int(vid),
                "civitai_name": str(it.get("civitai_name") or ""),
                "name": str(it.get("civitai_name") or Path(str(it.get("filename") or "")).stem or ""),
                "local_name": str(it.get("filename") or ""),
                "local_path": patch["local_path"],
                "type": "checkpoint" if it.get("scope") == "base" else "lora",
                "ecosystem": _pick_ecosystem(it.get("base_model")),
                "trigger_words": list(it.get("trained_words") or [])[:20],
                "file_hash": patch["file_hash"],
                "file_mtime": patch["file_mtime"],
                "file_size": patch["file_size"],
                "source": SRC_HASH,
                "missing": False,
                "last_checked_at": now,
            }
            changed += 1
        else:
            keep_eco = str(old.get("ecosystem") or "").strip()
            old.update(patch)
            if not keep_eco:
                old["ecosystem"] = _pick_ecosystem(it.get("base_model"), old)
            changed += 1
    return changed


def mark_missing(store: LocalStore) -> int:
    """把 `local_path` 已不存在的条目标 `missing=True`（不删条目）。返回被标记条数。"""
    n = 0
    now = int(time.time())
    for entry in store.models().values():
        if not isinstance(entry, dict):
            continue
        lp = str(entry.get("local_path") or "").strip()
        gone = bool(lp) and not Path(lp).exists()
        if gone and not entry.get("missing"):
            entry["missing"] = True
            entry["last_checked_at"] = now
            n += 1
        elif not gone and entry.get("missing"):
            entry["missing"] = False
            entry["last_checked_at"] = now
            n += 1
    return n
