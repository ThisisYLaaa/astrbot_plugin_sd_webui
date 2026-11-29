"""Shared Civitai & favorites contract for AstrBot image plugins.

Both `astrbot_plugin_civitai_master` and `astrbot_plugin_sd_webui` import this
stateless library via `AutoCivitai` (which sits outside AstrBot's plugin reload
boundary, avoiding stale cross-plugin module references on hot reload).

Provides:
- `pool_run` / `pool_stats`: plugin-isolated ThreadPoolExecutor helpers
- `ecosystems`: `normalize_ecosystem`, `normalize_base_family`, `normalize_model_type`,
  `build_air_urn`, `is_cloud_supported`
- `civitai_client`: `compute_sha256`, `compute_sha256_async`, `fetch_version_by_hash`,
  `fetch_model_detail`, `search_models`, `get_model_compact`, `download_model_file`,
  `parse_model_url`
- `FavoritesStore` + `normalize_favorite_entry`: unified schema & file-locked JSON store
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Callable, Literal

import requests

# ==============================================================================
# 1. Isolated thread pool & AutoCivitai loader
# ==============================================================================

_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="civ-shared")

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"
)
RED_API_V1 = "https://civitai.red/api/v1"
MODEL_EXTS = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".sft", ".cpkt", ".onnx", ".gguf"}
DIR_TYPE = {"Stable-diffusion": "checkpoint", "Lora": "lora"}
# 扫描只回写它自己产出的字段；note / use_count / added_at 归用户侧，扫描不覆盖
SCAN_PATCH_FIELDS = (
    "name", "local_name", "local_path", "type", "model_id", "version_id",
    "file_hash", "file_mtime", "file_size", "base_model_raw", "ecosystem",
    "civitai_name", "version_name", "trigger_words", "nsfw", "cloud_ready", "air_urn",
)

_COOKIE_CACHE: dict[str, str] = {}
_COOKIE_CACHE_TS: float = 0.0


def resolve_autocivitai_dir() -> Path:
    """Resolve the AutoCivitai directory."""
    env_dir = os.environ.get("AUTOCIVITAI_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    here = Path(__file__).resolve().parent
    if (here / "civitai_api.py").is_file():
        return here
    candidates: list[Path] = []
    try:
        from astrbot.core.utils.astrbot_path import get_astrbot_data_path
        candidates.append(Path(get_astrbot_data_path()) / "AutoCivitai")
    except Exception:
        pass
    candidates.extend([
        Path.home() / "AutoCivitai",
        Path.home() / "AstrBot" / "AutoCivitai",
    ])
    for c in candidates:
        try:
            if c.is_dir():
                return c
        except Exception:
            continue
    return here


def resolve_civitai_token() -> str:
    """Resolve the Civitai API token used for model downloads.

    Priority:
        1. env `CIVITAI_API_KEY`
        2. `AutoCivitai/config.json` -> `civitai.api_key`
        3. AstrBot plugin config `astrbot_plugin_civitai_master_config.json` -> `api_key`

    A token is required because `civitai.com/api/download/...` redirects to the
    login page (HTTP 200 + HTML) when neither a token nor a login cookie exists,
    and the caller would otherwise save that HTML as a model file.
    """
    env_key = (os.environ.get("CIVITAI_API_KEY") or "").strip()
    if env_key:
        return env_key

    d = resolve_autocivitai_dir()
    cfg_candidates = [
        d / "config.json",
        d.parent / ".new_env" / "data" / "config" / "astrbot_plugin_civitai_master_config.json",
        d.parent / "data" / "config" / "astrbot_plugin_civitai_master_config.json",
        d.parent.parent / "data" / "config" / "astrbot_plugin_civitai_master_config.json",
    ]
    for p in cfg_candidates:
        try:
            if not p.is_file():
                continue
            raw = json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if p.name == "config.json":
            key = ((raw.get("civitai") or {}).get("api_key") or "").strip()
        else:
            key = (raw.get("api_key") or "").strip()
        if key:
            return key
    return ""


def with_download_token(url: str, token: str | None = None) -> str:
    """Append `token=<civitai api key>` to a Civitai download URL when missing."""
    if not url:
        return url
    if not re.search(r"civitai\.(com|red)/api/download/", url):
        return url
    if re.search(r"[?&]token=", url):
        return url
    tok = (token or "").strip() or resolve_civitai_token()
    if not tok:
        return url
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}token={tok}"


def ensure_civitai_api():
    """Ensure `civitai_api` is importable and return the module."""
    d = resolve_autocivitai_dir()
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    import civitai_api
    return civitai_api


async def pool_run(fn: Callable[..., Any], /, *args: Any, timeout: float | None = None, **kwargs: Any) -> Any:
    """Run a blocking callable in the dedicated Civitai thread pool.

    Args:
        fn: Callable to execute off the event loop.
        *args: Positional arguments forwarded to `fn`.
        timeout: Optional timeout in seconds (`None` means no timeout).
        **kwargs: Keyword arguments forwarded to `fn`.
    """
    loop = asyncio.get_running_loop()
    call = partial(fn, *args, **kwargs) if kwargs else partial(fn, *args)
    fut = loop.run_in_executor(_POOL, call)
    if timeout is not None:
        return await asyncio.wait_for(fut, timeout)
    return await fut


def pool_stats() -> dict[str, int]:
    """Return current thread pool worker diagnostics."""
    return {"max_workers": _POOL._max_workers, "threads": len(_POOL._threads)}


# ==============================================================================
# 2. Ecosystems, model types & AIR URN normalization
# ==============================================================================

BASE_TO_ECO: dict[str, str] = {
    "Anima": "anima",
    "Illustrious": "sdxl",
    "Illustrious SDXL": "sdxl",
    "SDXL 1.0": "sdxl",
    "SDXL 0.9": "sdxl",
    "SDXL Turbo": "sdxl",
    "SDXL Lightning": "sdxl",
    "SDXL Distilled": "sdxl",
    "SDXL Hyper": "sdxl",
    "SD 1.5": "sd1",
    "SD 1.5 LCM": "sd1",
    "SD 1.4": "sd1",
    "Pony": "sdxl",
    "Pony V6": "sdxl",
    "Pony V7": "sdxl",
    "NoobAI": "sdxl",
    "Flux.1 D": "flux1",
    "Flux.1 S": "flux1",
    "Flux.1 K": "flux1",
    "Flux.1 G": "flux1",
    "Flux.1 Krea": "flux1",
    "Flux.1 Kontext": "flux1",
    "Flux.2 Klein 9B-base": "flux2",
    "Flux.2 Klein 4B-base": "flux2",
    "Flux.2 D": "flux2",
    "Flux.2 K": "flux2",
    "Qwen": "qwen",
    "Lumina": "lumina",
    "Other": "other",
}
BASE_TO_ECO.update({k.lower(): v for k, v in list(BASE_TO_ECO.items())})

CLOUD_ECOSYSTEMS = {"sd1", "sdxl", "anima", "flux1", "flux2"}
VALID_ECOSYSTEMS = CLOUD_ECOSYSTEMS | {"qwen", "lumina", "other"}
CLOUD_COLD_START_SECONDS = 240

_FAMILY_KEYS = (
    ("illustrious", "sdxl"),
    ("noobai", "sdxl"),
    ("pony", "sdxl"),
    ("sdxl", "sdxl"),
    ("kolors", "sdxl"),
    ("playground", "sdxl"),
    ("anima", "anima"),
    ("flux", "flux"),
    ("qwen", "qwen"),
    ("sd15", "sd1"),
    ("sd1", "sd1"),
)


def normalize_model_type(raw_type: str | None) -> Literal["checkpoint", "lora", "other"]:
    """Normalize Civitai/local model type into 'checkpoint' | 'lora' | 'other'."""
    t = str(raw_type or "").strip().lower()
    if "checkpoint" in t or "base" in t or t == "ckpt":
        return "checkpoint"
    if any(k in t for k in ("lora", "locon", "lycoris", "dora")):
        return "lora"
    if t in ("checkpoint", "lora"):
        return t  # type: ignore[return-value]
    return "other"


def normalize_ecosystem(base_model: str | None, default: str = "sdxl") -> str:
    """Normalize Civitai `baseModel` into orchestration ecosystem slug."""
    if not base_model:
        return default
    bm = str(base_model).strip()
    if not bm:
        return default
    if bm in BASE_TO_ECO:
        return BASE_TO_ECO[bm]
    low = bm.lower()
    if low in BASE_TO_ECO:
        return BASE_TO_ECO[low]
    if any(k in low for k in ("illustrious", "pony", "noobai", "sdxl")):
        return "sdxl"
    if "anima" in low:
        return "anima"
    if "flux.2" in low or "flux2" in low:
        return "flux2"
    if "flux" in low:
        return "flux1"
    if "1.5" in low or "1.4" in low or low == "sd1":
        return "sd1"
    if "qwen" in low:
        return "qwen"
    if "lumina" in low:
        return "lumina"
    return default


def normalize_base_family(value: str | None) -> str:
    """Normalize base/ecosystem strings into SD family ('sdxl'|'anima'|'sd1'|'flux'|'qwen'|...)."""
    s = re.sub(r"[^a-z0-9]", "", str(value or "").lower())
    if not s:
        return ""
    for key, fam in _FAMILY_KEYS:
        if key in s:
            return fam
    return s


def build_air_urn(ecosystem: str, model_type: str, model_id: int, version_id: int) -> str:
    """Build canonical Civitai AIR URN: `urn:air:<eco>:<checkpoint|lora>:civitai:<mid>@<vid>`."""
    eco = (ecosystem or "sdxl").strip().lower()
    seg = "checkpoint" if normalize_model_type(model_type) == "checkpoint" else "lora"
    return f"urn:air:{eco}:{seg}:civitai:{int(model_id)}@{int(version_id)}"


def is_cloud_supported(entry: dict[str, Any]) -> bool:
    """Return True if the favorite entry can run on Civitai Orchestration."""
    return bool(entry.get("cloud_ready")) and entry.get("ecosystem") in CLOUD_ECOSYSTEMS


# ==============================================================================
# 3. Civitai client & file hashing
# ==============================================================================

def compute_sha256(path: Path | str, chunk_size: int = 4 << 20) -> str:
    """Compute lowercase SHA256 hex digest of a file synchronously."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


async def compute_sha256_async(path: Path | str, chunk_size: int = 4 << 20) -> str:
    """Compute SHA256 hex digest in the isolated thread pool."""
    return await pool_run(compute_sha256, Path(path), chunk_size)


def _fetch_version_by_hash_sync(sha256_hex: str) -> dict[str, Any] | None:
    try:
        r = requests.get(
            f"{RED_API_V1}/model-versions/by-hash/{sha256_hex}",
            headers={"User-Agent": _UA},
            timeout=20,
        )
        if r.status_code != 200:
            return None
        return r.json()
    except Exception:
        return None


async def fetch_version_by_hash(sha256_hex: str) -> dict[str, Any] | None:
    """Lookup a Civitai model version by full SHA256 hex digest."""
    if not sha256_hex:
        return None
    return await pool_run(_fetch_version_by_hash_sync, sha256_hex, timeout=30.0)


def _make_aiohttp_resolver():
    import socket as _socket
    from aiohttp import abc as _abc

    class _PoolResolver(_abc.AbstractResolver):
        async def resolve(self, host, port=0, family=_socket.AF_UNSPEC):
            loop = asyncio.get_running_loop()
            infos = await loop.run_in_executor(
                _POOL,
                lambda: _socket.getaddrinfo(host, port or 443, family, _socket.SOCK_STREAM),
            )
            return [
                {
                    "hostname": host,
                    "host": i[4][0],
                    "port": i[4][1],
                    "family": i[0],
                    "proto": i[2],
                    "flags": 0,
                }
                for i in infos
            ]

        async def close(self):
            return None

    return _PoolResolver()


async def _browser_cookies_cached(ca, force: bool = False) -> dict[str, str]:
    global _COOKIE_CACHE, _COOKIE_CACHE_TS
    now = time.time()
    if not force and _COOKIE_CACHE and now - _COOKIE_CACHE_TS < 600:
        return _COOKIE_CACHE
    try:
        c = await pool_run(ca.load_browser_cookies, force, timeout=45.0)
        if isinstance(c, dict) and c:
            _COOKIE_CACHE, _COOKIE_CACHE_TS = c, now
            return c
    except Exception:
        pass
    return _COOKIE_CACHE or {}


def _detail_fresh_sync(ca, model_id: int) -> dict[str, Any]:
    base = getattr(ca, "API_V1", RED_API_V1)
    url = f"{base}/models/{int(model_id)}"
    headers = {
        "User-Agent": _UA,
        "Accept": "application/json",
        "Referer": getattr(ca, "BASE_URL", "https://civitai.red") + "/",
    }
    try:
        cookies = ca.load_browser_cookies() or {}
    except Exception:
        cookies = {}
    r = requests.get(url, headers=headers, cookies=cookies, timeout=30)
    r.raise_for_status()
    return r.json()


async def fetch_model_detail(
    model_id: int,
    timeout: float = 30.0,
    *,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Fetch Civitai model detail using direct aiohttp + AutoCivitai fallback.

    Args:
        model_id: Civitai model ID.
        timeout: Request timeout in seconds.
        raise_on_error: When True, re-raise on total failure instead of returning `{}`.
    """
    ca = ensure_civitai_api()
    base = getattr(ca, "API_V1", RED_API_V1)
    referer = getattr(ca, "BASE_URL", "https://civitai.red") + "/"
    url = f"{base}/models/{int(model_id)}"
    headers = {"User-Agent": _UA, "Accept": "application/json", "Referer": referer}

    try:
        import aiohttp
        cookies = await _browser_cookies_cached(ca)
        tmo = aiohttp.ClientTimeout(total=timeout, connect=15)
        conn = aiohttp.TCPConnector(resolver=_make_aiohttp_resolver(), ttl_dns_cache=300)
        try:
            async with aiohttp.ClientSession(
                headers=headers, cookies=cookies or None, timeout=tmo, connector=conn
            ) as sess:
                async with sess.get(url) as r:
                    if r.status >= 400:
                        raise RuntimeError(f"HTTP {r.status}")
                    return await r.json(content_type=None)
        finally:
            await conn.close()
    except Exception:
        pass

    try:
        return await pool_run(ca.get_model_detail, int(model_id), timeout=timeout + 20)
    except Exception:
        pass

    try:
        return await pool_run(_detail_fresh_sync, ca, int(model_id), timeout=timeout + 20)
    except Exception:
        if raise_on_error:
            raise
        return {}


async def search_models(
    query: str = "",
    types: str | list[str] | None = None,
    base_models: str | list[str] | None = None,
    sort: str = "Most Downloaded",
    period: str = "AllTime",
    limit: int = 20,
    cursor: int | None = None,
    nsfw: bool | None = None,
    timeout: float = 60.0,
    *,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Search Civitai models and always return `{"items": [...], "metadata": {...}}`."""
    ca = ensure_civitai_api()
    try:
        res = await pool_run(
            ca.search_models,
            query=query,
            types=types,
            base_models=base_models,
            sort=sort,
            period=period,
            limit=limit,
            cursor=cursor,
            nsfw=nsfw,
            timeout=timeout,
        )
        if isinstance(res, dict):
            res.setdefault("items", [])
            res.setdefault("metadata", {})
            return res
        return {"items": list(res or []), "metadata": {}}
    except Exception:
        if raise_on_error:
            raise
        return {"items": [], "metadata": {}}


async def get_model_compact(
    model_id: int,
    version_id: int | None = None,
    file_id: int | None = None,
) -> dict[str, Any]:
    """Fetch compact download metadata for a Civitai model version."""
    ca = ensure_civitai_api()
    return await pool_run(ca.get_model_compact, model_id, version_id, file_id, timeout=60.0)


def parse_model_url(url: str) -> tuple[int | None, int | None]:
    """Extract `(model_id, version_id)` from a Civitai URL."""
    try:
        ca = ensure_civitai_api()
        return ca.parse_model_url_parts(url)
    except Exception:
        m = re.search(r"/models/(\d+)", url or "")
        if not m:
            return None, None
        vm = re.search(r"[?&]modelVersionId=(\d+)", url or "")
        return int(m.group(1)), (int(vm.group(1)) if vm else None)


def download_model_file(
    download_url: str,
    save_path: Path | str,
    job: dict[str, Any] | None = None,
    cancel: Callable[[], bool] | None = None,
    timeout: int = 3600,
    chunk_size: int = 1 << 20,
) -> tuple[bool, str]:
    """Stream-download a model file synchronously with `.part` staging and optional progress."""
    ca = ensure_civitai_api()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = save_path.with_suffix(save_path.suffix + ".part")
    last_emit = 0.0
    # 下载链接必须带 Civitai token：没有登录 cookie 时 civitai.com 对
    # `/api/download/...` 会以 HTTP 200 返回登录页 HTML，把 9 KB 网页当模型落盘
    # （2026-11-22 实测：Lora 目录里出现 9995 字节的 safetensors）。
    download_url = with_download_token(download_url)
    for attempt in range(3):
        t0 = time.time()
        try:
            with ca.get_session().get(
                download_url, stream=True, timeout=60, allow_redirects=True
            ) as r:
                if r.status_code >= 400:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                _ctype = (r.headers.get("Content-Type") or "").lower()
                if "text/html" in _ctype or "json" in _ctype:
                    raise RuntimeError(
                        "下载地址返回了网页/JSON 而非模型文件（Civitai 登录态或 "
                        f"API token 缺失；Content-Type={_ctype}）"
                    )
                total = int(r.headers.get("Content-Length") or 0)
                if job is not None and total:
                    job["total"] = total
                done = 0
                with open(tmp_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=chunk_size):
                        if cancel is not None and cancel():
                            try:
                                f.close()
                            except OSError:
                                pass
                            tmp_path.unlink(missing_ok=True)
                            return False, "已取消"
                        if not chunk:
                            continue
                        f.write(chunk)
                        done += len(chunk)
                        now = time.time()
                        if job is not None and (now - last_emit) >= 0.4:
                            last_emit = now
                            el = max(now - t0, 0.001)
                            job["done"] = done
                            job["elapsed"] = el
                            job["speed"] = done / el
                            tot = job.get("total") or 0
                            if tot:
                                job["eta"] = max(0.0, (tot - done) / max(done / el, 1e-6))
                if total and done < total:
                    raise RuntimeError(f"文件不完整 {done}/{total} bytes")
            tmp_path.replace(save_path)
            if job is not None:
                el = max(time.time() - t0, 0.001)
                job["elapsed"] = el
                if not job.get("total"):
                    job["total"] = job.get("done") or 0
                job["done"] = job.get("done") or job.get("total") or 0
                job["speed"] = job["done"] / el
                job["eta"] = 0.0
            return True, ""
        except Exception as e:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            if cancel is not None and cancel():
                return False, "已取消"
            if attempt == 2:
                return False, str(e)
            time.sleep(2 * (attempt + 1))
    return False, "未知错误"


async def download_model_file_async(
    download_url: str,
    save_path: Path | str,
    job: dict[str, Any] | None = None,
    cancel: Callable[[], bool] | None = None,
    timeout: int = 3600,
    chunk_size: int = 1 << 20,
) -> tuple[bool, str]:
    """Async wrapper over `download_model_file` running in the isolated thread pool."""
    return await pool_run(
        download_model_file, download_url, save_path, job, cancel, timeout, chunk_size
    )


# ==============================================================================
# 4. Favorites schema normalization & file-locked FavoritesStore
# ==============================================================================

def _to_int_or_none(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _to_iso_ts(val: Any) -> str:
    if isinstance(val, str) and val.strip():
        return val.strip()
    if isinstance(val, (int, float)) and val > 0:
        return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(float(val)))
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _infer_eco_from_entry(entry: dict[str, Any]) -> str:
    eco = str(entry.get("ecosystem") or "").strip().lower()
    if eco in VALID_ECOSYSTEMS:
        return eco
    # Recover from base_model_raw / air_urn / version_name / local_name
    for cand in (entry.get("base_model_raw"), entry.get("base_model"), entry.get("base_type")):
        if cand:
            mapped = normalize_ecosystem(str(cand), default="")
            if mapped in VALID_ECOSYSTEMS:
                return mapped
    urn = str(entry.get("air_urn") or "")
    parts = urn.split(":")
    if len(parts) >= 3 and parts[2].lower() in VALID_ECOSYSTEMS:
        return parts[2].lower()
    for text in (entry.get("version_name"), entry.get("local_name"), entry.get("name")):
        low = str(text or "").lower()
        if "anima" in low:
            return "anima"
        if any(k in low for k in ("illustrious", "pony", "noobai", "sdxl")):
            return "sdxl"
        if "flux" in low:
            return "flux2" if "flux2" in low or "flux.2" in low else "flux1"
    return "sdxl"


def normalize_favorite_entry(raw: dict[str, Any], *, is_local_only: bool = False) -> dict[str, Any]:
    """Normalize a single favorites entry into canonical schema."""
    e = dict(raw or {})
    mid = _to_int_or_none(e.get("model_id"))
    vid = _to_int_or_none(e.get("version_id"))
    mtype = normalize_model_type(e.get("type"))
    if mtype == "other":
        # Infer from local_path or air_urn if raw type was missing
        lp = str(e.get("local_path") or "").lower()
        if "stable-diffusion" in lp:
            mtype = "checkpoint"
        elif "lora" in lp:
            mtype = "lora"
        else:
            urn = str(e.get("air_urn") or "").lower()
            if ":checkpoint:" in urn:
                mtype = "checkpoint"
            elif ":lora:" in urn:
                mtype = "lora"

    local_path = str(e.get("local_path") or "").strip()
    local_name = str(e.get("local_name") or "").strip()
    if local_path:
        lp_name = Path(local_path).name
        if lp_name and (not local_name or "." not in local_name):
            local_name = lp_name
    if local_name:
        local_name = Path(local_name).name

    name = str(e.get("name") or e.get("civitai_name") or Path(local_name).stem or "").strip()
    civitai_name = str(e.get("civitai_name") or e.get("name") or "").strip()

    out: dict[str, Any] = {
        "name": name or (f"Model {mid}" if mid else "unknown"),
        "local_name": local_name,
        "type": mtype,
        "local_path": local_path,
        "file_hash": str(e.get("file_hash") or ""),
        "note": str(e.get("note") or ""),
        "added_at": _to_iso_ts(e.get("added_at")),
        "use_count": int(e.get("use_count") or 0),
    }
    if e.get("file_mtime") is not None:
        out["file_mtime"] = e.get("file_mtime")
    if e.get("file_size") is not None:
        out["file_size"] = int(e["file_size"])

    if is_local_only or mid is None:
        out["cloud_ready"] = False
        return out

    eco = _infer_eco_from_entry(e)
    out["model_id"] = mid
    out["version_id"] = vid
    out["ecosystem"] = eco
    if e.get("base_model_raw"):
        out["base_model_raw"] = str(e["base_model_raw"])
    out["civitai_name"] = civitai_name or out["name"]
    out["version_name"] = str(e.get("version_name") or "")
    out["trigger_words"] = list(e.get("trigger_words") or [])[:20]
    out["nsfw"] = bool(e.get("nsfw", False))
    out["cloud_ready"] = eco in CLOUD_ECOSYSTEMS
    out["air_urn"] = build_air_urn(eco, mtype, mid, vid) if vid is not None else ""
    return out


def _strip_ext(name: str) -> str:
    return re.sub(r"\.(safetensors|ckpt|sft|pt|pth|bin|onnx|gguf)$", "", (name or "").strip(), flags=re.I)


def build_favorite_entry(
    detail: dict[str, Any],
    *,
    version_id: int | str | None = None,
    local_name: str = "",
    local_path: str = "",
    note: str = "",
) -> dict[str, Any]:
    """Build the canonical entry payload from a Civitai model detail payload.

    Pure function: no I/O, no store access, no normalization. Shared by
    :meth:`FavoritesStore.upsert_from_civitai` and the strict v2 write path so
    both sides build entries with exactly one set of rules.

    Args:
        detail: Civitai `/api/v1/models/{id}` payload.
        version_id: Pinned version id; unknown or None falls back to the newest.
        local_name: Local file name (optional).
        local_path: Local file path (optional).
        note: Initial note.

    Returns:
        Raw entry dict in the favorites schema (caller normalizes).

    Raises:
        ValueError: When the payload lacks a valid id or has no versions.
    """
    if not detail:
        raise ValueError("模型详情为空")
    mid = _to_int_or_none(detail.get("id"))
    if mid is None:
        raise ValueError("模型详情缺少有效的 id")
    versions = detail.get("modelVersions") or []
    if not versions:
        raise ValueError(f"模型 {mid} 无可用版本")

    want_vid = _to_int_or_none(version_id)
    picked = None
    if want_vid is not None:
        picked = next((v for v in versions if _to_int_or_none(v.get("id")) == want_vid), None)
    if picked is None:
        picked = versions[0]
    vid = _to_int_or_none(picked.get("id"))

    mtype = normalize_model_type(detail.get("type"))
    if mtype == "other":
        mtype = "lora"
    base_raw = picked.get("baseModel") or ((detail.get("baseModels") or [None])[0])
    eco = normalize_ecosystem(base_raw)

    file_hash = ""
    for f in picked.get("files") or []:
        if f.get("primary") or f.get("type") == "Model":
            file_hash = (f.get("hashes") or {}).get("SHA256", "")
            break

    return {
        "model_id": mid,
        "version_id": vid,
        "name": (detail.get("name") or f"Model {mid}").strip(),
        "civitai_name": detail.get("name") or f"Model {mid}",
        "type": mtype,
        "ecosystem": eco,
        "base_model_raw": str(base_raw or ""),
        "version_name": picked.get("name") or "",
        "trigger_words": (picked.get("trainedWords") or [])[:20],
        "nsfw": bool(detail.get("nsfw")),
        "local_name": Path(local_name).name if local_name else (Path(local_path).name if local_path else ""),
        "local_path": local_path,
        "file_hash": file_hash,
        "cloud_ready": eco in CLOUD_ECOSYSTEMS,
        "air_urn": build_air_urn(eco, mtype, mid, vid) if vid is not None else "",
        "note": note,
        "added_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "use_count": 0,
    }


def merge_favorite_entry(
    existing: dict[str, Any],
    raw_entry: dict[str, Any],
) -> dict[str, Any]:
    """Merge a freshly built entry over an existing one without losing local data.

    Empty `note` / local fields and an already-counted `use_count` / `added_at`
    never overwrite what is already stored.

    Args:
        existing: Entry currently in the store (may be empty).
        raw_entry: Freshly built entry (see `build_favorite_entry`).

    Returns:
        New merged dict; neither input is mutated.
    """
    merged = dict(existing or {})
    for k, v in (raw_entry or {}).items():
        if k == "note" and not v and (existing or {}).get("note"):
            continue
        if k == "use_count" and (existing or {}).get("use_count"):
            continue
        if k == "added_at" and (existing or {}).get("added_at"):
            continue
        if k in ("local_name", "local_path", "file_hash") and not v and (existing or {}).get(k):
            continue
        merged[k] = v
    return merged


_STRICT_WRITE_LOCK = threading.Lock()


class StoreWriteError(RuntimeError):
    """Strict write rejected: lock failure, unreadable source, or lost entry."""


class EntryConflictError(StoreWriteError):
    """The caller's `revision` no longer matches the entry on disk (HTTP 409)."""


class EntryNotFoundError(StoreWriteError):
    """The target entry does not exist in the given partition (HTTP 404)."""


class FavoritesStore:
    """Process-safe, schema-enforcing favorites store backed by `favorites.json`."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.data: dict[str, dict[str, dict[str, Any]]] = {"models": {}, "local_only": {}}
        self.reload()

    def _acquire_lock(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(".json.lock")
        lf = open(lock_path, "a", encoding="utf-8")
        try:
            import msvcrt
            msvcrt.locking(lf.fileno(), msvcrt.LK_LOCK, 1)
        except Exception:
            pass
        return lf

    @staticmethod
    def _release_lock(lf) -> None:
        if lf is None:
            return
        try:
            import msvcrt
            msvcrt.locking(lf.fileno(), msvcrt.LK_UNLCK, 1)
        except Exception:
            pass
        try:
            lf.close()
        except Exception:
            pass

    def reload(self) -> dict[str, dict[str, dict[str, Any]]]:
        """Reload data from disk and normalize entries in memory."""
        if not self.path.exists():
            self.data = {"models": {}, "local_only": {}}
            return self.data
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            self.data = {"models": {}, "local_only": {}}
            return self.data

        models: dict[str, dict[str, Any]] = {}
        local_only: dict[str, dict[str, Any]] = {}
        migrated_list = False

        if isinstance(raw, dict) and "models" in raw:
            for k, v in (raw.get("models") or {}).items():
                if not isinstance(v, dict):
                    continue
                norm = normalize_favorite_entry(v, is_local_only=False)
                mid, vid = norm.get("model_id"), norm.get("version_id")
                canon_key = f"{mid}@{vid}" if (mid is not None and vid is not None) else str(k)
                models[canon_key] = norm
            for k, v in (raw.get("local_only") or {}).items():
                if not isinstance(v, dict):
                    continue
                norm = normalize_favorite_entry(v, is_local_only=True)
                canon_key = _strip_ext(norm.get("local_name") or norm.get("name") or str(k))
                local_only[canon_key] = norm
        elif isinstance(raw, list):
            migrated_list = True
            for v in raw:
                if not isinstance(v, dict):
                    continue
                mid = _to_int_or_none(v.get("model_id"))
                vid = _to_int_or_none(v.get("version_id"))
                if mid is not None and vid is not None:
                    norm = normalize_favorite_entry(v, is_local_only=False)
                    models[f"{mid}@{vid}"] = norm
                else:
                    norm = normalize_favorite_entry(v, is_local_only=True)
                    canon_key = _strip_ext(norm.get("local_name") or norm.get("name") or f"m{len(local_only)}")
                    local_only[canon_key] = norm

        self.data = {"models": models, "local_only": local_only}
        if migrated_list:
            self.save()
        return self.data

    def save(self) -> None:
        """Atomically persist `self.data` with an advisory file lock."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        lf = self._acquire_lock()
        try:
            tmp.write_text(
                json.dumps(self.data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp.replace(self.path)
        finally:
            self._release_lock(lf)

    def mutate(self, mutator: Callable[[dict[str, dict[str, dict[str, Any]]]], Any]) -> Any:
        """Lock, reload latest disk state, run `mutator(data)`, and save atomically."""
        lf = self._acquire_lock()
        try:
            if self.path.exists():
                try:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        self.data = {
                            "models": {
                                (
                                    f"{normalize_favorite_entry(v).get('model_id')}@{normalize_favorite_entry(v).get('version_id')}"
                                    if normalize_favorite_entry(v).get("model_id") is not None
                                    and normalize_favorite_entry(v).get("version_id") is not None
                                    else k
                                ): normalize_favorite_entry(v)
                                for k, v in (raw.get("models") or {}).items()
                                if isinstance(v, dict)
                            },
                            "local_only": {
                                _strip_ext(normalize_favorite_entry(v, is_local_only=True).get("local_name") or k): normalize_favorite_entry(v, is_local_only=True)
                                for k, v in (raw.get("local_only") or {}).items()
                                if isinstance(v, dict)
                            },
                        }
                except Exception:
                    pass
            res = mutator(self.data)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(self.data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp.replace(self.path)
            return res
        finally:
            self._release_lock(lf)

    # ---------- Queries ----------

    def list_all(self) -> list[dict[str, Any]]:
        return list(self.data["models"].values()) + list(self.data["local_only"].values())

    def list_by_type(self, model_type: str) -> list[dict[str, Any]]:
        want = normalize_model_type(model_type)
        return [e for e in self.list_all() if normalize_model_type(e.get("type")) == want]

    def find_by_model_id(self, model_id: int | str) -> dict[str, Any] | None:
        mid = _to_int_or_none(model_id)
        if mid is None:
            return None
        for e in self.data["models"].values():
            if _to_int_or_none(e.get("model_id")) == mid:
                return e
        return None

    def find_entry(self, key: str) -> dict[str, Any] | None:
        """Lookup by `id@version`, numeric `model_id`, exact name/local_name (ext-insensitive), or prefix/substring."""
        k = (key or "").strip()
        if not k:
            return None
        if k in self.data["models"]:
            return self.data["models"][k]
        if k.isdigit():
            return self.find_by_model_id(int(k))

        lk = k.lower()
        lk_stem = _strip_ext(lk)

        # 1. Exact match on models
        for e in self.data["models"].values():
            name = (e.get("name") or "").lower()
            civ = (e.get("civitai_name") or "").lower()
            ln = (e.get("local_name") or "").lower()
            ln_stem = _strip_ext(ln)
            if lk in (name, civ, ln) or (lk_stem and lk_stem == ln_stem):
                return e
        # 2. Prefix / substring match on models
        for e in self.data["models"].values():
            cand = _strip_ext(e.get("local_name") or "") or (e.get("name") or "")
            cl = cand.lower()
            if cl.startswith(lk) or (lk_stem and cl.startswith(lk_stem)) or lk in cl:
                return e
        # 3. local_only exact then prefix
        for e in self.data["local_only"].values():
            name = (e.get("name") or "").lower()
            ln = (e.get("local_name") or "").lower()
            if lk in (name, ln) or (lk_stem and lk_stem in (_strip_ext(name), _strip_ext(ln))):
                return e
        for e in self.data["local_only"].values():
            name = _strip_ext(e.get("local_name") or e.get("name") or "").lower()
            if name.startswith(lk_stem):
                return e
        return None

    # ---------- Mutations ----------

    def put_entry(self, entry: dict[str, Any]) -> dict[str, Any]:
        mid = _to_int_or_none(entry.get("model_id"))
        vid = _to_int_or_none(entry.get("version_id"))
        is_local_only = mid is None or vid is None
        norm = normalize_favorite_entry(entry, is_local_only=is_local_only)
        if not is_local_only:
            self.data["models"][f"{norm['model_id']}@{norm['version_id']}"] = norm
        else:
            k = _strip_ext(norm.get("local_name") or norm.get("name") or "unknown")
            self.data["local_only"][k] = norm
        return norm

    def remove_by_model_id(self, model_id: int | str) -> list[str]:
        mid = _to_int_or_none(model_id)
        if mid is None:
            return []
        removed: list[str] = []

        def _do(d):
            for k in [kk for kk, vv in d["models"].items() if _to_int_or_none(vv.get("model_id")) == mid]:
                d["models"].pop(k, None)
                removed.append(k)

        self.mutate(_do)
        return removed

    def remove_entry(self, key: str) -> bool:
        e = self.find_entry(key)
        if not e:
            return False
        mid = _to_int_or_none(e.get("model_id"))
        vid = _to_int_or_none(e.get("version_id"))

        def _do(d):
            if mid is not None and vid is not None and f"{mid}@{vid}" in d["models"]:
                d["models"].pop(f"{mid}@{vid}", None)
                return True
            for lk in list(d["local_only"].keys()):
                if d["local_only"][lk].get("name") == e.get("name"):
                    d["local_only"].pop(lk, None)
                    return True
            return False

        return bool(self.mutate(_do))

    def set_note(self, key: str, note: str) -> bool:
        target = self.find_entry(key)
        if not target:
            return False
        mid = _to_int_or_none(target.get("model_id"))
        vid = _to_int_or_none(target.get("version_id"))

        def _do(d):
            if mid is not None and vid is not None and f"{mid}@{vid}" in d["models"]:
                d["models"][f"{mid}@{vid}"]["note"] = note
                return True
            if mid is not None:
                for v in d["models"].values():
                    if _to_int_or_none(v.get("model_id")) == mid:
                        v["note"] = note
                        return True
            for v in d["local_only"].values():
                if v.get("name") == target.get("name"):
                    v["note"] = note
                    return True
            return False

        return bool(self.mutate(_do))

    def upsert_from_civitai(
        self,
        detail: dict[str, Any],
        *,
        version_id: int | str | None = None,
        local_name: str = "",
        local_path: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        """Build/update a canonical entry from a Civitai model detail payload and persist it."""
        raw_entry = build_favorite_entry(
            detail,
            version_id=version_id,
            local_name=local_name,
            local_path=local_path,
            note=note,
        )
        mid = raw_entry["model_id"]
        vid = raw_entry["version_id"]

        def _do(d):
            key = f"{mid}@{vid}" if vid is not None else f"{mid}@"
            merged = merge_favorite_entry(d["models"].get(key) or {}, raw_entry)
            norm = normalize_favorite_entry(merged, is_local_only=(vid is None))
            d["models"][key] = norm
            return norm

        return self.mutate(_do)

    # ---------- Strict v2 write path (CM 收藏页 / 指令共用) ----------
    # 与 mutate() 的差别：同一把文件锁内**重读最新字节** → 原字节备份 →
    # 只改明确的条目 → 不跑全量白名单归一化 → 取锁或解析失败直接中止（不吞异常）。

    @staticmethod
    def entry_key_of(entry: dict[str, Any], section: str = "models") -> str:
        """Canonical key of one entry inside the given partition.

        Args:
            entry: Favorites entry.
            section: "models" or "local_only".

        Returns:
            The key that entry occupies in that partition.
        """
        if section == "local_only":
            return _strip_ext(entry.get("local_name") or entry.get("name") or "")
        mid = _to_int_or_none(entry.get("model_id"))
        vid = _to_int_or_none(entry.get("version_id"))
        return f"{mid}@{vid}" if vid is not None else f"{mid}@"

    @staticmethod
    def entry_revision(entry: dict[str, Any]) -> str:
        """Stable fingerprint of one entry, exposed to the WebUI as `revision`.

        Args:
            entry: Favorites entry.

        Returns:
            16 hex chars; equal only for identical entry payloads.
        """
        payload = json.dumps(entry or {}, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def locate_entry(self, entry: dict[str, Any]) -> tuple[str, str]:
        """Resolve the on-disk (section, key) of an entry returned by a query.

        Args:
            entry: Entry object previously returned by this store.

        Returns:
            (section, key) tuple; falls back to the local_only key derived from
            the entry when nothing matches (callers then get a "not found").
        """
        mid = _to_int_or_none(entry.get("model_id"))
        vid = _to_int_or_none(entry.get("version_id"))
        if mid is not None:
            want = f"{mid}@{vid}" if vid is not None else f"{mid}@"
            if want in self.data["models"]:
                return "models", want
            for key, value in self.data["models"].items():
                if _to_int_or_none(value.get("model_id")) == mid:
                    return "models", key
        name = entry.get("name")
        for key, value in self.data["local_only"].items():
            if name is not None and value.get("name") == name:
                return "local_only", key
        return "local_only", _strip_ext(entry.get("local_name") or entry.get("name") or "")

    def _backup_bytes(self, raw_bytes: bytes) -> str:
        """Write the untouched original bytes next to the store file.

        Args:
            raw_bytes: Bytes read from disk before this write.

        Returns:
            Absolute path of the backup file.
        """
        stamp = time.strftime("%Y%m%d_%H%M%S")
        target = self.path.with_name(f"{self.path.name}.bak_{stamp}_{uuid.uuid4().hex[:6]}")
        target.write_bytes(raw_bytes)
        return str(target)

    def _acquire_lock_strict(self):
        """Take the same advisory lock as `save()`, but fail loudly.

        Returns:
            Open lock-file handle.

        Raises:
            StoreWriteError: When the lock cannot be taken (never swallowed).
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path.with_suffix(".json.lock"), "a+", encoding="utf-8")
        try:
            import msvcrt
        except ImportError:
            return handle  # 非 Windows：退化为进程内串行（见 _STRICT_WRITE_LOCK）
        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        except Exception as exc:
            try:
                handle.close()
            except Exception:
                pass
            raise StoreWriteError(f"取收藏文件锁失败，本次写入已中止: {exc}") from exc
        return handle

    def _read_strict(self) -> tuple[bytes, dict[str, Any]]:
        """Re-read the store file inside the lock; malformed content aborts.

        Returns:
            (raw bytes, parsed doc with both partitions present).

        Raises:
            StoreWriteError: When the file is not usable JSON or has no partitions.
        """
        if not self.path.exists():
            return b"", {"models": {}, "local_only": {}}
        raw_bytes = self.path.read_bytes()
        try:
            raw = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise StoreWriteError(f"收藏文件不是合法 JSON，本次写入已中止: {exc}") from exc
        if not isinstance(raw, dict):
            raise StoreWriteError("收藏文件顶层不是对象，本次写入已中止")
        models, local_only = raw.get("models"), raw.get("local_only")
        if models is None and local_only is None:
            raise StoreWriteError("收藏文件缺少 models / local_only 分区，本次写入已中止")
        if not isinstance(models, dict) or not isinstance(local_only, dict):
            raise StoreWriteError("收藏文件分区结构异常，本次写入已中止")
        raw["models"], raw["local_only"] = models, local_only
        return raw_bytes, raw

    def _write_strict(self, raw_bytes: bytes, raw: dict[str, Any]) -> str:
        """Back up the original bytes, then atomically replace the file.

        Args:
            raw_bytes: Original file bytes (empty when the file did not exist).
            raw: Full document to persist.

        Returns:
            Backup file path (empty string when there was nothing to back up).
        """
        backup = self._backup_bytes(raw_bytes) if raw_bytes else ""
        tmp = self.path.with_name(f"{self.path.name}.tmp_{uuid.uuid4().hex[:8]}")
        try:
            tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return backup

    def write_entries(self, changes: list[dict[str, Any]]) -> dict[str, Any]:
        """Apply several per-entry patches in ONE locked pass.

        Args:
            changes: Each item may carry `section` ("models"/"local_only"),
                `key`, `patch` (fields written onto an existing entry only),
                `create` (entry inserted when the key is absent),
                `skip_if_missing` (silently skip instead of raising) and
                `expect_revision` (abort with EntryConflictError on mismatch).

        Returns:
            {"applied": int, "skipped": int, "backup": str,
             "entries": {"<section>:<key>": entry}}.

        Raises:
            EntryConflictError: revision mismatch for a targeted entry.
            EntryNotFoundError: targeted entry missing and `skip_if_missing` not set.
            StoreWriteError: lock failure or unusable source file.
        """
        with _STRICT_WRITE_LOCK:
            handle = self._acquire_lock_strict()
            try:
                raw_bytes, raw = self._read_strict()
                applied = 0
                skipped = 0
                touched: dict[str, dict[str, Any]] = {}
                for change in changes or []:
                    section = change.get("section") or "models"
                    key = str(change.get("key") or "")
                    bucket = raw[section]
                    current = bucket.get(key)
                    if not isinstance(current, dict):
                        created = change.get("create")
                        if isinstance(created, dict):
                            bucket[key] = dict(created)
                            touched[f"{section}:{key}"] = dict(created)
                            applied += 1
                            continue
                        if change.get("skip_if_missing"):
                            skipped += 1
                            continue
                        raise EntryNotFoundError(f"收藏条目不存在: {section}:{key}")
                    want_revision = change.get("expect_revision")
                    if want_revision and FavoritesStore.entry_revision(current) != want_revision:
                        raise EntryConflictError("条目已在别处被修改（revision 过期）")
                    patch = change.get("patch") or {}
                    if not patch:
                        skipped += 1
                        continue
                    current = dict(current)
                    current.update(patch)
                    bucket[key] = current
                    touched[f"{section}:{key}"] = current
                    applied += 1
                backup = self._write_strict(raw_bytes, raw) if applied else ""
                for token, entry in touched.items():
                    section, _, key = token.partition(":")
                    self.data.setdefault(section, {})[key] = normalize_favorite_entry(
                        entry, is_local_only=(section == "local_only")
                    )
                return {
                    "applied": applied,
                    "skipped": skipped,
                    "backup": backup,
                    "entries": touched,
                }
            finally:
                FavoritesStore._release_lock(handle)

    def patch_entry(
        self,
        section: str,
        key: str,
        patch: dict[str, Any],
        *,
        create: dict[str, Any] | None = None,
        expect_revision: str | None = None,
    ) -> dict[str, Any]:
        """Patch exactly one entry through the strict path.

        Args:
            section: "models" or "local_only".
            key: Key inside that partition.
            patch: Fields to write onto the existing entry only.
            create: Entry to insert when the key is absent.
            expect_revision: Required current fingerprint (409 on mismatch).

        Returns:
            The written entry (empty dict when nothing was applied).
        """
        result = self.write_entries([{
            "section": section,
            "key": key,
            "patch": patch,
            "create": create,
            "expect_revision": expect_revision,
        }])
        return result["entries"].get(f"{section}:{key}") or {}

    def delete_entry_strict(
        self,
        section: str,
        key: str,
        *,
        expect_revision: str | None = None,
    ) -> bool:
        """Remove exactly one entry through the strict path.

        Args:
            section: "models" or "local_only".
            key: Key inside that partition.
            expect_revision: Required current fingerprint (409 on mismatch).

        Returns:
            True when an entry was removed.

        Raises:
            EntryNotFoundError: The entry does not exist.
            EntryConflictError: revision mismatch.
            StoreWriteError: lock failure or unusable source file.
        """
        with _STRICT_WRITE_LOCK:
            handle = self._acquire_lock_strict()
            try:
                raw_bytes, raw = self._read_strict()
                current = raw[section].get(key)
                if not isinstance(current, dict):
                    raise EntryNotFoundError(f"收藏条目不存在: {section}:{key}")
                if expect_revision and FavoritesStore.entry_revision(current) != expect_revision:
                    raise EntryConflictError("条目已在别处被修改（revision 过期）")
                raw[section].pop(key, None)
                self._write_strict(raw_bytes, raw)
                self.data.setdefault(section, {}).pop(key, None)
                return True
            finally:
                FavoritesStore._release_lock(handle)

    def bump_use_count(self, entry: dict[str, Any], *, delta: int = 1) -> int:
        """Increment `use_count` of one entry inside the lock (no stale snapshot).

        Args:
            entry: Entry object (or anything `locate_entry` can resolve).
            delta: Increment; defaults to 1.

        Returns:
            The new `use_count` (0 when the entry vanished meanwhile).
        """
        section, key = self.locate_entry(entry)
        with _STRICT_WRITE_LOCK:
            handle = self._acquire_lock_strict()
            try:
                raw_bytes, raw = self._read_strict()
                current = raw[section].get(key)
                if not isinstance(current, dict):
                    return 0
                current = dict(current)
                new_count = int(current.get("use_count") or 0) + int(delta)
                current["use_count"] = new_count
                raw[section][key] = current
                self._write_strict(raw_bytes, raw)
                self.data.setdefault(section, {})[key] = normalize_favorite_entry(
                    current, is_local_only=(section == "local_only")
                )
                return new_count
            finally:
                FavoritesStore._release_lock(handle)

    def add_from_civitai(
        self,
        detail: dict[str, Any],
        *,
        version_id: int | str | None = None,
        local_name: str = "",
        local_path: str = "",
        note: str = "",
    ) -> tuple[str, dict[str, Any]]:
        """Add or refresh one entry from a Civitai detail payload (strict path).

        Args:
            detail: Civitai `/api/v1/models/{id}` payload.
            version_id: Pinned version id; falls back to the newest.
            local_name: Local file name (optional).
            local_path: Local file path (optional).
            note: Note used only when the entry is new or has none.

        Returns:
            ("added" | "updated", normalized entry).

        Raises:
            ValueError: When the payload is unusable.
            StoreWriteError: lock failure or unusable source file.
        """
        raw_entry = build_favorite_entry(
            detail,
            version_id=version_id,
            local_name=local_name,
            local_path=local_path,
            note=note,
        )
        mid = raw_entry["model_id"]
        vid = raw_entry["version_id"]
        key = f"{mid}@{vid}" if vid is not None else f"{mid}@"
        with _STRICT_WRITE_LOCK:
            handle = self._acquire_lock_strict()
            try:
                raw_bytes, raw = self._read_strict()
                existing = raw["models"].get(key)
                if isinstance(existing, dict):
                    merged = merge_favorite_entry(existing, raw_entry)
                    action = "updated"
                else:
                    merged = raw_entry
                    action = "added"
                raw["models"][key] = merged
                self._write_strict(raw_bytes, raw)
                norm = normalize_favorite_entry(merged, is_local_only=(vid is None))
                self.data["models"][key] = norm
                return action, norm
            finally:
                FavoritesStore._release_lock(handle)

    async def scan_local(
        self,
        models_root: Path,
        hash_lookup=None,
        detail_fetcher=None,
        force: bool = False,
    ) -> dict[str, int]:
        """Scan `models_root/{Stable-diffusion,Lora}` and enrich via SHA256 lookup."""
        hash_lookup = hash_lookup or fetch_version_by_hash
        detail_fetcher = detail_fetcher or fetch_model_detail

        stats = {"scanned": 0, "added": 0, "updated": 0, "skipped": 0, "failed": 0}
        changes: list[dict[str, Any]] = []
        files: list[tuple[Path, str]] = []
        for dirname, mtype in DIR_TYPE.items():
            d = models_root / dirname
            if not d.is_dir():
                continue
            for f in sorted(d.iterdir()):
                if f.is_file() and f.suffix.lower() in MODEL_EXTS:
                    files.append((f, mtype))

        for f, mtype in files:
            stats["scanned"] += 1
            fname = f.name
            stem = f.stem
            try:
                st = f.stat()
                mtime = st.st_mtime
                fsize = st.st_size
            except OSError:
                stats["failed"] += 1
                continue

            if not force:
                existing = self.find_entry(fname) or self.find_entry(stem)
                if existing and existing.get("file_mtime") == mtime:
                    stats["skipped"] += 1
                    continue

            sha = ""
            ver = None
            try:
                sha = await compute_sha256_async(f)
                ver = await hash_lookup(sha)
            except Exception:
                pass

            is_new = (self.find_entry(fname) or self.find_entry(stem)) is None

            if ver:
                mid = _to_int_or_none(ver.get("modelId"))
                vid = _to_int_or_none(ver.get("id"))
                key = f"{mid}@{vid}"
                existing = self.data["models"].get(key) or {}
                raw: dict[str, Any] = {
                    **existing,
                    "name": existing.get("name") or stem,
                    "local_name": fname,
                    "type": mtype,
                    "model_id": mid,
                    "version_id": vid,
                    "local_path": str(f),
                    "file_hash": sha,
                    "file_mtime": mtime,
                    "file_size": fsize,
                    "added_at": existing.get("added_at") or time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "use_count": existing.get("use_count", 0),
                    "note": existing.get("note", ""),
                }
                if mid is not None:
                    try:
                        detail = await detail_fetcher(mid)
                        if detail:
                            picked_ver = next(
                                (v for v in (detail.get("modelVersions") or []) if _to_int_or_none(v.get("id")) == vid),
                                None,
                            )
                            base_raw = (picked_ver or {}).get("baseModel") or ((detail.get("baseModels") or [None])[0])
                            raw["base_model_raw"] = str(base_raw or "")
                            raw["ecosystem"] = normalize_ecosystem(base_raw)
                            raw["name"] = (detail.get("name") or raw["name"]).strip()
                            raw["civitai_name"] = detail.get("name") or ""
                            raw["nsfw"] = bool(detail.get("nsfw"))
                            if picked_ver:
                                raw["trigger_words"] = (picked_ver.get("trainedWords") or [])[:20]
                                raw["version_name"] = picked_ver.get("name") or ""
                    except Exception:
                        pass
                norm = normalize_favorite_entry(raw, is_local_only=False)
                self.data["models"][key] = norm
                changes.append({
                    "section": "models",
                    "key": key,
                    "patch": {k: v for k, v in norm.items() if k in SCAN_PATCH_FIELDS},
                    "create": norm,
                    "skip_if_missing": True,
                })
            else:
                existing = self.data["local_only"].get(stem) or {}
                raw = {
                    **existing,
                    "name": stem,
                    "local_name": fname,
                    "type": mtype,
                    "local_path": str(f),
                    "file_hash": sha,
                    "file_mtime": mtime,
                    "file_size": fsize,
                    "added_at": existing.get("added_at") or time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "use_count": existing.get("use_count", 0),
                    "note": existing.get("note", ""),
                }
                norm = normalize_favorite_entry(raw, is_local_only=True)
                self.data["local_only"][stem] = norm
                changes.append({
                    "section": "local_only",
                    "key": stem,
                    "patch": {k: v for k, v in norm.items() if k in SCAN_PATCH_FIELDS},
                    "create": norm,
                    "skip_if_missing": True,
                })

            stats["updated" if not is_new else "added"] += 1

        # 只按本次扫描命中的键/字段合并写回：期间被删被改的条目不会被旧快照盖回
        if changes:
            self.write_entries(changes)
        return stats
