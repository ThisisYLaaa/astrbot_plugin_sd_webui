"""civitai.red 逆向接口模块（基于浏览器缓存登录态）。

逆向结论（2026-08 验证）：
- civitai.red 是 civitai.com 的镜像域，前端为 Next.js + tRPC，但公开 JSON API 直接可用：
    GET /api/v1/models?query=...&types=...&sort=...&period=...&limit=...&cursor=...
    GET /api/v1/models/{id}
- 直连 / 系统 Chrome 会被 SSL 断开（TLS 指纹校验），requests + 真实浏览器 UA/Referer 可通；
  requests 失败时自动回退到 Playwright 持久化上下文（browser_data，含登录 cookie）执行 fetch。
- 登录态从浏览器缓存提取：Chrome Cookies 为 DPAPI + AES-GCM(v10) 加密，需用
  Local State 中的 encrypted_key 解密。

接口方法：
    search_models(query, types=None, base_models=None, sort="Most Downloaded",
                  period="AllTime", limit=20, cursor=None, nsfw=None) -> dict
    get_model_detail(model_id) -> dict
    get_model_versions(model_id) -> list[dict]   # 简化的版本/文件信息
"""
from __future__ import annotations

import base64
import ctypes
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path

import requests

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    _HAS_CRYPTO = True
except ImportError:
    _HAS_CRYPTO = False

BASE_DIR = Path(__file__).resolve().parent
BROWSER_USER_DATA_DIR = BASE_DIR / "browser_data"
COOKIES_DB = BROWSER_USER_DATA_DIR / "Default" / "Network" / "Cookies"
LOCAL_STATE = BROWSER_USER_DATA_DIR / "Local State"

BASE_URL = "https://civitai.red"
API_V1 = f"{BASE_URL}/api/v1"

MODEL_TYPES = (
    "Checkpoint", "TextualInversion", "Hypernetwork", "AestheticGradient",
    "LORA", "Controlnet", "Poses", "Wildcards", "Workflows", "Other",
)
SORTS = (
    "Highest Rated", "Most Downloaded", "Most Liked", "Most Discussed",
    "Most Collected", "Most Images", "Newest", "Oldest",
)
PERIODS = ("AllTime", "Year", "Month", "Week", "Day")
BASE_MODELS = (
    "SD 1.5", "SD 1.4", "SDXL 1.0", "SDXL Turbo", "SD 3", "SD 3.5",
    "Illustrious", "Pony", "NoobAI", "Flux.1 D", "Flux.1 S", "Flux.1 K",
    "Flux.1 G", "Hunyuan", "PixArt", "Playground", "Cascade", "Other",
)

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36",
    "Accept": "application/json",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Referer": f"{BASE_URL}/",
}

_session = None
_session_lock = threading.Lock()
_cookie_cache: dict | None = None
_cookie_mtime: float = 0.0


# ============ 浏览器缓存 cookie 提取 ============

def _dpapi_decrypt(blob: bytes) -> bytes:
    """Windows DPAPI 解密（CryptUnprotectData）。"""
    if os.name != "nt":
        raise OSError("DPAPI 仅在 Windows 可用")

    class DATA_BLOB(ctypes.Structure):
        _fields_ = [("cbData", ctypes.c_ulong), ("pbData", ctypes.POINTER(ctypes.c_char))]

    buf_in = ctypes.create_string_buffer(blob, len(blob))
    inblob = DATA_BLOB(len(blob), buf_in)
    outblob = DATA_BLOB()
    if not ctypes.windll.crypt32.CryptUnprotectData(
        ctypes.byref(inblob), None, None, None, None, 0, ctypes.byref(outblob)
    ):
        raise OSError("CryptUnprotectData failed")
    try:
        return ctypes.string_at(outblob.pbData, outblob.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(outblob.pbData)


def _get_master_key() -> bytes:
    """从 Local State 提取并解密 AES master key。"""
    if not LOCAL_STATE.exists():
        raise FileNotFoundError(f"未找到浏览器 Local State: {LOCAL_STATE}")
    state = json.loads(LOCAL_STATE.read_text(encoding="utf-8"))
    encrypted = base64.b64decode(state["os_crypt"]["encrypted_key"])
    if not encrypted.startswith(b"DPAPI"):
        raise ValueError("不支持的 key 前缀（可能为 App-Bound 加密）")
    return _dpapi_decrypt(encrypted[5:])


def _decrypt_cookie_value(value: bytes, master_key: bytes) -> str:
    if not value:
        return ""
    if value.startswith(b"v10") and _HAS_CRYPTO:
        nonce, ciphertext = value[3:15], value[15:]
        return AESGCM(master_key).decrypt(nonce, ciphertext, None).decode("utf-8", "ignore")
    return _dpapi_decrypt(value).decode("utf-8", "ignore")


def load_browser_cookies(force: bool = False) -> dict:
    """从工作目录的浏览器缓存（browser_data）提取 civitai.red 登录 cookie。

    结果按 Cookies 文件 mtime 缓存，浏览器写入新 cookie 后会自动重新提取。
    """
    global _cookie_cache, _cookie_mtime
    mtime = COOKIES_DB.stat().st_mtime if COOKIES_DB.exists() else 0
    if not force and _cookie_cache is not None and mtime == _cookie_mtime:
        return dict(_cookie_cache)
    if not COOKIES_DB.exists():
        return {}

    master_key = _get_master_key()
    tmp = tempfile.mktemp(suffix=".db")
    cookies: dict = {}
    try:
        sqlite3.connect(tmp).close()  # 预创建以允许 copy
        shutil_copied = _copy_db(COOKIES_DB, tmp)
        if not shutil_copied:
            return {}
        conn = sqlite3.connect(tmp)
        rows = conn.execute(
            "SELECT host_key, name, encrypted_value FROM cookies "
            "WHERE host_key LIKE ? OR host_key = ?",
            ("%.civitai.red", "civitai.red"),
        ).fetchall()
        conn.close()
        for _host, name, val in rows:
            try:
                dec = _decrypt_cookie_value(val, master_key)
                # 解密结果尾部为明文，取最后一个可见 ASCII 段（避开噪声前缀）
                m = re.search(r"([\x20-\x7e]+)$", dec)
                if m:
                    cookies[name] = m.group(1)
            except Exception:
                continue
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    _cookie_cache, _cookie_mtime = dict(cookies), mtime
    return cookies


def _copy_db(src: Path, dst: str) -> bool:
    import shutil
    try:
        shutil.copy2(src, dst)
        return True
    except Exception:
        return False


def get_session() -> requests.Session:
    """带浏览器 cookie 的 requests.Session（线程安全单例）。"""
    global _session
    with _session_lock:
        if _session is None:
            s = requests.Session()
            s.headers.update(DEFAULT_HEADERS)
            s.cookies.update(load_browser_cookies())
            _session = s
        return _session


# ============ 核心 HTTP ============

class CivitaiError(Exception):
    """civitai.red API 请求失败。"""


def _validate_enum(value, allowed: tuple, name: str) -> str:
    if value is None:
        return value
    if value not in allowed:
        raise ValueError(
            f"{name} 必须是以下之一：{', '.join(allowed)}（实际：{value!r}）"
        )
    return value


def _api_get(path: str, params: dict | None = None, retries: int = 3) -> dict:
    """GET /api/v1/...。

    civitai.red 有 TLS 风控（偶发 SSL EOF / ERR_CONNECTION_CLOSED）：
    requests 失败时按退避重试，最后回退到 Playwright 浏览器 fetch。
    """
    url = f"{API_V1}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            resp = get_session().get(url, timeout=20)
            if resp.status_code >= 400:
                raise CivitaiError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            return resp.json()
        except (requests.RequestException, CivitaiError) as e:
            if attempt == retries - 1:
                last_err = e
            time.sleep(1.5 * (attempt + 1))
    try:
        return _api_get_via_browser(url)
    except Exception as e:
        raise CivitaiError(f"API 请求失败（requests 重试 {retries} 次 + 浏览器回退均失败）: {last_err} / {e}")


def _api_get_via_browser(url: str) -> dict:
    """回退方案：通过 Playwright 持久化上下文（浏览器缓存登录态）fetch。"""
    from playwright.sync_api import sync_playwright
    p = sync_playwright().start()
    try:
        ctx = p.chromium.launch_persistent_context(
            user_data_dir=str(BROWSER_USER_DATA_DIR),
            headless=True,
            args=["--disable-blink-features=AutomationControlled", "--no-first-run"],
        )
        page = ctx.new_page()
        try:
            page.goto(BASE_URL, wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(2000)
            result = page.evaluate(
                """async (url) => {
                    const resp = await fetch(url, { headers: { 'Accept': 'application/json' } });
                    const text = await resp.text();
                    return { status: resp.status, text };
                }""",
                url,
            )
            if result["status"] >= 400:
                raise CivitaiError(
                    f"HTTP {result['status']}: {result['text'][:300]}")
            return json.loads(result["text"])
        finally:
            page.close()
            ctx.close()
    finally:
        p.stop()


# ============ 对外接口 ============

def search_models(
    query: str = "",
    types: str | list[str] | None = None,
    base_models: str | list[str] | None = None,
    sort: str = "Most Downloaded",
    period: str = "AllTime",
    limit: int = 20,
    cursor: int | None = None,
    nsfw: bool | None = None,
    tag: str = "",
    username: str = "",
    favorites: bool | None = None,
    hidden: bool | None = None,
) -> dict:
    """搜索模型。

    返回 {"items": [...], "metadata": {...}}，其中每个 item 含：
    id / name / description(HTML) / type / nsfw / baseModels / tags /
    stats(downloadCount...) / creator / modelVersions(含 trainedWords、files、downloadUrl)。

    分页：下一页用返回 metadata.nextCursor 传入 cursor。
    """
    if query is None:
        query = ""
    _validate_enum(sort, SORTS, "sort")
    _validate_enum(period, PERIODS, "period")
    if isinstance(types, str):
        types = [types]
    if types:
        for t in types:
            _validate_enum(t, MODEL_TYPES, "types")
    if isinstance(base_models, str):
        base_models = [base_models]
    if base_models:
        for b in base_models:
            _validate_enum(b, BASE_MODELS, "base_models")

    params = {
        "query": query,
        "sort": sort,
        "period": period,
        "limit": min(max(int(limit), 1), 200),
        "tag": tag,
        "username": username,
    }
    if cursor is not None:
        params["cursor"] = int(cursor)
    if types:
        params["types"] = ",".join(types)
    if base_models:
        params["baseModels"] = ",".join(base_models)
    if nsfw is not None:
        params["nsfw"] = "true" if nsfw else "false"
    if favorites is not None:
        params["favorites"] = "true" if favorites else "false"
    if hidden is not None:
        params["hidden"] = "true" if hidden else "false"
    return _api_get("/models", params)


def get_model_detail(model_id: int) -> dict:
    """获取模型详细信息（含全部 modelVersions、trainedWords、files、downloadUrl）。"""
    return _api_get(f"/models/{int(model_id)}")


def get_model_versions(model_id: int) -> list[dict]:
    """获取模型全部版本的简化信息。

    每个版本：id / name / baseModel / trainedWords(触发词) / primary_file / download_url
    """
    detail = get_model_detail(model_id)
    versions = []
    for v in detail.get("modelVersions", []):
        files = v.get("files", [])
        primary = None
        for f in files:
            if f.get("primary") or (primary is None):
                primary = f
        versions.append({
            "id": v.get("id"),
            "name": v.get("name"),
            "baseModel": v.get("baseModel"),
            "baseModelType": v.get("baseModelType"),
            "status": v.get("status"),
            "trainedWords": v.get("trainedWords", []),
            "description": v.get("description"),
            "primary_file": {
                "id": primary.get("id") if primary else None,
                "name": primary.get("name") if primary else None,
                "sizeKB": primary.get("sizeKB") if primary else None,
            } if primary else None,
            "file_name": primary.get("name") if primary else None,
            "file_size_kb": primary.get("sizeKB") if primary else None,
            "download_url": build_download_url(
                v.get("id"), primary.get("id") if primary else None
            ),
        })
    return versions


def get_trigger_words(model_id: int) -> list[str]:
    """获取模型最新版本的 Trigger Words（trainedWords）。"""
    detail = get_model_detail(model_id)
    versions = detail.get("modelVersions", [])
    if not versions:
        return []
    return versions[0].get("trainedWords", [])


def versions_from_search_item(item: dict) -> list[dict]:
    """从搜索结果 item 中提取版本摘要（无需额外 API 调用）。

    搜索 API 已返回该模型的全部版本（含 index 排序），
    每个版本含 id/name/baseModel/trainedWords/主文件。
    """
    out = []
    for v in item.get("modelVersions") or []:
        files = v.get("files") or []
        primary = None
        for f in files:
            if f.get("primary") or (primary is None):
                primary = f
        out.append({
            "id": v.get("id"),
            "name": v.get("name"),
            "baseModel": v.get("baseModel"),
            "baseModelType": v.get("baseModelType"),
            "status": v.get("status"),
            "trainedWords": list(v.get("trainedWords") or []),
            "file_name": primary.get("name") if primary else None,
            "file_size_kb": primary.get("sizeKB") if primary else None,
            "url": f"{BASE_URL}/models/{item.get('id')}?modelVersionId={v.get('id')}",
        })
    return out


def build_download_url(version_id: int, file_id: int | None = None) -> str:
    """构建模型文件下载链接（需登录态；可用浏览器下载流）。"""
    if file_id:
        return f"{BASE_URL}/api/download/models/{version_id}?fileId={file_id}"
    return f"{BASE_URL}/api/download/models/{version_id}"


# ============ 下载 / URL 解析 / 精简信息 ============

def parse_model_url_parts(url: str) -> tuple[int | None, int | None]:
    """从 civitai(.red/.com) 模型页 URL 中提取 (model_id, version_id)。

    支持格式：
        https://civitai.red/models/2496808/remielle-dan-anima?modelVersionId=3176756
        https://civitai.red/models/934764/miaomiao-harem?modelVersionId=3153747
        https://civitai.com/models/1661534
    返回 (None, None) 表示不是模型页 URL。
    """
    m = re.search(r"/models/(\d+)", url or "")
    if not m:
        return None, None
    model_id = int(m.group(1))
    vm = re.search(r"[?&]modelVersionId=(\d+)", url or "")
    version_id = int(vm.group(1)) if vm else None
    return model_id, version_id


def parse_model_url(url: str) -> int | None:
    """从 civitai(.red/.com) 模型页 URL 中提取 model id（版本信息见 parse_model_url_parts）。

    支持格式：
        https://civitai.red/models/2496808/remielle-dan-anima?modelVersionId=3176756
        https://civitai.com/models/1661534
    返回 None 表示不是模型页 URL。
    """
    model_id, _ = parse_model_url_parts(url)
    return model_id


def pick_version(model_detail: dict, version_id: int | None = None) -> dict | None:
    """从模型详情中选择版本：优先指定 version_id，否则取首个 Published 版本。"""
    versions = model_detail.get("modelVersions") or []
    if version_id is not None:
        for v in versions:
            if str(v.get("id")) == str(version_id):
                return v
    for v in versions:
        if v.get("status", "Published") == "Published":
            return v
    return versions[0] if versions else None


def pick_file(version: dict, file_id: int | None = None) -> dict | None:
    """从版本中选择文件：优先指定 file_id，否则取 primary 文件。"""
    files = version.get("files") or []
    if file_id is not None:
        for f in files:
            if str(f.get("id")) == str(file_id):
                return f
    for f in files:
        if f.get("primary"):
            return f
    return files[0] if files else None


def get_model_compact(model_id: int, version_id: int | None = None,
                      file_id: int | None = None) -> dict:
    """获取模型下载所需的核心信息（一次 API 调用，避免多次请求）。

    返回 dict：model_id / title / model_type / base_model / version_id / version_name /
    file_id / file_name / file_size_kb / download_url / trained_words / description
    （description 为纯文本，剥离 HTML 标签）
    """
    detail = get_model_detail(model_id)
    version = pick_version(detail, version_id)
    version_id_out = None
    version_name = None
    base_model = None
    trained_words: list[str] = []
    version_description = ""
    file = None
    if version is not None:
        version_id_out = version.get("id")
        version_name = version.get("name")
        base_model = version.get("baseModel")
        trained_words = list(version.get("trainedWords") or [])
        version_description = version.get("description") or ""
        file = pick_file(version, file_id)
    file_id_out = None
    file_name = None
    file_size_kb = None
    if file is not None:
        file_id_out = file.get("id")
        file_name = file.get("name")
        file_size_kb = file.get("sizeKB")
    # 简介：合并所选版本描述 + 模型级描述（避免二选一丢失信息，
    # 例如 Outfit/触发词列表可能只写在某一级描述里）
    # 版本描述与模型描述常常是同一段内容的复制，按「空白归一化」去重，避免简介重复两遍
    desc_parts: list[str] = []
    seen: set[str] = set()

    def _add_desc(t: str) -> None:
        norm = " ".join(t.split())
        if norm and norm not in seen:
            seen.add(norm)
            desc_parts.append(t)

    if version_description:
        _add_desc(_html_to_text(version_description))
    _add_desc(_html_to_text(detail.get("description") or ""))
    description = "\n\n".join(p for p in desc_parts if p)
    return {
        "model_id": model_id,
        "title": (detail.get("name") or "").strip(),
        "model_type": (detail.get("type") or "").strip(),
        "base_models": detail.get("baseModels") or [],
        "version_id": version_id_out,
        "version_name": version_name,
        "base_model": base_model,
        "file_id": file_id_out,
        "file_name": file_name,
        "file_size_kb": file_size_kb,
        "trained_words": trained_words,
        "description": description,
        "download_url": build_download_url(version_id_out, file_id_out) if version_id_out else "",
        "is_lora": (detail.get("type") or "").lower() == "lora",
    }


def _html_to_text(html: str) -> str:
    """HTML → 纯文本（去掉标签、解码实体、压缩空白）。"""
    if not html:
        return ""
    import html as _html
    text = re.sub(r"<br\s*/?>", "\n", html)
    text = re.sub(r"</(p|div|h\d|li|ul|ol)>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = _html.unescape(text)
    lines = [ln.strip() for ln in text.splitlines()]
    text = "\n".join([ln for ln in lines if ln])
    return text[:20000]


def stream_download(download_url: str, save_path: Path | str, timeout: int = 3600,
                    chunk_size: int = 1 << 20,
                    proxies: dict | None = None) -> tuple[bool, str]:
    """流式下载模型文件到本地（requests 直连，无需浏览器）。

    依赖浏览器缓存的登录 cookie；civitai.red 偶发 SSL 风控，
    失败时自动重试 2 次。返回 (成功?, 错误信息或空串)。

    proxies: 显式指定代理（如 {"http": "...", "https": "..."}）。
        文件会 302 跳转到 b2.civitai.com，某些环境下环境变量里的代理到不了该域，
        需要传入系统代理。None 表示沿用 requests 默认（环境变量）。
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = save_path.with_suffix(save_path.suffix + ".part")
    for attempt in range(3):
        try:
            with get_session().get(download_url, stream=True, timeout=60,
                                   allow_redirects=True, proxies=proxies) as r:
                if r.status_code >= 400:
                    raise CivitaiError(f"HTTP {r.status_code}: {r.text[:200]}")
                total = int(r.headers.get("Content-Length") or 0)
                done = 0
                with open(tmp_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        f.write(chunk)
                        done += len(chunk)
                if total and done < total:
                    raise CivitaiError(f"文件不完整 {done}/{total} bytes")
            tmp_path.replace(save_path)
            return True, ""
        except Exception as e:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            if attempt == 2:
                return False, str(e)
            time.sleep(2 * (attempt + 1))
    return False, "未知错误"


def format_search_result(items: list[dict]) -> str:
    """将搜索结果格式化为易读文本（供 AI/命令行展示）。

    每个条目显示：id / 名称 / 类型 / 底模 / 下载量 / NSFW / 版本数 / 首个触发词。
    """
    lines = []
    for it in items:
        stats = it.get("stats", {})
        versions = it.get("modelVersions") or []
        base = it.get("baseModels") or []
        vcount = len(versions)
        vname = versions[0].get("name") if versions else ""
        tw = ""
        if versions:
            tws = versions[0].get("trainedWords") or []
            if tws:
                tw = f" | trigger: {tws[0][:60]}"
        lines.append(
            f"[{it.get('id')}] {it.get('name')} "
            f"| type={it.get('type')} | base={','.join(base)} "
            f"| dl={stats.get('downloadCount', 0)} | nsfw={it.get('nsfw')} "
            f"| 版本数={vcount}" + (f"（{vname}）" if vcount else "")
            + tw
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    def _main(argv):
        if len(argv) >= 2 and argv[1] in ("search", "detail"):
            cmd = argv[1]
            if cmd == "search":
                q = argv[2] if len(argv) > 2 else ""
                kwargs = {}
                for a in argv[3:]:
                    if "=" in a:
                        k, v = a.split("=", 1)
                        kwargs[k] = v
                res = search_models(query=q, **kwargs)
                print(format_search_result(res.get("items", [])))
                print("metadata:", res.get("metadata"))
            else:
                mid = int(argv[2])
                d = get_model_detail(mid)
                print(json.dumps({
                    "id": d.get("id"),
                    "name": d.get("name"),
                    "type": d.get("type"),
                    "baseModels": d.get("baseModels"),
                    "tags": d.get("tags"),
                    "versions": get_model_versions(mid),
                }, ensure_ascii=False, indent=2))
        else:
            print(__doc__)

    _main(sys.argv)
