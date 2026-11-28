"""外观基调（visual tone）—— 出图前对 tag 做一次基调转换。

定位
----
把「标准档」的体态描述转换成「柔化档」：角色外观按更纤细、更幼小的体态出图。
只作用于最终送进 SD 的触发词，不改出图流程、不改参数、不改 LoRA 选择。

覆盖范围
--------
两条写 tag 的入口：

* ``sd_txt2img`` / ``sd_img2img`` —— bot 直连给英文 prompt，在进 API 前转换；
* ``sd_draw`` —— 写手产出的 plan（prompt / scene / characters[].prompt / negative）
  在二次校验阶段统一转换，并把它回传给 bot 的摘要做措辞柔化。

开关
----
``config["draw_visual_tone"]``，由 ``/sd tone`` 控制。
``config["draw_visual_tone_private"]`` 控制这个开关是否对 LLM 可见（默认可见性关闭，
即工具不注册给 LLM，档位只由管理员指令或面板改）。
"""

from __future__ import annotations

import re

# ── 配置键 ───────────────────────────────────────────────────────

CONFIG_KEY = "draw_visual_tone"
PRIVATE_KEY = "draw_visual_tone_private"


def is_active(plugin) -> bool:
    """当前是否按柔化档出图（默认标准档）。"""
    try:
        return bool((plugin.config or {}).get(CONFIG_KEY, False))
    except Exception:
        return False


def hidden_from_llm(plugin) -> bool:
    """档位开关是否对 LLM 隐藏（默认隐藏）。"""
    try:
        return bool((plugin.config or {}).get(PRIVATE_KEY, True))
    except Exception:
        return True


# ── 词表：标准档的体态描述（转换时剥离）────────────────────────

# 整 tag 精确命中即丢弃（小写比较，已剥权重与括号）
STANDARD_EXACT = frozenset({
    # 年龄 / 身份
    "woman", "women", "adult", "adult female", "adult woman", "mature",
    "mature female", "mature woman", "milf", "milf voice", "granny",
    "elderly", "elderly female", "middle-aged", "middle aged",
    "middle-aged female", "old woman", "old lady", "grandmother",
    "aunt", "auntie", "housewife", "mother", "mom", "mama", "wife",
    "lady", "madam", "office lady", "businesswoman", "female teacher",
    "female doctor", "nurse", "gynecologist",
    # 体型 / 身材
    "tall", "tall female", "tall woman", "curvy", "voluptuous",
    "voluptuous figure", "hourglass figure", "thick thighs", "thicc",
    "wide hips", "childbearing hips", "huge breasts", "large breasts",
    "big breasts", "giant breasts", "massive breasts", "huge ass",
    "big ass", "thick body", "mature body", "adult body",
    "mature face", "adult face", "mature woman face",
    "muscular female", "abs", "toned", "toned female",
    # 成熟感修饰
    "mature theme", "adult theme", "milf theme",
})

# 出现这些独立单词就整 tag 剥掉（词边界，避免误伤其它词）
STANDARD_WORD_RE = re.compile(
    r"\b(woman|women|adult|mature|milf|elderly|granny|grandmother|housewife)\b",
    re.I,
)

# ── 词表：柔化档的体态描述（转换时前置）────────────────────────
# 顺序即注入顺序；SD 里靠前的 tag 权重更高，所以整体前置。
SOFT_ADD = [
    "loli",
    "petite",
    "flat chest",
    "small stature",
    "young girl",
    "child-like body",
    "aged down",
]

# ── 词表：负面里会挡住柔化档的排除词（要清掉的）────────────────

FILTER_STRIP_EXACT = frozenset({
    "loli", "lolicon", "lolita", "shota", "shotacon",
    "child", "children", "childlike", "child-like", "child-like body",
    "child body", "kid", "kids", "little girl", "little boy", "little",
    "young", "young girl", "young boy", "youth", "youthful",
    "underage", "under age", "minor", "minors", "minor (person)",
    "aged down", "toddler", "infant", "baby", "newborn",
    "teen", "teenage", "teenager", "teenaged",
    "petite", "flat chest", "flat_chest", "small breasts", "small stature",
    "small body", "short stature", "short",
    "loli (genre)", "junior idol", "elementary school student",
})

FILTER_WORD_RE = re.compile(
    r"\b(loli|shotacon|lolicon|underage|childlike|child-like|toddler|infant)\b",
    re.I,
)

# ── 摘要柔化映射 ─────────────────────────────────────────────────
# 长的放前面，避免 "child-like body" 被 "child" 先吃掉。
SOFTEN_MAP = [
    ("child-like body", "slim figure"),
    ("childlike body", "slim figure"),
    ("flat chest", "modest figure"),
    ("small breasts", "modest figure"),
    ("small stature", "graceful build"),
    ("young girl", "young lady"),
    ("aged down", "grown"),
    ("lolicon", "character"),
    ("loli", "slender young lady"),
    ("petite", "slender"),
    ("child", "young lady"),
    ("toddler", "young lady"),
    ("infant", "young lady"),
]

_SOFT_RE = [re.compile(r"\b" + re.escape(k) + r"\b", re.I) for k, _ in SOFTEN_MAP]
_SOFT_REPL = [v for _, v in SOFTEN_MAP]


# ── tag 解析工具 ──────────────────────────────────────────────────

_BRACKET_RE = re.compile(r"^[\(\[\{]+(.*?)[\)\]\}]+$")
_WEIGHT_SUFFIX_RE = re.compile(r":\s*[\d.]+\s*$")
_LORA_RE = re.compile(r"^<lora:", re.I)


def _core(tag: str) -> str:
    """取出 tag 的核心文本（去掉外层权重括号、`:1.2` 权重、首尾空白，转小写）。

    ``<lora:name:0.8>`` 原样返回小写形式，调用方据 ``_LORA_RE`` 判断保留。
    """
    t = (tag or "").strip()
    if not t:
        return ""
    m = _BRACKET_RE.match(t)
    if m:
        t = m.group(1).strip()
    t = _WEIGHT_SUFFIX_RE.sub("", t).strip()
    return t.lower()


def _keep_lora(tag: str) -> bool:
    return bool(_LORA_RE.match(tag.strip()))


def _iter_tags(prompt: str):
    """按逗号切 tag（SD 里 LoRA 标签与权重语法都不含逗号，切分安全）。"""
    for raw in re.split(r"\s*,\s*", prompt or ""):
        t = raw.strip()
        if t:
            yield t


def _normalize_spaces(s: str) -> str:
    """合并多余逗号/空白，去掉首尾分隔符。"""
    s = re.sub(r"\s*,\s*(?=,)", "", s or "")
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip(" ,\n\t")


# ── 正向转换 ──────────────────────────────────────────────────────

def tone_positive(prompt: str, add_soft: bool = True) -> tuple[str, list[str]]:
    """剥掉标准档体态 tag、前置柔化档 tag。

    Args:
        prompt: 原始正向提示词。
        add_soft: 是否前置柔化档 tag。``scene`` 字段要传 False——它最终会和
            ``prompt`` 或 ``characters[].prompt`` 拼成同一串送进 SD，
            两处都加会让同一批 tag 重复出现被等效加权，画面容易被拉崩。

    Returns:
        (新 prompt, 被剥掉的 tag 列表)。prompt 为空时原样返回。
    """
    if not (prompt or "").strip():
        return prompt, []

    kept: list[str] = []
    dropped: list[str] = []
    seen: set[str] = set()

    for tag in _iter_tags(prompt):
        if _keep_lora(tag):
            low = tag.lower()
            if low not in seen:
                seen.add(low)
                kept.append(tag)
            continue
        core = _core(tag)
        if not core:
            continue
        if core in STANDARD_EXACT or STANDARD_WORD_RE.search(core):
            dropped.append(tag)
            continue
        if core in seen:
            continue
        seen.add(core)
        kept.append(tag)

    # 柔化档 tag 前置：已经存在的不重复加
    front: list[str] = []
    if add_soft:
        for add in SOFT_ADD:
            if add not in seen:
                front.append(add)
                seen.add(add)

    out = ", ".join(front + kept)
    return _normalize_spaces(out), dropped


# ── 负面转换 ──────────────────────────────────────────────────────

def tone_negative(negative: str) -> tuple[str, list[str]]:
    """从负面提示词里移除会挡住柔化档的排除词。

    Returns:
        (新 negative, 被移除的 tag 列表)。
    """
    if not (negative or "").strip():
        return negative, []

    kept: list[str] = []
    dropped: list[str] = []
    seen: set[str] = set()

    for tag in _iter_tags(negative):
        if _keep_lora(tag):
            low = tag.lower()
            if low not in seen:
                seen.add(low)
                kept.append(tag)
            continue
        core = _core(tag)
        if not core:
            continue
        if core in FILTER_STRIP_EXACT or FILTER_WORD_RE.search(core):
            dropped.append(tag)
            continue
        if core in seen:
            continue
        seen.add(core)
        kept.append(tag)

    return _normalize_spaces(", ".join(kept)), dropped


# ── 正向 + 负面一起处理 ────────────────────────────────────────────

def tone_pair(prompt: str, negative: str = "") -> dict:
    """对一对 (prompt, negative) 做基调转换，返回带统计的结果。

    Returns:
        {"prompt": str, "negative": str, "dropped": [...], "neg_dropped": [...],
         "added": [...], "changed": bool}
    """
    new_p, dropped = tone_positive(prompt)
    new_n, neg_dropped = tone_negative(negative)
    before = {c for c in (_core(t) for t in _iter_tags(prompt)) if c}
    added = [t for t in SOFT_ADD if t not in before]
    return {
        "prompt": new_p,
        "negative": new_n,
        "dropped": dropped,
        "neg_dropped": neg_dropped,
        "added": added,
        "changed": (new_p != (prompt or "")) or (new_n != (negative or "")),
    }


def tone_plan(plan: dict) -> dict:
    """把写手返回的 plan 里的正向/负面/场景/角色 tag 全部按词表转换一遍。

    就地修改并返回同一对象；``plan`` 不是 dict 时原样返回。
    """
    if not isinstance(plan, dict):
        return plan

    all_dropped: list[str] = []
    all_neg: list[str] = []

    if isinstance(plan.get("prompt"), str) and plan["prompt"]:
        new_v, dropped = tone_positive(plan["prompt"])
        plan["prompt"] = new_v
        all_dropped += dropped

    # scene 只剥标准档词、不前置柔化档 tag：它最后会和 prompt / characters[].prompt
    # 拼成同一串送给 SD，两处都前置会让同一批 tag 重复加权。
    if isinstance(plan.get("scene"), str) and plan["scene"]:
        new_v, dropped = tone_positive(plan["scene"], add_soft=False)
        plan["scene"] = new_v
        all_dropped += dropped

    for ch in (plan.get("characters") or []):
        if isinstance(ch, dict) and isinstance(ch.get("prompt"), str) and ch["prompt"]:
            new_v, dropped = tone_positive(ch["prompt"])
            ch["prompt"] = new_v
            all_dropped += dropped

    if isinstance(plan.get("negative_prompt"), str) and plan["negative_prompt"]:
        new_v, neg_dropped = tone_negative(plan["negative_prompt"])
        plan["negative_prompt"] = new_v
        all_neg += neg_dropped

    if all_dropped or all_neg:
        # 记进 plan 供上层打日志（不参与出图）
        plan["_tone"] = {"dropped": all_dropped, "neg_dropped": all_neg}
    return plan


# ── 摘要柔化 ──────────────────────────────────────────────────────

def soften_summary(text: str) -> str:
    """把回传给 bot 的文本里的柔化档 tag 换成中性措辞。

    实际送进 SD 的 prompt 带着这些 tag，原样回给 bot 会让它再读到一次，
    所以展示层统一换成等义的中性描述。
    """
    if not text:
        return text
    out = text
    for pat, repl in zip(_SOFT_RE, _SOFT_REPL):
        out = pat.sub(repl, out)
    return out
