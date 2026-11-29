# SD WebUI 生图（astrbot_plugin_sd_webui）

让 AstrBot 通过本地 Stable Diffusion WebUI（推荐 Forge-Neo）的 `/sdapi` 出图：一条 `/sd` 指令族、一组 LLM function calling 工具，以及一个 LoRA / 底模管理面板。

> 版本见 `metadata.yaml`。面板页：`pages/lora_manager`（AstrBot「插件」页里的「LoRA 模型管理」）。

## 1. 功能特性

- **两条入口**：`/sd` 指令（人用）与 function calling 工具（模型自己用）。指令会调 `should_call_llm(False)`，不会额外触发一次 LLM 回复。
- **文生图 / 图生图**：`/sd img`、`/sd img2img`（同条消息带图），或工具 `sd_txt2img` / `sd_img2img`；工具调用可以逐次覆盖 Hires.fix 参数，指令走全局默认。
- **一句话出图 `sd_draw`**：中文需求 → 「写手」模型产出结构化 JSON（底模 / 尺寸 / 角色 / 场景 / 正负提示词）→ 插件二次校验（模型名是否真实存在、LoRA 与底模是否同族、权重上限、尺寸 16 对齐）→ 出图。写手只写外观与场景，`<lora:...>` 标签由插件按角色元数据注入。
- **双人同图**：`characters` 传两个角色；`draw_two_shot_mode=auto` 时，底模家族是 SDXL 系（或未识别出家族）且后端装了 Forge Couple 就走分区，否则走两段式（先出构图，再局部重绘第二个角色）。
- **缺 LoRA 就明确拒绝**：角色没有目标底模系的 LoRA 时不会硬画、不会偷换角色，而是回报缺哪个角色、需要哪个底模系。
- **底模 / VAE / Text Encoder 管理**：`/sd ckpt|vae|te` 与 `sd_switch_checkpoint` / `sd_set_vae` / `sd_set_text_encoder`；切底模后会按家族自动应用对应 VAE。
- **出图默认值跟随底模**：步数、采样器、CFG、尺寸取 `lora/base/*.json` 的 `recommended_settings`，元数据缺失才用内置兜底（不再由插件配置指定）。
- **Hires.fix**：放大算法、倍数、重绘幅度、二次步数有全局默认；`sd_set_hires_fix` 改完即持久化，Hires CFG 只能逐次/用工具设置（配置项里没有它）。
- **LoRA 元数据目录**：`lora/base|character|style/*.json` 存触发词、服装、适配底模系、推荐参数与画风配方；`sd_list_loras` 会把负面提示词参考、使用规则、画风模板一起交给模型。
- **Civitai**：指令内搜索与详情（`/sd civ search|info`）；面板内搜索、下载新版本、版本检查，下载后可选择「⬇+AI」接力写元信息。
- **AI 元信息**：用 LLM 把模型文件规格化成 `lora/*.json`（`/sd meta run [base|character]`，或面板「AI 元信息」页）。
- **进程托管**：`/sd start|stop` 自动识别 Forge-Neo / 旧版 Forge / 原版 SD，用 conda 环境或内置 Python 起 `launch.py --nowebui --api --port 7860`。
- **出图基调档**：`soft` / `standard` 两档，按词表转换 tag 并柔化回传摘要；默认对 LLM 隐藏。

## 2. 前置条件

- 一个开好 API 的 SD WebUI：
  - 推荐 **SD WebUI Forge-Neo**（分区、两段式、VAE / Text Encoder 切换都是按它实现的），启动参数必须带 `--api`；
  - 旧版 Forge 与原版 SD 也能连（走标准 `/sdapi/v1/*`），高级项按后端能力自动降级；
  - 插件自己拉进程时固定使用 `--nowebui --api --port 7860`，所以 `sd_url` 要与端口一致。
- Forge-Neo 需要 Python 3.13，建议用独立 conda 环境（如 `conda create -n sd-webui python=3.13`），配置项 `sd_conda_env` 填环境名。
- **`civ_shared.py` / `civitai_api.py`（仓库自带，不再需要外部目录）**：`vendor/` 里放了一份快照，`civitai_shared.py` 在导入期按「外部 `AutoCivitai`（`AUTOCIVITAI_DIR` 或自动探测）→ 仓库内 `vendor/`」的顺序加载，所以单独克隆本仓库就能起，不会再有 `No module named 'civ_shared'`。若你本地另有 `AutoCivitai` 目录，它会被优先使用（查找顺序 `AUTOCIVITAI_DIR` → `<AstrBot 环境目录>/AutoCivitai` → `~/AutoCivitai` → `~/AstrBot/AutoCivitai`）；Civitai 的搜索 / 详情 / 下载 / 版本检查都跑在这个模块上。
- Python 依赖：`aiohttp`、`requests`、`cryptography`、`pydantic`（AstrBot 自带，见 `requirements.txt`）；`playwright` 只有 Civitai 登录自动化那条路径需要。视觉回传另需 `Pillow` 与 `mcp`，缺了会自动降级成纯文本结果。

## 3. 安装

1. 把整个目录放到 `data/plugins/astrbot_plugin_sd_webui/`；
2. 重启 AstrBot，或在面板「插件」页重载（重载会重新注册 LLM 工具与 Web API）；
3. 面板「插件配置」里至少填 `sd_url`；要让插件代管进程再填 `sd_path`（留空 = 插件不启动子进程，你自己起 SD）；
4. 发 `/sd status` 验证连通，再发一次 `/sd img a cat` 试出图。

## 4. 配置说明

| 键 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `sd_url` | string | `http://127.0.0.1:7860` | SD WebUI API 地址 |
| `api_auth` | string | 空 | 对应 `--api-auth` 的 `username:password`，无认证留空 |
| `sd_path` | string | 空（需自行填写） | Forge-Neo 根目录（含 `launch.py`）；**留空则不启动子进程** |
| `sd_conda_env` | string | `sd-webui` | 拉进程用的 conda 环境名；清空则用当前 Python |
| `timeout` | int | `180` | 生图请求超时（秒）；框架侧 `tool_call_timeout` 必须 ≥ 此值（见常见问题） |
| `lora_model_dir` | string | 空 | LoRA 落地目录；留空用 SD 目录下 `models/Lora` |
| `sd_model_dir` | string | 空 | 底模落地目录；留空用 SD 目录下 `models/Stable-diffusion` |
| `save_dir` | string | 空 | `/sd save` 保存目录；留空存 `temp/sd_saved/` |
| `allowed_image_dir` | string | 空 | 允许 LLM 读取的本地图片白名单（逗号分隔）；插件 `temp/` 始终允许 |
| `tool_require_admin` | bool | `true` | LLM 生图工具是否仅限 AstrBot 管理员（只影响工具，不影响 `/sd`） |
| `register_legacy_tool_aliases` | bool | `true` | 额外注册 9 个旧版工具名 |
| `draw_writer_provider_id` | string | 空 | 写手模型（select_provider）；留空用当前会话模型 |
| `draw_writer_prompt_mode` | string | `full` | 写手看到的目录规模：`full`（约 5 万 token）/ `compact`（约 8 千） |
| `draw_nsfw` | bool | `true` | 允许写手直接产出露骨 tag 并在负面加反审查词；关掉则只画 SFW |
| `draw_default_hires` | bool | `true` | `sd_draw` 默认开 Hires.fix |
| `draw_vision_feedback` | bool | `true` | 把出图回传给模型看；关掉则只发给用户 |
| `draw_image_max_side` | int | `960` | 回传图片长边（约 1k 视觉 token/张） |
| `draw_cooldown_s` | int | `20` | 相同需求在冷却期内直接复用上次结果 |
| `draw_two_shot_mode` | string | `auto` | 双人同图：`auto` / `regional`（Forge Couple）/ `two_pass` |
| `draw_visual_tone` | bool | `false` | 柔化档开关，默认标准档（也可 `/sd tone soft\|standard`） |
| `draw_visual_tone_private` | bool | `true` | 档位对 LLM 隐藏：不注册 `sd_visual_tone`，`/sd tone` 仅管理员可改 |
| `hr_fix_enabled` | bool | `true` | 默认启用 Hires.fix |
| `hr_upscaler` | string | `4x-AnimeSharp` | 放大算法（需 SD 端已装该模型） |
| `hr_scale` / `hr_steps` / `hr_denoising_strength` | float/int/float | `2.0` / `12` / `0.35` | 放大倍数 / 二次采样步数 / 重绘幅度 |
| `search_nsfw` | bool | `true` | Civitai 搜索默认含 NSFW；命令里 `--sfw` 可单次关闭 |
| `ai_meta_provider_id` | string | 空 | AI 元信息模型；需 OpenAI 兼容类型 Provider，留空用当前会话模型 |
| `ai_rewrite_after_download` | bool | `true` | 下载完成自动接力 AI 元信息任务 |
| `replace_old_model` / `keep_old_backup` | bool | `true` / `false` | 新版本替换旧文件 / 替换时改成 `.bak_<时间戳>` 备份 |
| `ui_lora_view` / `ui_updates_view` | string | `card` / `list` | 面板默认视图，由工具栏按钮自动维护，一般不用手改 |

## 5. 使用方式

### 5.1 指令（统一 `/sd` 入口）

| 指令 | 说明 |
|---|---|
| `/sd` 或 `/sd help` | 命令列表 |
| `/sd img <prompt>` | 文生图（用当前底模推荐参数 + Hires 默认值） |
| `/sd img2img <prompt>` | 图生图，需同条消息附带图片 |
| `/sd status` | 连通性检查 + `cmd-flags` 版本探测 |
| `/sd start` / `/sd stop` | 启动 / 停止 SD 子进程 |
| `/sd models` | Checkpoint（前 20 个）/ LoRA / VAE / Text Encoder 列表 |
| `/sd models list\|check\|scan` | 列出索引 / 检查本地模型新版本 / 扫描落盘到 `local_models.json` |
| `/sd config` | 当前底模 + VAE + Text Encoder 状态 |
| `/sd ckpt <名称>` | 切换底模（精确名或模糊关键词） |
| `/sd vae <名称\|auto\|none>` | 设置 VAE |
| `/sd te <名称\|auto\|none>` | 设置 Text Encoder |
| `/sd timeout [秒]` | 查看 / 修改生图超时（最小 30） |
| `/sd auth [on\|off]` | 查看 / 修改 LLM 工具的管理员闸门 |
| `/sd tone [soft\|standard]` | 查看 / 切换出图基调档 |
| `/sd save [n]` | 把 `temp/` 里第 n 新的图另存到 `save_dir` |
| `/sd clear` | 清理临时图与缓存目录 |
| `/sd civ search <关键词> [页码] [--sfw\|--nsfw]` | Civitai 搜索（合并转发，分页走会话缓存） |
| `/sd civ info <UID>` | Civitai 模型详情 |
| `/sd meta status\|run [base\|character]\|stop\|ai` | AI 元信息任务：状态 / 启动 / 停止 / 查看配置 |

### 5.2 LLM 工具

| 工具名 | 作用 |
|---|---|
| `sd_draw` | 自然语言出图（推荐入口）：写手 → 校验 → 出图，可指定底模、角色（最多 2 个）、接触动作、是否 hires |
| `sd_txt2img` | 文生图直连：prompt / negative / steps / 尺寸 / 采样器 / CFG + 一整套 hires 覆盖 |
| `sd_img2img` | 图生图：`init_image` 支持 URL、data URL、白名单内本地路径；重绘幅度默认 0.75 |
| `sd_list_loras` | LoRA 清单 + 画风提示词模板 + 使用规则 + `negative_prompt_reference` |
| `sd_get_character_lora` | 某角色的全部底模变体与服装触发词 |
| `sd_get_current_model` | 当前底模名 / hash / SHA256 / 文件名 + 推荐参数 |
| `sd_get_model_config` | 底模 + VAE + Text Encoder 的完整状态 |
| `sd_switch_checkpoint` | 切底模（精确名或模糊匹配），返回新底模推荐参数 |
| `sd_set_vae` | VAE：名称 / `auto` / `none` |
| `sd_set_text_encoder` | Text Encoder：名称 / `auto` / `none`（后端不支持会降级提示） |
| `sd_get_model_recommendations` | 指定底模的前缀关键词与推荐参数；不传参则列可用底模 |
| `sd_set_hires_fix` | 修改 Hires.fix 开关与参数，改完持久化 |
| `sd_visual_tone` | 切换出图基调；`draw_visual_tone_private=true` 时**不注册**，LLM 看不到 |

旧版工具名（`register_legacy_tool_aliases=true`，默认开时一并注册）：`get_available_loras`、`get_character_lora`、`get_current_sd_model`、`get_sd_model_config`、`switch_sd_checkpoint`、`set_sd_vae`、`set_sd_text_encoder`、`set_sd_hires_fix`、`get_sd_model_recommendations`。

### 5.3 面板（`pages/lora_manager`）

六个页签：**LoRA 管理**（卡片/列表、搜索、编辑 JSON、全局配置）、**版本检查**（本地模型 vs Civitai 新版本、批量下载、`⬇+AI`）、**AI 元信息**（模型选择、任务日志）、**设置**（视图偏好、运行日志）、**画风配方**（`style_prompts` 增删改）、**双人测试**（选角色 A/B、接触动作、策略、重绘幅度，直接试跑 `sd_draw` 链路）。

## 6. 数据与目录

| 位置 | 内容 |
|---|---|
| `data/plugin_data/astrbot_plugin_sd_webui/temp/` | 出图临时文件，`/sd clear` 清理；`/sd save` 从这里复制出去 |
| `data/plugin_data/astrbot_plugin_sd_webui/local_models.json` | 本地模型索引（`/sd models scan` 写入；若同机装了 `astrbot_plugin_civitai_master` 且有收藏夹，首次会做一次只读种子导入） |
| `vendor/civ_shared.py`、`vendor/civitai_api.py` | 随仓库发布的 civ_shared 快照（外部 `AutoCivitai` 不在时用它；含 Civitai 原生 API 封装） |
| `lora/index.json`、`lora/{base,character,style}/*.json` | LoRA / 底模元数据：触发词、服装、适配底模系、推荐参数、画风配方（**不含权重**） |
| `lora_config.json` | 全局说明、规则、`negative_prompt_reference`、`base_model` 提示、`style_prompts` |
| `lora_model_dir` / `sd_model_dir` | 真正的 `.safetensors` 权重，不在插件目录里 |

面板删 LoRA 默认只删 JSON 配置，权重保留；只有显式勾选连模型一起删才会动磁盘文件（目录若在 junction / mklink 上会先 `realpath` 解析到真实目录）。

## 7. 常见问题

- **生图总被框架判超时**：插件 `timeout`（默认 180 秒）只作用于到 SD 的连接；AstrBot 的 `provider_settings.tool_call_timeout` 默认 120 秒，比它小就会先被判死。两边一起调大。
- **`sd_draw` 报「写手模型未配置」**：`draw_writer_provider_id` 留空时会用当前会话模型，若当前会话也没有可用 Provider 就会报这句。
- **`sd_draw` 说缺角色 LoRA**：这是设计行为，不是故障。换角色，或换到该角色有 LoRA 的底模系。
- **双人分区没生效**：后端没装 Forge Couple（`/sdapi/v1/scripts` 里找不到），`auto` 会自动退到两段式；也可以直接 `draw_two_shot_mode=two_pass`。
- **图出来了但模型说看不到**：`draw_vision_feedback` 关着，或环境缺 `Pillow` / `mcp`——插件会降级为纯文本结果。
- **切完底模画面发灰 / 糊**：VAE 没跟上。切底模会自动按家族应用 VAE；手动改过就 `/sd vae auto` 复位。
- **`/sd save` 保存到了临时目录**：`save_dir` 没配。
- **人格 / 记忆里引用的旧工具名失效**：确认 `register_legacy_tool_aliases` 是开的（默认开）。
- **bot 画图被拒「仅限 AstrBot 管理员调用」**：`tool_require_admin` 默认开；`/sd auth off` 可关，但只影响 LLM 工具。
- **`/sd` 指令谁能用**：指令本身没有管理员校验（只有工具受 `tool_require_admin` 管），群里谁都能让显卡开工，按需在平台侧限制。
- **`/sd civ` 报「civitai_api 模块不可用」**：`civ_shared` 在、但里面的 `civitai_api` 初始化失败（通常是缺 Civitai 的 key 或网络问题）。若连插件都没加载出来，见「前置条件」里 civ_shared 那一条。
- **`/sd civ download`、`/sd fav`**：已移除，只保留提示语；下载与版本检查都在面板「版本检查」页做。
- **`draw_max_per_turn` 没反应**：这一项在当前版本里没有任何代码读取，属预留键。

## 8. 已知限制

- Civitai 相关功能跑在仓库自带的 `vendor/civ_shared.py` + `vendor/civitai_api.py` 上（外部 `AutoCivitai` 存在时优先用外部那份）；两份快照与 `astrbot_plugin_civitai_master` 里的完全一致，同一进程里先加载的那份生效，行为等价。
- 生图默认值来自各底模 JSON 的 `recommended_settings`；自己新加底模时记得补上，否则用内置兜底。
- 目录里的 `*.bak_*` 是开发期备份文件，不参与运行，可直接删除。
