"""收藏夹与生态契约薄代理（对齐 `AutoCivitai/civ_shared.py`）。"""
from __future__ import annotations

from .civitai import resolve_autocivitai_dir
import sys

_d = resolve_autocivitai_dir()
if str(_d) not in sys.path:
    sys.path.insert(0, str(_d))

import civ_shared as _shared  # noqa: E402

BASE_TO_ECO = _shared.BASE_TO_ECO
CLOUD_ECOSYSTEMS = _shared.CLOUD_ECOSYSTEMS
VALID_ECOSYSTEMS = _shared.VALID_ECOSYSTEMS
MODEL_EXTS = _shared.MODEL_EXTS

pool_run = _shared.pool_run
pool_stats = _shared.pool_stats
normalize_ecosystem = _shared.normalize_ecosystem
normalize_base_family = _shared.normalize_base_family
normalize_model_type = _shared.normalize_model_type
build_air_urn = _shared.build_air_urn
is_cloud_supported = _shared.is_cloud_supported
compute_sha256 = _shared.compute_sha256
compute_sha256_async = _shared.compute_sha256_async
normalize_favorite_entry = _shared.normalize_favorite_entry
FavoritesStore = _shared.FavoritesStore
