from __future__ import annotations

from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Re-exported so the rest of the app imports config from one place.
from shared.config import Settings

Config = Settings


@lru_cache
def get_config() -> Settings:
    return Settings()
