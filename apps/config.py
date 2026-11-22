from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    DEPLOYMENT_TYPE: str = "debug"
    NETWORKS_DIR: str = str(PROJECT_ROOT / "networks")

    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    @property
    def debug(self) -> bool:
        """Whether the app should expose debug behaviour."""
        return self.DEPLOYMENT_TYPE.lower() == "debug"


Config = Settings


@lru_cache
def get_config() -> Settings:
    return Settings()
