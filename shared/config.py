from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    DEPLOYMENT_TYPE: str = "debug"
    SECRET_KEY: str = Field(
        min_length=32, description="Session signing key, >=32 chars"
    )
    MYSQL_USER: str = "snake"
    MYSQL_PASS: str = Field(description="Database password")
    MYSQL_HOST: str = "mysql-db"
    MYSQL_PORT: int = 3306
    MYSQL_DATABASE: str = "snake"
    DATABASE_URL_OVERRIDE: str | None = Field(default=None, validation_alias="DATABASE_URL")

    COOKIE_SECURE: bool = False
    SESSION_DAYS: int = 30

    ADMIN_USER: str = Field(description="System administrator username")
    ADMIN_PASS: str = Field(description="System administrator password")

    DATA_DIR: str = str(PROJECT_ROOT / "data")
    MAX_BOARD: int = 50
    MIN_BOARD: int = 5
    DEFAULT_BOARD: int = 20

    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    @property
    def debug(self) -> bool:
        return self.DEPLOYMENT_TYPE.lower() == "debug"

    @property
    def db_url(self) -> str:
        if self.DATABASE_URL_OVERRIDE:
            return self.DATABASE_URL_OVERRIDE
        return (
            f"mysql+aiomysql://{self.MYSQL_USER}:{self.MYSQL_PASS}"
            f"@{self.MYSQL_HOST}:{self.MYSQL_PORT}/{self.MYSQL_DATABASE}?charset=utf8mb4"
        )

    @property
    def data_dir(self) -> Path:
        path = Path(self.DATA_DIR)
        path.mkdir(parents=True, exist_ok=True)
        return path


Config = Settings


@lru_cache
def get_config() -> Settings:
    return Settings()
