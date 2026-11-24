from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Environment configuration shared by the web app and the training worker.

    `MYSQL_PASS` is required by both. `SECRET_KEY` and the admin credentials are
    required only where sessions are minted and the seed account is created, so they
    are validated on access (`require_web_secrets`) rather than at import: the worker
    container is never given them and must still boot.
    """

    DEPLOYMENT_TYPE: str = "debug"
    SECRET_KEY: str | None = Field(default=None, min_length=32)
    MYSQL_USER: str = "snake"
    MYSQL_PASS: str = Field(description="Database password")
    MYSQL_HOST: str = "mysql-db"
    MYSQL_PORT: int = 3306
    MYSQL_DATABASE: str = "snake"
    DATABASE_URL_OVERRIDE: str | None = Field(default=None, validation_alias="DATABASE_URL")

    COOKIE_SECURE: bool = False
    SESSION_DAYS: int = 30

    ADMIN_USER: str | None = None
    ADMIN_PASS: str | None = None

    DATA_DIR: str = str(PROJECT_ROOT / "data")
    # 30 is the ceiling the client can train in a browser; see agent_stuff plans.
    MAX_BOARD: int = 30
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

    def require_web_secrets(self) -> None:
        """Fail closed on the fields only the web process needs."""
        missing = [
            name
            for name in ("SECRET_KEY", "ADMIN_USER", "ADMIN_PASS")
            if not getattr(self, name)
        ]
        if missing:
            raise RuntimeError(
                "Missing required environment variables for the web process: "
                + ", ".join(missing)
            )

    @property
    def secret_key(self) -> str:
        if not self.SECRET_KEY:
            raise RuntimeError("SECRET_KEY is required")
        return self.SECRET_KEY


Config = Settings


@lru_cache
def get_config() -> Settings:
    return Settings()
