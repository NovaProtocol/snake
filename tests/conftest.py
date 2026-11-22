import os
import sys
import tempfile
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "trainer"))

_DATA = Path(tempfile.mkdtemp(prefix="snake-data-"))

os.environ.setdefault("DEPLOYMENT_TYPE", "debug")
os.environ["SECRET_KEY"] = "test-secret-key-that-is-at-least-32-characters"
os.environ["MYSQL_PASS"] = "test-db-password"
os.environ["DATA_DIR"] = str(_DATA)
os.environ["ADMIN_USER"] = "admin"
os.environ["ADMIN_PASS"] = "admin-password"
os.environ["COOKIE_SECURE"] = "false"
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_DATA}/test.db"

from fastapi.testclient import TestClient  # noqa: E402

from apps import create_app  # noqa: E402
from shared import db as shared_db  # noqa: E402


def _enforce_foreign_keys() -> None:
    """SQLite ignores foreign keys unless asked; production is MySQL, which does not.

    Without this the suite cannot catch a delete that violates a constraint, which is how
    a 500 on model deletion reached production.
    """
    from sqlalchemy import event

    @event.listens_for(shared_db.engine().sync_engine, "connect")
    def _fk_on(dbapi_connection, _record):  # noqa: ANN001
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


_enforce_foreign_keys()


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return _DATA


@pytest.fixture(scope="session")
def app():
    return create_app()


@pytest.fixture(scope="session")
def client(app):
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def admin(client):
    response = client.post(
        "/api/auth/login",
        json={"username": "admin", "password": "admin-password"},
    )
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture()
def user(client):
    import uuid

    name = f"user-{uuid.uuid4().hex[:8]}"
    response = client.post(
        "/api/auth/register",
        json={"username": name, "password": "user-password"},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    yield {"id": body["id"], "username": name, "password": "user-password"}
    client.post("/api/auth/logout")


@pytest.fixture(autouse=True)
def _reset_cookies(client):
    yield
    client.cookies.clear()
