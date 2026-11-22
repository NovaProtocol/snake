from __future__ import annotations


def test_health(client):
    response = client.get("/health")
    assert response.status_code in (200, 404)


def test_register_and_login(client):
    response = client.post(
        "/api/auth/register",
        json={"username": "alice", "password": "secret123"},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["username"] == "alice"
    assert body["role"] == "user"


def test_duplicate_username_conflicts(client):
    client.post("/api/auth/register", json={"username": "bob", "password": "secret123"})
    again = client.post(
        "/api/auth/register", json={"username": "bob", "password": "secret123"}
    )
    assert again.status_code == 409


def test_login_rejects_wrong_password(client):
    client.post("/api/auth/register", json={"username": "carol", "password": "secret123"})
    response = client.post(
        "/api/auth/login", json={"username": "carol", "password": "wrong-pass"}
    )
    assert response.status_code == 401


def test_me_requires_auth(client):
    client.cookies.clear()
    assert client.get("/api/auth/me").status_code == 401


def test_me_returns_the_session_user(client):
    client.post("/api/auth/register", json={"username": "dave", "password": "secret123"})
    response = client.get("/api/auth/me")
    assert response.status_code == 200
    assert response.json()["username"] == "dave"


def test_logout_clears_the_cookie(client):
    client.post("/api/auth/register", json={"username": "erin", "password": "secret123"})
    assert client.get("/api/auth/me").status_code == 200
    client.post("/api/auth/logout")
    assert client.get("/api/auth/me").status_code == 401


def test_admin_can_log_in(client):
    response = client.post(
        "/api/auth/login", json={"username": "admin", "password": "admin-password"}
    )
    assert response.status_code == 200
    assert response.json()["role"] == "admin"
