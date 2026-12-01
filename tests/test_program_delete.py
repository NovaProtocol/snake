"""Deleting a library program, which had no route at all until now.

The library accumulated every experiment ever saved because there was no way to take one out.
These guards exist so the new route cannot become a way to remove someone else's work.
"""

from __future__ import annotations


def _program(name: str, visibility: str = "private") -> dict:
    return {
        "program": {
            "version": 1,
            "name": name,
            "visibility": visibility,
            "description": "",
            "blocks": [{"id": "reward", "kind": "reward", "config": {}}],
            "edges": [],
        }
    }


def test_the_owner_can_delete_a_program(client, admin):
    created = client.post("/api/reward-programs", json=_program("Disposable"))
    assert created.status_code == 201, created.text
    program_id = created.json()["id"]

    response = client.delete(f"/api/reward-programs/{program_id}")

    assert response.status_code == 200, response.text
    assert response.json() == {"ok": True, "id": program_id}
    assert client.get(f"/api/reward-programs/{program_id}").status_code == 404


def test_a_deleted_program_leaves_the_listing(client, admin):
    created = client.post("/api/reward-programs", json=_program("Vanish"))
    program_id = created.json()["id"]
    before = [row["id"] for row in client.get("/api/reward-programs").json()["data"]]
    assert program_id in before

    client.delete(f"/api/reward-programs/{program_id}")

    after = [row["id"] for row in client.get("/api/reward-programs").json()["data"]]
    assert program_id not in after


def test_another_users_program_cannot_be_deleted(client, user, admin):
    """Fixtures are requested user-then-admin on purpose: each one logs in, so the last one
    requested is the session the test starts with. Requesting them the other way round left
    the client authenticated as the plain user, which made this assertion pass for the wrong
    reason."""
    created = client.post("/api/reward-programs", json=_program("Not-Yours"))
    assert created.status_code == 201, created.text
    program_id = created.json()["id"]

    # Switch to the other account. The jar is cleared first: logout alone did not drop the
    # cookie, and a stale admin cookie made an earlier version of this test pass by accident.
    client.post("/api/auth/logout")
    client.cookies.clear()
    login = client.post(
        "/api/auth/login",
        json={"username": user["username"], "password": user["password"]},
    )
    assert login.status_code == 200, login.text
    assert client.get("/api/auth/me").json()["role"] == "user"

    response = client.delete(f"/api/reward-programs/{program_id}")

    assert response.status_code == 403, response.text
    # And the program is still there, seen by its owner again.
    client.post("/api/auth/logout")
    client.cookies.clear()
    client.post(
        "/api/auth/login", json={"username": "admin", "password": "admin-password"}
    )
    assert client.get(f"/api/reward-programs/{program_id}").status_code == 200


def test_deleting_needs_a_login(client, admin):
    created = client.post("/api/reward-programs", json=_program("Guarded"))
    program_id = created.json()["id"]
    client.post("/api/auth/logout")

    response = client.delete(f"/api/reward-programs/{program_id}")

    assert response.status_code in (401, 403), response.text


def test_deleting_something_that_never_existed_is_a_404(client, admin):
    assert client.delete("/api/reward-programs/99999").status_code == 404
