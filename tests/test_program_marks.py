"""Voting and favouriting a program, through the JSON body the client actually sends.

Both routes referenced request models that were never defined, so FastAPI read the
annotation for a plain parameter and looked for `payload` in the query string - every vote
and every favourite answered 422 while the buttons silently did nothing. These post the
same body `RewardPrograms.tsx` posts.
"""

from __future__ import annotations


def _make(client, name: str) -> int:
    created = client.post(
        "/api/reward-programs",
        json={
            "program": {
                "version": 1,
                "name": name,
                "visibility": "public",
                "description": "",
                "blocks": [{"id": "reward", "kind": "reward", "config": {}}],
                "edges": [],
            }
        },
    )
    assert created.status_code == 201, created.text
    return created.json()["id"]


def test_a_vote_is_read_from_the_json_body(client, admin):
    program_id = _make(client, "Votable")

    up = client.post(f"/api/reward-programs/{program_id}/vote", json={"vote": 1})
    assert up.status_code == 200, up.text
    assert up.json()["my_vote"] == 1
    assert up.json()["up"] == 1

    down = client.post(f"/api/reward-programs/{program_id}/vote", json={"vote": -1})
    assert down.json()["my_vote"] == -1
    assert down.json()["down"] == 1 and down.json()["up"] == 0, "a vote replaces, never adds"

    withdrawn = client.post(f"/api/reward-programs/{program_id}/vote", json={"vote": 0})
    assert withdrawn.json()["my_vote"] == 0
    assert withdrawn.json()["up"] == 0 and withdrawn.json()["down"] == 0


def test_a_vote_outside_minus_one_to_one_is_refused(client, admin):
    program_id = _make(client, "Unvotable")
    assert client.post(f"/api/reward-programs/{program_id}/vote", json={"vote": 5}).status_code == 422


def test_a_favourite_is_read_from_the_json_body(client, admin):
    program_id = _make(client, "Favourable")

    on = client.post(f"/api/reward-programs/{program_id}/favourite", json={"favourite": True})
    assert on.status_code == 200, on.text
    assert on.json()["favourite"] is True
    assert on.json()["favourites"] == 1

    off = client.post(f"/api/reward-programs/{program_id}/favourite", json={"favourite": False})
    assert off.json()["favourite"] is False
    assert off.json()["favourites"] == 0
