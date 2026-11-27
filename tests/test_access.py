"""Access rules, tested once rather than assumed at seven call sites.

These were copy-pasted inline in seven route modules, which is how a rule ends up enforced
on a read and missing on a write. The matrix below is the contract every route now shares.
"""

from __future__ import annotations

import pytest

from apps.access import may_edit, may_view
from shared.models import User


def user(role: str = "user", user_id: int = 1) -> User:
    return User(id=user_id, username=f"u{user_id}", password_hash="x", role=role)


OWNER = user(user_id=1)
OTHER = user(user_id=2)
ADMIN = user(role="admin", user_id=3)


@pytest.mark.parametrize(
    "viewer,public,expected",
    [
        # A public object is visible to anyone, signed in or not relevant here.
        (OWNER, True, True),
        (OTHER, True, True),
        (ADMIN, True, True),
        # A private one is the owner's and an admin's only.
        (OWNER, False, True),
        (OTHER, False, False),
        (ADMIN, False, True),
    ],
)
def test_visibility_matrix(viewer, public, expected):
    assert may_view(OWNER.id, viewer, public=public) is expected


@pytest.mark.parametrize(
    "editor,expected",
    [
        (OWNER, True),
        (OTHER, False),
        # An admin may change anything. Deliberate: they run the site.
        (ADMIN, True),
    ],
)
def test_edit_matrix(editor, expected):
    assert may_edit(OWNER.id, editor) is expected


def test_public_does_not_imply_editable():
    """The distinction the old inline checks kept blurring."""
    assert may_view(OWNER.id, OTHER, public=True) is True
    assert may_edit(OWNER.id, OTHER) is False
