"""Access rules, in one place.

Every route that touches a model, a version or a program needs the same two questions
answered: may this user see it, and may this user change it. That logic was copy-pasted
into seven route modules, which is how a rule quietly ends up enforced on the read path and
missing on the write path.

The distinction the code keeps getting wrong is between *seeing* and *changing*:

- A public object is visible to everyone, but only its owner may change it.
- A private object is visible to its owner only, and an admin, who can see everything in
  order to run the site.
- An admin may change anything. That is a deliberate capability, not an accident of the
  role check being inlined differently in each file.

Nothing here returns a row to a caller who failed the check: these raise, so a route cannot
carry on with a half-authorised object.
"""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.models import Model, ModelVersion, RewardProgramRow, User


def is_admin(user: User) -> bool:
    return user.role == "admin"


def may_view(owner_id: int, user: User, *, public: bool) -> bool:
    """Whether this user may read an object.

    Public means public. Private means the owner, plus an admin.
    """
    if public:
        return True
    return owner_id == user.id or is_admin(user)


def may_edit(owner_id: int, user: User) -> bool:
    """Whether this user may change an object. Ownership only, or an admin."""
    return owner_id == user.id or is_admin(user)


def require_owner(owner_id: int, user: User, what: str = "object") -> None:
    if not may_edit(owner_id, user):
        raise HTTPException(status_code=403, detail=f"That {what} belongs to another account")


def require_view(owner_id: int, user: User, *, public: bool, what: str = "object") -> None:
    if not may_view(owner_id, user, public=public):
        raise HTTPException(status_code=403, detail=f"That {what} is private")


async def load_model(db: AsyncSession, model_id: int, user: User) -> Model:
    """A model this user may read. Ownership is not required for a public one."""
    model = await db.get(Model, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    require_view(model.owner_id, user, public=model.is_public, what="model")
    return model


async def load_owned_model(db: AsyncSession, model_id: int, user: User) -> Model:
    """A model this user may change."""
    model = await db.get(Model, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    require_owner(model.owner_id, user, "model")
    return model


async def load_program(
    db: AsyncSession, program_id: int, user: User, *, for_edit: bool = False
) -> RewardProgramRow:
    """A reward program, checked for the requested capability."""
    row = await db.get(RewardProgramRow, program_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Program not found")
    if for_edit:
        require_owner(row.owner_id, user, "program")
    else:
        require_view(
            row.owner_id, user, public=row.visibility == "public", what="program"
        )
    return row


async def load_version(
    db: AsyncSession, model_id: int, kind: str, *, create: bool = True
) -> ModelVersion:
    """The model's version row of that kind, created on demand.

    One model has exactly one training version and at most one live version, so a missing
    row is a first use rather than an error.
    """
    row = (
        await db.execute(
            select(ModelVersion).where(
                ModelVersion.model_id == model_id, ModelVersion.kind == kind
            )
        )
    ).scalar_one_or_none()
    if row is None:
        if not create:
            raise HTTPException(status_code=404, detail=f"No {kind} version for that model")
        row = ModelVersion(model_id=model_id, kind=kind, version=1)
        db.add(row)
        await db.flush()
    return row


def as_public(model: Model) -> dict[str, Any]:
    """The shape a model takes in a listing. Owner ids are included; nothing secret is."""
    return {
        "id": model.id,
        "name": model.name,
        "slug": model.slug,
        "owner_id": model.owner_id,
        "is_public": model.is_public,
    }
