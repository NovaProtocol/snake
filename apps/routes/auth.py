from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.auth import (
    clear_session_cookie,
    create_token,
    hash_password,
    resolve_user,
    set_session_cookie,
    verify_password,
)
from shared.db import get_db
from shared.models import User

router = APIRouter(prefix="/api/auth", tags=["auth"])


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=6, max_length=128)


class UserOut(BaseModel):
    id: int
    username: str
    role: str


def _out(user: User) -> UserOut:
    return UserOut(id=user.id, username=user.username, role=user.role)


@router.post("/register", status_code=201)
async def register(
    payload: Credentials, response: Response, db: AsyncSession = Depends(get_db)
):
    existing = await db.execute(select(User).where(User.username == payload.username))
    if existing.scalar_one_or_none() is not None:
        raise HTTPException(status_code=409, detail="That username is taken")

    user = User(
        username=payload.username,
        password_hash=hash_password(payload.password),
        role="user",
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)

    set_session_cookie(response, create_token(user.id))
    return _out(user)


@router.post("/login")
async def login(
    payload: Credentials, response: Response, db: AsyncSession = Depends(get_db)
):
    result = await db.execute(select(User).where(User.username == payload.username))
    user = result.scalar_one_or_none()
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Wrong username or password")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="This account is disabled")

    set_session_cookie(response, create_token(user.id))
    return _out(user)


@router.post("/logout")
async def logout(response: Response):
    clear_session_cookie(response)
    return {"ok": True}


@router.get("/me")
async def me(request: Request, db: AsyncSession = Depends(get_db)):
    user = await resolve_user(request, db)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    return _out(user)
