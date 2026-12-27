from __future__ import annotations

import base64
import datetime as dt
import hashlib
import hmac
import secrets
import uuid

import jwt
from fastapi import Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.config import get_config
from shared.db import get_db
from shared.models import User

ISS = "snake"
AUD = "snake-arena"
ALG = "HS256"
COOKIE_NAME = "snake_token"

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
DKLEN = 32
SALT_BYTES = 16


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _unb64(value: str) -> bytes:
    return base64.b64decode(value.encode("ascii"))


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(SALT_BYTES)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=DKLEN,
    )
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(derived)}"


def verify_password(password: str, stored: str | None) -> bool:
    if not stored:
        return False
    try:
        scheme, n_raw, r_raw, p_raw, salt_raw, hash_raw = stored.split("$")
        if scheme != "scrypt":
            return False
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=_unb64(salt_raw),
            n=int(n_raw),
            r=int(r_raw),
            p=int(p_raw),
            dklen=len(_unb64(hash_raw)),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(derived, _unb64(hash_raw))


def create_token(user_id: int) -> str:
    config = get_config()
    now = dt.datetime.now(dt.UTC)
    payload = {
        "iss": ISS,
        "aud": AUD,
        "iat": now,
        "exp": now + dt.timedelta(days=config.SESSION_DAYS),
        "jti": uuid.uuid4().hex,
        "user_id": user_id,
    }
    return jwt.encode(payload, config.secret_key, algorithm=ALG)


def read_token(token: str | None) -> int | None:
    if not token:
        return None
    try:
        data = jwt.decode(
            token,
            get_config().secret_key,
            algorithms=[ALG],
            audience=AUD,
            issuer=ISS,
        )
        return int(data["user_id"])
    except (jwt.InvalidTokenError, KeyError, TypeError, ValueError):
        return None


async def resolve_user(request: Request, db: AsyncSession) -> User | None:
    user_id = read_token(request.cookies.get(COOKIE_NAME))
    if user_id is None:
        return None
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if user is None or not user.is_active:
        return None
    return user


async def optional_user(
    request: Request, db: AsyncSession = Depends(get_db)
) -> User | None:
    """The signed-in user, or None for an anonymous visitor."""
    return await resolve_user(request, db)


async def require_user(
    request: Request, db: AsyncSession = Depends(get_db)
) -> User:
    user = await resolve_user(request, db)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    return user


async def require_admin(
    request: Request, db: AsyncSession = Depends(get_db)
) -> User:
    user = await resolve_user(request, db)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Administrator only")
    return user


def set_session_cookie(response, token: str) -> None:
    config = get_config()
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=config.SESSION_DAYS * 86400,
        httponly=True,
        samesite="lax",
        secure=config.COOKIE_SECURE,
        path="/",
    )


def clear_session_cookie(response) -> None:
    response.delete_cookie(COOKIE_NAME, path="/")
