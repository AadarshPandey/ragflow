"""Authentication service: Argon2id password hashing, JWT tokens, admin bootstrap."""

from __future__ import annotations

import logging
import re
import uuid
from datetime import UTC, datetime, timedelta

import jwt
from fastapi import status
from pwdlib import PasswordHash
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import Settings
from backend.errors import AppError
from database.models import User, UserRole
from database.repositories import UserRepository

logger = logging.getLogger(__name__)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_password_hasher = PasswordHash.recommended()


def hash_password(plain: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _password_hasher.hash(plain)


def verify_password(plain: str, hashed: str) -> bool:
    """Verify a plaintext password against an Argon2id hash."""
    try:
        return bool(_password_hasher.verify(plain, hashed))
    except Exception:
        return False


def create_access_token(user: User, settings: Settings) -> tuple[str, int]:
    """Sign a short-lived HS256 JWT access token."""
    expires_seconds = settings.jwt_expire_minutes * 60
    now = datetime.now(UTC)
    payload = {
        "sub": str(user.id),
        "email": user.email,
        "role": user.role.value,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=expires_seconds)).timestamp()),
    }
    token = jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    return token, expires_seconds


def decode_access_token(token: str, settings: Settings) -> dict[str, object]:
    """Decode and validate an HS256 JWT access token."""
    try:
        decoded: dict[str, object] = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
        )
        return decoded
    except jwt.ExpiredSignatureError as exc:
        raise AppError(
            code="TOKEN_EXPIRED",
            message="Access token has expired.",
            status_code=status.HTTP_401_UNAUTHORIZED,
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise AppError(
            code="INVALID_TOKEN",
            message="Invalid access token.",
            status_code=status.HTTP_401_UNAUTHORIZED,
        ) from exc


class AuthService:
    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self._session = session
        self._settings = settings
        self._users = UserRepository(session)

    async def register(
        self,
        email: str,
        password: str,
        full_name: str | None = None,
    ) -> User:
        if not self._settings.allow_registration:
            raise AppError(
                code="REGISTRATION_DISABLED",
                message="User registration is disabled.",
                status_code=status.HTTP_403_FORBIDDEN,
            )

        normalized = email.strip().lower()
        if not _EMAIL_RE.match(normalized):
            raise AppError(
                code="INVALID_EMAIL",
                message="Please provide a valid email address.",
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            )

        existing = await self._users.get_by_email(normalized)
        if existing is not None:
            raise AppError(
                code="EMAIL_ALREADY_EXISTS",
                message="An account with this email already exists.",
                status_code=status.HTTP_409_CONFLICT,
            )

        try:
            user = await self._users.create(
                email=normalized,
                password_hash=hash_password(password),
                full_name=full_name,
                role=UserRole.USER,
            )
            await self._session.commit()
        except IntegrityError as exc:
            await self._session.rollback()
            raise AppError(
                code="EMAIL_ALREADY_EXISTS",
                message="An account with this email already exists.",
                status_code=status.HTTP_409_CONFLICT,
            ) from exc
        return user

    async def login(self, email: str, password: str) -> tuple[str, int, User]:
        user = await self._users.get_by_email(email)
        if user is None or not verify_password(password, user.password_hash):
            raise AppError(
                code="INVALID_CREDENTIALS",
                message="Invalid email or password.",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )
        if not user.is_active:
            raise AppError(
                code="USER_INACTIVE",
                message="This account has been deactivated.",
                status_code=status.HTTP_403_FORBIDDEN,
            )
        token, expires_in = create_access_token(user, self._settings)
        return token, expires_in, user

    async def get_user_from_token(self, token: str) -> User:
        claims = decode_access_token(token, self._settings)
        sub = claims.get("sub")
        if not isinstance(sub, str):
            raise AppError(
                code="INVALID_TOKEN",
                message="Token subject missing.",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )
        try:
            user_id = uuid.UUID(sub)
        except ValueError as exc:
            raise AppError(
                code="INVALID_TOKEN",
                message="Malformed user identifier in token.",
                status_code=status.HTTP_401_UNAUTHORIZED,
            ) from exc

        user = await self._users.get_by_id(user_id)
        if user is None:
            raise AppError(
                code="UNAUTHORIZED",
                message="User no longer exists.",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )
        if not user.is_active:
            raise AppError(
                code="USER_INACTIVE",
                message="This account has been deactivated.",
                status_code=status.HTTP_403_FORBIDDEN,
            )
        return user


async def bootstrap_admin_user(session: AsyncSession, settings: Settings) -> User | None:
    """Create initial admin account from environment if no users exist yet."""
    if not settings.admin_email or not settings.admin_password:
        return None
    repo = UserRepository(session)
    existing = await repo.get_by_email(settings.admin_email)
    if existing is not None:
        return existing
    if await repo.count() > 0:
        return None

    admin = await repo.create(
        email=settings.admin_email,
        password_hash=hash_password(settings.admin_password),
        full_name="System Administrator",
        role=UserRole.ADMIN,
    )
    await session.commit()
    logger.info("Bootstrapped initial admin user", extra={"email": admin.email})
    return admin
