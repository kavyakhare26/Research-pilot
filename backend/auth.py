"""Default workspace user and optional JWT bearer utilities (no login required)."""

from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
import jwt
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.models import User

bearer_scheme = HTTPBearer(auto_error=False)

DEFAULT_USER_EMAIL = "default@researchpilot.local"
DEFAULT_USER_NAME = "ResearchPilot User"


def hash_password(password: str) -> str:
    """Hash a plaintext password with bcrypt."""
    password_bytes = password.encode("utf-8")[:72]
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password_bytes, salt).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8")[:72], password_hash.encode("utf-8"))
    except ValueError:
        return False


def create_access_token(user_id: int, email: str) -> str:
    """Create a signed HS256 JWT access token for a user."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "email": email,
        "iat": now,
        "exp": now + timedelta(minutes=settings.JWT_EXPIRE_MINUTES),
    }
    return jwt.encode(payload, settings.JWT_SECRET, algorithm=settings.JWT_ALGORITHM)


def get_or_create_default_user(db: Session) -> User:
    """Return the built-in default user so projects/papers link to a user without sign-in."""
    user = db.query(User).filter(User.email == DEFAULT_USER_EMAIL).first()
    if user is not None:
        return user

    user = User(
        email=DEFAULT_USER_EMAIL,
        full_name=DEFAULT_USER_NAME,
        password_hash=hash_password("default-local-workspace"),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Resolve user from optional Bearer token, or fall back to the built-in default user."""
    if credentials is not None and credentials.credentials:
        settings = get_settings()
        try:
            payload = jwt.decode(
                credentials.credentials,
                settings.JWT_SECRET,
                algorithms=[settings.JWT_ALGORITHM],
            )
            user_id = int(payload["sub"])
            user = db.get(User, user_id)
            if user is not None:
                return user
        except (jwt.PyJWTError, KeyError, ValueError):
            pass

    return get_or_create_default_user(db)


def get_image_user(
    token: Optional[str] = None,
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Resolve user from Bearer header or ?token= query param for <img> thumbnail requests."""
    raw_token = (credentials.credentials if credentials and credentials.credentials else None) or token
    if raw_token:
        settings = get_settings()
        try:
            payload = jwt.decode(raw_token, settings.JWT_SECRET, algorithms=[settings.JWT_ALGORITHM])
            user = db.get(User, int(payload["sub"]))
            if user is not None:
                return user
        except (jwt.PyJWTError, KeyError, ValueError):
            pass
    return get_or_create_default_user(db)
