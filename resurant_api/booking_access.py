"""Booking ownership stays outside chat history, tool arguments and API responses."""

import hashlib
import hmac
import os
import re
import secrets
from contextvars import ContextVar
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

COOKIE = "booking_session"
current_session = ContextVar("booking_session", default=None)


def new_session():
    return secrets.token_urlsafe(32)


def browser_session(request: Request, response: Response) -> str:
    secure = request.url.scheme == "https"
    name = "__Host-" + COOKIE if secure else COOKIE
    session = request.cookies.get(name, "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{43}", session):
        session = new_session()
        response.set_cookie(
            name, session, httponly=True, secure=secure, samesite="strict"
        )
    response.headers["Cache-Control"] = "no-store"
    return session


def booking_headers():
    session = current_session.get()
    if not session:
        raise ValueError("Booking session missing")
    return {"Cookie": f"{COOKIE}={session}"}


def require_staff(auth: Annotated[HTTPAuthorizationCredentials, Depends(HTTPBearer())]):
    password = os.getenv("ADMIN_PASSWORD", "")
    if not password or not secrets.compare_digest(
        auth.credentials.encode(), password.encode()
    ):
        raise HTTPException(401, "Check your staff password.")


def booking_access(
    request: Request,
    response: Response,
    auth: Annotated[
        HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))
    ],
) -> str | None:
    if auth:
        require_staff(auth)
        return None  # Only authenticated staff can bypass ownership.
    return browser_session(request, response)


def init_access(db):
    db.execute("""CREATE TABLE IF NOT EXISTS booking_access (
        booking_id INTEGER PRIMARY KEY, token_hash BLOB NOT NULL
    )""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS remove_booking_access
        AFTER DELETE ON reservations BEGIN
        DELETE FROM booking_access WHERE booking_id = OLD.booking_id;
        END""")


def token_hash(session, booking_id):
    # Derive a distinct private token per ID from the random session secret.
    token = hmac.digest(session.encode(), f"booking:{booking_id}".encode(), "sha256")
    return hashlib.sha256(token).digest()


def bind_booking(db, booking_id, session):
    if session is not None:
        db.execute(
            "INSERT INTO booking_access VALUES (?, ?)",
            (booking_id, token_hash(session, booking_id)),
        )


def check_owner(db, booking_id, session):
    if session is None:
        return
    row = db.execute(
        "SELECT token_hash FROM booking_access WHERE booking_id = ?", (booking_id,)
    ).fetchone()
    if not row or not secrets.compare_digest(row[0], token_hash(session, booking_id)):
        raise HTTPException(
            404, "Booking unavailable in this session. Please contact staff."
        )
