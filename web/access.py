"""Resolve one server-side identity for all workspace requests."""
import hashlib
import secrets
import sqlite3
import time

from fastapi import Depends, HTTPException, Request, Response

from storage import users
from storage.database import connect

COOKIE = "agent_session"
LIFETIME = 14 * 86400


def digest(token):
    return hashlib.sha256(token.encode()).digest()


def consume_session(db, request, uid):
    """Reject stale sessions inside the same transaction as the account change."""
    active = db.execute("DELETE FROM sessions WHERE user_id=? AND token_hash=? AND expires_at>?",
                        (uid, digest(request.cookies[COOKIE]), int(time.time())))
    if not active.rowcount:
        raise HTTPException(401, "Sign in again")


def configure(app, root, config):
    mode = config.get("mode", "local")
    if mode not in ("local", "online"):
        raise ValueError("mode must be local or online")
    name = config.get("web_user", "local")
    local = None
    if mode == "local":
        with connect(root) as db:
            row = users.get_user_by_username(db, name)
            if row and row["password_hash"].startswith("$argon2"):
                raise ValueError("Choose a separate local user")
            local = users.get_user(db, row["id"]) if row else users.create_user(db, name, "!")

    def identify(request: Request):
        if local:
            return local
        token = request.cookies.get(COOKIE)
        if token:
            with connect(root) as db:
                row = db.execute("""SELECT u.id,u.username,u.email,u.created_at FROM sessions s
                    JOIN users u ON u.id=s.user_id WHERE s.token_hash=? AND s.expires_at>?""",
                                 (digest(token), int(time.time()))).fetchone()
                return dict(row) if row else None

    def current(request: Request, user=Depends(identify)):
        if not user or request.headers.get("x-agent-user", user["id"]) != user["id"]:
            raise HTTPException(401, "Sign in again")
        return user

    @app.get("/api/session")
    def session(user=Depends(identify)):
        return dict(mode=mode, user=user)

    if local:
        return current, None

    try:
        from argon2 import PasswordHasher
        from argon2.exceptions import VerificationError
    except ImportError as error:
        raise RuntimeError("Online mode requires argon2-cffi. Install Agent with [online].") from error
    passwords = PasswordHasher()

    def credentials(body):
        username = str(body.get("username") or "").strip()
        if not username or username in (name, "local"):
            raise HTTPException(400, "username")
        return username, str(body.get("email") or "").strip() or None

    def verify(row, password):
        if row and row["password_hash"].startswith("$argon2") and isinstance(password, str):
            try:
                if passwords.verify(row["password_hash"], password):
                    return
            except VerificationError:
                pass
        raise HTTPException(401, "credentials")

    def hashed(password):
        if not isinstance(password, str) or len(password) < 8:
            raise HTTPException(400, "password")
        return passwords.hash(password)

    def sign_in(db, request, response, uid):
        token = secrets.token_urlsafe()
        now = int(time.time())
        db.execute("DELETE FROM sessions WHERE expires_at<=? OR token_hash=?",
                   (now, digest(request.cookies.get(COOKIE, ""))))
        db.execute("INSERT INTO sessions(token_hash,user_id,expires_at) VALUES(?,?,?)",
                   (digest(token), uid, now + LIFETIME))
        response.set_cookie(COOKIE, token, max_age=LIFETIME, httponly=True,
                            secure=request.url.scheme == "https", samesite="lax")
        return users.get_user(db, uid)

    @app.post("/api/register")
    def register(body: dict, request: Request, response: Response):
        username, email = credentials(body)
        value = hashed(body.get("password"))
        with connect(root) as db:
            try:
                user = users.create_user(db, username, value, email)
            except sqlite3.IntegrityError:
                raise HTTPException(409, "taken")
            return sign_in(db, request, response, user["id"])

    @app.post("/api/login")
    def login(body: dict, request: Request, response: Response):
        with connect(root) as db:
            row = users.get_user_by_username(db, str(body.get("username", "")).strip())
            verify(row, body.get("password"))
            return sign_in(db, request, response, row["id"])

    @app.post("/api/logout")
    def logout(request: Request, response: Response, user=Depends(current)):
        with connect(root) as db:
            db.execute("DELETE FROM sessions WHERE token_hash=?", (digest(request.cookies[COOKIE]),))
        response.delete_cookie(COOKIE)
        return {}

    @app.post("/api/account")
    def account(body: dict, user=Depends(current)):
        username, email = credentials(body)
        if body.get("password"):
            raise HTTPException(400, "Refresh the page to change your password")
        with connect(root) as db:
            try:
                return users.update_user(db, user["id"], username=username, email=email)
            except sqlite3.IntegrityError:
                raise HTTPException(409, "taken")

    @app.post("/api/account/password")
    def change_password(body: dict, request: Request, response: Response, user=Depends(current)):
        uid = user["id"]
        value = hashed(body.get("password"))
        with connect(root) as db:
            consume_session(db, request, uid)
            users.update_user(db, uid, password_hash=value)
            db.execute("DELETE FROM sessions WHERE user_id=?", (uid,))
            return sign_in(db, request, response, uid)

    def confirmed_account(body: dict, user=Depends(current)):
        # Verify the signed-in identity before taking a write lock for deletion.
        with connect(root) as db:
            row = db.execute("SELECT password_hash FROM users WHERE id=?", (user["id"],)).fetchone()
        verify(row, body.get("password"))
        return user

    return current, confirmed_account
