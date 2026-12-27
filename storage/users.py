"""用户信息管理。"""

from .database import new_id, now


def create_user(db, username, password_hash, email=None):
    """创建用户。"""
    row = db.execute(
        """
        INSERT INTO users (
            id, username, password_hash, email, created_at
        ) VALUES (?, ?, ?, ?, ?)
        RETURNING id, username, email, created_at
        """,
        (new_id(), username, password_hash, email, now()),
    ).fetchone()

    return dict(row)


def get_user(db, user_id):
    """根据用户 ID 获取用户信息。"""
    row = db.execute(
        """
        SELECT id, username, email, created_at
        FROM users
        WHERE id = ?
        """,
        (user_id,),
    ).fetchone()

    return dict(row) if row is not None else None


def get_user_by_username(db, username):
    """根据用户名获取用户信息及密码哈希，供登录验证使用。"""
    row = db.execute(
        "SELECT * FROM users WHERE username = ?",
        (username,),
    ).fetchone()

    return dict(row) if row is not None else None


def update_user(db, user_id, **changes):
    """更新用户信息。"""
    fields = {
        "username": "username = :username",
        "password_hash": "password_hash = :password_hash",
        "email": "email = :email",
    }

    if not changes:
        return get_user(db, user_id)

    assignments = ", ".join(fields[name] for name in changes)

    row = db.execute(
        f"""
        UPDATE users
        SET {assignments}
        WHERE id = :user_id
        RETURNING id, username, email, created_at
        """,
        {"user_id": user_id, **changes},
    ).fetchone()

    return dict(row) if row is not None else None