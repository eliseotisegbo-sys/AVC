"""Local offline user authentication backed by SQLite with salted PBKDF2 password hashing."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from config import DATA_DIR

DEFAULT_AUTH_DB = DATA_DIR / "users.db"
_PBKDF2_ITERATIONS = 120_000


class AuthError(Exception):
    """Raised when local registration or sign-in fails with a user-facing message."""


@dataclass(frozen=True)
class UserAccount:
    """Authenticated local user profile (never contains password hash or salt)."""

    user_id: int
    username: str
    full_name: str
    role_label: str
    created_at: str
    last_login_at: str | None


def _hash_password(password: str, salt_hex: str) -> str:
    salt = bytes.fromhex(salt_hex)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return digest.hex()


class LocalAuthStore:
    """Manages local user accounts inside a SQLite file without external services."""

    def __init__(self, db_path: Path | str = DEFAULT_AUTH_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    full_name TEXT NOT NULL,
                    role_label TEXT NOT NULL DEFAULT 'Opérateur',
                    password_salt TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    last_login_at TEXT
                )
                """
            )
            conn.commit()

    def has_users(self) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()
            return bool(row and int(row["c"]) > 0)

    def register(
        self,
        username: str,
        password: str,
        full_name: str = "",
        role_label: str = "Opérateur",
    ) -> UserAccount:
        clean_user = username.strip()
        clean_name = full_name.strip() or clean_user
        clean_role = role_label.strip() or "Opérateur"

        if len(clean_user) < 3:
            raise AuthError("Saisir un identifiant d'au moins 3 caractères.")
        if " " in clean_user:
            raise AuthError("L'identifiant ne doit pas contenir d'espace.")
        if len(password) < 4:
            raise AuthError("Choisir un mot de passe d'au moins 4 caractères.")

        salt_hex = secrets.token_hex(16)
        pw_hash = _hash_password(password, salt_hex)
        now = datetime.now().isoformat(timespec="seconds")

        try:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO users (username, full_name, role_label, password_salt, password_hash, created_at, last_login_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (clean_user, clean_name, clean_role, salt_hex, pw_hash, now, now),
                )
                conn.commit()
                user_id = int(cursor.lastrowid)
        except sqlite3.IntegrityError as exc:
            raise AuthError(f"L'identifiant '{clean_user}' existe déjà.") from exc

        return UserAccount(
            user_id=user_id,
            username=clean_user,
            full_name=clean_name,
            role_label=clean_role,
            created_at=now,
            last_login_at=now,
        )

    def authenticate(self, username: str, password: str) -> UserAccount:
        clean_user = username.strip()
        if not clean_user or not password:
            raise AuthError("Renseigner l'identifiant et le mot de passe.")

        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, username, full_name, role_label, password_salt, password_hash, created_at FROM users WHERE username = ?",
                (clean_user,),
            ).fetchone()
            if row is None:
                raise AuthError("Identifiant introuvable. Créer un compte si besoin.")

            expected_hash = str(row["password_hash"])
            candidate_hash = _hash_password(password, str(row["password_salt"]))
            if not hmac.compare_digest(expected_hash, candidate_hash):
                raise AuthError("Mot de passe incorrect.")

            now = datetime.now().isoformat(timespec="seconds")
            conn.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (now, int(row["id"])))
            conn.commit()

        return UserAccount(
            user_id=int(row["id"]),
            username=str(row["username"]),
            full_name=str(row["full_name"]),
            role_label=str(row["role_label"]),
            created_at=str(row["created_at"]),
            last_login_at=now,
        )

    def last_username(self) -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT username FROM users ORDER BY COALESCE(last_login_at, created_at) DESC LIMIT 1"
            ).fetchone()
            return str(row["username"]) if row else ""
