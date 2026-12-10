from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import os
from pathlib import Path
import sqlite3
import threading


DB_PATH = Path(__file__).resolve().with_name("bot.sqlite3")
BACKUP_DIR = Path(__file__).resolve().with_name("backups")
_BACKUP_LOCK = threading.RLock()


def _utc_now(now: datetime | None = None) -> datetime:
    value = now or datetime.now(timezone.utc)
    if value.tzinfo is None:
        raise ValueError("now must include a timezone")
    return value.astimezone(timezone.utc)


def _connect(db_path: str | Path = DB_PATH) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path, timeout=10)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db(db_path: str | Path = DB_PATH) -> None:
    with closing(_connect(db_path)) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                total_requests INTEGER NOT NULL DEFAULT 0
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS daily_usage (
                user_id INTEGER NOT NULL REFERENCES users(user_id),
                usage_date TEXT NOT NULL,
                request_count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (user_id, usage_date)
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS user_settings (
                user_id INTEGER PRIMARY KEY REFERENCES users(user_id)
                    ON DELETE CASCADE,
                language TEXT NOT NULL DEFAULT 'uz'
                    CHECK(language IN ('uz', 'en', 'ko'))
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS feedback (
                chat_id INTEGER NOT NULL,
                message_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL REFERENCES users(user_id),
                rating TEXT NOT NULL CHECK(rating IN ('up', 'down')),
                created_at TEXT NOT NULL,
                PRIMARY KEY (chat_id, message_id)
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS monthly_api_usage (
                usage_month TEXT PRIMARY KEY,
                charged_nano_usd INTEGER NOT NULL DEFAULT 0,
                reserved_nano_usd INTEGER NOT NULL DEFAULT 0,
                calls_started INTEGER NOT NULL DEFAULT 0,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0
            )"""
        )
        connection.commit()



def backup_database(
    db_path: str | Path = DB_PATH,
    backup_dir: str | Path = BACKUP_DIR,
    keep_days: int = 7,
    now: datetime | None = None,
) -> Path | None:
    if keep_days < 1:
        raise ValueError("keep_days must be at least 1")

    source_path = Path(db_path)
    if not source_path.exists():
        return None

    current = _utc_now(now)
    directory = Path(backup_dir)
    target_path = directory / f"bot-{current.date().isoformat()}.sqlite3"
    temporary_path = directory / f".{target_path.name}.{os.getpid()}.tmp"

    with _BACKUP_LOCK:
        directory.mkdir(parents=True, exist_ok=True)
        try:
            with closing(sqlite3.connect(source_path, timeout=10)) as source:
                with closing(sqlite3.connect(temporary_path, timeout=10)) as target:
                    source.backup(target)
            os.replace(temporary_path, target_path)

            oldest_date = current.date() - timedelta(days=keep_days - 1)
            for candidate in directory.glob("bot-*.sqlite3"):
                try:
                    backup_date = date.fromisoformat(
                        candidate.stem.removeprefix("bot-")
                    )
                except ValueError:
                    continue
                if backup_date < oldest_date:
                    candidate.unlink()

            return target_path
        finally:
            temporary_path.unlink(missing_ok=True)



def reserve_monthly_api_spend(
    budget_nano_usd: int,
    estimate_nano_usd: int,
    now: datetime | None = None,
    db_path: str | Path = DB_PATH,
) -> tuple[str, bool]:
    if budget_nano_usd <= 0 or estimate_nano_usd <= 0:
        raise ValueError("Budget and estimate must be positive")

    usage_month = _utc_now(now).strftime("%Y-%m")
    with closing(_connect(db_path)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute(
                """INSERT OR IGNORE INTO monthly_api_usage(usage_month)
                   VALUES (?)""",
                (usage_month,),
            )
            row = connection.execute(
                """SELECT charged_nano_usd, reserved_nano_usd
                   FROM monthly_api_usage WHERE usage_month = ?""",
                (usage_month,),
            ).fetchone()
            charged, reserved = row

            if charged + reserved + estimate_nano_usd > budget_nano_usd:
                connection.commit()
                return usage_month, False

            connection.execute(
                """UPDATE monthly_api_usage
                   SET reserved_nano_usd = reserved_nano_usd + ?,
                       calls_started = calls_started + 1
                   WHERE usage_month = ?""",
                (estimate_nano_usd, usage_month),
            )
            connection.commit()
            return usage_month, True
        except Exception:
            connection.rollback()
            raise


def settle_monthly_api_spend(
    usage_month: str,
    reserved_nano_usd: int,
    input_tokens: int,
    output_tokens: int,
    input_rate_nano_usd: int,
    output_rate_nano_usd: int,
    db_path: str | Path = DB_PATH,
) -> None:
    actual_nano_usd = (
        input_tokens * input_rate_nano_usd
        + output_tokens * output_rate_nano_usd
    )
    with closing(_connect(db_path)) as connection:
        connection.execute(
            """UPDATE monthly_api_usage
               SET reserved_nano_usd = MAX(0, reserved_nano_usd - ?),
                   charged_nano_usd = charged_nano_usd + ?,
                   input_tokens = input_tokens + ?,
                   output_tokens = output_tokens + ?
               WHERE usage_month = ?""",
            (
                reserved_nano_usd,
                actual_nano_usd,
                input_tokens,
                output_tokens,
                usage_month,
            ),
        )
        connection.commit()


def get_monthly_api_spend(
    now: datetime | None = None,
    db_path: str | Path = DB_PATH,
) -> dict[str, int | str]:
    usage_month = _utc_now(now).strftime("%Y-%m")
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            """SELECT charged_nano_usd, reserved_nano_usd,
                      calls_started, input_tokens, output_tokens
               FROM monthly_api_usage WHERE usage_month = ?""",
            (usage_month,),
        ).fetchone()

    if row is None:
        return {
            "usage_month": usage_month,
            "charged_nano_usd": 0,
            "reserved_nano_usd": 0,
            "calls_started": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }

    return {
        "usage_month": usage_month,
        "charged_nano_usd": row[0],
        "reserved_nano_usd": row[1],
        "calls_started": row[2],
        "input_tokens": row[3],
        "output_tokens": row[4],
    }


def consume_request(
    user_id: int,
    owner_id: int,
    daily_limit: int,
    now: datetime | None = None,
    db_path: str | Path = DB_PATH,
) -> bool:
    current = _utc_now(now)
    timestamp = current.isoformat(timespec="seconds")
    usage_date = current.date().isoformat()

    with closing(_connect(db_path)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute(
                """INSERT INTO users(user_id, first_seen, last_seen)
                   VALUES (?, ?, ?)
                   ON CONFLICT(user_id) DO UPDATE
                   SET last_seen = excluded.last_seen""",
                (user_id, timestamp, timestamp),
            )
            row = connection.execute(
                """SELECT request_count FROM daily_usage
                   WHERE user_id = ? AND usage_date = ?""",
                (user_id, usage_date),
            ).fetchone()
            count = row[0] if row else 0

            if user_id != owner_id and count >= daily_limit:
                connection.commit()
                return False

            connection.execute(
                """INSERT INTO daily_usage(user_id, usage_date, request_count)
                   VALUES (?, ?, 1)
                   ON CONFLICT(user_id, usage_date) DO UPDATE
                   SET request_count = request_count + 1""",
                (user_id, usage_date),
            )
            connection.execute(
                "UPDATE users SET total_requests = total_requests + 1 WHERE user_id = ?",
                (user_id,),
            )
            connection.commit()
            return True
        except Exception:
            connection.rollback()
            raise


def get_user_language(
    user_id: int,
    db_path: str | Path = DB_PATH,
) -> str:
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            "SELECT language FROM user_settings WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    return row[0] if row else "uz"


def set_user_language(
    user_id: int,
    language: str,
    db_path: str | Path = DB_PATH,
) -> None:
    if language not in {"uz", "en", "ko"}:
        raise ValueError("Unsupported language")

    record_user(user_id, db_path=db_path)
    with closing(_connect(db_path)) as connection:
        connection.execute(
            """INSERT INTO user_settings(user_id, language)
               VALUES (?, ?)
               ON CONFLICT(user_id) DO UPDATE
               SET language = excluded.language""",
            (user_id, language),
        )
        connection.commit()


def save_feedback(
    chat_id: int,
    message_id: int,
    user_id: int,
    rating: str,
    now: datetime | None = None,
    db_path: str | Path = DB_PATH,
) -> bool:
    if rating not in {"up", "down"}:
        raise ValueError("Unsupported feedback rating")

    timestamp = _utc_now(now).isoformat(timespec="seconds")
    with closing(_connect(db_path)) as connection:
        cursor = connection.execute(
            """INSERT INTO feedback(
                   chat_id, message_id, user_id, rating, created_at
               )
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(chat_id, message_id) DO UPDATE
               SET rating = excluded.rating,
                   created_at = excluded.created_at
               WHERE feedback.user_id = excluded.user_id""",
            (chat_id, message_id, user_id, rating, timestamp),
        )
        connection.commit()
        return cursor.rowcount > 0


def get_feedback_stats(
    db_path: str | Path = DB_PATH,
) -> dict[str, int]:
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            """SELECT
                   COALESCE(SUM(CASE WHEN rating = 'up' THEN 1 ELSE 0 END), 0),
                   COALESCE(SUM(CASE WHEN rating = 'down' THEN 1 ELSE 0 END), 0)
               FROM feedback"""
        ).fetchone()
    return {"up": row[0], "down": row[1]}


def get_stats(
    now: datetime | None = None,
    db_path: str | Path = DB_PATH,
) -> dict[str, int]:
    current = _utc_now(now)
    usage_date = current.date().isoformat()
    day_start = datetime(
        current.year, current.month, current.day, tzinfo=timezone.utc
    ).isoformat(timespec="seconds")

    with closing(_connect(db_path)) as connection:
        total_users = connection.execute(
            "SELECT COUNT(*) FROM users"
        ).fetchone()[0]
        active_today = connection.execute(
            "SELECT COUNT(*) FROM users WHERE last_seen >= ?",
            (day_start,),
        ).fetchone()[0]
        totals = connection.execute(
            """SELECT COALESCE(SUM(request_count), 0),
                      COUNT(DISTINCT user_id)
               FROM daily_usage WHERE usage_date = ?""",
            (usage_date,),
        ).fetchone()
        total_requests = connection.execute(
            "SELECT COALESCE(SUM(total_requests), 0) FROM users"
        ).fetchone()[0]

    return {
        "total_users": total_users,
        "active_today": active_today,
        "requests_today": totals[0],
        "requesters_today": totals[1],
        "total_requests": total_requests,
    }


def get_user_usage(
    user_id: int,
    now: datetime | None = None,
    db_path: str | Path = DB_PATH,
) -> int:
    usage_date = _utc_now(now).date().isoformat()
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            "SELECT request_count FROM daily_usage "
            "WHERE user_id = ? AND usage_date = ?",
            (user_id, usage_date),
        ).fetchone()
    return row[0] if row else 0


def record_user(
    user_id: int,
    now: datetime | None = None,
    db_path: str | Path = DB_PATH,
) -> None:
    timestamp = _utc_now(now).isoformat(timespec="seconds")
    with closing(_connect(db_path)) as connection:
        connection.execute(
            """INSERT INTO users(user_id, first_seen, last_seen)
               VALUES (?, ?, ?)
               ON CONFLICT(user_id) DO UPDATE
               SET last_seen = excluded.last_seen""",
            (user_id, timestamp, timestamp),
        )
        connection.commit()



def _delete_user_from_database(
    user_id: int,
    db_path: str | Path,
) -> None:
    with closing(_connect(db_path)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute(
                "DELETE FROM daily_usage WHERE user_id = ?",
                (user_id,),
            )
            connection.execute(
                "DELETE FROM feedback WHERE user_id = ?",
                (user_id,),
            )
            connection.execute(
                "DELETE FROM user_settings WHERE user_id = ?",
                (user_id,),
            )
            connection.execute(
                "DELETE FROM users WHERE user_id = ?",
                (user_id,),
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise


def delete_user_data(
    user_id: int,
    db_path: str | Path = DB_PATH,
) -> None:
    active_path = Path(db_path)
    with _BACKUP_LOCK:
        _delete_user_from_database(user_id, active_path)
        if active_path.resolve() == DB_PATH.resolve() and BACKUP_DIR.exists():
            for backup_path in sorted(BACKUP_DIR.glob("bot-*.sqlite3")):
                _delete_user_from_database(user_id, backup_path)
