"""SQLite 資料庫操作模組。"""

from __future__ import annotations

import json
import re
import sqlite3
import shutil
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

try:
    from i18n import t
except Exception:  # pragma: no cover - i18n/streamlit unavailable
    def t(text, **values):
        return text.format(**values) if values else text


BASE_DIR = Path(__file__).resolve().parents[1]
APP_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else BASE_DIR
BUNDLED_DATA_DIR = BASE_DIR / "data"
DATA_DIR = APP_DIR / "data" if getattr(sys, "frozen", False) else BUNDLED_DATA_DIR
DB_PATH = DATA_DIR / "chicken_phenotype.db"
BUNDLED_DB_PATH = BUNDLED_DATA_DIR / "chicken_phenotype.db"

DEFAULT_BREED = "紅羽土雞"  # existing rows (from before breeds existed) belong to this breed


class _AgeMarker:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name


ANY_AGE = _AgeMarker("ANY_AGE")  # age filter: every age (None means "age not set")
CURRENT_AGE = _AgeMarker("CURRENT_AGE")  # default argument: the current age setting
KEEP_AGE = _AgeMarker("KEEP_AGE")  # update_chicken default: keep the chicken's age

DISPLAY_COLUMNS = [
    "chicken_id",
    "breed",
    "age_weeks",
    "weight_g",
    "comb_area_cm2",
    "shank_width_cm",
    "shank_length_cm",
    "grade_result",
    "light_result",
    "selected_features",
    "created_at",
    "updated_at",
    "graded_at",
    "final_scanned_at",
]


def now_text():
    """回傳資料庫使用的時間字串。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def get_connection():
    """SQLite 連線：區塊成功結束時 commit、發生例外時 rollback，最後一定關閉連線。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if getattr(sys, "frozen", False) and not DB_PATH.exists() and BUNDLED_DB_PATH.exists():
        shutil.copy2(BUNDLED_DB_PATH, DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def table_columns(conn, table_name):
    return {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    }


def normalize_optional_measurement(value, name):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    number = float(value)
    if number < 0:
        raise ValueError(f"{name} must be non-negative")
    if number == 0:
        return None
    return number


def normalize_chicken_values(weight_g, comb_area_cm2, shank_width_cm, shank_length_cm=None):
    return (
        normalize_optional_measurement(weight_g, "weight_g"),
        normalize_optional_measurement(comb_area_cm2, "comb_area_cm2"),
        normalize_optional_measurement(shank_width_cm, "shank_width_cm"),
        normalize_optional_measurement(shank_length_cm, "shank_length_cm"),
    )


def migrate_nullable_measurements(conn):
    table_info = conn.execute("PRAGMA table_info(chickens)").fetchall()
    columns = {row["name"]: row for row in table_info}
    needs_rebuild = (
        "comb_area_cm2" in columns
        and "shank_width_cm" in columns
        and (columns["weight_g"]["notnull"] or columns["comb_area_cm2"]["notnull"] or columns["shank_width_cm"]["notnull"])
    )
    if needs_rebuild:
        conn.execute("ALTER TABLE chickens RENAME TO chickens_old")
        conn.execute(
            """
            CREATE TABLE chickens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chicken_id TEXT NOT NULL,
                weight_g REAL,
                comb_area_cm2 REAL,
                shank_width_cm REAL,
                shank_length_cm REAL,
                selected_features TEXT,
                weight_threshold REAL,
                comb_area_threshold REAL,
                shank_width_threshold REAL,
                shank_length_threshold REAL,
                weight_standby_threshold REAL,
                comb_area_standby_threshold REAL,
                shank_width_standby_threshold REAL,
                shank_length_standby_threshold REAL,
                grade_result TEXT,
                light_result TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                graded_at TEXT,
                final_scanned_at TEXT
            );
            """
        )
        old_columns = table_columns(conn, "chickens_old")
        shank_source = "shank_width_cm" if "shank_width_cm" in old_columns else "shank_" + "area_cm2"
        shank_threshold_source = (
            "shank_width_threshold"
            if "shank_width_threshold" in old_columns
            else "shank_" + "area_threshold"
        )
        shank_threshold_expr = shank_threshold_source if shank_threshold_source in old_columns else "NULL"
        conn.execute(
            f"""
            INSERT INTO chickens (
                id, chicken_id, weight_g, comb_area_cm2, shank_width_cm, shank_length_cm,
                selected_features, weight_threshold, comb_area_threshold,
                shank_width_threshold, shank_length_threshold,
                weight_standby_threshold, comb_area_standby_threshold,
                shank_width_standby_threshold, shank_length_standby_threshold,
                grade_result, light_result,
                created_at, updated_at, graded_at, final_scanned_at
            )
            SELECT
                id,
                chicken_id,
                CASE
                    WHEN weight_g IS NULL OR weight_g = '' OR CAST(weight_g AS REAL) = 0 THEN NULL
                    ELSE CAST(weight_g AS REAL)
                END,
                CASE
                    WHEN comb_area_cm2 IS NULL OR comb_area_cm2 = '' OR CAST(comb_area_cm2 AS REAL) = 0 THEN NULL
                    ELSE CAST(comb_area_cm2 AS REAL)
                END,
                CASE
                    WHEN {shank_source} IS NULL OR {shank_source} = '' OR CAST({shank_source} AS REAL) = 0 THEN NULL
                    ELSE CAST({shank_source} AS REAL)
                END,
                NULL,
                selected_features,
                weight_threshold,
                comb_area_threshold,
                {shank_threshold_expr},
                NULL,
                NULL,
                NULL,
                NULL,
                NULL,
                grade_result,
                light_result,
                created_at,
                updated_at,
                graded_at,
                NULL
            FROM chickens_old
            """
        )
        conn.execute("DROP TABLE chickens_old")
    conn.execute("UPDATE chickens SET comb_area_cm2 = NULL WHERE comb_area_cm2 = '' OR CAST(comb_area_cm2 AS REAL) = 0")
    conn.execute("UPDATE chickens SET shank_width_cm = NULL WHERE shank_width_cm = '' OR CAST(shank_width_cm AS REAL) = 0")
    if "shank_length_cm" in columns:
        conn.execute("UPDATE chickens SET shank_length_cm = NULL WHERE shank_length_cm = '' OR CAST(shank_length_cm AS REAL) = 0")
    conn.execute("UPDATE chickens SET weight_g = NULL WHERE weight_g = '' OR CAST(weight_g AS REAL) = 0")


_INITIALIZED_DB_PATHS: set[str] = set()


def init_db():
    """建立 chickens 資料表（每個資料庫路徑只在本程序第一次呼叫時執行 schema 與遷移）。"""
    key = str(DB_PATH)
    if key in _INITIALIZED_DB_PATHS and DB_PATH.exists():
        return
    _init_db_schema()
    _INITIALIZED_DB_PATHS.add(key)


def _init_db_schema():
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chickens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chicken_id TEXT NOT NULL,
                weight_g REAL,
                comb_area_cm2 REAL,
                shank_width_cm REAL,
                shank_length_cm REAL,
                selected_features TEXT,
                weight_threshold REAL,
                comb_area_threshold REAL,
                shank_width_threshold REAL,
                shank_length_threshold REAL,
                weight_standby_threshold REAL,
                comb_area_standby_threshold REAL,
                shank_width_standby_threshold REAL,
                shank_length_standby_threshold REAL,
                grade_result TEXT,
                light_result TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                graded_at TEXT,
                final_scanned_at TEXT
            );
            """
        )
        columns = table_columns(conn, "chickens")
        if "shank_width_cm" not in columns:
            conn.execute("ALTER TABLE chickens ADD COLUMN shank_width_cm REAL")
            legacy_width_source = "shank_" + "area_cm2"
            if legacy_width_source in columns:
                conn.execute(f"UPDATE chickens SET shank_width_cm = {legacy_width_source}")
        if "shank_length_cm" not in columns:
            conn.execute("ALTER TABLE chickens ADD COLUMN shank_length_cm REAL")
        if "shank_width_threshold" not in columns:
            conn.execute("ALTER TABLE chickens ADD COLUMN shank_width_threshold REAL")
            legacy_threshold_source = "shank_" + "area_threshold"
            if legacy_threshold_source in columns:
                conn.execute(f"UPDATE chickens SET shank_width_threshold = {legacy_threshold_source}")
        if "shank_length_threshold" not in columns:
            conn.execute("ALTER TABLE chickens ADD COLUMN shank_length_threshold REAL")
        for column_name in (
            "weight_standby_threshold",
            "comb_area_standby_threshold",
            "shank_width_standby_threshold",
            "shank_length_standby_threshold",
        ):
            if column_name not in columns:
                conn.execute(f"ALTER TABLE chickens ADD COLUMN {column_name} REAL")
        if "final_scanned_at" not in columns:
            conn.execute("ALTER TABLE chickens ADD COLUMN final_scanned_at TEXT")
        migrate_nullable_measurements(conn)
        _init_breed_schema(conn)
        _init_age_schema(conn)
        _migrate_record_key(conn)
        conn.execute("""CREATE TABLE IF NOT EXISTS change_log (id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL,
                        action TEXT NOT NULL, target TEXT, details TEXT)""")


def _migrate_record_key(conn):
    """One record per chicken per age (growth history): chicken_id is no longer unique on its own; the pair
    (chicken_id, age_weeks) is (age not set counts as one age)."""
    sql = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'chickens'").fetchone()[0]
    if re.search(r"chicken_id\s+TEXT\s+UNIQUE", sql, re.IGNORECASE):
        columns = ", ".join(row["name"] for row in conn.execute("PRAGMA table_info(chickens)"))
        new_sql = re.sub(r"chicken_id\s+TEXT\s+UNIQUE\s+NOT\s+NULL", "chicken_id TEXT NOT NULL", sql,
                         flags=re.IGNORECASE)
        conn.execute("ALTER TABLE chickens RENAME TO chickens_by_id")
        conn.execute(new_sql)
        conn.execute(f"INSERT INTO chickens ({columns}) SELECT {columns} FROM chickens_by_id")
        conn.execute("DROP TABLE chickens_by_id")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS chickens_record_key ON chickens (chicken_id, IFNULL(age_weeks, -1))")


# ---------------------------------------------------------------- change log
def _log(conn, action, target="", details=None):
    """One change-log entry (action = Chinese source text, translated when shown)."""
    conn.execute(
        "INSERT INTO change_log (at, action, target, details) VALUES (?, ?, ?, ?)",
        (now_text(), action, str(target or ""), json.dumps(details, ensure_ascii=False) if details else None),
    )


def change_log(limit=200):
    """Newest first: dicts with at, action, target and details (a dict)."""
    init_db()
    with get_connection() as conn:
        rows = conn.execute("SELECT at, action, target, details FROM change_log ORDER BY id DESC LIMIT ?",
                            (limit,)).fetchall()
    return [{**dict(row), "details": json.loads(row["details"]) if row["details"] else {}} for row in rows]


# ---------------------------------------------------------------- backups
BACKUP_KEEP_DAILY = 30
BACKUP_KEEP_EVENTS = 20


def backup_dir(db_path=None):
    return Path(db_path or DB_PATH).parent / "backups"


def backup_database(reason="manual", db_path=None):
    """Copy the database (SQLite online backup, safe while the app runs) into data/backups. reason "daily"
    gives one file per day; other reasons (manual, before-delete, before-import) get a time stamp.
    Returns the backup path, or None when there is no database yet."""
    db_path = Path(db_path or DB_PATH)
    if not db_path.exists():
        return None
    folder = backup_dir(db_path)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now()
    name = (f"chicken_phenotype_{stamp:%Y%m%d}.db" if reason == "daily"
            else f"chicken_phenotype_{stamp:%Y%m%d-%H%M%S}_{reason}.db")
    target = folder / name
    source = sqlite3.connect(db_path)
    copy = sqlite3.connect(target)
    try:
        source.backup(copy)
    finally:
        copy.close()
        source.close()
    _prune_backups(folder)
    return target


def _prune_backups(folder):
    daily = sorted(folder.glob("chicken_phenotype_????????.db"), reverse=True)
    events = sorted((f for f in folder.glob("chicken_phenotype_*_*.db")), reverse=True)
    for old in daily[BACKUP_KEEP_DAILY:] + events[BACKUP_KEEP_EVENTS:]:
        old.unlink(missing_ok=True)


def ensure_daily_backup(db_path=None):
    """Make today's backup if it does not exist yet; returns its path (None without a database)."""
    target = backup_dir(db_path) / f"chicken_phenotype_{datetime.now():%Y%m%d}.db"
    if target.exists():
        return target
    return backup_database("daily", db_path)


def list_backups(db_path=None):
    """Newest first: dicts with name, path, size (bytes) and modified (text)."""
    folder = backup_dir(db_path)
    if not folder.exists():
        return []
    files = sorted(folder.glob("chicken_phenotype_*.db"), key=lambda f: f.stat().st_mtime, reverse=True)
    return [{"name": f.name, "path": f, "size": f.stat().st_size,
             "modified": datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")} for f in files]


_backup_thread = None


def start_backup_scheduler(interval_seconds=3600):
    """Background thread (once per process): today's backup now, then checked every hour, so a system that
    runs for days still gets one backup per day without anybody opening the page."""
    global _backup_thread
    if _backup_thread is not None:
        return
    db_path = DB_PATH  # fixed at start (tests patch DB_PATH temporarily)

    def loop():
        while True:
            try:
                ensure_daily_backup(db_path)
            except Exception as exc:  # pragma: no cover - disk full, permissions …
                print(f"Daily database backup failed: {exc}")
            time.sleep(interval_seconds)

    _backup_thread = threading.Thread(target=loop, name="chicken-db-backup", daemon=True)
    _backup_thread.start()


THRESHOLD_COLUMNS = (
    "weight_threshold", "comb_area_threshold", "shank_width_threshold", "shank_length_threshold",
    "weight_standby_threshold", "comb_area_standby_threshold", "shank_width_standby_threshold",
    "shank_length_standby_threshold",
)


def _init_breed_schema(conn):
    """Breeds, the threshold history of every breed and the current-breed setting. Additive only: existing
    chickens get DEFAULT_BREED, and the thresholds last used before breeds existed become its first record."""
    if "breed" not in table_columns(conn, "chickens"):
        conn.execute("ALTER TABLE chickens ADD COLUMN breed TEXT")
    conn.execute("UPDATE chickens SET breed = ? WHERE breed IS NULL OR breed = ''", (DEFAULT_BREED,))
    conn.execute("CREATE TABLE IF NOT EXISTS breeds (name TEXT PRIMARY KEY, created_at TEXT NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS app_settings (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS breed_thresholds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            breed TEXT NOT NULL,
            selected_features TEXT,
            {", ".join(f"{column} REAL" for column in THRESHOLD_COLUMNS)},
            graded_count INTEGER,
            saved_at TEXT NOT NULL
        )
        """
    )
    if conn.execute("SELECT COUNT(*) FROM breeds").fetchone()[0] == 0:  # first run (a deleted default stays deleted)
        conn.execute("INSERT INTO breeds (name, created_at) VALUES (?, ?)", (DEFAULT_BREED, now_text()))
    conn.execute("INSERT OR IGNORE INTO breeds (name, created_at) SELECT DISTINCT breed, ? FROM chickens", (now_text(),))
    if conn.execute("SELECT COUNT(*) FROM breed_thresholds").fetchone()[0] == 0:
        legacy = conn.execute(
            f"""SELECT selected_features, {", ".join(THRESHOLD_COLUMNS)}, graded_at FROM chickens
                WHERE graded_at IS NOT NULL ORDER BY graded_at DESC, updated_at DESC LIMIT 1"""
        ).fetchone()
        if legacy:
            conn.execute(
                f"""INSERT INTO breed_thresholds (breed, selected_features, {", ".join(THRESHOLD_COLUMNS)}, saved_at)
                    VALUES (?, ?, {", ".join("?" for _ in THRESHOLD_COLUMNS)}, ?)""",
                (DEFAULT_BREED, legacy["selected_features"], *[legacy[c] for c in THRESHOLD_COLUMNS], legacy["graded_at"]),
            )


def _init_age_schema(conn):
    """Ages (weeks). Additive only: no preset age; existing chickens and thresholds keep age NULL (= not set)."""
    if "age_weeks" not in table_columns(conn, "chickens"):
        conn.execute("ALTER TABLE chickens ADD COLUMN age_weeks INTEGER")
    if "age_weeks" not in table_columns(conn, "breed_thresholds"):
        conn.execute("ALTER TABLE breed_thresholds ADD COLUMN age_weeks INTEGER")
    conn.execute("CREATE TABLE IF NOT EXISTS ages (weeks INTEGER PRIMARY KEY, created_at TEXT NOT NULL)")
    conn.execute("INSERT OR IGNORE INTO ages (weeks, created_at) SELECT DISTINCT age_weeks, ? FROM chickens "
                 "WHERE age_weeks IS NOT NULL", (now_text(),))


# ---------------------------------------------------------------- ages
def normalize_age(value):
    """Weeks as a positive int, or None (blank = not set)."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(t("週齡需為正整數：{age}", age=value)) from exc
    if number <= 0 or number != int(number):
        raise ValueError(t("週齡需為正整數：{age}", age=value))
    return int(number)


def age_label(age):
    """Display text of an age (None = not set)."""
    return t("未指定週齡") if age is None else t("{n} 週", n=age)


def list_ages():
    init_db()
    with get_connection() as conn:
        return [row["weeks"] for row in conn.execute("SELECT weeks FROM ages ORDER BY weeks")]


def add_age(weeks):
    weeks = normalize_age(weeks)
    if weeks is None:
        raise ValueError(t("請輸入週齡"))
    init_db()
    with get_connection() as conn:
        try:
            conn.execute("INSERT INTO ages (weeks, created_at) VALUES (?, ?)", (weeks, now_text()))
        except sqlite3.IntegrityError as exc:
            raise ValueError(t("週齡已存在：{age}", age=age_label(weeks))) from exc
        _log(conn, "新增週齡", weeks)
    return weeks


def get_current_age():
    """The age new chickens are recorded under and graded with (None = not set)."""
    init_db()
    with get_connection() as conn:
        row = conn.execute("SELECT value FROM app_settings WHERE key = 'current_age'").fetchone()
        if row and row["value"] not in (None, ""):
            weeks = int(row["value"])
            if conn.execute("SELECT 1 FROM ages WHERE weeks = ?", (weeks,)).fetchone():
                return weeks
    return None


def set_current_age(weeks):
    weeks = normalize_age(weeks)
    if weeks is not None and weeks not in list_ages():
        raise ValueError(t("查無此週齡：{age}", age=age_label(weeks)))
    init_db()
    with get_connection() as conn:
        if weeks is None:
            conn.execute("DELETE FROM app_settings WHERE key = 'current_age'")
        else:
            conn.execute("INSERT OR REPLACE INTO app_settings (key, value) VALUES ('current_age', ?)", (str(weeks),))


def age_chicken_count(weeks):
    init_db()
    with get_connection() as conn:
        return conn.execute("SELECT COUNT(*) FROM chickens WHERE age_weeks = ?", (weeks,)).fetchone()[0]


def delete_age(weeks):
    """Delete an age together with its chickens of every breed (the UI asks for confirmation first); returns the
    number of chickens deleted. Its threshold history is kept (re-adding the same age brings it back)."""
    weeks = normalize_age(weeks)
    if weeks is None or weeks not in list_ages():
        raise ValueError(t("查無此週齡：{age}", age=age_label(weeks)))
    was_current = get_current_age() == weeks
    backup_database("before-delete")
    with get_connection() as conn:
        deleted = conn.execute("DELETE FROM chickens WHERE age_weeks = ?", (weeks,)).rowcount
        conn.execute("DELETE FROM ages WHERE weeks = ?", (weeks,))
        if was_current:
            conn.execute("DELETE FROM app_settings WHERE key = 'current_age'")
        _log(conn, "刪除週齡", weeks, {"deleted": deleted})
    return deleted


def _resolve_age(age):
    return get_current_age() if age is CURRENT_AGE else age


# ---------------------------------------------------------------- breeds
def list_breeds():
    init_db()
    with get_connection() as conn:
        return [row["name"] for row in conn.execute("SELECT name FROM breeds ORDER BY rowid")]


def add_breed(name):
    name = str(name or "").strip()
    if not name:
        raise ValueError(t("請輸入品系名稱"))
    init_db()
    with get_connection() as conn:
        try:
            conn.execute("INSERT INTO breeds (name, created_at) VALUES (?, ?)", (name, now_text()))
        except sqlite3.IntegrityError as exc:
            raise ValueError(t("品系已存在：{breed}", breed=name)) from exc
        _log(conn, "新增品系", name)
    return name


def get_current_breed():
    """The breed new chickens are recorded under and graded with (shared by every page and the worker)."""
    init_db()
    with get_connection() as conn:
        row = conn.execute("SELECT value FROM app_settings WHERE key = 'current_breed'").fetchone()
        if row and conn.execute("SELECT 1 FROM breeds WHERE name = ?", (row["value"],)).fetchone():
            return row["value"]
        first = conn.execute("SELECT name FROM breeds ORDER BY rowid LIMIT 1").fetchone()
    return first["name"] if first else DEFAULT_BREED


def breed_mismatch_message(chicken_id, breed=None):
    """A message when the chicken is recorded under another breed than `breed` (default: the current breed),
    else "" (also for a new chicken ID). Pages that work on the current breed refuse such chickens. Another
    age is fine: measuring a chicken at a new age adds a record to its growth history."""
    breed = breed or get_current_breed()
    other = chicken_breed(chicken_id)
    if other and other != breed:
        return t("chicken ID {chicken_id} 屬於品系「{other}」，不是目前品系「{breed}」；請先切換目前品系",
                 chicken_id=str(chicken_id).strip(), other=other, breed=breed)
    return ""


def breed_chicken_count(name):
    init_db()
    with get_connection() as conn:
        return conn.execute("SELECT COUNT(*) FROM chickens WHERE breed = ?", (name,)).fetchone()[0]


def delete_breed(name):
    """Delete a breed together with all of its chickens (the UI asks for confirmation first); returns the
    number of chickens deleted. Its threshold history is kept (re-adding the same name brings it back).
    Refuses the last breed."""
    breeds = list_breeds()
    if name not in breeds:
        raise ValueError(t("查無此品系：{breed}", breed=name))
    if len(breeds) <= 1:
        raise ValueError(t("至少需保留一個品系"))
    was_current = get_current_breed() == name
    backup_database("before-delete")
    with get_connection() as conn:
        deleted = conn.execute("DELETE FROM chickens WHERE breed = ?", (name,)).rowcount
        conn.execute("DELETE FROM breeds WHERE name = ?", (name,))
        if was_current:
            conn.execute("DELETE FROM app_settings WHERE key = 'current_breed'")
        _log(conn, "刪除品系", name, {"deleted": deleted})
    return deleted


def set_current_breed(name):
    if name not in list_breeds():
        raise ValueError(t("查無此品系：{breed}", breed=name))
    with get_connection() as conn:
        conn.execute("INSERT OR REPLACE INTO app_settings (key, value) VALUES ('current_breed', ?)", (name,))


def save_breed_thresholds(breed, selected_features, pass_thresholds, standby_thresholds, graded_count=None,
                          age=CURRENT_AGE):
    """Append one record to the breed + age threshold history (never overwritten)."""
    init_db()
    age = _resolve_age(age)
    values = (
        pass_thresholds.get("weight_g"), pass_thresholds.get("comb_area_cm2"),
        pass_thresholds.get("shank_width_cm"), pass_thresholds.get("shank_length_cm"),
        standby_thresholds.get("weight_g"), standby_thresholds.get("comb_area_cm2"),
        standby_thresholds.get("shank_width_cm"), standby_thresholds.get("shank_length_cm"),
    )
    with get_connection() as conn:
        conn.execute(
            f"""INSERT INTO breed_thresholds (breed, age_weeks, selected_features, {", ".join(THRESHOLD_COLUMNS)},
                    graded_count, saved_at)
                VALUES (?, ?, ?, {", ".join("?" for _ in THRESHOLD_COLUMNS)}, ?, ?)""",
            (breed, age, ",".join(selected_features), *values, graded_count, now_text()),
        )
        _log(conn, "設定門檻", breed, {"age_weeks": age, "graded_count": graded_count})


def threshold_groups():
    """(breed, age) pairs of existing breeds that have saved thresholds."""
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT DISTINCT t.breed, t.age_weeks FROM breed_thresholds t JOIN breeds b ON b.name = t.breed
               ORDER BY b.rowid, t.age_weeks IS NULL, t.age_weeks"""
        ).fetchall()
    return [(row["breed"], row["age_weeks"]) for row in rows]


def breed_threshold_history(breed, limit=50, age=CURRENT_AGE):
    init_db()
    age = _resolve_age(age)
    with get_connection() as conn:
        rows = conn.execute(
            f"""SELECT saved_at, selected_features, {", ".join(THRESHOLD_COLUMNS)}, graded_count
                FROM breed_thresholds WHERE breed = ? AND age_weeks IS ? ORDER BY id DESC LIMIT ?""",
            (breed, age, limit),
        ).fetchall()
    return [dict(row) for row in rows]


MEASURE_COLUMNS = ("weight_g", "comb_area_cm2", "shank_width_cm", "shank_length_cm")


def breed_stats(breed=None, age=ANY_AGE):
    """Measured statistics of one breed (None = every breed) and age (ANY_AGE = every age): count, graded
    counts and, per feature, the number of measured values, mean, standard deviation, min and max."""
    rows = get_all_chickens(breed, age)
    stats = {"count": len(rows), "grades": {}, "features": {}}
    for row in rows:
        if row.get("grade_result"):
            stats["grades"][row["grade_result"]] = stats["grades"].get(row["grade_result"], 0) + 1
    for column in MEASURE_COLUMNS:
        values = [float(row[column]) for row in rows if row.get(column) is not None]
        if values:
            mean = sum(values) / len(values)
            std = (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5 if len(values) > 1 else 0.0
            stats["features"][column] = {"n": len(values), "mean": mean, "std": std,
                                         "min": min(values), "max": max(values)}
        else:
            stats["features"][column] = {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    return stats


LEGACY_WIDTH_COLUMN = "shank_" + "area_cm2"


def validate_chicken_values(chicken_id, weight_g, comb_area_cm2, shank_width_cm, shank_length_cm=None):
    """Validate and normalize phenotype values once; returns (chicken_id, weight, comb, width, length)."""
    chicken_id = str(chicken_id).strip()
    if not chicken_id:
        raise ValueError("chicken_id is required")
    return (chicken_id, *normalize_chicken_values(weight_g, comb_area_cm2, shank_width_cm, shank_length_cm))


def _register_age(conn, age):
    if age is not None:
        conn.execute("INSERT OR IGNORE INTO ages (weeks, created_at) VALUES (?, ?)", (age, now_text()))


def _chicken_breed(conn, chicken_id):
    row = conn.execute("SELECT breed FROM chickens WHERE chicken_id = ? LIMIT 1", (str(chicken_id).strip(),)).fetchone()
    return row["breed"] if row else None


def chicken_breed(chicken_id):
    """The breed of a chicken (from any of its records), or None for a new chicken ID."""
    init_db()
    with get_connection() as conn:
        return _chicken_breed(conn, chicken_id)


def _duplicate_message(chicken_id, age):
    return t("chicken ID {chicken_id} 在「{age}」已有資料", chicken_id=chicken_id, age=age_label(age))


def _insert_chicken(conn, has_legacy_width, values, breed, age=None, log=True):
    chicken_id, weight_g, comb_area_cm2, shank_width_cm, shank_length_cm = values
    timestamp = now_text()
    columns = ["chicken_id", "weight_g", "comb_area_cm2", "shank_width_cm", "shank_length_cm", "created_at", "updated_at",
               "breed", "age_weeks"]
    row = [chicken_id, weight_g, comb_area_cm2, shank_width_cm, shank_length_cm, timestamp, timestamp, breed, age]
    _register_age(conn, age)
    if has_legacy_width:
        columns.insert(3, LEGACY_WIDTH_COLUMN)
        row.insert(3, shank_width_cm)
    try:
        conn.execute(
            f"INSERT INTO chickens ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
            tuple(row),
        )
    except sqlite3.IntegrityError as exc:
        raise ValueError(_duplicate_message(chicken_id, age)) from exc
    if log:
        _log(conn, "新增雞隻", chicken_id, {"age_weeks": age, "breed": breed})


def _changed(old, new):
    if old is None or new is None:
        return old != new
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        return abs(float(old) - float(new)) > 1e-9
    return old != new


def _write_record(conn, has_legacy_width, record, values, breed=None, new_age=KEEP_AGE, log=True):
    """Update one record (a row dict) with new measurements. breed (when given) applies to every record of the
    chicken (a chicken has one breed); new_age moves the record to another age."""
    _, weight_g, comb_area_cm2, shank_width_cm, shank_length_cm = values
    chicken_id = record["chicken_id"]
    new = {"weight_g": weight_g, "comb_area_cm2": comb_area_cm2, "shank_width_cm": shank_width_cm,
           "shank_length_cm": shank_length_cm}
    assignments = [f"{column} = ?" for column in new] + ["updated_at = ?"]
    row = [*new.values(), now_text()]
    if new_age is not KEEP_AGE and new_age != record.get("age_weeks"):
        assignments.append("age_weeks = ?")
        row.append(new_age)
        new["age_weeks"] = new_age
        _register_age(conn, new_age)
    if has_legacy_width:
        assignments.insert(2, f"{LEGACY_WIDTH_COLUMN} = ?")
        row.insert(2, shank_width_cm)
    try:
        conn.execute(f"UPDATE chickens SET {', '.join(assignments)} WHERE id = ?", (*row, record["id"]))
    except sqlite3.IntegrityError as exc:
        raise ValueError(_duplicate_message(chicken_id, new_age)) from exc
    if breed and breed != record.get("breed"):
        conn.execute("UPDATE chickens SET breed = ? WHERE chicken_id = ?", (breed, chicken_id))
        new["breed"] = breed
    changes = {key: [record.get(key), value] for key, value in new.items() if _changed(record.get(key), value)}
    if log and changes:
        _log(conn, "修改雞隻", chicken_id, {"age_weeks": record.get("age_weeks"), "changes": changes})


def add_chicken(chicken_id, weight_g, comb_area_cm2, shank_width_cm, shank_length_cm=None, breed=None,
                age=CURRENT_AGE):
    """新增一筆雞隻量測（某週齡一筆；未指定品系時沿用該雞隻既有品系，否則為目前品系；未指定週齡時為目前週齡）。"""
    values = validate_chicken_values(chicken_id, weight_g, comb_area_cm2, shank_width_cm, shank_length_cm)
    breed = str(breed or "").strip()
    age = normalize_age(_resolve_age(age))
    with get_connection() as conn:
        existing_breed = _chicken_breed(conn, values[0])
        if breed and existing_breed and breed != existing_breed:
            raise ValueError(t("chicken ID {chicken_id} 已屬於品系「{breed}」", chicken_id=values[0],
                               breed=existing_breed))
        breed = breed or existing_breed or get_current_breed()
        _insert_chicken(conn, LEGACY_WIDTH_COLUMN in table_columns(conn, "chickens"), values, breed, age)


def update_chicken(chicken_id, weight_g, comb_area_cm2, shank_width_cm, shank_length_cm=None, breed=None,
                   age=CURRENT_AGE):
    """更新雞隻在某週齡（預設目前週齡）的量測，保留既有分級結果（breed 為 None 時保留原品系）。"""
    values = validate_chicken_values(chicken_id, weight_g, comb_area_cm2, shank_width_cm, shank_length_cm)
    age = _resolve_age(age)
    with get_connection() as conn:
        record = conn.execute("SELECT * FROM chickens WHERE chicken_id = ? AND age_weeks IS ?",
                              (values[0], age)).fetchone()
        if not record:
            raise ValueError(t("查無此雞隻：{chicken_id}", chicken_id=values[0]))
        _write_record(conn, LEGACY_WIDTH_COLUMN in table_columns(conn, "chickens"), dict(record), values,
                      str(breed or "").strip() or None)


def update_record(record_id, weight_g, comb_area_cm2, shank_width_cm, shank_length_cm=None, breed=None,
                  age=KEEP_AGE):
    """Edit one record by its row id (data-management page); age moves it to another age."""
    with get_connection() as conn:
        record = conn.execute("SELECT * FROM chickens WHERE id = ?", (record_id,)).fetchone()
        if not record:
            raise ValueError(t("查無此雞隻：{chicken_id}", chicken_id=record_id))
        values = validate_chicken_values(record["chicken_id"], weight_g, comb_area_cm2, shank_width_cm, shank_length_cm)
        if age is not KEEP_AGE:
            age = normalize_age(age)
        _write_record(conn, LEGACY_WIDTH_COLUMN in table_columns(conn, "chickens"), dict(record), values,
                      str(breed or "").strip() or None, age)


def delete_record(record_id):
    """Delete one record (one chicken at one age) by its row id."""
    with get_connection() as conn:
        record = conn.execute("SELECT chicken_id, age_weeks FROM chickens WHERE id = ?", (record_id,)).fetchone()
        if record:
            conn.execute("DELETE FROM chickens WHERE id = ?", (record_id,))
            _log(conn, "刪除雞隻", record["chicken_id"], {"age_weeks": record["age_weeks"]})


def delete_chicken(chicken_id, age=ANY_AGE):
    """刪除雞隻資料（age 為 ANY_AGE 時刪除所有週齡的紀錄）。"""
    chicken_id = str(chicken_id).strip()
    with get_connection() as conn:
        if age is ANY_AGE:
            deleted = conn.execute("DELETE FROM chickens WHERE chicken_id = ?", (chicken_id,)).rowcount
        else:
            age = _resolve_age(age)
            deleted = conn.execute("DELETE FROM chickens WHERE chicken_id = ? AND age_weeks IS ?",
                                   (chicken_id, age)).rowcount
        if deleted:
            _log(conn, "刪除雞隻", chicken_id, {} if age is ANY_AGE else {"age_weeks": age})


def get_chicken(chicken_id, age=CURRENT_AGE):
    """One record: the chicken at an age (default the current age; None = age not set), or None."""
    age = _resolve_age(age)
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM chickens WHERE chicken_id = ? AND age_weeks IS ?",
            (str(chicken_id).strip(), age),
        ).fetchone()
    return dict(row) if row else None


def get_record(record_id):
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM chickens WHERE id = ?", (record_id,)).fetchone()
    return dict(row) if row else None


def get_chicken_records(chicken_id):
    """Every record of a chicken (its growth history), youngest first (age not set last)."""
    init_db()
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM chickens WHERE chicken_id = ? ORDER BY age_weeks IS NULL, age_weeks",
                            (str(chicken_id).strip(),)).fetchall()
    return [dict(row) for row in rows]


def get_all_chickens(breed=None, age=ANY_AGE):
    """查詢所有雞隻資料（指定 breed 時只回傳該品系；age 非 ANY_AGE 時只回傳該週齡，None = 未指定週齡）。"""
    init_db()
    conditions, params = [], []
    if breed:
        conditions.append("breed = ?")
        params.append(breed)
    if age is not ANY_AGE:
        conditions.append("age_weeks IS ?")
        params.append(_resolve_age(age))
    where = f"WHERE {' AND '.join(conditions)} " if conditions else ""
    with get_connection() as conn:
        rows = conn.execute(f"SELECT * FROM chickens {where}ORDER BY chicken_id ASC, age_weeks IS NULL, age_weeks",
                            params).fetchall()
    return [dict(row) for row in rows]


def get_all_chickens_df(rows=None):
    """以 DataFrame 回傳所有雞隻資料（可傳入已讀取的 rows，避免再查一次）。"""
    rows = get_all_chickens() if rows is None else rows
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=DISPLAY_COLUMNS)
    return df[DISPLAY_COLUMNS]


def update_grading_result(
    chicken_id,
    selected_features,
    pass_thresholds,
    standby_thresholds,
    grade_result,
    light_result,
    age=CURRENT_AGE,
):
    """將單隻雞（某週齡）的分級結果寫回資料庫。"""
    update_grading_results([(chicken_id, grade_result, light_result)],
                           selected_features, pass_thresholds, standby_thresholds, age=age)


def update_grading_results(results, selected_features, pass_thresholds, standby_thresholds, age=CURRENT_AGE):
    """Write many (chicken_id, grade_result, light_result) rows of one age with the same thresholds in one
    transaction."""
    age = _resolve_age(age)
    timestamp = now_text()
    thresholds = (
        ",".join(selected_features),
        pass_thresholds.get("weight_g"),
        pass_thresholds.get("comb_area_cm2"),
        pass_thresholds.get("shank_width_cm"),
        pass_thresholds.get("shank_length_cm"),
        standby_thresholds.get("weight_g"),
        standby_thresholds.get("comb_area_cm2"),
        standby_thresholds.get("shank_width_cm"),
        standby_thresholds.get("shank_length_cm"),
    )
    with get_connection() as conn:
        conn.executemany(
            """
            UPDATE chickens
            SET selected_features = ?,
                weight_threshold = ?,
                comb_area_threshold = ?,
                shank_width_threshold = ?,
                shank_length_threshold = ?,
                weight_standby_threshold = ?,
                comb_area_standby_threshold = ?,
                shank_width_standby_threshold = ?,
                shank_length_standby_threshold = ?,
                grade_result = ?,
                light_result = ?,
                updated_at = ?,
                graded_at = ?
            WHERE chicken_id = ? AND age_weeks IS ?
            """,
            [(*thresholds, grade, light, timestamp, timestamp, chicken_id, age) for chicken_id, grade, light in results],
        )


def mark_final_scanned(chicken_id, age=CURRENT_AGE):
    """記錄該雞隻（某週齡）已完成第二階段掃描與亮燈判定。"""
    age = _resolve_age(age)
    chicken_id = str(chicken_id).strip()
    timestamp = now_text()
    with get_connection() as conn:
        cursor = conn.execute(
            """
            UPDATE chickens
            SET final_scanned_at = ?,
                updated_at = ?
            WHERE chicken_id = ? AND age_weeks IS ?
            """,
            (timestamp, timestamp, chicken_id, age),
        )
        if cursor.rowcount == 0:
            raise ValueError(t("查無此雞隻：{chicken_id}", chicken_id=chicken_id))
        grade = conn.execute("SELECT grade_result FROM chickens WHERE chicken_id = ? AND age_weeks IS ?",
                             (chicken_id, age)).fetchone()["grade_result"]
        _log(conn, "最終判斷", chicken_id, {"age_weeks": age, "grade_result": grade})
    return timestamp


def get_latest_grading_config(breed=None, age=CURRENT_AGE):
    """Return the latest saved grading thresholds of a breed + age (breed None / age CURRENT_AGE = the current
    ones; age None = age not set), or None."""
    init_db()
    breed = breed or get_current_breed()
    age = _resolve_age(age)
    with get_connection() as conn:
        row = conn.execute(
            f"SELECT selected_features, {', '.join(THRESHOLD_COLUMNS)} FROM breed_thresholds "
            "WHERE breed = ? AND age_weeks IS ? ORDER BY id DESC LIMIT 1",
            (breed, age),
        ).fetchone()
        if not row:  # no history record yet: the thresholds stored on the group's last graded chicken
            row = conn.execute(
                f"""SELECT selected_features, {', '.join(THRESHOLD_COLUMNS)} FROM chickens
                    WHERE graded_at IS NOT NULL AND breed = ? AND age_weeks IS ?
                    ORDER BY graded_at DESC, updated_at DESC LIMIT 1""",
                (breed, age),
            ).fetchone()
    if not row:
        return None

    selected_features = [
        feature.strip()
        for feature in str(row["selected_features"] or "").split(",")
        if feature.strip()
    ]
    pass_thresholds = {
        "weight_g": row["weight_threshold"],
        "comb_area_cm2": row["comb_area_threshold"],
        "shank_width_cm": row["shank_width_threshold"],
        "shank_length_cm": row["shank_length_threshold"],
    }
    standby_thresholds = {
        "weight_g": row["weight_standby_threshold"],
        "comb_area_cm2": row["comb_area_standby_threshold"],
        "shank_width_cm": row["shank_width_standby_threshold"],
        "shank_length_cm": row["shank_length_standby_threshold"],
    }
    return selected_features, pass_thresholds, standby_thresholds


EXCEL_SUFFIXES = (".xlsx", ".xlsm")


def read_table(file):
    """CSV or Excel (by the file name; a file without a name is read as CSV). chicken_id stays text, so an ID
    such as 001 keeps its leading zeros; fully empty rows (common at the end of an Excel sheet) are dropped."""
    name = str(getattr(file, "name", "") or "").lower()
    if name.endswith(EXCEL_SUFFIXES):
        sheets = pd.read_excel(file, sheet_name=None, dtype={"chicken_id": str})
        # The exported workbook starts with a summary sheet: use the first sheet that has chicken_id.
        df = next((sheet for sheet in sheets.values() if "chicken_id" in sheet.columns), next(iter(sheets.values())))
    else:
        df = pd.read_csv(file, dtype={"chicken_id": str})
    return df.dropna(how="all")


def import_csv(file):
    """匯入 CSV 或 Excel，已存在 chicken_id 則更新，不存在則新增。"""
    df = read_table(file)
    required = {"chicken_id", "weight_g", "comb_area_cm2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(t("CSV 缺少必要欄位：{columns}", columns=", ".join(sorted(missing))))
    if "shank_width_cm" not in df.columns:
        raise ValueError(t("CSV 缺少必要欄位：{columns}", columns="shank_width_cm"))
    if "shank_length_cm" not in df.columns:
        df["shank_length_cm"] = None

    # Validate every row first (nothing is written if one row is bad), then write all rows in one transaction.
    rows = [
        validate_chicken_values(row.chicken_id, row.weight_g, row.comb_area_cm2, row.shank_width_cm, row.shank_length_cm)
        for row in df[["chicken_id", "weight_g", "comb_area_cm2", "shank_width_cm", "shank_length_cm"]].itertuples(index=False)
    ]
    # Optional breed column: a filled cell sets the breed (new breeds are added); blank = current breed for new
    # chickens, unchanged for existing ones.
    breeds = [str(value).strip() if "breed" in df.columns and not pd.isna(value) else ""
              for value in (df["breed"] if "breed" in df.columns else [None] * len(df))]
    # Optional age_weeks column: the record's age (blank = the current age). A chicken ID at a new age adds a
    # record (growth history); at an age it already has, that record is updated.
    ages = [normalize_age(value) for value in (df["age_weeks"] if "age_weeks" in df.columns else [None] * len(df))]
    current_breed = get_current_breed()
    current_age = get_current_age()
    inserted = 0
    updated = 0
    backup_database("before-import")
    with get_connection() as conn:
        has_legacy_width = LEGACY_WIDTH_COLUMN in table_columns(conn, "chickens")
        for breed in {b for b in breeds if b}:
            conn.execute("INSERT OR IGNORE INTO breeds (name, created_at) VALUES (?, ?)", (breed, now_text()))
        for values, breed, age in zip(rows, breeds, ages):
            age = current_age if age is None else age
            record = conn.execute("SELECT * FROM chickens WHERE chicken_id = ? AND age_weeks IS ?",
                                  (values[0], age)).fetchone()
            if record:
                _write_record(conn, has_legacy_width, dict(record), values, breed or None, log=False)
                updated += 1
            else:
                existing_breed = _chicken_breed(conn, values[0])
                _insert_chicken(conn, has_legacy_width, values, breed or existing_breed or current_breed, age,
                                log=False)
                if breed and existing_breed and breed != existing_breed:  # a filled cell sets the breed
                    conn.execute("UPDATE chickens SET breed = ? WHERE chicken_id = ?", (breed, values[0]))
                inserted += 1
        _log(conn, "匯入資料", "", {"inserted": inserted, "updated": updated})
    return inserted, updated


EXPORT_HIDDEN_COLUMNS = ("light_result",)  # the light colour repeats grade_result
DATE_COLUMNS = ("created_at", "updated_at", "graded_at", "final_scanned_at")
EXCEL_DATE_FORMAT = "yyyy-mm-dd hh:mm:ss"


def group_summary(breed=None, age=ANY_AGE):
    """Per breed + age: count, graded count, passed count, pass rate (% of graded, None if none graded) and the
    mean of each measurement (None without values). Breeds in their list order, ages youngest first."""
    from grading import GRADE_PASS

    groups = {}
    for row in get_all_chickens(breed, age):
        groups.setdefault((row["breed"], row["age_weeks"]), []).append(row)
    order = {name: index for index, name in enumerate(list_breeds())}
    summary = []
    for (group_breed, group_age), rows in sorted(
            groups.items(), key=lambda item: (order.get(item[0][0], len(order)), item[0][0],
                                              item[0][1] is None, item[0][1] or 0)):
        graded = [row for row in rows if row.get("grade_result")]
        passed = sum(1 for row in graded if row["grade_result"] == GRADE_PASS)
        entry = {"breed": group_breed, "age_weeks": group_age, "count": len(rows), "graded": len(graded),
                 "passed": passed, "pass_rate": passed / len(graded) * 100 if graded else None}
        for column in MEASURE_COLUMNS:
            values = [float(row[column]) for row in rows if row.get(column) is not None]
            entry[column] = sum(values) / len(values) if values else None
        summary.append(entry)
    return summary


SUMMARY_HEADERS = {  # summary field → column title (Chinese source; English via the locale)
    "breed": "品系", "age_weeks": "週齡", "count": "隻數", "pass_rate": "通過率 (%)",
    "weight_g": "平均體重 (g)", "comb_area_cm2": "平均雞冠面積 (cm²)",
    "shank_width_cm": "平均腳脛寬度 (cm)", "shank_length_cm": "平均腳脛長度 (cm)",
}


def summary_frame(breed=None, age=ANY_AGE, entries=None):
    """The farmer-facing summary table: few columns, rounded, ages as text (entries: group_summary rows)."""
    rows = []
    for entry in group_summary(breed, age) if entries is None else entries:
        row = {}
        for key, header in SUMMARY_HEADERS.items():
            value = entry[key]
            if key == "age_weeks":
                value = age_label(value)
            elif key in ("pass_rate", "weight_g") and value is not None:
                value = round(value, 1)
            elif isinstance(value, float):
                value = round(value, 2)
            row[t(header)] = value
        rows.append(row)
    return pd.DataFrame(rows, columns=[t(header) for header in SUMMARY_HEADERS.values()])


def export_frame(breed=None, age=ANY_AGE):
    """The rows of one breed / age (breed None = 全部品系；age ANY_AGE = 全部週齡，None = 未指定週齡) as exported."""
    df = get_all_chickens_df(get_all_chickens(breed, age))
    return df.drop(columns=[c for c in EXPORT_HIDDEN_COLUMNS if c in df.columns])


def export_csv_bytes(breed=None, age=ANY_AGE):
    """CSV bytes of export_frame (kept for scripts / tests; the app exports Excel)."""
    return export_frame(breed, age).to_csv(index=False).encode("utf-8-sig")


def _text_width(text):
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)  # CJK characters are about twice as wide


def export_excel_bytes(breed=None, age=ANY_AGE):
    """Excel (.xlsx) bytes for Streamlit's download: real date cells shown as yyyy-mm-dd hh:mm:ss, a frozen
    header row and columns wide enough to read."""
    import io

    from openpyxl.utils import get_column_letter

    df = export_frame(breed, age)
    for column in DATE_COLUMNS:
        if column in df.columns:
            parsed = pd.to_datetime(df[column], format="%Y-%m-%d %H:%M:%S", errors="coerce")
            df[column] = parsed.astype(object).where(parsed.notna(), df[column])  # unparsable text stays as is
    summary = summary_frame(breed, age)
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        # Summary first (what a farmer reads), then every record (what the app imports back).
        summary.to_excel(writer, index=False, sheet_name=t("摘要"))
        summary_sheet = writer.sheets[t("摘要")]
        summary_sheet.freeze_panes = "A2"
        for index, column in enumerate(summary.columns, start=1):
            values = [str(column)] + [str(v) for v in summary[column].tolist() if v is not None and not pd.isna(v)]
            summary_sheet.column_dimensions[get_column_letter(index)].width = min(max(_text_width(v) for v in values) + 2, 30)
        df.to_excel(writer, index=False, sheet_name="chickens")
        sheet = writer.sheets["chickens"]
        sheet.freeze_panes = "A2"
        for index, column in enumerate(df.columns, start=1):
            letter = get_column_letter(index)
            if column in DATE_COLUMNS:
                for cell in sheet[letter][1:]:
                    cell.number_format = EXCEL_DATE_FORMAT
                width = 20
            else:
                values = [str(column)] + [str(v) for v in df[column].tolist() if v is not None and not pd.isna(v)]
                width = min(max(_text_width(v) for v in values) + 2, 40)
            sheet.column_dimensions[letter].width = width
    return buffer.getvalue()


def export_filename(breed=None, age=ANY_AGE, suffix=".xlsx"):
    """chicken_data.xlsx, plus the exported breed / age (e.g. chicken_data_紅羽土雞_20w.xlsx)."""
    parts = ["chicken_data"]
    if breed:
        parts.append("".join(c for c in str(breed) if c not in '\\/:*?"<>|').strip() or "breed")
    if age is not ANY_AGE:
        parts.append("no-age" if age is None else f"{age}w")
    return "_".join(parts) + suffix

