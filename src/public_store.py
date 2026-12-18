"""Daily budget & feedback counter stores for public beta (YDB Serverless + SQLite fallback).

Stores strictly aggregated per-day metrics — never raw user questions (152-FZ hygiene).
"""

# ANCHOR: atomic daily_budget(day, queries, cost_rub, likes, dislikes) counters.
# Production uses Yandex YDB Serverless; dev/tests fall back to local SQLite.

from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import structlog

logger = structlog.get_logger()

_TABLE_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,63}$")


@dataclass(frozen=True)
class DailyCounters:
    day: str
    queries: int = 0
    cost_rub: float = 0.0
    likes: int = 0
    dislikes: int = 0


@dataclass(frozen=True)
class BudgetCheckResult:
    allowed: bool
    reason: Literal["ok", "daily_query_limit", "daily_rub_limit"]
    counters: DailyCounters


class PublicCounterStore(Protocol):
    """Unified counter store contract shared by YDB Serverless and local SQLite."""

    def check_and_reserve_query(
        self, day: str, *, max_queries: int, max_rub: float
    ) -> BudgetCheckResult: ...

    def add_cost_rub(self, day: str, cost_rub: float) -> None: ...

    def record_feedback(self, day: str, verdict: Literal[1, -1]) -> None: ...

    def get_daily_counters(self, day: str) -> DailyCounters: ...

    def close(self) -> None: ...


class SqlitePublicStore:
    """Thread-safe local SQLite counter store for dev, tests, and local Docker runs."""

    def __init__(self, db_path: str | Path) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._con = sqlite3.connect(str(self._path), check_same_thread=False)
        self._con.execute("PRAGMA journal_mode=WAL")
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS daily_budget (
                day TEXT PRIMARY KEY,
                queries INTEGER NOT NULL DEFAULT 0,
                cost_rub REAL NOT NULL DEFAULT 0.0,
                likes INTEGER NOT NULL DEFAULT 0,
                dislikes INTEGER NOT NULL DEFAULT 0
            )
            """)
        self._con.commit()

    def _read_row_unlocked(self, day: str) -> DailyCounters:
        row = self._con.execute(
            "SELECT day, queries, cost_rub, likes, dislikes FROM daily_budget WHERE day = ?",
            (day,),
        ).fetchone()
        if row is None:
            return DailyCounters(day=day)
        return DailyCounters(
            day=row[0],
            queries=int(row[1]),
            cost_rub=float(row[2]),
            likes=int(row[3]),
            dislikes=int(row[4]),
        )

    def check_and_reserve_query(
        self, day: str, *, max_queries: int, max_rub: float
    ) -> BudgetCheckResult:
        with self._lock:
            cur = self._read_row_unlocked(day)
            if cur.queries >= max_queries:
                return BudgetCheckResult(False, "daily_query_limit", cur)
            if cur.cost_rub >= max_rub:
                return BudgetCheckResult(False, "daily_rub_limit", cur)
            self._con.execute(
                """
                INSERT INTO daily_budget(day, queries, cost_rub, likes, dislikes)
                VALUES (?, 1, 0.0, 0, 0)
                ON CONFLICT(day) DO UPDATE SET queries = queries + 1
                """,
                (day,),
            )
            self._con.commit()
            updated = self._read_row_unlocked(day)
            return BudgetCheckResult(True, "ok", updated)

    def add_cost_rub(self, day: str, cost_rub: float) -> None:
        delta = max(0.0, float(cost_rub))
        if delta == 0.0:
            return
        with self._lock:
            self._con.execute(
                """
                INSERT INTO daily_budget(day, queries, cost_rub, likes, dislikes)
                VALUES (?, 0, ?, 0, 0)
                ON CONFLICT(day) DO UPDATE SET cost_rub = cost_rub + excluded.cost_rub
                """,
                (day, delta),
            )
            self._con.commit()

    def record_feedback(self, day: str, verdict: Literal[1, -1]) -> None:
        like_inc = 1 if verdict == 1 else 0
        dislike_inc = 1 if verdict == -1 else 0
        with self._lock:
            self._con.execute(
                """
                INSERT INTO daily_budget(day, queries, cost_rub, likes, dislikes)
                VALUES (?, 0, 0.0, ?, ?)
                ON CONFLICT(day) DO UPDATE SET
                    likes = likes + excluded.likes,
                    dislikes = dislikes + excluded.dislikes
                """,
                (day, like_inc, dislike_inc),
            )
            self._con.commit()

    def get_daily_counters(self, day: str) -> DailyCounters:
        with self._lock:
            return self._read_row_unlocked(day)

    def close(self) -> None:
        with self._lock:
            self._con.close()


class YdbPublicStore:
    """Yandex YDB Serverless counter store (lazy ydb import; IAM metadata or env creds)."""

    def __init__(
        self,
        endpoint: str,
        database: str,
        *,
        table_name: str = "daily_budget",
    ) -> None:
        import ydb  # noqa: PLC0415

        if not _TABLE_NAME_RE.match(table_name):
            raise ValueError(f"Invalid YDB table_name: {table_name!r}")
        self._ydb = ydb
        self._database = database
        self._table_name = table_name
        creds = self._resolve_credentials(ydb)
        self._driver = ydb.Driver(
            endpoint=endpoint,
            database=database,
            credentials=creds,
        )
        self._driver.wait(timeout=10, fail_fast=True)
        self._pool = ydb.SessionPool(self._driver)
        self._ensure_table()

    @staticmethod
    def _resolve_credentials(ydb):
        try:
            creds = ydb.credentials_from_env_variables()
            if creds is not None:
                return creds
        except Exception:
            pass
        return ydb.iam.MetadataUrlCredentials()

    def _ensure_table(self) -> None:
        ydb = self._ydb
        table_path = f"{self._database.rstrip('/')}/{self._table_name}"

        def _create(session):
            try:
                session.describe_table(table_path)
            except ydb.SchemeError:
                session.create_table(
                    table_path,
                    ydb.TableDescription()
                    .with_column(
                        ydb.Column("day", ydb.OptionalType(ydb.PrimitiveType.Utf8))
                    )
                    .with_column(
                        ydb.Column("queries", ydb.OptionalType(ydb.PrimitiveType.Int64))
                    )
                    .with_column(
                        ydb.Column(
                            "cost_rub", ydb.OptionalType(ydb.PrimitiveType.Double)
                        )
                    )
                    .with_column(
                        ydb.Column("likes", ydb.OptionalType(ydb.PrimitiveType.Int64))
                    )
                    .with_column(
                        ydb.Column(
                            "dislikes", ydb.OptionalType(ydb.PrimitiveType.Int64)
                        )
                    )
                    .with_primary_key("day"),
                )

        self._pool.retry_operation_sync(_create)

    def check_and_reserve_query(
        self, day: str, *, max_queries: int, max_rub: float
    ) -> BudgetCheckResult:
        ydb = self._ydb
        table = self._table_name

        def _callee(session):
            tx = session.transaction(ydb.SerializableReadWrite()).begin()
            q_select = session.prepare(
                f"DECLARE $day AS Utf8; "
                f"SELECT queries, cost_rub, likes, dislikes FROM `{table}` WHERE day = $day;"
            )
            res = tx.execute(q_select, {"$day": day})
            rows = res[0].rows if res and res[0].rows else []
            if rows:
                row = rows[0]
                cur = DailyCounters(
                    day=day,
                    queries=int(row.queries or 0),
                    cost_rub=float(row.cost_rub or 0.0),
                    likes=int(row.likes or 0),
                    dislikes=int(row.dislikes or 0),
                )
            else:
                cur = DailyCounters(day=day)

            if cur.queries >= max_queries:
                tx.rollback()
                return BudgetCheckResult(False, "daily_query_limit", cur)
            if cur.cost_rub >= max_rub:
                tx.rollback()
                return BudgetCheckResult(False, "daily_rub_limit", cur)

            new_queries = cur.queries + 1
            q_upsert = session.prepare(
                f"DECLARE $day AS Utf8; DECLARE $queries AS Int64; "
                f"DECLARE $cost_rub AS Double; DECLARE $likes AS Int64; "
                f"DECLARE $dislikes AS Int64; "
                f"UPSERT INTO `{table}` (day, queries, cost_rub, likes, dislikes) "
                f"VALUES ($day, $queries, $cost_rub, $likes, $dislikes);"
            )
            tx.execute(
                q_upsert,
                {
                    "$day": day,
                    "$queries": new_queries,
                    "$cost_rub": cur.cost_rub,
                    "$likes": cur.likes,
                    "$dislikes": cur.dislikes,
                },
                commit_tx=True,
            )
            return BudgetCheckResult(
                True,
                "ok",
                DailyCounters(
                    day=day,
                    queries=new_queries,
                    cost_rub=cur.cost_rub,
                    likes=cur.likes,
                    dislikes=cur.dislikes,
                ),
            )

        return self._pool.retry_operation_sync(_callee)

    def add_cost_rub(self, day: str, cost_rub: float) -> None:
        delta = max(0.0, float(cost_rub))
        if delta == 0.0:
            return
        ydb = self._ydb
        table = self._table_name

        def _callee(session):
            tx = session.transaction(ydb.SerializableReadWrite()).begin()
            q_sel = session.prepare(
                f"DECLARE $day AS Utf8; "
                f"SELECT queries, cost_rub, likes, dislikes FROM `{table}` WHERE day = $day;"
            )
            res = tx.execute(q_sel, {"$day": day})
            rows = res[0].rows if res and res[0].rows else []
            if rows:
                row = rows[0]
                queries = int(row.queries or 0)
                total_rub = float(row.cost_rub or 0.0) + delta
                likes = int(row.likes or 0)
                dislikes = int(row.dislikes or 0)
            else:
                queries, total_rub, likes, dislikes = 0, delta, 0, 0
            q_up = session.prepare(
                f"DECLARE $day AS Utf8; DECLARE $queries AS Int64; "
                f"DECLARE $cost_rub AS Double; DECLARE $likes AS Int64; "
                f"DECLARE $dislikes AS Int64; "
                f"UPSERT INTO `{table}` (day, queries, cost_rub, likes, dislikes) "
                f"VALUES ($day, $queries, $cost_rub, $likes, $dislikes);"
            )
            tx.execute(
                q_up,
                {
                    "$day": day,
                    "$queries": queries,
                    "$cost_rub": total_rub,
                    "$likes": likes,
                    "$dislikes": dislikes,
                },
                commit_tx=True,
            )

        self._pool.retry_operation_sync(_callee)

    def record_feedback(self, day: str, verdict: Literal[1, -1]) -> None:
        ydb = self._ydb
        table = self._table_name
        like_inc = 1 if verdict == 1 else 0
        dislike_inc = 1 if verdict == -1 else 0

        def _callee(session):
            tx = session.transaction(ydb.SerializableReadWrite()).begin()
            q_sel = session.prepare(
                f"DECLARE $day AS Utf8; "
                f"SELECT queries, cost_rub, likes, dislikes FROM `{table}` WHERE day = $day;"
            )
            res = tx.execute(q_sel, {"$day": day})
            rows = res[0].rows if res and res[0].rows else []
            if rows:
                row = rows[0]
                queries = int(row.queries or 0)
                cost_rub = float(row.cost_rub or 0.0)
                likes = int(row.likes or 0) + like_inc
                dislikes = int(row.dislikes or 0) + dislike_inc
            else:
                queries, cost_rub, likes, dislikes = 0, 0.0, like_inc, dislike_inc
            q_up = session.prepare(
                f"DECLARE $day AS Utf8; DECLARE $queries AS Int64; "
                f"DECLARE $cost_rub AS Double; DECLARE $likes AS Int64; "
                f"DECLARE $dislikes AS Int64; "
                f"UPSERT INTO `{table}` (day, queries, cost_rub, likes, dislikes) "
                f"VALUES ($day, $queries, $cost_rub, $likes, $dislikes);"
            )
            tx.execute(
                q_up,
                {
                    "$day": day,
                    "$queries": queries,
                    "$cost_rub": cost_rub,
                    "$likes": likes,
                    "$dislikes": dislikes,
                },
                commit_tx=True,
            )

        self._pool.retry_operation_sync(_callee)

    def get_daily_counters(self, day: str) -> DailyCounters:
        ydb = self._ydb
        table = self._table_name

        def _callee(session):
            q_sel = session.prepare(
                f"DECLARE $day AS Utf8; "
                f"SELECT queries, cost_rub, likes, dislikes FROM `{table}` WHERE day = $day;"
            )
            res = session.transaction(ydb.OnlineReadOnly()).execute(
                q_sel, {"$day": day}, commit_tx=True
            )
            rows = res[0].rows if res and res[0].rows else []
            if not rows:
                return DailyCounters(day=day)
            row = rows[0]
            return DailyCounters(
                day=day,
                queries=int(row.queries or 0),
                cost_rub=float(row.cost_rub or 0.0),
                likes=int(row.likes or 0),
                dislikes=int(row.dislikes or 0),
            )

        return self._pool.retry_operation_sync(_callee)

    def close(self) -> None:
        self._pool.stop()
        self._driver.stop()


def create_public_store(
    *,
    ydb_endpoint: str = "",
    ydb_database: str = "",
    sqlite_path: str | Path = "/tmp/public_beta_counters.sqlite3",
) -> PublicCounterStore:
    """Create YDB Serverless store when configured, else local SQLite fallback."""
    if ydb_endpoint.strip() and ydb_database.strip():
        logger.info(
            "public_store.init",
            backend="ydb",
            endpoint=ydb_endpoint.strip(),
            database=ydb_database.strip(),
        )
        return YdbPublicStore(ydb_endpoint.strip(), ydb_database.strip())
    logger.info("public_store.init", backend="sqlite", path=str(sqlite_path))
    return SqlitePublicStore(sqlite_path)
