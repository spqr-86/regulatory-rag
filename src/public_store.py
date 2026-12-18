"""Daily budget & feedback counter stores for public beta (YDB Serverless + SQLite fallback).

Stores strictly aggregated per-day metrics — never raw user questions (152-FZ hygiene).
Budget counters (`daily_budget`) and feedback counters (`daily_feedback`) live in
separate tables so feedback traffic never contends on billing transactions.
"""

# ANCHOR: atomic daily_budget(day, queries, cost_rub) with upfront reserve/adjust
# plus separate daily_feedback(day, likes, dislikes) table.
# Production uses Yandex YDB Serverless with explicit IAM metadata auth; dev/tests
# fall back to local SQLite unless PUBLIC_REQUIRE_YDB=true.

from __future__ import annotations

import os
import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import structlog

logger = structlog.get_logger()

_TABLE_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,63}$")
_YDB_ENV_CRED_KEYS = (
    "YDB_SERVICE_ACCOUNT_KEY_FILE_CREDENTIALS",
    "YDB_ACCESS_TOKEN_CREDENTIALS",
    "YDB_USER",
    "YDB_ANONYMOUS_CREDENTIALS",
    "YDB_METADATA_CREDENTIALS",
    "YDB_OAUTH2_KEY_FILE",
)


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
        self,
        day: str,
        *,
        max_queries: int,
        max_rub: float,
        reserve_rub: float = 0.0,
    ) -> BudgetCheckResult: ...

    def adjust_cost_rub(self, day: str, delta_rub: float) -> None: ...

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
                cost_rub REAL NOT NULL DEFAULT 0.0
            )
            """)
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS daily_feedback (
                day TEXT PRIMARY KEY,
                likes INTEGER NOT NULL DEFAULT 0,
                dislikes INTEGER NOT NULL DEFAULT 0
            )
            """)
        self._con.commit()

    def _read_row_unlocked(self, day: str) -> DailyCounters:
        b_row = self._con.execute(
            "SELECT queries, cost_rub FROM daily_budget WHERE day = ?",
            (day,),
        ).fetchone()
        f_row = self._con.execute(
            "SELECT likes, dislikes FROM daily_feedback WHERE day = ?",
            (day,),
        ).fetchone()
        return DailyCounters(
            day=day,
            queries=int(b_row[0]) if b_row else 0,
            cost_rub=float(b_row[1]) if b_row else 0.0,
            likes=int(f_row[0]) if f_row else 0,
            dislikes=int(f_row[1]) if f_row else 0,
        )

    def check_and_reserve_query(
        self,
        day: str,
        *,
        max_queries: int,
        max_rub: float,
        reserve_rub: float = 0.0,
    ) -> BudgetCheckResult:
        reserve = max(0.0, float(reserve_rub))
        with self._lock:
            cur = self._read_row_unlocked(day)
            if cur.queries >= max_queries:
                return BudgetCheckResult(False, "daily_query_limit", cur)
            if cur.cost_rub >= max_rub or (
                reserve > 0.0 and cur.cost_rub + reserve > max_rub
            ):
                return BudgetCheckResult(False, "daily_rub_limit", cur)
            self._con.execute(
                """
                INSERT INTO daily_budget(day, queries, cost_rub)
                VALUES (?, 1, ?)
                ON CONFLICT(day) DO UPDATE SET
                    queries = queries + 1,
                    cost_rub = cost_rub + excluded.cost_rub
                """,
                (day, reserve),
            )
            self._con.commit()
            updated = self._read_row_unlocked(day)
            return BudgetCheckResult(True, "ok", updated)

    def adjust_cost_rub(self, day: str, delta_rub: float) -> None:
        delta = float(delta_rub)
        if abs(delta) < 1e-9:
            return
        with self._lock:
            cur = self._read_row_unlocked(day)
            new_cost = max(0.0, round(cur.cost_rub + delta, 4))
            self._con.execute(
                """
                INSERT INTO daily_budget(day, queries, cost_rub)
                VALUES (?, 0, ?)
                ON CONFLICT(day) DO UPDATE SET cost_rub = excluded.cost_rub
                """,
                (day, new_cost),
            )
            self._con.commit()

    def add_cost_rub(self, day: str, cost_rub: float) -> None:
        delta = max(0.0, float(cost_rub))
        if delta > 0.0:
            self.adjust_cost_rub(day, delta)

    def record_feedback(self, day: str, verdict: Literal[1, -1]) -> None:
        like_inc = 1 if verdict == 1 else 0
        dislike_inc = 1 if verdict == -1 else 0
        with self._lock:
            self._con.execute(
                """
                INSERT INTO daily_feedback(day, likes, dislikes)
                VALUES (?, ?, ?)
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
    """Yandex YDB Serverless counter store (lazy ydb import; IAM metadata or explicit env creds)."""

    def __init__(
        self,
        endpoint: str,
        database: str,
        *,
        budget_table: str = "daily_budget",
        feedback_table: str = "daily_feedback",
    ) -> None:
        import ydb  # noqa: PLC0415

        for name in (budget_table, feedback_table):
            if not _TABLE_NAME_RE.match(name):
                raise ValueError(f"Invalid YDB table_name: {name!r}")
        self._ydb = ydb
        self._database = database
        self._budget_table = budget_table
        self._feedback_table = feedback_table
        creds = self._resolve_credentials(ydb)
        self._driver = ydb.Driver(
            endpoint=endpoint,
            database=database,
            credentials=creds,
        )
        self._driver.wait(timeout=10, fail_fast=True)
        self._pool = ydb.SessionPool(self._driver)
        self._ensure_tables()

    @staticmethod
    def _resolve_credentials(ydb):
        """Use explicit env credentials only when configured; otherwise IAM metadata service.

        `ydb.credentials_from_env_variables()` never returns None — it falls back
        to `AnonymousCredentials()`, which always fails UNAUTHENTICATED on YDB Serverless.
        """
        if any(os.getenv(k) for k in _YDB_ENV_CRED_KEYS):
            return ydb.credentials_from_env_variables()
        import ydb.iam  # noqa: PLC0415

        return ydb.iam.MetadataUrlCredentials()

    def _ensure_tables(self) -> None:
        ydb = self._ydb
        base = self._database.rstrip("/")
        budget_path = f"{base}/{self._budget_table}"
        feedback_path = f"{base}/{self._feedback_table}"

        def _create(session):
            try:
                session.describe_table(budget_path)
            except ydb.SchemeError:
                session.create_table(
                    budget_path,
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
                    .with_primary_key("day"),
                )
            try:
                session.describe_table(feedback_path)
            except ydb.SchemeError:
                session.create_table(
                    feedback_path,
                    ydb.TableDescription()
                    .with_column(
                        ydb.Column("day", ydb.OptionalType(ydb.PrimitiveType.Utf8))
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
        self,
        day: str,
        *,
        max_queries: int,
        max_rub: float,
        reserve_rub: float = 0.0,
    ) -> BudgetCheckResult:
        ydb = self._ydb
        table = self._budget_table
        reserve = max(0.0, float(reserve_rub))

        def _callee(session):
            tx = session.transaction(ydb.SerializableReadWrite()).begin()
            q_select = session.prepare(
                f"DECLARE $day AS Utf8; "
                f"SELECT queries, cost_rub FROM `{table}` WHERE day = $day;"
            )
            res = tx.execute(q_select, {"$day": day})
            rows = res[0].rows if res and res[0].rows else []
            if rows:
                row = rows[0]
                cur = DailyCounters(
                    day=day,
                    queries=int(row.queries or 0),
                    cost_rub=float(row.cost_rub or 0.0),
                )
            else:
                cur = DailyCounters(day=day)

            if cur.queries >= max_queries:
                tx.rollback()
                return BudgetCheckResult(False, "daily_query_limit", cur)
            if cur.cost_rub >= max_rub or (
                reserve > 0.0 and cur.cost_rub + reserve > max_rub
            ):
                tx.rollback()
                return BudgetCheckResult(False, "daily_rub_limit", cur)

            new_queries = cur.queries + 1
            new_cost = round(cur.cost_rub + reserve, 4)
            q_upsert = session.prepare(
                f"DECLARE $day AS Utf8; DECLARE $queries AS Int64; "
                f"DECLARE $cost_rub AS Double; "
                f"UPSERT INTO `{table}` (day, queries, cost_rub) "
                f"VALUES ($day, $queries, $cost_rub);"
            )
            tx.execute(
                q_upsert,
                {"$day": day, "$queries": new_queries, "$cost_rub": new_cost},
                commit_tx=True,
            )
            return BudgetCheckResult(
                True,
                "ok",
                DailyCounters(day=day, queries=new_queries, cost_rub=new_cost),
            )

        return self._pool.retry_operation_sync(_callee)

    def adjust_cost_rub(self, day: str, delta_rub: float) -> None:
        delta = float(delta_rub)
        if abs(delta) < 1e-9:
            return
        ydb = self._ydb
        table = self._budget_table

        def _callee(session):
            tx = session.transaction(ydb.SerializableReadWrite()).begin()
            q_sel = session.prepare(
                f"DECLARE $day AS Utf8; "
                f"SELECT queries, cost_rub FROM `{table}` WHERE day = $day;"
            )
            res = tx.execute(q_sel, {"$day": day})
            rows = res[0].rows if res and res[0].rows else []
            if rows:
                row = rows[0]
                queries = int(row.queries or 0)
                total_rub = max(0.0, round(float(row.cost_rub or 0.0) + delta, 4))
            else:
                queries, total_rub = 0, max(0.0, round(delta, 4))
            q_up = session.prepare(
                f"DECLARE $day AS Utf8; DECLARE $queries AS Int64; "
                f"DECLARE $cost_rub AS Double; "
                f"UPSERT INTO `{table}` (day, queries, cost_rub) "
                f"VALUES ($day, $queries, $cost_rub);"
            )
            tx.execute(
                q_up,
                {"$day": day, "$queries": queries, "$cost_rub": total_rub},
                commit_tx=True,
            )

        self._pool.retry_operation_sync(_callee)

    def add_cost_rub(self, day: str, cost_rub: float) -> None:
        delta = max(0.0, float(cost_rub))
        if delta > 0.0:
            self.adjust_cost_rub(day, delta)

    def record_feedback(self, day: str, verdict: Literal[1, -1]) -> None:
        ydb = self._ydb
        table = self._feedback_table
        like_inc = 1 if verdict == 1 else 0
        dislike_inc = 1 if verdict == -1 else 0

        def _callee(session):
            tx = session.transaction(ydb.SerializableReadWrite()).begin()
            q_sel = session.prepare(
                f"DECLARE $day AS Utf8; "
                f"SELECT likes, dislikes FROM `{table}` WHERE day = $day;"
            )
            res = tx.execute(q_sel, {"$day": day})
            rows = res[0].rows if res and res[0].rows else []
            if rows:
                row = rows[0]
                likes = int(row.likes or 0) + like_inc
                dislikes = int(row.dislikes or 0) + dislike_inc
            else:
                likes, dislikes = like_inc, dislike_inc
            q_up = session.prepare(
                f"DECLARE $day AS Utf8; DECLARE $likes AS Int64; "
                f"DECLARE $dislikes AS Int64; "
                f"UPSERT INTO `{table}` (day, likes, dislikes) "
                f"VALUES ($day, $likes, $dislikes);"
            )
            tx.execute(
                q_up,
                {"$day": day, "$likes": likes, "$dislikes": dislikes},
                commit_tx=True,
            )

        self._pool.retry_operation_sync(_callee)

    def get_daily_counters(self, day: str) -> DailyCounters:
        ydb = self._ydb
        b_table = self._budget_table
        f_table = self._feedback_table

        def _callee(session):
            q = session.prepare(
                f"DECLARE $day AS Utf8; "
                f"SELECT queries, cost_rub FROM `{b_table}` WHERE day = $day; "
                f"SELECT likes, dislikes FROM `{f_table}` WHERE day = $day;"
            )
            res = session.transaction(ydb.OnlineReadOnly()).execute(
                q, {"$day": day}, commit_tx=True
            )
            b_rows = res[0].rows if len(res) > 0 and res[0].rows else []
            f_rows = res[1].rows if len(res) > 1 and res[1].rows else []
            return DailyCounters(
                day=day,
                queries=int(b_rows[0].queries or 0) if b_rows else 0,
                cost_rub=float(b_rows[0].cost_rub or 0.0) if b_rows else 0.0,
                likes=int(f_rows[0].likes or 0) if f_rows else 0,
                dislikes=int(f_rows[0].dislikes or 0) if f_rows else 0,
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
    require_ydb: bool = False,
) -> PublicCounterStore:
    """Create YDB Serverless store when configured, else local SQLite fallback.

    When ``require_ydb=True`` (production Serverless Containers), missing YDB
    configuration fails fast instead of silently degrading to per-instance SQLite.
    """
    if ydb_endpoint.strip() and ydb_database.strip():
        logger.info(
            "public_store.init",
            backend="ydb",
            endpoint=ydb_endpoint.strip(),
            database=ydb_database.strip(),
        )
        return YdbPublicStore(ydb_endpoint.strip(), ydb_database.strip())
    if require_ydb:
        raise RuntimeError(
            "YDB_ENDPOINT and YDB_DATABASE are required when PUBLIC_REQUIRE_YDB=true"
        )
    logger.info("public_store.init", backend="sqlite", path=str(sqlite_path))
    return SqlitePublicStore(sqlite_path)
