"""In-memory SQLite database populated with synthetic but statistically representative data.

Values are drawn from literals mined out of the gold SQL (so filters actually match rows),
mixed with random values. Pools are keyed by canonical column name so that join keys such as
SOURCE_IP / UID overlap across tables.
"""
from __future__ import annotations

import random
import sqlite3
import time
from collections import defaultdict
from typing import Iterable

from sqlglot import exp

from . import schema as S
from .stage0 import parse

_SQL_TYPE = {"TEXT": "TEXT", "INTEGER": "INTEGER", "FLOAT": "REAL", "TIMESTAMP": "TEXT", "BOOLEAN": "TEXT"}
_CMP = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like)


def _lit(n):
    if isinstance(n, exp.Literal):
        if n.is_string:
            return n.this.strip("%")
        return float(n.this) if any(c in n.this for c in ".eE") else int(n.this)
    return None


def _colname(n):
    c = n if isinstance(n, exp.Column) else (n.find(exp.Column) if n is not None else None)
    return S.canon_col(c.name) if c is not None else None


def mine_literals(sqls: Iterable[str]) -> dict[str, set]:
    """canonical column name -> set of literal values seen in gold SQL."""
    pools: dict[str, set] = defaultdict(set)
    for sql in sqls:
        if not sql:
            continue
        try:
            tree = parse(sql)
        except Exception:
            continue
        for n in tree.walk():
            n = n[0] if isinstance(n, tuple) else n
            if isinstance(n, _CMP) and _colname(n.this):
                v = _lit(n.expression)
                if v not in (None, ""):
                    pools[_colname(n.this)].add(v)
            elif isinstance(n, exp.In) and _colname(n.this):
                for e in n.expressions:
                    v = _lit(e)
                    if v not in (None, ""):
                        pools[_colname(n.this)].add(v)
            elif isinstance(n, exp.Between) and _colname(n.this):
                for e in (n.args.get("low"), n.args.get("high")):
                    v = _lit(e)
                    if v is not None:
                        pools[_colname(n.this)].add(v)
    return pools


def _random_value(col: str, typ: str, rng: random.Random, table: str = ""):
    if col.endswith("_IP") or col in ("ASSIGNED_ADDR",):
        return f"192.168.{rng.randint(0, 3)}.{rng.randint(1, 30)}"
    if col.endswith("_PORT"):
        return rng.choice([22, 23, 53, 80, 123, 443, 8080, rng.randint(1024, 65535)])
    if col == "UID":
        return f"C{rng.randint(1, 60):04d}"
    if typ == "TIMESTAMP":                       # ISO text so date()/strftime() work
        import datetime as dt
        base = dt.datetime(2013, 8, 1) if table.startswith(("BUILDING", "MOTION")) else dt.datetime(2018, 9, 1)
        return (base + dt.timedelta(seconds=rng.randint(0, 60 * 86400))).strftime("%Y-%m-%d %H:%M:%S")
    if typ == "BOOLEAN":
        return rng.choice(["T", "F"])
    if typ == "INTEGER":
        return rng.randint(0, 100)
    if typ == "FLOAT":
        return round(rng.random() * 100, 3)
    return f"{col.lower()}_{rng.randint(1, 12)}"


def _cast(v, typ):
    try:
        if typ == "INTEGER":
            return int(float(v))
        if typ in ("FLOAT", "TIMESTAMP"):
            return float(v)
    except (TypeError, ValueError):
        return None
    return str(v)


def build_db(pools: dict[str, set] | None = None, rows_per_table: int = 300, seed: int = 7) -> sqlite3.Connection:
    rng = random.Random(seed)
    pools = pools or {}
    conn = sqlite3.connect(":memory:")
    for t, cols in S.SCHEMA.items():
        conn.execute(f"CREATE TABLE {t} ({', '.join(f'{c} {_SQL_TYPE[ty]}' for c, ty in cols)})")
        rows = []
        for _ in range(rows_per_table):
            row = []
            for c, ty in cols:
                pool = sorted((x for x in (_cast(v, ty) for v in pools.get(c, ())) if x is not None),
                              key=lambda v: (type(v).__name__, str(v)))      # deterministic order
                row.append(rng.choice(pool) if pool and rng.random() < 0.6 else _random_value(c, ty, rng, t))
            if t == "MOTION_LOG":                               # NUMERIC_DAY/MONTH, DAYOFWEEK are functions of TIMESTAMP
                import datetime as dt
                names = [c for c, _ in cols]
                try:
                    d = dt.datetime.strptime(str(row[names.index("TIMESTAMP")])[:10], "%Y-%m-%d")
                    row[names.index("NUMERIC_DAY")], row[names.index("NUMERIC_MONTH")] = d.day, d.month
                    row[names.index("DAYOFWEEK")] = d.strftime("%a")
                except ValueError:
                    pass
            rows.append(row)
        conn.executemany(f"INSERT INTO {t} VALUES ({','.join('?' * len(cols))})", rows)
    conn.commit()
    return conn


def execute(conn: sqlite3.Connection, sql: str, params=(), timeout: float = 5.0):
    """-> (rows, n_columns, error). Aborts runaway queries after `timeout` seconds."""
    deadline = time.time() + timeout
    conn.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 20000)
    try:
        cur = conn.execute(sql, list(params))
        rows = cur.fetchall()
        return rows, len(cur.description or []), None
    except Exception as e:
        return None, 0, f"{type(e).__name__}: {e}"
    finally:
        conn.set_progress_handler(None, 0)


def build_suite(pools=None, sizes=(150, 300, 450, 600), base_seed: int = 101) -> list:
    """Test-suite of DB variants: same schema/pools, different random rows and sizes."""
    return [build_db(pools, rows_per_table=n, seed=base_seed + i) for i, n in enumerate(sizes)]
