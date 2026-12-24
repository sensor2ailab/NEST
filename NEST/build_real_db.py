#!/usr/bin/env python
"""Build a SQLite database with NEST's canonical table/column names from REAL data.

IoT-23 Zeek logs (6 tables) + building-sensor CSVs (6 tables).

Expected layouts (ASSUMPTIONS - adjust the flags if yours differ):

  zeek-dir/<capture_name>[/bro]/conn.log.labeled   (or conn.log)  http.log  dns.log  ntp.log  weird.log  files.log
      - Zeek TSV (with #fields header) or Zeek JSON-lines. Both are auto-detected.
      - IoT-23 captures are named like CTU-IoT-Malware-Capture-1-1.

  building-dir/<room>/{pir,co2,humidity,light,temperature}.csv      (KETI-style: 'epoch_seconds,value', no header)
      - Or pass --building-long-csv with columns: room_number,date_time_stamp,kind,value

IOT_DEVICE / MALWARE are NOT inside the Zeek logs. Provide --meta meta.json:
  {"CTU-IoT-Malware-Capture-1-1": {"iot_device": "Philips HUE", "malware": "Mirai"}, ...}
(without it: IOT_DEVICE = capture name, MALWARE = NULL; gold queries that filter on them will return nothing).

Usage:
  python build_real_db.py --zeek-dir iot23 --captures CTU-IoT-Malware-Capture-1-1 CTU-IoT-Malware-Capture-3-1 \
      --building-dir keti --meta meta.json --out iot23_a.db --max-rows 200000
  python build_real_db.py ... --out iot23_b.db            # a second capture set -> test-suite accuracy
  python build_real_db.py --check data/processed/test.jsonl --out iot23_a.db   # how many gold queries are informative?
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import sqlite3
import sys
from pathlib import Path

from nest import db as ndb
from nest import schema as S

ZEEK_FILES = {                      # canonical table -> candidate file names (first one found wins)
    "CONN_LOG": ["conn.log.labeled", "conn.log"], "HTTP_LOG": ["http.log"], "DNS_LOG": ["dns.log"],
    "NTP_LOG": ["ntp.log"], "WEIRD_LOG": ["weird.log"], "FILES_LOG": ["files.log"],
}
# Zeek field names that differ from the dataset's raw column names.
ZEEK_ALIASES = {"num_exts": "num_ext", "precision": "preci", "detailed-label": "detailed_label",
                "detailed_label": "detailed_label", "local_orig": "local_orig"}
BUILDING_KIND = {"pir": "MOTION_LOG", "co2": "BUILDING_CO2", "humidity": "BUILDING_HUMIDITY",
                 "light": "BUILDING_LUMINOSITY", "luminosity": "BUILDING_LUMINOSITY",
                 "temperature": "BUILDING_TEMPERATURE"}
BUILDING_VALUE_COL = {"MOTION_LOG": "MOTION_ACTIVITY", "BUILDING_CO2": "CO2_CONCENTRATION",
                      "BUILDING_HUMIDITY": "ROOM_AIR_HUMIDITY", "BUILDING_LUMINOSITY": "LUMINOSITY",
                      "BUILDING_TEMPERATURE": "TEMPERATURE"}


def iso(epoch) -> str:
    return dt.datetime.fromtimestamp(float(epoch), dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


# ------------------------------------------------------------------------------ Zeek
def read_zeek(path: Path):
    """Yield dicts {raw_field_name: str|None} from a Zeek TSV or JSON-lines log."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        fields, unset, empty, setsep = None, "-", "(empty)", ","
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith("#"):
                if line.startswith("#separator"):
                    pass
                elif line.startswith("#unset_field"):
                    unset = line.split("\t", 1)[1]
                elif line.startswith("#empty_field"):
                    empty = line.split("\t", 1)[1]
                elif line.startswith("#fields"):
                    fields = line.split("\t")[1:]
                    if fields and re.search(r"\s{2,}", fields[-1]):          # IoT-23 labeled conn.log quirk
                        fields = fields[:-1] + re.split(r"\s{2,}", fields[-1].strip())
                continue
            if line.startswith("{"):                                         # Zeek JSON
                d = json.loads(line)
                yield {k: (None if v is None else str(v)) for k, v in d.items()}
                continue
            if fields is None:
                continue
            parts = line.split("\t")
            if len(parts) < len(fields):
                parts = parts[:-1] + re.split(r"\s{2,}", parts[-1].strip())
            parts = (parts + [unset] * len(fields))[: len(fields)]
            yield {k: (None if v in (unset, empty) else v) for k, v in zip(fields, parts)}


def convert(val, typ, col):
    if val is None or val == "":
        return None
    try:
        if col == "TIMESTAMP":
            return iso(val) if re.fullmatch(r"-?\d+(\.\d+)?", str(val)) else str(val)
        if typ == "BOOLEAN":                                  # Zeek TSV uses T/F, JSON uses true/false
            return {"true": "T", "false": "F"}.get(str(val).lower(), str(val))
        if typ == "INTEGER":
            return int(float(val))
        if typ in ("FLOAT", "TIMESTAMP"):
            return float(val)
    except ValueError:
        return None
    return str(val)


def load_zeek(conn, zeek_dir: Path, captures: list[str], meta: dict, max_rows: int):
    counts = {t: 0 for t in ZEEK_FILES}
    for cap in captures:
        m = meta.get(cap, {})
        extra = {"IOT_DEVICE": m.get("iot_device", cap), "MALWARE": m.get("malware")}
        for table, names in ZEEK_FILES.items():
            path = next((d / n for d in (zeek_dir / cap, zeek_dir / cap / "bro") for n in names
                         if (d / n).exists()), None)           # full IoT-23 keeps logs in <capture>/bro/
            if path is None:
                print(f"  [skip] {cap}: no log for {table}", file=sys.stderr)
                continue
            cols = [c for c, _ in S.SCHEMA[table]]
            types = dict(S.SCHEMA[table])
            batch = []
            for rec in read_zeek(path):
                if counts[table] >= max_rows:
                    break
                canon = {}
                for k, v in rec.items():
                    raw = ZEEK_ALIASES.get(k.lower(), k)
                    canon[S.canon_col(raw)] = v
                canon.update({k: v for k, v in extra.items() if k in types})
                row = [convert(canon.get(c), types[c], c) for c in cols]
                batch.append(row)
                counts[table] += 1
                if len(batch) >= 5000:
                    _insert(conn, table, cols, batch)
                    batch = []
            _insert(conn, table, cols, batch)
            print(f"  {cap}/{path.name} -> {table}", file=sys.stderr)
    return counts


def _insert(conn, table, cols, rows):
    if rows:
        conn.executemany(f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", rows)


# ------------------------------------------------------------------------ building
def load_building(conn, building_dir: Path | None, long_csv: Path | None):
    series: dict[str, list[tuple[str, str, float]]] = {t: [] for t in set(BUILDING_KIND.values())}
    if long_csv:
        for r in csv.DictReader(long_csv.open(newline="", encoding="utf-8")):
            t = BUILDING_KIND.get(r["kind"].lower())
            if t:
                ts = r["date_time_stamp"]
                series[t].append((r["room_number"], iso(ts) if re.fullmatch(r"\d+(\.\d+)?", ts) else ts, float(r["value"])))
    elif building_dir:
        for room_dir in sorted(p for p in building_dir.iterdir() if p.is_dir()):
            for f in room_dir.glob("*.csv"):
                t = BUILDING_KIND.get(f.stem.lower())
                if not t:
                    continue
                for row in csv.reader(f.open(newline="", encoding="utf-8")):
                    if len(row) >= 2 and re.fullmatch(r"\d+(\.\d+)?", row[0].strip()):
                        series[t].append((room_dir.name, iso(row[0]), float(row[1])))
    avg_temp = {}
    for room, _, v in series["BUILDING_TEMPERATURE"]:
        s, n = avg_temp.get(room, (0.0, 0))
        avg_temp[room] = (s + v, n + 1)
    avg_temp = {r: s / n for r, (s, n) in avg_temp.items()}

    for t, rows in series.items():
        if not rows:
            continue
        vcol = BUILDING_VALUE_COL[t]
        cols = [c for c, _ in S.SCHEMA[t]]
        out = []
        for room, ts, v in rows:
            d = dt.datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
            rec = {"LOCATION_ID": room, "TIMESTAMP": ts, vcol: v, "NUMERIC_DAY": d.day,
                   "NUMERIC_MONTH": d.month, "DAYOFWEEK": d.strftime("%a"),
                   "AVG_TEMPERATURE": avg_temp.get(room)}
            out.append([rec.get(c) for c in cols])
        _insert(conn, t, cols, out)
        print(f"  building -> {t}: {len(out)} rows", file=sys.stderr)
    _insert(conn, "BUILDING_AVG_TEMP", ["LOCATION_ID", "AVG_TEMPERATURE"], [[r, v] for r, v in avg_temp.items()])


# --------------------------------------------------------------------------- check
def check(db_path: str, jsonl: str):
    """How many gold queries are informative (execute AND return rows) on this DB?"""
    conn = sqlite3.connect(db_path)
    recs = [json.loads(l) for l in Path(jsonl).read_text().splitlines() if l.strip()]
    ok = non_empty = 0
    for r in recs:
        rows, _, err = ndb.execute(conn, r["gold_sql_canon"])
        ok += err is None
        non_empty += bool(rows)
    print(f"{db_path}: {len(recs)} gold queries | execute {ok} | non-empty (informative) {non_empty} "
          f"({100 * non_empty / max(1, len(recs)):.1f}%)")
    for t in S.SCHEMA:
        n = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"  {t:<22}{n:>10} rows")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zeek-dir", type=Path)
    p.add_argument("--captures", nargs="+", default=[])
    p.add_argument("--building-dir", type=Path)
    p.add_argument("--building-long-csv", type=Path)
    p.add_argument("--meta", type=Path, help="JSON: capture -> {iot_device, malware}")
    p.add_argument("--max-rows", type=int, default=200000, help="cap per Zeek table")
    p.add_argument("--out", required=True)
    p.add_argument("--check", help="processed test.jsonl: report how many gold queries are informative")
    a = p.parse_args()
    if a.check and not a.zeek_dir and not a.building_dir and not a.building_long_csv:
        return check(a.out, a.check)
    out = Path(a.out)
    if out.exists():
        out.unlink()
    conn = sqlite3.connect(out)
    for t, cols in S.SCHEMA.items():
        conn.execute(f"CREATE TABLE {t} ({', '.join(f'{c} {ndb._SQL_TYPE[ty]}' for c, ty in cols)})")
    meta = json.loads(a.meta.read_text()) if a.meta else {}
    if a.zeek_dir:
        counts = load_zeek(conn, a.zeek_dir, a.captures, meta, a.max_rows)
        print("zeek rows:", counts, file=sys.stderr)
    if a.building_dir or a.building_long_csv:
        load_building(conn, a.building_dir, a.building_long_csv)
    conn.commit()
    conn.close()
    if a.check:
        check(a.out, a.check)


if __name__ == "__main__":
    main()
