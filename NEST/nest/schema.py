"""Schema registry S, context map M and join-path table (IoT-SQL: 6 IoT-23 Zeek logs + 6 building tables).

Tables/columns come from the dataset's own context_map, the SQL in final_cleaned_dataset.jsonl and the
view definitions in the authors' evaluator. Column TYPES are inferred from names (heuristic).
"""
from __future__ import annotations

import re
from typing import Optional

TEXT, INTEGER, FLOAT, TIMESTAMP, BOOLEAN = "TEXT", "INTEGER", "FLOAT", "TIMESTAMP", "BOOLEAN"
NUMERIC_TYPES = {INTEGER, FLOAT, TIMESTAMP}

def _typ(c: str) -> str:
    if c == "TIMESTAMP":
        return TIMESTAMP
    if c in ("REF_TIME", "ORG_TIME", "REC_TIME", "XMT_TIME", "RTT", "DURATION", "POLL", "PRECI", "ROOT_DELAY",
             "ROOT_DISP", "MOTION_ACTIVITY", "LUMINOSITY", "CO2_CONCENTRATION", "ROOM_AIR_HUMIDITY",
             "TEMPERATURE", "AVG_TEMPERATURE"):
        return FLOAT
    if c.startswith("IS_") or c in ("AA", "TRUNCATED_FLAG", "RA", "RD", "REJECTED", "TRUNCATED_FLAG"):
        return BOOLEAN
    if (c.endswith(("_BYTES", "_PKTS", "_LEN", "_CODE")) or c in (
            "STRATUM", "VERSION", "MODE", "DEPTH", "TRANS_ID", "TRANS_DEPTH", "NUM_EXT", "RCODE", "QTYPE",
            "QCLASS", "Z", "NUMERIC_DAY", "NUMERIC_MONTH") or re.fullmatch(r"ID_(ORIG|RESP)_P", c)):
        return INTEGER
    return TEXT


_NET = ["SESSION_ID", "TIMESTAMP", "SOURCE_IP", "DESTINATION_IP"]
_COLS = {
    "HTTP_LOG": _NET + ["HOST_NAME", "METHOD", "URI", "STATUS_CODE", "STATUS_MSG", "ORIG_MIME_TYPES",
        "RESP_MIME_TYPES", "ORIG_FUIDS", "RESP_FUIDS", "REQUEST_BODY_LEN", "RESPONSE_BODY_LEN", "TRANS_DEPTH",
        "USER_AGENT", "INFO_CODE", "ID_ORIG_P", "ID_RESP_P", "IOT_DEVICE", "MALWARE"],
    "WEIRD_LOG": _NET + ["ENTITY_NAME", "SOURCE", "NOTICE", "ADDL", "PEER", "STATUS_MSG", "IOT_DEVICE",
        "MALWARE", "IS_TIMEDOUT", "TRUNCATED_FLAG", "ID_ORIG_P", "ID_RESP_P"],
    "FILES_LOG": ["FILE_ID", "TIMESTAMP", "TX_HOSTS", "RX_HOSTS", "CONN_UIDS", "SOURCE", "DEPTH", "ANALYZERS",
        "MIME_TYPE", "DURATION", "TOTAL_BYTES", "SEEN_BYTES", "MISSING_BYTES", "OVERFLOW_BYTES", "IS_TIMEDOUT",
        "IS_ORIG", "IOT_DEVICE", "MALWARE"],
    "NTP_LOG": _NET + ["VERSION", "MODE", "STRATUM", "POLL", "PRECI", "ROOT_DELAY", "ROOT_DISP", "REF_ID",
        "REF_TIME", "ORG_TIME", "REC_TIME", "XMT_TIME", "NUM_EXT", "IOT_DEVICE", "MALWARE", "ID_ORIG_P",
        "ID_RESP_P"],
    "DNS_LOG": _NET + ["PROTO", "TRANS_ID", "RTT", "QUERY", "QCLASS", "QCLASS_NAME", "QTYPE", "QTYPE_NAME",
        "RCODE", "RCODE_NAME", "ANSWERS", "TTLS", "AA", "TRUNCATED_FLAG", "RA", "RD", "Z", "REJECTED", "STATUS_MSG",
        "IOT_DEVICE", "MALWARE", "ID_ORIG_P", "ID_RESP_P", "RX_HOSTS"],
    "CONN_LOG": _NET + ["PROTO", "SERVICE", "CONN_STATE", "DURATION", "ORIG_PKTS", "ORIG_IP_BYTES", "RESP_PKTS",
        "RESP_IP_BYTES", "LABEL", "DETAILED_LABEL", "MALWARE", "IOT_DEVICE", "TUNNEL_PARENTS", "RX_HOSTS"],
    "MOTION_LOG": ["LOCATION_ID", "TIMESTAMP", "MOTION_ACTIVITY", "NUMERIC_DAY", "NUMERIC_MONTH", "DAYOFWEEK"],
    "BUILDING_CO2": ["LOCATION_ID", "TIMESTAMP", "CO2_CONCENTRATION"],
    "BUILDING_HUMIDITY": ["LOCATION_ID", "TIMESTAMP", "ROOM_AIR_HUMIDITY"],
    "BUILDING_TEMPERATURE": ["LOCATION_ID", "TIMESTAMP", "TEMPERATURE"],
    "BUILDING_LUMINOSITY": ["LOCATION_ID", "TIMESTAMP", "LUMINOSITY", "AVG_TEMPERATURE"],
    "BUILDING_AVG_TEMP": ["LOCATION_ID", "AVG_TEMPERATURE"],
}
SCHEMA: dict[str, list[tuple[str, str]]] = {t: [(c, _typ(c)) for c in cols] for t, cols in _COLS.items()}

# Context map M (raw -> canonical). Taken from the context_map in S-FIR_GOLD_ICDCS_FINAL.jsonl;
# anything not listed maps to its upper-cased self (the dataset's own default rule).
RAW_TO_CANON = {
    "id_orig_h": "SOURCE_IP", "id_resp_h": "DESTINATION_IP", "uid": "SESSION_ID", "fuid": "FILE_ID",
    "room_number": "LOCATION_ID", "pir_motion_sensor": "MOTION_ACTIVITY", "date_time_stamp": "TIMESTAMP",
    "date_time": "TIMESTAMP", "ts": "TIMESTAMP", "name": "ENTITY_NAME", "timedout": "IS_TIMEDOUT",
    "tc": "TRUNCATED_FLAG", "host": "HOST_NAME", "destination_ip": "DESTINATION_IP",
}
RAW_TABLES = {
    "building_pir_motion": "MOTION_LOG", "iot23_http_log": "HTTP_LOG", "iot23_weird_log": "WEIRD_LOG",
    "iot23_files_log": "FILES_LOG", "iot23_dns_log": "DNS_LOG", "iot23_ntp_log": "NTP_LOG",
    "iot23_conn_log": "CONN_LOG",
}

# Join paths: unlisted pairs are inferred from shared columns in this priority order.
JOIN_OVERRIDES: dict[tuple[str, str], tuple[str, str]] = {}
JOIN_KEY_PRIORITY = ["SOURCE_IP", "SESSION_ID", "LOCATION_ID"]

TABLES = set(SCHEMA)
_FIELDS = {t: dict(cols) for t, cols in SCHEMA.items()}
AGG_FUNCS = ("COUNT", "SUM", "AVG", "MIN", "MAX")
_EXPR_RE = re.compile(r"^\s*(COUNT|SUM|AVG|MIN|MAX)\s*\(\s*(DISTINCT\s+)?([\w.*]+)\s*\)\s*$", re.I)


def canon_col(name: str) -> str:
    key = name.strip().strip('"`[]').replace(".", "_").lower()
    return RAW_TO_CANON.get(key, key.upper())


def canon_table(name: str) -> str:
    raw = name.strip().strip('"`[]')
    if "." in raw:
        raw = raw.split(".")[-1]                      # drop schema prefix (iot.)
    if raw.lower() in RAW_TABLES:
        return RAW_TABLES[raw.lower()]
    n = raw.upper().replace(" ", "_")
    if n in TABLES:
        return n
    if n + "_LOG" in TABLES:
        return n + "_LOG"
    return n


def is_table(name: str) -> bool:
    return canon_table(name) in TABLES


def fields(table: str) -> dict[str, str]:
    return _FIELDS.get(table, {})


def field_type(table: str, col: str) -> Optional[str]:
    return fields(table).get(col)


def col_owner(col: str, relations: list[str]) -> Optional[str]:
    """First relation (in order) that owns `col`."""
    for r in relations:
        if col in fields(r):
            return r
    return None


_TIMEFN_RE = re.compile(r"^(DATE|YEAR|MONTH|DAY|TIME|DAYOFWEEK)\((.+)\)$", re.I)


def unwrap_time(s: str):
    """'DATE(TIMESTAMP)' -> ('DATE', 'TIMESTAMP'); otherwise (None, s)."""
    m = _TIMEFN_RE.match((s or "").strip())
    return (m.group(1).upper(), m.group(2).strip()) if m else (None, (s or "").strip())


def parse_expr(s: str):
    """'COUNT(DISTINCT X)' -> ('COUNT', True, 'X'); 'X' -> (None, False, 'X')."""
    m = _EXPR_RE.match(s or "")
    if m:
        return m.group(1).upper(), bool(m.group(2)), m.group(3).upper()
    return None, False, (s or "").strip()


def join_path(a: str, b: str) -> Optional[tuple[str, str]]:
    """(col_in_a, col_in_b) or None."""
    if (a, b) in JOIN_OVERRIDES:
        return JOIN_OVERRIDES[(a, b)]
    if (b, a) in JOIN_OVERRIDES:
        return JOIN_OVERRIDES[(b, a)][::-1]
    fa, fb = fields(a), fields(b)
    for k in JOIN_KEY_PRIORITY:
        if k in fa and k in fb:
            return k, k
    return None


def schema_prompt() -> str:
    return "\n".join(f"{t}({', '.join(c for c, _ in cols)})" for t, cols in SCHEMA.items())
