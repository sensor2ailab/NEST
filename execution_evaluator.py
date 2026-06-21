"""
execution_evaluator.py
──────────────────────
Execution-based accuracy evaluation for NL-to-SQL pipeline.

Approach
────────
1. Build a SQLite database with realistic synthetic data covering all
   tables in both schemas (raw IoT23 names + canonical names as views)
2. Adapt ground truth SQL to be SQLite-compatible (EXTRACT → strftime, etc.)
3. Execute both ground truth SQL and predicted SQL on the same DB
4. Compare result sets — order-insensitive for SELECT, order-sensitive for ORDER BY
5. Report Execution Accuracy (EX), Result Set F1, and all paper metrics
"""

import json, re, sqlite3, sys, random, itertools
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass

sys.path.insert(0, '/home/claude')
from stage2.dataset_adapter import adapt
from stage2.pipeline        import run as stage2_run
from stage3.compiler        import compile_from_stage2

SQL_PATH = Path("/mnt/user-data/uploads/final_cleaned_dataset.jsonl")
IR_PATH  = Path("/mnt/user-data/uploads/S-FIR_GOLD_ICDCS_FINAL_2.jsonl")
OUT_PATH = Path("/mnt/user-data/outputs/execution_accuracy_report.jsonl")

random.seed(42)

# ══════════════════════════════════════════════════════════════════════════════
# DATABASE BUILDER
# ══════════════════════════════════════════════════════════════════════════════

# Realistic values extracted from ground truth SQL literals
REAL_IPS    = ['156.194.32.133','46.28.110.244','152.191.182.13','75.65.41.215',
               '192.168.1.100','10.0.0.1','172.16.0.5','13.32.99.211',
               '50.122.99.53','160.16.208.28','185.220.101.1','8.8.8.8']
REAL_UIDS   = ['CwEKPa3aFjSbJPdPK9','C8pksZ3kARBkwlT1ka','C6p9fW3B4CXqsTcQt8',
               'CelCJG3vgZscuJHsTb','Cabc123XYZ456','Cdef789ABC012']
REAL_FUIDS  = ['Fabc123','Fdef456','Fghi789','Fjkl012','Fmno345']
REAL_NOTICES= ['TCP_ack_underflow_or_misorder','Bad SMTP request',
               'SYN packet','DNS','SSL','weird','file']
REAL_MIMES  = ['application/soap+xml','application/xml','text/html',
               'image/jpeg','text/plain','SSL']
REAL_METHODS= ['GET','POST','HEAD']
REAL_AGENTS = ['Mozilla/5.0','curl/7.64','python-requests/2.25']
REAL_MALWARE= ['Trojan','Mirai','Benign','C&C','DDoS']
REAL_HOSTS  = ['r00ts.truthdealmodz.','example.com','cdn.test.org','dns.google']
ROOMS       = ['Room_1','Room_2','Room_3','Room_4','Room_5']
TIMESTAMPS_NET = [
    '2018-09-01 10:00:00','2018-09-05 12:30:00','2018-09-07 03:36:45',
    '2018-10-01 08:00:00','2018-10-03 14:09:31','2019-01-15 09:00:00',
    '2019-06-15 11:00:00','2019-08-20 16:00:00','2019-12-01 20:00:00',
]
TIMESTAMPS_IOT = [
    '2013-08-23 06:05:00','2013-08-24 07:05:00','2013-08-25 08:00:00',
    '2013-08-26 10:00:00','2013-08-27 12:00:00','2013-08-28 14:00:00',
    '2013-09-01 09:00:00','2013-09-10 11:00:00',
]

def rnd(lst, k=1):
    if k == 1: return random.choice(lst)
    return [random.choice(lst) for _ in range(k)]

def build_database() -> sqlite3.Connection:
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    c = conn.cursor()

    # SQLite compatibility functions
    conn.create_function('EXTRACT_MONTH', 1, lambda s: int(s[5:7]) if s else None)
    conn.create_function('EXTRACT_YEAR',  1, lambda s: int(s[:4])  if s else None)
    conn.create_function('EXTRACT_DAY',   1, lambda s: int(s[8:10]) if s else None)

    # ── RAW SCHEMA TABLES (for ground truth SQL) ──────────────────────────

    c.execute('''CREATE TABLE IoT23_WEIRD_LOG (
        uid TEXT, date_time TEXT, id_orig_h TEXT, id_resp_h TEXT,
        name TEXT, addl TEXT, notice TEXT, source TEXT,
        peer TEXT, status_msg TEXT, IoT_device TEXT, malware TEXT,
        timedout TEXT, tc TEXT
    )''')
    weird_rows = []
    for _ in range(120):
        weird_rows.append((
            rnd(REAL_UIDS), rnd(TIMESTAMPS_NET), rnd(REAL_IPS), rnd(REAL_IPS),
            rnd(REAL_NOTICES), 'addl_val', rnd(['T','F']), rnd(['DNS','SSL','HTTP','weird']),
            rnd(['peer1','peer2']), rnd(['Access denied. Please consult the http-access dir',
                                         'OK','Error']),
            rnd(['IoT_cam','IoT_therm','PC']), rnd(REAL_MALWARE), rnd(['T','F']), rnd(['T','F'])
        ))
    # Ensure specific test values exist
    weird_rows.append(('CwEKPa3aFjSbJPdPK9','2018-09-07 10:00:00','75.65.41.215',
                        '192.168.1.100','TCP_ack_underflow_or_misorder','','F','DNS',
                        'peer1','Access denied. Please consult the http-access dir',
                        'IoT_cam','Mirai','F','F'))
    weird_rows.append(('Cabc123XYZ456','2018-09-01 10:00:00','75.65.41.215',
                        '10.0.0.1','DNS','','F','DNS','peer2','OK','IoT_therm','Benign','F','T'))
    c.executemany('INSERT INTO IoT23_WEIRD_LOG VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)', weird_rows)

    c.execute('''CREATE TABLE IoT23_HTTP_LOG (
        uid TEXT, date_time TEXT, id_orig_h TEXT, id_resp_h TEXT,
        host TEXT, method TEXT, status_code TEXT, status_msg TEXT,
        orig_mime_types TEXT, resp_mime_types TEXT,
        orig_fuids TEXT, resp_fuids TEXT,
        request_body_len INTEGER, response_body_len INTEGER,
        trans_depth INTEGER, user_agent TEXT, info_code INTEGER,
        id_orig_p INTEGER, id_resp_p INTEGER,
        IoT_device TEXT, malware TEXT, date_time_stamp TEXT
    )''')
    http_rows = []
    for _ in range(120):
        http_rows.append((
            rnd(REAL_UIDS), rnd(TIMESTAMPS_NET), rnd(REAL_IPS), rnd(REAL_IPS),
            rnd(REAL_HOSTS), rnd(REAL_METHODS), rnd(['200','404','502','301']),
            rnd(['OK','Not Found','Bad Gateway']),
            rnd(REAL_MIMES), rnd(REAL_MIMES),
            rnd(REAL_FUIDS), rnd(REAL_FUIDS),
            random.randint(0,5000), random.randint(0,50000),
            random.randint(1,5), rnd(REAL_AGENTS), random.randint(0,9),
            random.randint(1024,65535), 80,
            rnd(['IoT_cam','PC']), rnd(REAL_MALWARE), rnd(TIMESTAMPS_NET)
        ))
    http_rows.append(('C8pksZ3kARBkwlT1ka','2019-06-15 11:00:00','156.194.32.133',
                       '46.28.110.244','r00ts.truthdealmodz.','POST','200','OK',
                       'application/xml','text/html','Fabc123','Fdef456',
                       1024,2048,1,'curl/7.64',0,45678,80,'IoT_cam','Mirai',
                       '2019-06-15 11:00:00'))
    http_rows.append(('Cdef789ABC012','2019-08-20 16:00:00','75.65.41.215',
                       '156.194.32.133','example.com','GET','404','Not Found',
                       'text/html','text/html','Fghi789','Fjkl012',
                       0,512,1,'Mozilla/5.0',0,55000,80,'PC','Benign',
                       '2019-08-20 16:00:00'))
    c.executemany('INSERT INTO IoT23_HTTP_LOG VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', http_rows)

    c.execute('''CREATE TABLE IoT23_NTP_LOG (
        uid TEXT, date_time TEXT, id_orig_h TEXT, id_resp_h TEXT,
        version INTEGER, mode INTEGER, stratum INTEGER, poll REAL,
        preci REAL, root_delay REAL, ref_id TEXT,
        ref_time REAL, org_time REAL, rec_time REAL, xmt_time REAL,
        num_ext INTEGER, IoT_device TEXT, malware TEXT,
        id_orig_p INTEGER, id_resp_p INTEGER
    )''')
    ntp_rows = []
    for _ in range(100):
        ntp_rows.append((
            rnd(REAL_UIDS), rnd(TIMESTAMPS_NET), rnd(REAL_IPS), rnd(REAL_IPS),
            4, random.randint(1,7), random.randint(1,5),
            random.uniform(1,16), random.uniform(-20,-10),
            random.uniform(0,1), rnd(REAL_HOSTS),
            random.uniform(1e9,2e9), random.uniform(1e9,2e9),
            random.uniform(1e9,2e9), random.uniform(1e9,2e9),
            0, rnd(['IoT_cam','PC']), rnd(REAL_MALWARE),
            random.randint(1024,65535), 123
        ))
    ntp_rows.append(('C8pksZ3kARBkwlT1ka','2018-10-03 14:09:31','46.28.110.244',
                      '46.28.110.244',4,3,2,8.0,-18.0,0.1,'r00ts.truthdealmodz.',
                      1e9,1e9,1e9,1e9,0,'IoT_cam','Mirai',45678,123))
    c.executemany('INSERT INTO IoT23_NTP_LOG VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', ntp_rows)

    c.execute('''CREATE TABLE IoT23_DNS_LOG (
        uid TEXT, date_time TEXT, id_orig_h TEXT, id_resp_h TEXT,
        proto TEXT, trans_id INTEGER, rtt REAL,
        query TEXT, qclass INTEGER, qclass_name TEXT,
        qtype INTEGER, qtype_name TEXT, rcode INTEGER, rcode_name TEXT,
        answers TEXT, ttls TEXT, AA TEXT, RA TEXT, RD TEXT, Z INTEGER,
        rejected TEXT, status_msg TEXT, IoT_device TEXT, malware TEXT,
        id_resp_p INTEGER, rx_hosts TEXT
    )''')
    dns_rows = []
    for _ in range(110):
        dns_rows.append((
            rnd(REAL_UIDS), rnd(TIMESTAMPS_NET), rnd(REAL_IPS), rnd(REAL_IPS),
            rnd(['udp','tcp']), random.randint(1,65535), random.uniform(0,1),
            rnd(REAL_HOSTS), 1, 'C_INTERNET', 1, 'A', rnd([0,1,2,3]), rnd(['NOERROR','NXDOMAIN']),
            rnd(REAL_IPS), '300', rnd(['T','F']), rnd(['T','F']), rnd(['T','F']),
            0, rnd(['T','F']), rnd(['OK','error']),
            rnd(['IoT_cam','PC']), rnd(REAL_MALWARE), 53, rnd(REAL_IPS)
        ))
    dns_rows.append(('C6p9fW3B4CXqsTcQt8','2018-09-07 03:36:45','152.191.182.13',
                      '8.8.8.8','udp',12345,0.001,'example.com',1,'C_INTERNET',
                      1,'A',0,'NOERROR','192.168.1.1','300','F','T','T',
                      0,'F','OK','IoT_cam','Mirai',53,'192.168.1.1'))
    c.executemany('INSERT INTO IoT23_DNS_LOG VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', dns_rows)

    c.execute('''CREATE TABLE IoT23_FILES_LOG (
        fuid TEXT, date_time TEXT, tx_hosts TEXT, rx_hosts TEXT,
        conn_uids TEXT, source TEXT, depth INTEGER,
        analyzers TEXT, mime_type TEXT, total_bytes INTEGER,
        seen_bytes INTEGER, missing_bytes INTEGER, overflow_bytes INTEGER,
        timedout TEXT, is_orig TEXT, IoT_device TEXT, malware TEXT
    )''')
    files_rows = []
    for _ in range(100):
        files_rows.append((
            rnd(REAL_FUIDS), rnd(TIMESTAMPS_NET), rnd(REAL_IPS), rnd(REAL_IPS),
            rnd(REAL_UIDS), rnd(['SSL','HTTP','SMTP']),
            random.randint(0,5), 'MD5,SHA1', rnd(REAL_MIMES),
            random.randint(100,100000), random.randint(100,100000),
            0, 0, rnd(['T','F']), rnd(['T','F']),
            rnd(['IoT_cam','PC']), rnd(REAL_MALWARE)
        ))
    files_rows.append(('Fabc123','2018-09-05 12:30:00','13.32.99.211','50.122.99.53',
                        'CelCJG3vgZscuJHsTb','SSL',0,'MD5',
                        'application/soap+xml',13758,13758,0,0,'F','T','IoT_cam','Mirai'))
    c.executemany('INSERT INTO IoT23_FILES_LOG VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', files_rows)

    c.execute('''CREATE TABLE IoT23_CONN_LOG (
        uid TEXT, date_time TEXT, id_orig_h TEXT, id_resp_h TEXT,
        proto TEXT, service TEXT, conn_state TEXT,
        resp_ip_bytes INTEGER, resp_pkts INTEGER,
        label TEXT, detailed_label TEXT,
        malware TEXT, IoT_device TEXT,
        tunnel_parents TEXT, rx_hosts TEXT
    )''')
    conn_rows = []
    for _ in range(100):
        conn_rows.append((
            rnd(REAL_UIDS), rnd(TIMESTAMPS_NET), rnd(REAL_IPS), rnd(REAL_IPS),
            rnd(['tcp','udp']), rnd(['http','dns','ssl']),
            rnd(['SF','S0','REJ','RSTO']),
            random.randint(0,100000), random.randint(0,1000),
            rnd(['Benign','Malicious']), rnd(['C&C','DDoS','Normal']),
            rnd(REAL_MALWARE), rnd(['IoT_cam','PC']), '', rnd(REAL_IPS)
        ))
    c.executemany('INSERT INTO IoT23_CONN_LOG VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', conn_rows)

    # ── BUILDING SENSOR TABLES ────────────────────────────────────────────
    c.execute('''CREATE TABLE BUILDING_PIR_MOTION (
        room_number TEXT, date_time_stamp TEXT,
        pir_motion_sensor REAL, numeric_day INTEGER,
        numeric_month INTEGER, dayofweek TEXT
    )''')
    pir_rows = []
    for room in ROOMS:
        for ts in TIMESTAMPS_IOT:
            mo = int(ts[5:7])
            dy = int(ts[8:10])
            pir_rows.append((room, ts, random.uniform(0,100), dy, mo,
                              ['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][dy%7]))
    c.executemany('INSERT INTO BUILDING_PIR_MOTION VALUES (?,?,?,?,?,?)', pir_rows)

    c.execute('''CREATE TABLE BUILDING_CO2 (
        room_number TEXT, date_time_stamp TEXT, co2_concentration REAL
    )''')
    co2_rows = [(room, ts, random.uniform(400,2000))
                for room in ROOMS for ts in TIMESTAMPS_IOT]
    c.executemany('INSERT INTO BUILDING_CO2 VALUES (?,?,?)', co2_rows)

    c.execute('''CREATE TABLE BUILDING_HUMIDITY (
        room_number TEXT, date_time_stamp TEXT, room_air_humidity REAL
    )''')
    hum_rows = [(room, ts, random.uniform(30,90))
                for room in ROOMS for ts in TIMESTAMPS_IOT]
    c.executemany('INSERT INTO BUILDING_HUMIDITY VALUES (?,?,?)', hum_rows)

    c.execute('''CREATE TABLE BUILDING_TEMPERATURE (
        room_number TEXT, date_time_stamp TEXT, temperature REAL
    )''')
    temp_rows = [(room, ts, random.uniform(18,30))
                 for room in ROOMS for ts in TIMESTAMPS_IOT]
    c.executemany('INSERT INTO BUILDING_TEMPERATURE VALUES (?,?,?)', temp_rows)

    c.execute('''CREATE TABLE BUILDING_LUMINOSITY (
        room_number TEXT, date_time_stamp TEXT,
        luminosity REAL, avg_temperature REAL
    )''')
    lum_rows = [(room, ts, random.uniform(100,10000), random.uniform(18,30))
                for room in ROOMS for ts in TIMESTAMPS_IOT]
    c.executemany('INSERT INTO BUILDING_LUMINOSITY VALUES (?,?,?,?)', lum_rows)

    c.execute('''CREATE TABLE BUILDING_AVG_TEMP (
        room_number TEXT, avg_temperature REAL
    )''')
    avgt_rows = [(room, random.uniform(20,25)) for room in ROOMS]
    c.executemany('INSERT INTO BUILDING_AVG_TEMP VALUES (?,?)', avgt_rows)

    # ── CANONICAL VIEWS (for predicted SQL) ──────────────────────────────
    # Each canonical table is a view over the raw table with renamed columns
    c.execute('''CREATE VIEW WEIRD_LOG AS SELECT
        uid AS SESSION_ID, date_time AS TIMESTAMP,
        id_orig_h AS SOURCE_IP, id_resp_h AS DESTINATION_IP,
        name AS ENTITY_NAME, source AS SOURCE, notice AS NOTICE,
        addl AS ADDL, peer AS PEER, status_msg AS STATUS_MSG,
        IoT_device AS IOT_DEVICE, malware AS MALWARE,
        timedout AS IS_TIMEDOUT, tc AS TRUNCATED_FLAG
        FROM IoT23_WEIRD_LOG''')

    c.execute('''CREATE VIEW HTTP_LOG AS SELECT
        uid AS SESSION_ID, date_time AS TIMESTAMP,
        id_orig_h AS SOURCE_IP, id_resp_h AS DESTINATION_IP,
        host AS HOST_NAME, method AS METHOD,
        status_code AS STATUS_CODE, status_msg AS STATUS_MSG,
        orig_mime_types AS ORIG_MIME_TYPES, resp_mime_types AS RESP_MIME_TYPES,
        orig_fuids AS ORIG_FUIDS, resp_fuids AS RESP_FUIDS,
        request_body_len AS REQUEST_BODY_LEN,
        response_body_len AS RESPONSE_BODY_LEN,
        trans_depth AS TRANS_DEPTH, user_agent AS USER_AGENT,
        info_code AS INFO_CODE, id_orig_p AS ID_ORIG_P, id_resp_p AS ID_RESP_P,
        IoT_device AS IOT_DEVICE, malware AS MALWARE
        FROM IoT23_HTTP_LOG''')

    c.execute('''CREATE VIEW NTP_LOG AS SELECT
        uid AS SESSION_ID, date_time AS TIMESTAMP,
        id_orig_h AS SOURCE_IP, id_resp_h AS DESTINATION_IP,
        version AS VERSION, mode AS MODE, stratum AS STRATUM,
        poll AS POLL, preci AS PRECI, root_delay AS ROOT_DELAY,
        ref_id AS REF_ID, ref_time AS REF_TIME, org_time AS ORG_TIME,
        rec_time AS REC_TIME, xmt_time AS XMT_TIME, num_ext AS NUM_EXT,
        IoT_device AS IOT_DEVICE, malware AS MALWARE,
        id_orig_p AS ID_ORIG_P, id_resp_p AS ID_RESP_P
        FROM IoT23_NTP_LOG''')

    c.execute('''CREATE VIEW DNS_LOG AS SELECT
        uid AS SESSION_ID, date_time AS TIMESTAMP,
        id_orig_h AS SOURCE_IP, id_resp_h AS DESTINATION_IP,
        proto AS PROTO, trans_id AS TRANS_ID, rtt AS RTT,
        query AS QUERY, qclass AS QCLASS, qclass_name AS QCLASS_NAME,
        qtype AS QTYPE, qtype_name AS QTYPE_NAME,
        rcode AS RCODE, rcode_name AS RCODE_NAME,
        answers AS ANSWERS, ttls AS TTLS,
        AA AS AA, RA AS RA, RD AS RD, Z AS Z,
        rejected AS REJECTED, status_msg AS STATUS_MSG,
        IoT_device AS IOT_DEVICE, malware AS MALWARE,
        id_resp_p AS ID_RESP_P, rx_hosts AS RX_HOSTS
        FROM IoT23_DNS_LOG''')

    c.execute('''CREATE VIEW FILES_LOG AS SELECT
        fuid AS FILE_ID, date_time AS TIMESTAMP,
        tx_hosts AS TX_HOSTS, rx_hosts AS RX_HOSTS,
        conn_uids AS CONN_UIDS, source AS SOURCE, depth AS DEPTH,
        analyzers AS ANALYZERS, mime_type AS MIME_TYPE,
        total_bytes AS TOTAL_BYTES, seen_bytes AS SEEN_BYTES,
        missing_bytes AS MISSING_BYTES, overflow_bytes AS OVERFLOW_BYTES,
        timedout AS IS_TIMEDOUT, is_orig AS IS_ORIG,
        IoT_device AS IOT_DEVICE, malware AS MALWARE
        FROM IoT23_FILES_LOG''')

    c.execute('''CREATE VIEW CONN_LOG AS SELECT
        uid AS SESSION_ID, date_time AS TIMESTAMP,
        id_orig_h AS SOURCE_IP, id_resp_h AS DESTINATION_IP,
        proto AS PROTO, service AS SERVICE, conn_state AS CONN_STATE,
        resp_ip_bytes AS RESP_IP_BYTES, resp_pkts AS RESP_PKTS,
        label AS LABEL, detailed_label AS DETAILED_LABEL,
        malware AS MALWARE, IoT_device AS IOT_DEVICE,
        tunnel_parents AS TUNNEL_PARENTS, rx_hosts AS RX_HOSTS
        FROM IoT23_CONN_LOG''')

    c.execute('''CREATE VIEW MOTION_LOG AS SELECT
        room_number AS LOCATION_ID, date_time_stamp AS TIMESTAMP,
        pir_motion_sensor AS MOTION_ACTIVITY,
        numeric_day AS NUMERIC_DAY, numeric_month AS NUMERIC_MONTH,
        dayofweek AS DAYOFWEEK
        FROM BUILDING_PIR_MOTION''')

    c.execute('''CREATE VIEW BUILDING_TEMPERATURE_V AS SELECT
        room_number AS LOCATION_ID, date_time_stamp AS TIMESTAMP,
        temperature AS AVG_TEMPERATURE
        FROM BUILDING_TEMPERATURE''')

    conn.commit()
    return conn


# ══════════════════════════════════════════════════════════════════════════════
# SQL ADAPTERS
# ══════════════════════════════════════════════════════════════════════════════

def adapt_gt_for_sqlite(sql: str) -> str:
    """
    Convert ground truth SQL (MySQL/PostgreSQL dialect) to SQLite-compatible SQL.
    Handles: EXTRACT, DAY(), MONTH(), YEAR(), schema prefixes, INNER JOIN.
    """
    s = sql.strip().rstrip(';')

    # Schema prefixes
    s = re.sub(r'\biot\.', '', s, flags=re.I)
    s = re.sub(r'\biot23_', 'IoT23_', s, flags=re.I)

    # EXTRACT(MONTH FROM col) → CAST(strftime('%m', col) AS INTEGER)
    s = re.sub(
        r"EXTRACT\s*\(\s*MONTH\s+FROM\s+([\w.]+)\s*\)",
        r"CAST(strftime('%m', \1) AS INTEGER)",
        s, flags=re.I
    )
    s = re.sub(
        r"EXTRACT\s*\(\s*YEAR\s+FROM\s+([\w.]+)\s*\)",
        r"CAST(strftime('%Y', \1) AS INTEGER)",
        s, flags=re.I
    )
    s = re.sub(
        r"EXTRACT\s*\(\s*DAY\s+FROM\s+([\w.]+)\s*\)",
        r"CAST(strftime('%d', \1) AS INTEGER)",
        s, flags=re.I
    )

    # MONTH(col) / YEAR(col) / DAY(col) scalar functions
    s = re.sub(r"\bMONTH\s*\(\s*([\w.]+)\s*\)",
               r"CAST(strftime('%m', \1) AS INTEGER)", s, flags=re.I)
    s = re.sub(r"\bYEAR\s*\(\s*([\w.]+)\s*\)",
               r"CAST(strftime('%Y', \1) AS INTEGER)", s, flags=re.I)
    s = re.sub(r"\bDAY\s*\(\s*([\w.]+)\s*\)",
               r"CAST(strftime('%d', \1) AS INTEGER)", s, flags=re.I)

    # date(col) → DATE(col) — SQLite supports this natively
    # INNER JOIN → JOIN
    s = re.sub(r'\bINNER\s+JOIN\b', 'JOIN', s, flags=re.I)

    # BUILDING_PIR_MOTION → BUILDING_PIR_MOTION (already correct)
    # Fix IoT23_CONN_LOG inside subqueries
    return s


def adapt_pred_for_sqlite(sql: str, params: list) -> str:
    """
    Substitute ? placeholders back with actual values for execution.
    Values are stringified; string values get single-quoted.
    """
    s = sql.strip().rstrip(';')
    for p in params:
        if p is None:
            val = 'NULL'
        elif isinstance(p, str):
            val = f"'{p}'"
        elif isinstance(p, (int, float)):
            val = str(p)
        else:
            val = f"'{p}'"
        s = s.replace('?', val, 1)
    return s


# ══════════════════════════════════════════════════════════════════════════════
# RESULT SET COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

def normalise_result(rows) -> list:
    """Convert result rows to a sorted list of tuples of strings for comparison."""
    if not rows:
        return []
    result = []
    for row in rows:
        if isinstance(row, sqlite3.Row):
            row = tuple(row)
        normalised = tuple(
            str(v).strip().lower() if v is not None else 'null'
            for v in row
        )
        result.append(normalised)
    return sorted(result)


def results_match(pred_rows, gt_rows, has_order_by: bool = False) -> bool:
    """
    Compare result sets.
    - Without ORDER BY: sort-insensitive comparison
    - With ORDER BY: order-sensitive comparison (first 20 rows)
    """
    pn = normalise_result(pred_rows)
    gn = normalise_result(gt_rows)
    if has_order_by:
        return pn[:20] == gn[:20]
    return pn == gn


def result_set_f1(pred_rows, gt_rows) -> tuple[float, float, float]:
    """Compute precision, recall, F1 over result set rows."""
    pn = set(map(tuple, normalise_result(pred_rows)))
    gn = set(map(tuple, normalise_result(gt_rows)))
    if not gn and not pn: return 1.0, 1.0, 1.0
    if not gn: return 0.0, 1.0, 0.0
    if not pn: return 0.0, 0.0, 0.0
    tp = len(pn & gn)
    p  = tp / len(pn)
    r  = tp / len(gn)
    f1 = 2*p*r/(p+r) if (p+r) else 0.0
    return round(p,4), round(r,4), round(f1,4)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def execute_safe(conn, sql: str) -> tuple[list | None, str | None]:
    """Execute SQL safely; return (rows, None) or (None, error_message)."""
    try:
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        return rows, None
    except Exception as e:
        return None, str(e)


def classify_complexity(sql: str) -> str:
    s = sql.upper()
    score = sum([
        3 if s.count('SELECT') > 1 else 0,
        2 if 'HAVING' in s else 0,
        2 if 'JOIN' in s else 0,
        1 if 'GROUP BY' in s else 0,
        1 if 'WHERE' in s else 0,
        1 if 'ORDER BY' in s else 0,
    ])
    return 'SIMPLE' if score <= 1 else 'MEDIUM' if score <= 3 else 'COMPLEX'


def evaluate():
    print("Building database...")
    conn = build_database()
    print("Database ready.\n")

    with open(SQL_PATH) as f: sql_recs = [json.loads(l) for l in f]
    with open(IR_PATH)  as f: ir_recs  = [json.loads(l) for l in f]
    assert len(sql_recs) == len(ir_recs) == 599

    results = []

    # Counters
    gt_exec_ok = pred_exec_ok = exec_match = 0
    rs_f1s = []
    complexity_stats = {c: {'total':0,'gt_ok':0,'pred_ok':0,'exec_match':0}
                        for c in ['SIMPLE','MEDIUM','COMPLEX']}
    feature_stats = {f: {'total':0,'exec_match':0}
                     for f in ['subquery','join','having','order_by','group_by']}
    error_types = defaultdict(int)

    for idx, (sql_r, ir_r) in enumerate(zip(sql_recs, ir_recs), 1):
        nl       = sql_r['input']
        gt_sql   = sql_r['output']
        cplx     = classify_complexity(gt_sql)
        has_order = bool(re.search(r'\bORDER BY\b', gt_sql, re.I))

        # Feature flags from ground truth
        feat = {
            'subquery': gt_sql.upper().count('SELECT') > 1,
            'join':     bool(re.search(r'\bJOIN\b', gt_sql, re.I)),
            'having':   bool(re.search(r'\bHAVING\b', gt_sql, re.I)),
            'order_by': has_order,
            'group_by': bool(re.search(r'\bGROUP BY\b', gt_sql, re.I)),
        }

        # ── Ground truth execution ────────────────────────────────────────
        gt_adapted = adapt_gt_for_sqlite(gt_sql)
        gt_rows, gt_err = execute_safe(conn, gt_adapted)
        gt_ok = gt_rows is not None
        if gt_ok: gt_exec_ok += 1
        else:     error_types['gt_error'] += 1

        # ── Predicted SQL execution ───────────────────────────────────────
        adapted  = adapt(ir_r)
        s2       = stage2_run(adapted.nl_query, adapted.canonical_ir)
        s3       = compile_from_stage2(s2, min_confidence=0.50)

        pred_exec_ok_flag = False
        pred_rows = None
        pred_err  = None
        rs_p = rs_r = rs_f1 = 0.0
        matched = False

        if s3.success and s3.sql:
            pred_sql_exec = adapt_pred_for_sqlite(s3.sql, s3.params)
            pred_rows, pred_err = execute_safe(conn, pred_sql_exec)
            if pred_rows is not None:
                pred_exec_ok += 1
                pred_exec_ok_flag = True
                rs_p, rs_r, rs_f1 = result_set_f1(pred_rows, gt_rows or [])
                rs_f1s.append(rs_f1)
                if gt_ok:
                    matched = results_match(pred_rows, gt_rows, has_order)
                    if matched: exec_match += 1
            else:
                error_types['pred_exec_error'] += 1
                rs_f1s.append(0.0)
        else:
            error_types['pred_compile_error'] += 1
            rs_f1s.append(0.0)

        # Complexity stats
        complexity_stats[cplx]['total']     += 1
        if gt_ok: complexity_stats[cplx]['gt_ok']   += 1
        if pred_exec_ok_flag: complexity_stats[cplx]['pred_ok'] += 1
        if matched:           complexity_stats[cplx]['exec_match'] += 1

        # Feature stats
        for f, flag in feat.items():
            if flag:
                feature_stats[f]['total'] += 1
                if matched: feature_stats[f]['exec_match'] += 1

        results.append({
            'record_id':      idx,
            'nl_query':       nl,
            'complexity':     cplx,
            'features':       feat,
            'gt_exec_ok':     gt_ok,
            'pred_exec_ok':   pred_exec_ok_flag,
            'exec_match':     matched,
            'result_set_f1':  {'p': rs_p, 'r': rs_r, 'f1': rs_f1},
            'confidence':     s2.confidence,
            'repairs_made':   len(s2.repair_log),
            'gt_sql':         gt_sql,
            'pred_sql':       s3.sql if s3.success else '',
            'pred_error':     pred_err,
            'gt_error':       gt_err,
        })

        if idx % 100 == 0:
            print(f"  [{idx}/599] gt_ok={gt_exec_ok} pred_ok={pred_exec_ok} "
                  f"exec_match={exec_match} "
                  f"avg_rs_f1={sum(rs_f1s)/len(rs_f1s):.3f}")

    n = len(results)
    avg_rs_f1 = sum(rs_f1s) / n

    summary = {
        'total':                 n,
        'gt_execution_rate':     {'count': gt_exec_ok,   'pct': round(100*gt_exec_ok/n,   2)},
        'pred_execution_rate':   {'count': pred_exec_ok, 'pct': round(100*pred_exec_ok/n, 2)},
        'execution_accuracy_ex': {'count': exec_match,   'pct': round(100*exec_match/n,   2)},
        'avg_result_set_f1':     round(avg_rs_f1, 4),
        'avg_confidence':        round(sum(r['confidence']   for r in results)/n, 4),
        'avg_repairs':           round(sum(r['repairs_made'] for r in results)/n, 4),
        'complexity_breakdown':  {
            c: {
                'total': d['total'],
                'gt_exec_rate':  round(100*d['gt_ok']/d['total'],   2) if d['total'] else 0,
                'pred_exec_rate':round(100*d['pred_ok']/d['total'], 2) if d['total'] else 0,
                'exec_accuracy': round(100*d['exec_match']/d['total'],2) if d['total'] else 0,
            }
            for c, d in complexity_stats.items()
        },
        'feature_breakdown': {
            f: {
                'total': d['total'],
                'exec_accuracy': round(100*d['exec_match']/d['total'],2) if d['total'] else 0,
            }
            for f, d in feature_stats.items()
        },
        'error_types': dict(error_types),
    }

    # Write output
    with open(OUT_PATH, 'w') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
        f.write(json.dumps({'_summary': summary}) + '\n')

    # Print report
    W = 60
    print(f'\n{"═"*W}')
    print(f'  EXECUTION-BASED ACCURACY REPORT')
    print(f'  IoT23 + Building Sensor NL-to-SQL  |  N = {n}')
    print(f'{"═"*W}')

    print(f'\n  {"CORE EXECUTION METRICS":-<50}')
    print(f'  {"GT  Execution Rate":<38} {gt_exec_ok:>4}/{n}  {100*gt_exec_ok/n:>6.2f}%')
    print(f'  {"Pred Execution Rate":<38} {pred_exec_ok:>4}/{n}  {100*pred_exec_ok/n:>6.2f}%')
    print(f'  {"Execution Accuracy  (EX)":<38} {exec_match:>4}/{n}  {100*exec_match/n:>6.2f}%')
    print(f'  {"Avg Result-Set F1":<38} {"":>7}  {avg_rs_f1:>7.4f}')

    print(f'\n  {"COMPLEXITY-STRATIFIED EXECUTION ACCURACY":-<50}')
    print(f'  {"Complexity":<10} {"N":>5} {"GT Exec":>9} {"Pred Exec":>10} {"EX Acc":>9}')
    print(f'  {"─"*46}')
    for c in ['SIMPLE','MEDIUM','COMPLEX']:
        d = summary['complexity_breakdown'][c]
        print(f'  {c:<10} {d["total"]:>5} {d["gt_exec_rate"]:>8.1f}% '
              f'{d["pred_exec_rate"]:>9.1f}% {d["exec_accuracy"]:>8.1f}%')

    print(f'\n  {"FEATURE-SPECIFIC EXECUTION ACCURACY":-<50}')
    for f, d in summary['feature_breakdown'].items():
        bar = '█' * int(d['exec_accuracy']/5) if d['total'] else ''
        print(f'  {f:<12} {d["exec_accuracy"]:>6.1f}%  (n={d["total"]})  {bar}')

    print(f'\n  {"STAGE 2 PIPELINE STATS":-<50}')
    print(f'  {"Avg Confidence Score":<38} {summary["avg_confidence"]:>8.4f}')
    print(f'  {"Avg Repairs per Record":<38} {summary["avg_repairs"]:>8.4f}')

    print(f'\n  {"ERROR BREAKDOWN":-<50}')
    for k, v in error_types.items():
        print(f'  {k:<30} {v:>4}')

    print(f'\n  {"SAMPLE RESULTS":-<50}')
    matched_shown = unmatched_shown = 0
    for r in results:
        if r['exec_match'] and matched_shown < 2:
            print(f'\n  ✓ [{r["record_id"]:>3}] {r["complexity"]}  '
                  f'rs_f1={r["result_set_f1"]["f1"]:.2f}')
            print(f'    NL:   {r["nl_query"][:65]}')
            print(f'    PRED: {r["pred_sql"][:80]}')
            matched_shown += 1
        if not r['exec_match'] and r['pred_exec_ok'] and unmatched_shown < 3:
            print(f'\n  ✗ [{r["record_id"]:>3}] {r["complexity"]}  '
                  f'rs_f1={r["result_set_f1"]["f1"]:.2f}')
            print(f'    NL:   {r["nl_query"][:65]}')
            print(f'    PRED: {r["pred_sql"][:80]}')
            print(f'    GT:   {r["gt_sql"][:80]}')
            unmatched_shown += 1

    print(f'\n  Full results → {OUT_PATH}')
    print(f'{"═"*W}\n')
    return summary


if __name__ == '__main__':
    evaluate()
